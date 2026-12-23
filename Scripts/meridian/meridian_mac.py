"""Mac (MPS) fixes and choice of the geometry model for Meridian's own `inference/sample.py`.

Loaded by meridian_prepare.py before it runs sample.py: `install(...)` replaces functions of `recam.geometry`
(sample.py imports them by name, hence the installation first).

- Chunked attention on MPS: `scaled_dot_product_attention` builds the whole attention matrix, and the global attention
  of VGGT over 73 frames (about 75,000 tokens) would need about 344 GB. Same computation, by chunks of queries.
- Resizes of `recam.geometry` on the CPU: on MPS the images are wrong from the 17th on (grey mosaic).
- MPS memory released after the reconstruction, point cloud rendered on the CPU (out of memory at 124 frames).
- Cache of the reconstruction, which depends only on the input frames and the geometry model.
- Geometry model: `omega`, `vggt-commercial`, `da3` or `mapanything` (licenses in README.md). VGGT-1B works at 518x518
  (patches of 14); its depth and cameras are brought back to the 512x512 frame Meridian expects. The dependencies of
  MapAnything and Depth Anything 3 break Meridian's environment: each runs in its own virtual environment through
  geometry_external.py, started as a subprocess.
"""
import gc
import hashlib
import math
import os
import sys

import torch
import torch.nn.functional as F

COMMERCIAL_RES = 518  # input size of VGGT-1B (37 x 37 patches of 14)


def _free():
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()


def _install_chunked_attention(chunk_gb):
    sdpa = F.scaled_dot_product_attention
    budget = int(chunk_gb * 2**30 / 4)

    def chunked(q, k, v, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None, **kw):
        rows = math.prod(q.shape[:-2]) * k.shape[-2]
        if q.device.type != "mps" or attn_mask is not None or is_causal or rows * q.shape[-2] <= budget:
            return sdpa(q, k, v, attn_mask=attn_mask, dropout_p=dropout_p, is_causal=is_causal, scale=scale, **kw)
        step = max(1, budget // rows)
        return torch.cat([sdpa(q[..., i:i + step, :], k, v, dropout_p=dropout_p, scale=scale, **kw)
                          for i in range(0, q.shape[-2], step)], dim=-2)

    F.scaled_dot_product_attention = chunked


def _load_commercial(repo, weights, device):
    """VGGT-1B-Commercial: `weights` is the folder downloaded from facebook/VGGT-1B-Commercial, or the file."""
    if repo:
        sys.path.insert(0, repo)
    from vggt.models.vggt import VGGT

    path = weights
    if os.path.isdir(path):
        try:
            model = VGGT.from_pretrained(path)
            return model.eval().to(device)
        except Exception:  # not in the hub format: look for the weights file
            names = sorted(n for n in os.listdir(path) if n.endswith((".safetensors", ".pt", ".pth", ".bin")))
            if not names:
                raise RuntimeError(f"No weights file in {path}")
            path = os.path.join(path, names[0])
    if path.endswith(".safetensors"):
        from safetensors.torch import load_file
        state = load_file(path)
    else:
        state = torch.load(path, map_location="cpu")
        state = state.get("model", state) if isinstance(state, dict) else state
    model = VGGT()
    model.load_state_dict(state)
    return model.eval().to(device)


def _reconstruct_commercial(g, model, imgs):
    """Same output as `recam.geometry.reconstruct` (VGGT 512 frame), from VGGT-1B at 518."""
    from vggt.utils.pose_enc import pose_encoding_to_extri_intri

    device = imgs.device
    res = g.RES
    x = F.interpolate(imgs.detach().cpu().float(), size=(COMMERCIAL_RES, COMMERCIAL_RES), mode="bicubic",
                      align_corners=False, antialias=True).clamp_(0, 1)
    with torch.inference_mode():
        pred = model(x.to(device))
    extr, intr = pose_encoding_to_extri_intri(pred["pose_enc"].float().cpu(), (COMMERCIAL_RES, COMMERCIAL_RES))
    extr = extr[0].float().clone()
    intr = g.scale_k(intr[0].float().clone(), res / COMMERCIAL_RES)
    depth = F.interpolate(pred["depth"][0, ..., 0].float().cpu()[:, None], size=(res, res), mode="bilinear",
                          align_corners=False)[:, 0]
    conf = F.interpolate(pred["depth_conf"][0].float().cpu()[:, None], size=(res, res), mode="bilinear",
                         align_corners=False)[:, 0].clone()
    del pred
    return _finish(g, depth, conf, extr, intr, device)


def _finish(g, depth, conf, extr, intr, device):
    """Depth, confidence [N,512,512], extr w2c [N,3,4], intr [N,3,3] (512 frame) -> output of reconstruct."""
    depth, conf = depth.float().cpu(), conf.float().cpu().clone()
    extr, intr = extr.float().cpu(), intr.float().cpu()
    # Same filter as recam.geometry.reconstruct: depth edges and the least certain points are dropped.
    mx = F.max_pool2d(depth[None], 3, 1, 1)[0]
    mn = -F.max_pool2d(-depth[None], 3, 1, 1)[0]
    conf[(mx - mn) / depth.abs().clamp(min=1e-6) > g.EDGE_RTOL] = 0.0
    keep = torch.isfinite(depth) & torch.isfinite(conf) & (conf > 1e-5)
    q = torch.stack([torch.quantile(conf[i][keep[i]], g.CONF_PCT / 100) if keep[i].any()
                     else conf.new_zeros(()) for i in range(len(conf))])
    keep &= conf >= q[:, None, None]
    w2c = torch.eye(4).repeat(len(depth), 1, 1)
    w2c[:, :3, :4] = extr
    out = dict(extr=extr, intr=intr, depth=depth.clone(), keep=keep.clone(), c2w=torch.linalg.inv(w2c))
    # contiguous(): on the CPU linalg.inv returns a column-major matrix; moved as is to MPS, the linalg.inv that
    # follows in sample.py fails ("A_t.is_contiguous() INTERNAL ASSERT").
    return {k: v.contiguous().to(device) for k, v in out.items()}


def _reconstruct_external(g, imgs, geometry, python, weights, chunk_gb, da3_res=504):
    """MapAnything or DA3 in their own virtual environment (subprocess); the filter and the rest stay here."""
    import subprocess
    import tempfile

    here = os.path.dirname(os.path.abspath(__file__))
    with tempfile.TemporaryDirectory() as tmp:
        src, dst = os.path.join(tmp, "imgs.pt"), os.path.join(tmp, "geometry.pt")
        torch.save(imgs.detach().cpu().contiguous(), src)
        _free()
        cmd = [python, os.path.join(here, "geometry_external.py"), "--model", geometry, "--weights", weights,
               "--images", src, "--out", dst, "--res", str(g.RES), "--attention-chunk-gb", str(chunk_gb)]
        if geometry == "da3":
            cmd += ["--da3-res", str(da3_res)]
        # MPS ceiling: beyond it, a "MPS backend out of memory" error instead of freezing the Mac. 1.0 is the working
        # set macOS recommends; the low watermark must stay under the high one (default 1.4).
        env = dict(os.environ, PYTORCH_ENABLE_MPS_FALLBACK="1", PYTORCH_MPS_HIGH_WATERMARK_RATIO="1.0",
                   PYTORCH_MPS_LOW_WATERMARK_RATIO="0.8")
        if geometry == "da3":
            # torch and opencv / pycolmap each load their own libomp: without this, it stops at once
            # ("OMP: Error #15").
            env["KMP_DUPLICATE_LIB_OK"] = "TRUE"
        if subprocess.run(cmd, env=env).returncode != 0:
            raise RuntimeError(f"geometry_external.py ({geometry}) failed")
        r = torch.load(dst, map_location="cpu")
    return _finish(g, r["depth"], r["conf"], r["extr"], r["intr"], imgs.device)


def install(meridian, cache_dir, chunk_gb=2.0, geometry="omega", commercial_repo=None, commercial_weights=None,
            external_python=None, external_weights=None, da3_res=504):
    _install_chunked_attention(chunk_gb)
    sys.path.insert(0, meridian)
    import recam.geometry as g

    def resize_u8(x, size, mode=g.TF.InterpolationMode.BILINEAR, chunk=16):
        out = []
        for i in range(0, len(x), chunk):
            y = g.TF.resize(x[i:i + chunk].cpu().contiguous().permute(0, 3, 1, 2).float(), list(size), mode,
                            antialias=True)
            out.append(y.clamp_(0, 255).round_().to(torch.uint8).permute(0, 2, 3, 1).contiguous())
        return torch.cat(out).to(x.device)

    def to_input(x, chunk=16):
        out = []
        for i in range(0, len(x), chunk):
            y = x[i:i + chunk].cpu().contiguous().permute(0, 3, 1, 2).float().div(255)
            out.append(g.TF.resize(y, [g.RES, g.RES], g.TF.InterpolationMode.BICUBIC, antialias=True).clamp_(0, 1))
        return torch.cat(out).to(x.device)

    g.resize_u8, g.to_input = resize_u8, to_input

    omega_loader, omega_reconstruct, warp = g.vggt, g.reconstruct, g.warp

    class LazyModel:
        """Loads the geometry model only when the reconstruction is not in the cache."""

        def __init__(self, *a, **k):
            self.a, self.k, self.m = a, k, None

        def load(self):
            if self.m is None:
                if geometry == "omega":
                    self.m = omega_loader(*self.a, **self.k)
                elif geometry in ("mapanything", "da3"):
                    self.m = "external"  # loaded in the subprocess
                else:
                    device = self.a[2] if len(self.a) > 2 else self.k.get("device", "cpu")
                    self.m = _load_commercial(commercial_repo, commercial_weights, device)
            return self.m

        def __call__(self, imgs):
            return self.load()(imgs)

    g.vggt = lambda *a, **k: LazyModel(*a, **k)
    label = {"omega": "VGGT-Omega", "vggt-commercial": "VGGT-1B-Commercial", "mapanything": "MapAnything (Apache)",
             "da3": "Depth Anything 3 BASE"}[geometry]

    def reconstruct(model, imgs):
        digest = hashlib.sha256(imgs.detach().cpu().contiguous().numpy().tobytes()).hexdigest()[:32]
        key = digest if geometry == "omega" else f"{geometry}-{digest}"
        if geometry == "da3" and da3_res != 504:
            key = f"da3-{da3_res}-{digest}"  # another working resolution is another reconstruction
        path = os.path.join(cache_dir, key + ".pt")
        if os.path.isfile(path):
            print(f"Geometry {label} read from the cache: {path}", flush=True)
            try:
                os.utime(path)  # last use, so that old reconstructions can be told apart
            except OSError:
                pass
            return {k: v.contiguous().to(imgs.device) for k, v in torch.load(path, map_location="cpu").items()}
        print(f"Geometry: {label}", flush=True)
        # Loaded first: reconstruct imports the package of the model on its first line, and loading is what adds its
        # repository to the import path.
        model.load()
        if geometry == "omega":
            out = omega_reconstruct(model, imgs)
        elif geometry in ("mapanything", "da3"):
            out = _reconstruct_external(g, imgs, geometry, external_python, external_weights, chunk_gb, da3_res)
        else:
            out = _reconstruct_commercial(g, model.m, imgs)
        os.makedirs(cache_dir, exist_ok=True)
        torch.save({k: v.detach().cpu().contiguous() for k, v in out.items()}, path + ".tmp")
        os.replace(path + ".tmp", path)
        model.m = None
        _free()
        return out

    def warp_cpu(S, w2c, intr_t, src_full, box, canvas):
        _free()
        device = src_full.device
        img, cov = warp({k: v.cpu() for k, v in S.items()}, w2c.cpu(), intr_t.cpu(), src_full.cpu(), box, canvas)
        return img.to(device), cov.to(device)

    g.reconstruct, g.warp = reconstruct, warp_cpu
