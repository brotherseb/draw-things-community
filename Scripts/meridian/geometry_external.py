"""Geometry for Meridian with MapAnything (Apache 2.0) or Depth Anything 3 BASE (Apache 2.0).

Started by meridian_mac.py as a subprocess, with the python of the model's virtual environment (their dependencies
break Meridian's). Input: the frames as Meridian gives them to VGGT, [N,3,512,512] in [0,1].
Output (.pt file): depth and conf [N,512,512], extr OpenCV w2c [N,3,4], intr [N,3,3] in the 512 frame.
meridian_mac.py then filters the points (edges, confidence), as for VGGT.
"""
import argparse
import os
import sys
import time

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from meridian_mac import _install_chunked_attention  # noqa: E402


def device_for(name):
    if name == "mps" and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def to_512(x, res, mode="bilinear"):
    return F.interpolate(x.float().cpu()[:, None], size=(res, res), mode=mode, align_corners=False)[:, 0]


def run_mapanything(imgs, weights, device, res):
    from mapanything.models import MapAnything
    from mapanything.utils.image import preprocess_inputs

    model = MapAnything.from_pretrained(weights).to(device).eval()
    u8 = (imgs.permute(0, 2, 3, 1) * 255).round().clamp(0, 255).to(torch.uint8)
    views = preprocess_inputs([{"img": u8[i]} for i in range(len(u8))], resize_mode="square", size=518)
    # fp32: fp16 gives a background torn into steps in render.mp4.
    with torch.inference_mode():
        preds = model.infer(views, memory_efficient_inference=True, minibatch_size=1, use_amp=False,
                            apply_mask=True, mask_edges=False, apply_confidence_mask=False)
    depth, conf, extr, intr = [], [], [], []
    for p in preds:
        d = p["depth_z"][0, ..., 0].float().cpu()
        c = p["conf"][0].float().cpu()
        if "mask" in p:
            c = c * p["mask"][0, ..., 0].float().cpu()
        side = d.shape[-1]
        depth.append(to_512(d[None], res)[0])
        conf.append(to_512(c[None], res)[0])
        w2c = torch.linalg.inv(p["camera_poses"][0].float().cpu())  # cam2world OpenCV -> world2cam
        extr.append(w2c[:3, :4])
        k = p["intrinsics"][0].float().cpu().clone()
        k[:2] *= res / side
        intr.append(k)
    return torch.stack(depth), torch.stack(conf), torch.stack(extr), torch.stack(intr)


def run_da3(imgs, weights, device, res, process_res=504):
    # api.forward picks bf16 when torch.cuda.is_bf16_supported(): force fp16 on a Mac.
    torch.cuda.is_bf16_supported = lambda *a, **k: False
    from depth_anything_3.api import DepthAnything3

    model = DepthAnything3.from_pretrained(weights).to(device=device).eval()
    u8 = (imgs.permute(0, 2, 3, 1) * 255).round().clamp(0, 255).to(torch.uint8).numpy()
    pred = model.inference([u8[i] for i in range(len(u8))], process_res=process_res, process_res_method="upper_bound_resize")
    d = torch.from_numpy(pred.depth).float()
    c = torch.from_numpy(pred.conf).float() if pred.conf is not None else torch.ones_like(d)
    side = d.shape[-1]
    e = torch.from_numpy(pred.extrinsics).float()[:, :3, :4]  # OpenCV world2cam
    k = torch.from_numpy(pred.intrinsics).float().clone()
    k[:, :2] *= res / side
    return to_512(d, res), to_512(c, res), e, k


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, choices=["mapanything", "da3"])
    parser.add_argument("--weights", required=True)
    parser.add_argument("--images", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--res", type=int, default=512)
    parser.add_argument("--device", default="mps")
    parser.add_argument("--attention-chunk-gb", type=float, default=2.0)
    parser.add_argument("--da3-res", type=int, default=504,
                        help="working resolution of DA3 (a multiple of 14); lower means less memory and coarser depth")
    args = parser.parse_args()
    if args.da3_res % 14 or args.da3_res < 224:
        sys.exit("--da3-res: a multiple of 14, at least 224 (504 by default).")

    _install_chunked_attention(args.attention_chunk_gb)
    if args.images.startswith("random:"):
        # Memory measurement only: N random frames, nothing is written (--out -).
        imgs = torch.rand(int(args.images.split(":")[1]), 3, args.res, args.res)
    else:
        imgs = torch.load(args.images, map_location="cpu").float()
    device = device_for(args.device)
    start = time.time()
    run = run_mapanything if args.model == "mapanything" else run_da3
    extra = {"process_res": args.da3_res} if args.model == "da3" else {}
    depth, conf, extr, intr = run(imgs, args.weights, device, args.res, **extra)
    for name, t, shape in (("depth", depth, (len(imgs), args.res, args.res)), ("extr", extr, (len(imgs), 3, 4)),
                           ("intr", intr, (len(imgs), 3, 3))):
        if tuple(t.shape) != shape:
            sys.exit(f"{name}: shape {tuple(t.shape)}, expected {shape}")
    mem = ""
    if device.type == "mps":
        mem = f", MPS memory reserved {torch.mps.driver_allocated_memory() / 2**30:.1f} GB"
    print(f"Geometry {args.model}{f' at {args.da3_res}' if args.model == 'da3' else ''}: {len(imgs)} frames in {time.time() - start:.0f} s{mem}", flush=True)
    if args.out != "-":
        torch.save(dict(depth=depth, conf=conf, extr=extr, intr=intr), args.out)


if __name__ == "__main__":
    main()
