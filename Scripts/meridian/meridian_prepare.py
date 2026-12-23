#!/usr/bin/env python3
"""Meridian (Viggle) geometry step on a Mac: writes the folder read by `draw-things-cli generate --meridian`.

Experimental. Meridian films an existing clip again from another camera: a geometry model estimates depth and
cameras, the point cloud is rendered from the requested camera (grey holes where the source saw nothing), then
MiniMax H3 FL2VA with the Meridian LoRAs completes that render.
This script does the first part. It runs Meridian's own `inference/sample.py` with `--preview-only` on MPS (it is
written for CUDA; only the line `device = torch.device("cuda")` is replaced), then adds what the CLI needs:
  source.mp4         <Video 1>, the source cropped to the output size (768 class)
  cond_render.mp4    <Video 2>, the point-cloud render at the condition size (480 class)
  prompt_embeds.f32  Meridian's frozen prompt for this length (assets/fixed_embed_N.pt, raw Float32)
  meridian.json      frames, canvas, cond_canvas, embed_tokens (and the geometry command)

See README.md in this folder for the setup, the licenses and an example.

Everything after `--` is passed as is to sample.py (--yaw, --truck, --dolly, --zoom, --boom, --sweep, --ease,
--freeze F:N, --pivot fx,fy, --aim, --start, --frames ...); see <Meridian>/docs/inference.md. --frames must be a length
that has a prompt in assets/ (73, 90, 107, 124, 141, 158, 175, 243). The source must be a continuous 24 fps take.
"""
import argparse
import json
import os
import subprocess
import sys

DEVICE_LINE = 'device = torch.device("cuda")'


def main():
    argv = sys.argv[1:]
    passthrough = []
    if "--" in argv:
        i = argv.index("--")
        argv, passthrough = argv[:i], argv[i + 1:]
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--meridian", default=os.environ.get("MERIDIAN_DIR"),
                        help="folder of the Viggle/Meridian repository, code and assets/ (default $MERIDIAN_DIR)")
    parser.add_argument("--vggt-repo", default=os.environ.get("VGGT_OMEGA_DIR"),
                        help="omega: clone of facebookresearch/vggt-omega (default $VGGT_OMEGA_DIR)")
    parser.add_argument("--vggt", default=os.environ.get("VGGT_OMEGA_CKPT"),
                        help="omega: vggt_omega_1b_512.pt (default <vggt-repo>/checkpoints/vggt_omega_1b_512.pt)")
    parser.add_argument("--video", required=True, help="source clip (continuous take, 24 fps)")
    parser.add_argument("--out", required=True, help="output folder, to pass to draw-things-cli --meridian")
    parser.add_argument("--device", default="mps", choices=["mps", "cpu"],
                        help="mps by default; cpu if an operation of the geometry model is missing on MPS")
    parser.add_argument("--vertical", action="store_true",
                        help="first crop the source to 9:16 around its center (output 768x1344, references 480x832)")
    parser.add_argument("--geometry", default="da3", choices=["omega", "vggt-commercial", "mapanything", "da3"],
                        help="geometry model: da3 (Depth Anything 3 BASE, Apache 2.0, default), vggt-commercial (VGGT-1B-Commercial, "
                             "commercial use allowed by its license), omega (VGGT-Omega, the one Meridian was trained with, "
                             "NON-COMMERCIAL license) or mapanything (MapAnything, Apache 2.0)")
    parser.add_argument("--vggt-commercial-repo", default=os.environ.get("VGGT_DIR"),
                        help="vggt-commercial: clone of facebookresearch/vggt (default $VGGT_DIR)")
    parser.add_argument("--vggt-commercial-weights",
                        help="vggt-commercial: folder downloaded from facebook/VGGT-1B-Commercial, or the weights file")
    parser.add_argument("--external-python",
                        help="da3 / mapanything: python of the virtual environment where the model is installed")
    parser.add_argument("--external-weights",
                        help="da3 / mapanything: folder of the model weights")
    parser.add_argument("--da3-res", type=int, default=504,
                        help="da3: working resolution, a multiple of 14 (504 by default; lower uses less memory)")
    parser.add_argument("--cache", default=os.path.expanduser("~/Library/Caches/meridian-geometry"),
                        help="cache of the reconstructions (reused for the same clip, whatever the camera)")
    parser.add_argument("--attention-chunk-gb", type=float, default=2.0,
                        help="largest chunk of the attention matrix on MPS, in GB")
    args = parser.parse_args(argv)

    required = {"--meridian": args.meridian}
    if args.geometry == "omega":
        required["--vggt-repo"] = args.vggt_repo
    elif args.geometry == "vggt-commercial":
        required.update({"--vggt-commercial-repo": args.vggt_commercial_repo,
                         "--vggt-commercial-weights": args.vggt_commercial_weights})
    else:
        required.update({"--external-python": args.external_python, "--external-weights": args.external_weights})
    missing = [name for name, value in required.items() if not value]
    if missing:
        parser.error(f"--geometry {args.geometry} needs {', '.join(missing)}")

    if "--preview-only" in passthrough or "--out" in passthrough or "--video" in passthrough:
        sys.exit("--video, --out and --preview-only are set by this script: do not put them after --.")
    if "--canvas" in passthrough:
        # --canvas only changes the output: <Video 1> / <Video 2> would keep the aspect ratio of the source.
        sys.exit("No --canvas: for a vertical output use --vertical (the source is cropped to 9:16 first).")
    frames = 73
    if "--frames" in passthrough:
        frames = int(passthrough[passthrough.index("--frames") + 1])

    meridian = os.path.abspath(os.path.expanduser(args.meridian))
    sample = os.path.join(meridian, "inference", "sample.py")
    embed_path = os.path.join(meridian, "assets", f"fixed_embed_{frames}.pt")
    for path in (sample, embed_path):
        if not os.path.isfile(path):
            sys.exit(f"Not found: {path}")
    out = os.path.abspath(os.path.expanduser(args.out))
    os.makedirs(out, exist_ok=True)
    video = os.path.abspath(os.path.expanduser(args.video))
    if args.vertical:
        # Meridian picks its sizes from the aspect ratio of the source: 9:16 -> 768x1344 and 480x832.
        cropped = os.path.join(out, "source_9x16.mp4")
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", video, "-vf",
                        "crop='min(iw,ih*9/16)':'min(ih,iw*16/9)',setsar=1", "-c:v", "libx264", "-crf", "12",
                        "-an", cropped], check=True)
        video = cropped

    # 1. Geometry and render: Meridian's sample.py with --preview-only, on MPS (or the CPU).
    source = open(sample, encoding="utf8").read()
    if source.count(DEVICE_LINE) != 1:
        sys.exit(f"sample.py has changed (line '{DEVICE_LINE}' not found): this script must be adapted.")
    patched = os.path.join(out, "_sample_mac.py")
    with open(patched, "w", encoding="utf8") as f:
        f.write(source.replace(DEVICE_LINE, f'device = torch.device("{args.device}")'))
    env = dict(os.environ, PYTORCH_ENABLE_MPS_FALLBACK="1")
    if args.vggt_repo:
        env["VGGT_OMEGA_DIR"] = os.path.abspath(os.path.expanduser(args.vggt_repo))
    if args.vggt:
        env["VGGT_OMEGA_CKPT"] = os.path.abspath(os.path.expanduser(args.vggt))
    # sample.py finds recam/ and assets/ from its own path: run the modified text as if it were in its place
    # (__file__ = the real sample.py).
    cache_dir = os.path.abspath(os.path.expanduser(args.cache))
    commercial_repo = commercial_weights = None
    if args.geometry == "vggt-commercial":
        commercial_repo = os.path.abspath(os.path.expanduser(args.vggt_commercial_repo))
        commercial_weights = os.path.abspath(os.path.expanduser(args.vggt_commercial_weights))
        for path in (os.path.join(commercial_repo, "vggt"), commercial_weights):
            if not os.path.exists(path):
                sys.exit(f"Not found for --geometry vggt-commercial: {path}")
    external_python = external_weights = None
    if args.geometry in ("mapanything", "da3"):
        external_python = os.path.expanduser(args.external_python)
        external_weights = os.path.abspath(os.path.expanduser(args.external_weights))
        for path in (external_python, external_weights):
            if not os.path.exists(path):
                sys.exit(f"Not found for --geometry {args.geometry}: {path}")
    runner = (
        "import sys\n"
        f"sys.path.insert(0, {os.path.dirname(os.path.abspath(__file__))!r})\n"
        "import meridian_mac\n"
        f"meridian_mac.install({meridian!r}, {cache_dir!r}, chunk_gb={args.attention_chunk_gb!r}, "
        f"geometry={args.geometry!r}, commercial_repo={commercial_repo!r}, commercial_weights={commercial_weights!r}, "
        f"external_python={external_python!r}, external_weights={external_weights!r}, da3_res={args.da3_res!r})\n"
        f"sys.argv = [{sample!r}] + sys.argv[1:]\n"
        f"code = compile(open({patched!r}, encoding='utf8').read(), {sample!r}, 'exec')\n"
        f"exec(code, {{'__name__': '__main__', '__file__': {sample!r}}})\n"
    )
    command = [sys.executable, "-c", runner, "--video", video,
               "--out", out, "--preview-only"] + passthrough
    print("Geometry:", " ".join(passthrough), flush=True)
    result = subprocess.run(command, env=env)
    os.remove(patched)
    if result.returncode != 0:
        sys.exit(f"sample.py --preview-only failed (code {result.returncode}).")

    # 2. What the CLI reads: the frozen prompt as raw Float32, and meridian.json.
    import av
    import numpy as np
    import torch

    def size_and_frames(path):
        with av.open(path) as container:
            stream = container.streams.video[0]
            count = sum(1 for _ in container.decode(video=0))
            return [stream.codec_context.width, stream.codec_context.height], count

    canvas, n_source = size_and_frames(os.path.join(out, "source.mp4"))
    cond_canvas, n_render = size_and_frames(os.path.join(out, "cond_render.mp4"))
    if n_source != frames or n_render != frames:
        sys.exit(f"source.mp4 has {n_source} frames and cond_render.mp4 {n_render}, not {frames}.")
    if abs(canvas[0] / canvas[1] - cond_canvas[0] / cond_canvas[1]) > 0.02:
        sys.exit(f"Output {canvas[0]}x{canvas[1]} and references {cond_canvas[0]}x{cond_canvas[1]} have different aspect ratios.")
    embed = torch.load(embed_path, map_location="cpu", weights_only=False)
    prompt = embed["prompt_embeds"].float().numpy()
    if prompt.ndim != 3 or prompt.shape[0] != 1 or prompt.shape[2] != 5120:
        sys.exit(f"{embed_path}: unexpected shape {prompt.shape}")
    prompt.astype("<f4").tofile(os.path.join(out, "prompt_embeds.f32"))
    meta = dict(frames=frames, canvas=canvas, cond_canvas=cond_canvas, embed_tokens=int(prompt.shape[1]),
                geometry=" ".join(passthrough), geometry_model=args.geometry, video=os.path.abspath(os.path.expanduser(args.video)),
                vertical=args.vertical)
    with open(os.path.join(out, "meridian.json"), "w", encoding="utf8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
    print(f"Ready: {out} ({frames} frames, output {canvas[0]}x{canvas[1]}, references {cond_canvas[0]}x{cond_canvas[1]}, "
          f"{prompt.shape[1]} prompt tokens). Check render.mp4 (grey holes) before running draw-things-cli.")


if __name__ == "__main__":
    main()
