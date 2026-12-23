# Meridian on a Mac

[Meridian](https://huggingface.co/Viggle/Meridian) (Viggle) films an existing clip again from another camera: orbit, truck, crane, bullet time. These scripts run its geometry step on Apple silicon and prepare the folder that `draw-things-cli generate --meridian` reads.

This is experimental. On an M4 Max with 36 GB, 124 vertical frames took about 3 minutes of geometry with Depth Anything 3, then 47 to 49 minutes of rendering.

## Licenses

Nothing below is included in this repository. You download it yourself, under its own terms.

| Item | License |
|---|---|
| Meridian LoRAs and MiniMax H3 | MiniMax H3 Community License. It **excludes the European Union, the United Kingdom, South Korea and the United States**, where you must ask MiniMax for a license. |
| `da3`: Depth Anything 3 BASE (default) | Apache 2.0 |
| `mapanything`: MapAnything, Apache weights | Apache 2.0 |
| `vggt-commercial`: VGGT-1B-Commercial | VGGT license, commercial use allowed except military |
| `omega`: VGGT-Omega | FAIR Noncommercial Research License: **no commercial use** |

Meridian was trained with VGGT-Omega. In our few comparisons, `da3` stayed closer to the real place and `omega` moved the background more. `mapanything` gave a torn background.

## Setup

1. Install `ffmpeg`.
2. Download Meridian's code and assets, then create its environment:

   ```bash
   hf download Viggle/Meridian --local-dir Meridian --exclude "*.safetensors" --exclude "legacy/*"
   python3.12 -m venv meridian-venv
   meridian-venv/bin/pip install -r Meridian/requirements.txt
   ```

3. Install [Depth Anything 3](https://github.com/ByteDance-Seed/Depth-Anything-3) in a **separate** environment, because its dependencies break Meridian's, and download its BASE weights.
4. Import the two Meridian LoRAs, `teacher` and `turbo`, with `draw-things-cli import-lora`.
5. In the `custom.json` of your models folder, add a copy of the MiniMax H3 **FL2VA** entry whose `modifier` is `ref2va`. Meridian is trained on FL2VA but takes reference clips.

## Use

The source must be a continuous take at 24 fps. Lengths: 73, 90, 107, 124, 141, 158, 175 or 243 frames.

```bash
meridian-venv/bin/python Scripts/meridian/meridian_prepare.py \
  --meridian Meridian \
  --external-python da3-venv/bin/python --external-weights DA3-BASE \
  --video clip.mp4 --out orbit25 --vertical \
  -- --yaw 25 --sweep --ease --frames 124
```

What follows `--` goes to Meridian's own `sample.py`; its camera options are in `docs/inference.md` of the Meridian repository. `--vertical` crops the source to 9:16.

Look at `orbit25/render.mp4` before going further: the grey areas are what the model will invent. Then render, with your own file names for the model and the LoRAs:

```bash
draw-things-cli generate --model minimax_h3_fl2va_as_ref2va_i4x.ckpt \
  --meridian orbit25 --frames 124 --strength 1 --cfg 1 --seed 42 \
  --config-json '{"steps":3,"guidanceScale":1,"sampler":16,"shift":3,"loras":[{"file":"meridian_teacher_lora_f16.ckpt","weight":1},{"file":"meridian_turbo_lora_f16.ckpt","weight":1}]}' \
  --output orbit25/meridian.mp4
```

There is no prompt: Meridian uses a frozen one. The output has no usable sound, so put the original audio back afterwards.

Reconstructions are cached in `~/Library/Caches/meridian-geometry` (about 2 MB per frame), so another camera move on the same clip is much faster. Delete the folder to free the space.
