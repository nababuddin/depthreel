# DepthReel 🎬

English · [বাংলা](README.bn.md)

**Turn any video into a grayscale depth-map video — white = near, black = far —
locally on your CPU. No uploads, no API keys, no GPU required.**

> ▶️ **Try it free in your browser:** https://nababuddin.github.io/depthreel/ — no install, nothing uploaded (first 15s, runs on your device).

Built for AI video creators who need a clean depth pass as a control /
reference signal: ControlNet-style depth conditioning, motion & structure
guidance for video models, relighting and VFX compositing, parallax and
3D-photo effects.

```
input.mp4 ──► ffmpeg decode ──► Depth Anything V2 Small (ONNX, CPU)
          ──► temporally-smoothed normalization (no brightness flicker)
          ──► ffmpeg encode ──► input-depth.mp4
```

## Before / after

| Original frame | DepthReel output |
|---|---|
| Your clip, as shot | Same framing & timing, grayscale: the subject in front renders **bright white**, the background falls off to **black**, with smooth gradients in between |

Because the normalization range is median-smoothed over ~0.5 s windows,
the depth brightness stays stable frame-to-frame instead of pumping or
flickering — which matters when another model consumes it as guidance.

> 📸 A real before/after demo (original footage) is coming. Want to help?
> See [`ISSUES.md`](ISSUES.md).

## Requirements

- Python **3.10+**
- **ffmpeg** (includes `ffprobe`) on your PATH —
  [download](https://ffmpeg.org/download.html), or
  `sudo apt install ffmpeg` · `brew install ffmpeg` ·
  `winget install Gyan.FFmpeg`
- The Depth Anything V2 **Small** ONNX weights (one-time download, below)

## Install

```bash
git clone https://github.com/nababuddin/depthreel.git
cd depthreel
pip install .
```

Or, for development:

```bash
pip install -r requirements.txt
PYTHONPATH=src python -m depthreel --help
```

## Get the model

Model weights are **not** included in this repo. Download the quantized
Depth Anything V2 Small ONNX model (~26 MB) from Hugging Face:

```bash
pip install -U huggingface_hub
hf download onnx-community/depth-anything-v2-small \
  onnx/model_quantized.onnx --local-dir models
```

That gives you `models/onnx/model_quantized.onnx`. Pass it with
`--model`, or place/copy it at `models/model_quantized.onnx` (the default
path DepthReel looks for).

> **⚠️ Model licensing — read this.**
> DepthReel's own code is MIT. The model is separate:
> **Depth Anything V2 _Small_ is Apache-2.0** (commercial use OK), but
> **Base / Large / Giant are CC-BY-NC-4.0 — non-commercial only.**
> DepthReel is designed and documented for the Small model. If you point
> `--model` at a larger variant, that license is on you.
> Sources: the [Depth Anything V2 repository](https://github.com/DepthAnything/Depth-Anything-V2)
> states "Depth-Anything-V2-Small model is under the Apache-2.0 license.
> Depth-Anything-V2-Base/Large/Giant models are under the CC-BY-NC-4.0
> license"; the [ONNX export used here](https://huggingface.co/onnx-community/depth-anything-v2-small/tree/main/onnx)
> is tagged `license:apache-2.0`.

## Run with Docker

The image contains DepthReel and `ffmpeg`, but **not** the model weights:
mount the model (downloaded as in "Get the model" above), your input, and an
output directory as volumes.

```bash
docker build -t depthreel .

mkdir -p input output
# put clip.mp4 in input/, and the weights at models/onnx/model_quantized.onnx
docker run --rm \
  -v "$PWD/input:/input:ro" \
  -v "$PWD/output:/output" \
  -v "$PWD/models:/models:ro" \
  depthreel /input/clip.mp4 \
    -o /output/clip-depth.mp4 \
    --model /models/onnx/model_quantized.onnx
```

The container runs as a non-root user (UID 10001). If `/output` is not
writable by that user on your host, add `--user "$(id -u):$(id -g)"` to the
`docker run` command so the output file is owned by you. Any `depthreel`
flag from the Usage section can be appended the same way, and
`docker run --rm depthreel --help` lists them all.

## Usage

```bash
# Simplest: writes clip-depth.mp4 next to the input
depthreel clip.mp4 --model models/onnx/model_quantized.onnx

# Choose the output, force 24 fps, keep the original audio
depthreel clip.mp4 -o depth.mp4 --fps 24 --keep-audio

# Trim first (seconds), e.g. cut black head/tail
depthreel clip.mp4 --start 3.9 --end 35.7

# Some tools expect near = black
depthreel clip.mp4 --invert

# Faster on a weak CPU: smaller model input, more threads
depthreel clip.mp4 --max-model-side 392 --threads 8

# Side-by-side demo video (original left / depth right; stacked for 9:16)
depthreel clip.mp4 --side-by-side --keep-audio -o demo.mp4

# Write numbered PNG frames (frame_000001.png, ...) for ComfyUI/ControlNet
depthreel clip.mp4 --frames -o depth-frames --start 1.0 --end 3.0
```

Output resolution and aspect ratio match the source (odd dimensions are
trimmed by 1 px for x264/yuv420p). Vertical 9:16 reels, 16:9, square —
all fine. Run `depthreel --help` for every flag.

### Options

| Flag | Default | Meaning |
|---|---|---|
| `-o, --output` | `<input>-depth.mp4` | Output video path |
| `--model` | `models/model_quantized.onnx` | ONNX weights path |
| `--fps` | source fps | Output frame rate |
| `--start` / `--end` | — | Trim, in seconds |
| `--invert` | off | Near = black instead of white |
| `--batch-size` | 8 | Frames per inference batch |
| `--threads` | 4 | CPU threads for inference |
| `--crf` | 16 | x264 quality (lower = better/bigger) |
| `--keep-audio` | off | Copy source audio, trimmed to match |
| `--max-model-side` | 518 | Cap model input long side (lower = faster, softer) |
| `--quiet` | off | Print only errors and the final output path |
| `--verbose` | off | Show ffmpeg commands and per-stage timings |
| `--side-by-side` | off | Original + depth in one video (side-by-side, or stacked for vertical) |
| `--frames` | off | Write numbered PNGs (`frame_000001.png`, …) into `<input>-depth-frames` (or `-o`) |

### How fast is it?

On a modest CPU, expect roughly **0.3–0.7 s per frame** at the default
518 px model input with the quantized model — a 30 s / 30 fps clip
(900 frames) takes on the order of 5–11 minutes. (Measured ~0.7 s/frame
on a small shared-CPU cloud VM; a desktop CPU will be faster.) Lower `--fps` and
`--max-model-side` if you just need a quick preview. (Benchmarks from
real machines are very welcome as a contribution — see `ISSUES.md`.)

### Tips

- **Letterboxed footage:** DepthReel processes the full frame, black bars
  included. For the cleanest depth, trim/crop bars beforehand
  (`ffmpeg -vf crop=...`), or help us add auto letterbox detection —
  it's in `ISSUES.md`.
- **Memory:** raw depth for every frame is held in RAM (float16) so the
  normalization can be smoothed over time. Very long clips will use a
  lot of memory; trim with `--start/--end` and process in chunks.
  Streaming support is on the roadmap.
- **Missing ffmpeg/model errors** are explicit — DepthReel tells you
  exactly what to install or download.
- More answers? See the [FAQ & troubleshooting guide](docs/faq.md).

## Roadmap

- [ ] Still-image input (single depth map PNG)
- [ ] Batch folder mode
- [ ] GIF / WebM output
- [ ] Color depth colormaps (turbo, inferno) for previews
- [ ] Progress bar with ETA
- [ ] Auto letterbox (black-bar) detection & crop
- [ ] Streaming pipeline for long videos (low memory)
- [ ] Optional GPU execution providers (CUDA / CoreML / DirectML)
- [x] Docker image
- [ ] `pip install depthreel` on PyPI

## Contributing

**Contributors wanted — especially first-time open-source contributors
from the AI-video community.** [`ISSUES.md`](ISSUES.md) lists 25
ready-to-pick-up issues, many tagged `good first issue`, and
[`CONTRIBUTING.md`](CONTRIBUTING.md) explains the whole flow. Docs,
tests, install guides for your OS, example clips, features — all of it
counts, and every merged PR gets a proper review and credit.

## Maintainer

Created and maintained by **Seikh Nabab Uddin**
([@nababuddin](https://github.com/nababuddin)) — AI video creator behind
**Emperor AI**. DepthReel started as an internal tool for producing depth
passes for cinematic AI video work, generalized here so anyone can use it.

## License

MIT © 2026 Seikh Nabab Uddin — see [`LICENSE`](LICENSE).
Model weights are **not** covered by this license; see
"Get the model" above.
