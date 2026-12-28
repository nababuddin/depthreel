# FAQ & Troubleshooting

Short, practical answers to the most common setup and rendering issues.

## "ffmpeg not found"

DepthReel shells out to both `ffmpeg` and `ffprobe`, so both must be on your `PATH`.

- **Ubuntu / Debian:** `sudo apt install ffmpeg`
- **macOS (Homebrew):** `brew install ffmpeg`
- **Windows (winget):** `winget install Gyan.FFmpeg`
- **Manual download:** [ffmpeg.org/download.html](https://ffmpeg.org/download.html)

After installing, open a new terminal and confirm `ffmpeg -version` and `ffprobe -version` both work.

## "model not found"

Model weights are not bundled with the repo. Download the quantized **Depth Anything V2 Small** ONNX model (~26 MB):

```bash
pip install -U huggingface_hub
hf download onnx-community/depth-anything-v2-small \
  onnx/model_quantized.onnx --local-dir models
```

That writes `models/onnx/model_quantized.onnx`. Either pass it explicitly:

```bash
depthreel clip.mp4 --model models/onnx/model_quantized.onnx
```

or copy/move it to the default path `models/model_quantized.onnx`.

## Output looks inverted

By default DepthReel outputs **white = near, black = far**. If your downstream tool expects near = black, pass `--invert`:

```bash
depthreel clip.mp4 --invert
```

## It's slow

On a modest CPU, expect roughly **0.3–0.7 s per frame** at the default `--max-model-side 518` (a 30 s / 30 fps clip takes roughly 5–11 minutes). To speed up previews or long renders:

- Lower the frame rate: `--fps 12` or `--fps 15`
- Lower the model input size: `--max-model-side 392` (faster, slightly softer edges)
- Give ONNX Runtime more CPU threads: `--threads 8` (match your core count)
- Trim first with `--start` and `--end` so you only process the shot you need

## Black bars in depth

DepthReel processes the entire frame, including letterbox or pillarbox bars, which skews the normalization range. Crop them before running DepthReel:

```bash
ffmpeg -i clip.mp4 -vf crop=iw:ih-160:0:80 cropped.mp4
depthreel cropped.mp4
```

(Replace the `crop` dimensions with values that match your bars; `ffmpeg -i clip.mp4 -vf cropdetect -f null -` helps detect them.)

## Which model may I use commercially?

DepthReel's own code is **MIT**. The model weights are licensed separately:

- **Depth Anything V2 Small** is **Apache-2.0** — commercial use is OK.
- **Depth Anything V2 Base / Large / Giant** are **CC-BY-NC-4.0** — **non-commercial only**.

DepthReel is designed and documented for the **Small** model (`onnx-community/depth-anything-v2-small`, tagged `license:apache-2.0`). If you point `--model` at a larger variant, that license is on you.

## How do I use this in ComfyUI / ControlNet / Kling workflows?

DepthReel outputs a standard H.264 grayscale MP4 (`yuv420p`) with the same framing and timing as your input (odd dimensions are trimmed by 1 px for x264):

- **ComfyUI / ControlNet:** load the output video with a video loader node (e.g., *Load Video*) and feed the frames directly into a depth ControlNet / ControlNet-Aux or V2V conditioning node. Use `--invert` if your workflow expects near = black.
- **Kling / video-to-video tools:** upload the depth pass as the motion/structure reference alongside your prompt (or use `--fps` to match the target model's frame rate and `--keep-audio` if you want the trimmed source audio preserved).
