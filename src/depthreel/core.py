"""Core depth-map conversion logic for DepthReel.

Pipeline:
  1. Decode frames with ffmpeg, scaled to the model's input size.
  2. Run a Depth Anything V2 (Small) ONNX model in batches.
  3. Temporally smooth the per-frame normalization range (median filter)
     so brightness does not flicker between frames.
  4. Normalize each depth frame to 8-bit grayscale (white = near,
     black = far), upscale back to the source resolution, and encode
     with ffmpeg (libx264).

Pure helper functions (sizing, smoothing, normalization) have no heavy
dependencies and are unit-tested without a model or ffmpeg.
"""

from __future__ import annotations

import json
import shlex
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

# ImageNet normalization used by Depth Anything V2.
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

PATCH = 14  # Depth Anything V2 patch size; input dims must be multiples of 14.
DEFAULT_MAX_MODEL_SIDE = 518  # 37 * 14, the model's native training size.


class DepthReelError(RuntimeError):
    """User-facing error with a clear, actionable message."""


# ---------------------------------------------------------------------------
# Pure helpers (unit-tested)
# ---------------------------------------------------------------------------

def model_input_size(
    width: int,
    height: int,
    max_long_side: int = DEFAULT_MAX_MODEL_SIDE,
    multiple: int = PATCH,
) -> tuple[int, int]:
    """Model input (w, h): aspect preserved, dims multiples of ``multiple``.

    The long side is capped at ``max_long_side`` (rounded down to a
    multiple). Smaller videos are not upscaled. Each dimension is at
    least one multiple.
    """
    if width <= 0 or height <= 0:
        raise ValueError(f"invalid frame size {width}x{height}")
    if max_long_side < multiple:
        raise ValueError("max_long_side must be at least the patch multiple")

    scale = min(1.0, max_long_side / max(width, height))

    def snap(value: float) -> int:
        return max(multiple, int(round(value / multiple)) * multiple)

    return snap(width * scale), snap(height * scale)


def even_size(width: int, height: int) -> tuple[int, int]:
    """Largest even (w, h) not exceeding the input (yuv420p needs even dims)."""
    return max(2, width - width % 2), max(2, height - height % 2)


def median_filter_1d(values: np.ndarray, window: int) -> np.ndarray:
    """Median-filter a 1-D array with edge padding. ``window`` is forced odd."""
    a = np.asarray(values, dtype=np.float64)
    if a.ndim != 1:
        raise ValueError("median_filter_1d expects a 1-D array")
    if len(a) == 0 or window <= 1:
        return a.copy()
    if window % 2 == 0:
        window += 1
    window = min(window, len(a) if len(a) % 2 == 1 else len(a) - 1)
    if window <= 1:
        return a.copy()
    pad = window // 2
    padded = np.pad(a, pad, mode="edge")
    return np.array([np.median(padded[i : i + window]) for i in range(len(a))])


def smooth_ranges(
    los: np.ndarray, his: np.ndarray, window: int
) -> tuple[np.ndarray, np.ndarray]:
    """Temporally smooth per-frame (lo, hi) normalization bounds.

    Guarantees hi > lo for every frame so normalization never divides
    by zero (e.g. a completely black or flat frame).
    """
    lo_s = median_filter_1d(los, window)
    hi_s = median_filter_1d(his, window)
    hi_s = np.maximum(hi_s, lo_s + 0.1)
    return lo_s, hi_s


def percentile_range(
    depth: np.ndarray, lo_pct: float = 2.0, hi_pct: float = 98.0
) -> tuple[float, float]:
    """Robust (lo, hi) bounds for one depth frame, ignoring outliers."""
    lo, hi = np.percentile(depth, [lo_pct, hi_pct])
    return float(lo), float(hi)


def normalize_depth(
    depth: np.ndarray, lo: float, hi: float, invert: bool = False
) -> np.ndarray:
    """Normalize a float depth frame to uint8 grayscale.

    Depth Anything V2 outputs larger values for nearer surfaces, so by
    default near = white (255), far = black (0). ``invert=True`` flips
    that convention (some tools expect near = black).
    """
    if hi <= lo:
        hi = lo + 0.1
    norm = np.clip((depth.astype(np.float32) - lo) / (hi - lo), 0.0, 1.0)
    if invert:
        norm = 1.0 - norm
    return (norm * 255).astype(np.uint8)


def default_output_path(input_path: str | Path, fmt: str = "mp4") -> Path:
    """``clip.mp4`` -> ``clip-depth.<fmt>`` next to the input."""
    p = Path(input_path)
    return p.with_name(f"{p.stem}-depth.{fmt}")


def resolve_output_format(output_path: str | Path, fmt: str | None = None) -> str:
    """Return ``'mp4'`` or ``'webm'``, inferred from extension when ``fmt`` is None."""
    suffix = Path(output_path).suffix.lower()
    if fmt is not None:
        if suffix in (".mp4", ".webm") and suffix != f".{fmt}":
            raise DepthReelError(
                f"--format {fmt} does not match output extension {suffix} ({output_path})."
            )
        return fmt
    return "webm" if suffix == ".webm" else "mp4"


def map_crf_for_vp9(crf: int) -> int:
    """Scale an x264 CRF (0-51) into VP9's CRF range (0-63)."""
    clamped = min(51, max(0, crf))
    return min(63, max(0, round(clamped * 63 / 51)))


def side_by_side_filter(width: int, height: int, fps: float) -> str:
    """ffmpeg filtergraph pairing original video (input 1) with depth (input 0).

    Landscape/square videos are placed side-by-side (original left, depth
    right via ``hstack``); vertical videos (``height > width``) are stacked
    (original top, depth bottom via ``vstack``).
    """
    stack = "vstack=inputs=2:shortest=1" if height > width else "hstack=inputs=2:shortest=1"
    return (
        f"[1:v]fps={fps},scale={width}:{height},format=yuv420p[orig];"
        f"[0:v]format=yuv420p[depth];"
        f"[orig][depth]{stack},format=yuv420p[out]"
    )


# ---------------------------------------------------------------------------
# Probing / external tools
# ---------------------------------------------------------------------------

@dataclass
class VideoInfo:
    width: int
    height: int
    fps: float
    duration: float | None
    has_audio: bool


def require_tools() -> None:
    missing = [t for t in ("ffmpeg", "ffprobe") if shutil.which(t) is None]
    if missing:
        raise DepthReelError(
            f"{' and '.join(missing)} not found on PATH. DepthReel needs "
            "ffmpeg (which includes ffprobe). Install it from "
            "https://ffmpeg.org/download.html or your package manager "
            "(e.g. `sudo apt install ffmpeg`, `brew install ffmpeg`, "
            "`winget install Gyan.FFmpeg`), then re-run."
        )


def probe_video(path: str | Path) -> VideoInfo:
    """Read width/height/fps/duration/audio presence via ffprobe."""
    cmd = [
        "ffprobe", "-v", "error",
        "-show_entries", "stream=codec_type,width,height,avg_frame_rate",
        "-show_entries", "format=duration",
        "-of", "json", str(path),
    ]
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, check=True)
    except subprocess.CalledProcessError as exc:
        raise DepthReelError(
            f"ffprobe could not read {path!r}. Is it a valid video file?\n"
            f"{exc.stderr.strip()}"
        ) from exc
    data = json.loads(out.stdout)
    streams = data.get("streams", [])
    video = next((s for s in streams if s.get("codec_type") == "video"), None)
    if video is None:
        raise DepthReelError(f"No video stream found in {path!r}.")
    fps = 30.0
    rate = video.get("avg_frame_rate", "")
    if "/" in rate:
        num, den = rate.split("/", 1)
        if float(den) != 0:
            fps = float(num) / float(den)
    duration = data.get("format", {}).get("duration")
    return VideoInfo(
        width=int(video["width"]),
        height=int(video["height"]),
        fps=fps,
        duration=float(duration) if duration else None,
        has_audio=any(s.get("codec_type") == "audio" for s in streams),
    )


def check_model(model_path: str | Path) -> Path:
    p = Path(model_path)
    if not p.is_file():
        raise DepthReelError(
            f"Model file not found: {p}\n"
            "Download the Depth Anything V2 Small ONNX weights (Apache-2.0) "
            "and pass the path with --model. See the 'Get the model' "
            "section of the README:\n"
            "  pip install -U huggingface_hub\n"
            "  hf download onnx-community/depth-anything-v2-small "
            "onnx/model_quantized.onnx --local-dir models\n"
            "  depthreel input.mp4 --model models/onnx/model_quantized.onnx"
        )
    return p


# ---------------------------------------------------------------------------
# Conversion pipeline
# ---------------------------------------------------------------------------

@dataclass
class ConvertOptions:
    input: Path
    output: Path
    model: Path
    fps: float | None = None          # None = source fps
    start: float | None = None        # seconds
    end: float | None = None          # seconds
    invert: bool = False
    batch_size: int = 8
    threads: int = 4
    crf: int = 16
    keep_audio: bool = False
    max_model_side: int = DEFAULT_MAX_MODEL_SIDE
    verbose: bool = False
    side_by_side: bool = False
    output_format: str | None = None


def _load_session(model: Path, threads: int):
    try:
        import onnxruntime as ort
    except ImportError as exc:
        raise DepthReelError(
            "onnxruntime is not installed. Install DepthReel's "
            "dependencies with `pip install depthreel` (or "
            "`pip install -r requirements.txt` from a source checkout)."
        ) from exc
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = max(1, threads)
    opts.inter_op_num_threads = 1
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    try:
        return ort.InferenceSession(
            str(model), opts, providers=["CPUExecutionProvider"]
        )
    except Exception as exc:  # onnxruntime raises several error types
        raise DepthReelError(
            f"Could not load ONNX model {model}: {exc}\n"
            "If the .onnx file has a companion *_data file, keep both in "
            "the same folder with their original names."
        ) from exc


def convert(opts: ConvertOptions, log=lambda msg: print(msg, flush=True)) -> Path:
    """Convert ``opts.input`` to a grayscale depth-map video. Returns output."""
    if not opts.input.is_file():
        raise DepthReelError(f"Input video not found: {opts.input}")
    resolve_output_format(opts.output, opts.output_format)
    require_tools()
    model = check_model(opts.model)
    t_stage = time.perf_counter()
    info = probe_video(opts.input)
    if opts.verbose:
        log(f"probe: {time.perf_counter() - t_stage:.2f}s")

    fps = opts.fps if opts.fps else info.fps
    iw, ih = model_input_size(info.width, info.height, opts.max_model_side)
    out_w, out_h = even_size(info.width, info.height)
    keep_audio = opts.keep_audio and info.has_audio
    if opts.keep_audio and not info.has_audio:
        log("warning: --keep-audio set but the input has no audio stream; "
            "continuing without audio.")

    log(f"input {info.width}x{info.height} @ {info.fps:.3g}fps -> "
        f"depth {out_w}x{out_h} @ {fps:.3g}fps (model input {iw}x{ih})")

    t_stage = time.perf_counter()
    sess = _load_session(model, opts.threads)
    if opts.verbose:
        log(f"model load: {time.perf_counter() - t_stage:.2f}s")
    input_name = sess.get_inputs()[0].name

    # ---- pass 1: decode + inference, store raw depth as float16 ----
    dec_cmd = ["ffmpeg", "-v", "error"]
    if opts.start is not None:
        dec_cmd += ["-ss", str(opts.start)]
    if opts.end is not None:
        dec_cmd += ["-to", str(opts.end)]
    dec_cmd += [
        "-i", str(opts.input), "-map", "0:v", "-an",
        "-vf", f"fps={fps},scale={iw}:{ih}",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
    ]
    if opts.verbose:
        log(f"decode cmd: {shlex.join(dec_cmd)}")
    dec = subprocess.Popen(dec_cmd, stdout=subprocess.PIPE)

    depths: list[np.ndarray] = []
    los: list[float] = []
    his: list[float] = []
    buf: list[np.ndarray] = []
    frame_bytes = iw * ih * 3
    t0 = time.time()
    t_stage = time.perf_counter()
    last_log = t0

    def run_batch(frames: list[np.ndarray]) -> None:
        x = np.stack(frames).astype(np.float32) / 255.0
        x = (x - MEAN) / STD
        x = x.transpose(0, 3, 1, 2).astype(np.float32)
        out = sess.run(None, {input_name: x})[0]
        out = np.asarray(out)
        if out.ndim == 4:            # (B, 1, H, W)
            out = out[:, 0]
        for d in out:
            depths.append(d.astype(np.float16))
            lo, hi = percentile_range(d)
            los.append(lo)
            his.append(hi)

    assert dec.stdout is not None
    while True:
        raw = dec.stdout.read(frame_bytes)
        if len(raw) < frame_bytes:
            break
        buf.append(np.frombuffer(raw, dtype=np.uint8).reshape(ih, iw, 3).copy())
        if len(buf) >= opts.batch_size:
            run_batch(buf)
            buf = []
        now = time.time()
        if now - last_log >= 5:
            log(f"  depth: {len(depths) + len(buf)} frames, "
                f"{now - t0:.0f}s elapsed")
            last_log = now
    if buf:
        run_batch(buf)
    dec.wait()
    if dec.returncode != 0:
        raise DepthReelError("ffmpeg failed while decoding the input video.")
    if not depths:
        raise DepthReelError(
            "No frames decoded. Check --start/--end against the video "
            f"duration ({info.duration}s)."
        )
    n = len(depths)
    log(f"pass 1 done: {n} frames in {time.time() - t0:.0f}s")
    if opts.verbose:
        log(f"pass 1 timing: {time.perf_counter() - t_stage:.2f}s")

    # ---- temporal smoothing of the normalization range (~0.5s window) ----
    t_stage = time.perf_counter()
    window = max(1, int(round(fps * 0.5)))
    lo_s, hi_s = smooth_ranges(np.array(los), np.array(his), window)
    if opts.verbose:
        log(f"smooth timing: {time.perf_counter() - t_stage:.2f}s (window={window})")

    # ---- pass 2: normalize, upscale, encode ----
    opts.output.parent.mkdir(parents=True, exist_ok=True)
    enc_cmd = [
        "ffmpeg", "-v", "error", "-y",
        "-f", "rawvideo", "-pix_fmt", "gray",
        "-s", f"{out_w}x{out_h}", "-r", str(fps), "-i", "-",
    ]
    need_source_input = keep_audio or opts.side_by_side
    if need_source_input:
        if opts.start is not None:
            enc_cmd += ["-ss", str(opts.start)]
        if opts.end is not None:
            enc_cmd += ["-to", str(opts.end)]
        enc_cmd += ["-i", str(opts.input)]
    if opts.side_by_side:
        enc_cmd += [
            "-filter_complex", side_by_side_filter(out_w, out_h, fps),
            "-map", "[out]",
        ]
        if keep_audio:
            enc_cmd += ["-map", "1:a"]
    else:
        if keep_audio:
            enc_cmd += ["-map", "0:v", "-map", "1:a"]
        enc_cmd += ["-vf", "format=yuv420p"]

    out_fmt = resolve_output_format(opts.output, opts.output_format)
    if out_fmt == "webm":
        vp9_crf = map_crf_for_vp9(opts.crf)
        enc_cmd += [
            "-c:v", "libvpx-vp9", "-deadline", "good", "-cpu-used", "2",
            "-b:v", "0", "-crf", str(vp9_crf),
            "-row-mt", "1", "-r", str(fps),
        ]
        if keep_audio:
            enc_cmd += ["-c:a", "libopus", "-shortest"]
    else:
        enc_cmd += [
            "-c:v", "libx264", "-preset", "medium", "-crf", str(opts.crf),
            "-r", str(fps),
        ]
        if keep_audio:
            enc_cmd += ["-c:a", "aac", "-shortest"]
    enc_cmd += [str(opts.output)]

    if opts.verbose:
        log(f"encode cmd: {shlex.join(enc_cmd)}")
    t_stage = time.perf_counter()
    enc = subprocess.Popen(enc_cmd, stdin=subprocess.PIPE)
    assert enc.stdin is not None
    try:
        for i, d16 in enumerate(depths):
            gray = normalize_depth(d16, lo_s[i], hi_s[i], invert=opts.invert)
            img = Image.fromarray(gray).resize((out_w, out_h), Image.BICUBIC)
            enc.stdin.write(np.asarray(img, dtype=np.uint8).tobytes())
    except BrokenPipeError as exc:
        raise DepthReelError("ffmpeg failed while encoding the output.") from exc
    finally:
        if enc.stdin and not enc.stdin.closed:
            enc.stdin.close()
    enc.wait()
    if enc.returncode != 0:
        raise DepthReelError("ffmpeg failed while encoding the output.")
    if opts.verbose:
        log(f"pass 2 timing: {time.perf_counter() - t_stage:.2f}s")

    log(f"done: {n} frames ({n / fps:.2f}s) in {time.time() - t0:.0f}s -> "
        f"{opts.output}")
    return opts.output


def main_guard(fn) -> int:
    """Run a CLI entry point, turning DepthReelError into a clean message."""
    try:
        return fn()
    except DepthReelError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("interrupted", file=sys.stderr)
        return 130
