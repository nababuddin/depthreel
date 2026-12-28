"""Opt-in integration test using a synthetic ffmpeg clip and a fake ONNX session.

Runs end-to-end through ffmpeg decode, normalization, smoothing, and ffmpeg
encode without downloading model weights. Skips cleanly when ffmpeg/ffprobe
are not available on PATH.
"""

from __future__ import annotations

import shutil
import subprocess
from types import SimpleNamespace

import numpy as np
import pytest

from depthreel.core import ConvertOptions, convert, probe_video

HAS_FFMPEG = shutil.which("ffmpeg") is not None and shutil.which("ffprobe") is not None


class _GradientFakeSession:
    """Stub ONNX session returning a left-to-right depth gradient."""

    def get_inputs(self):
        return [SimpleNamespace(name="pixel_values")]

    def run(self, _outputs, feed):
        x = feed["pixel_values"]
        batch, _, height, width = x.shape
        ramp = np.linspace(0.0, 1.0, width, dtype=np.float32)
        plane = np.broadcast_to(ramp, (height, width))
        out = np.broadcast_to(plane, (batch, 1, height, width)).copy()
        return [out]


@pytest.mark.skipif(not HAS_FFMPEG, reason="ffmpeg and ffprobe are required")
def test_synthetic_clip_pipeline_end_to_end(monkeypatch, tmp_path):
    width, height, fps, duration = 64, 48, 10, 1
    expected_frames = fps * duration

    src = tmp_path / "synthetic.mp4"
    out = tmp_path / "synthetic-depth.mp4"
    model = tmp_path / "fake-model.onnx"
    model.write_bytes(b"stub")

    subprocess.run(
        [
            "ffmpeg", "-v", "error", "-y",
            "-f", "lavfi",
            "-i", f"testsrc=duration={duration}:size={width}x{height}:rate={fps}",
            "-pix_fmt", "yuv420p",
            str(src),
        ],
        check=True,
    )

    monkeypatch.setattr(
        "depthreel.core._load_session",
        lambda _model, _threads: _GradientFakeSession(),
    )

    result = convert(
        ConvertOptions(input=src, output=out, model=model, batch_size=4, crf=18),
        log=lambda _msg: None,
    )
    assert result == out
    assert out.is_file() and out.stat().st_size > 0

    info = probe_video(out)
    assert (info.width, info.height) == (width, height)

    raw = subprocess.run(
        [
            "ffmpeg", "-v", "error",
            "-i", str(out),
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
        ],
        capture_output=True,
        check=True,
    ).stdout
    frame_bytes = width * height * 3
    assert len(raw) % frame_bytes == 0
    frames = np.frombuffer(raw, dtype=np.uint8).reshape(-1, height, width, 3)
    assert frames.shape[0] == expected_frames

    # Output should be grayscale (allow tiny rounding drift from yuv420p/x264).
    r, g, b = frames[..., 0].astype(np.int16), frames[..., 1].astype(np.int16), frames[..., 2].astype(np.int16)
    assert int(np.max(np.abs(r - g))) <= 2
    assert int(np.max(np.abs(r - b))) <= 2

    # Gradient orientation: default near=white means right side > left side.
    assert float(frames[:, :, -8:, 0].mean()) > float(frames[:, :, :8, 0].mean()) + 100
