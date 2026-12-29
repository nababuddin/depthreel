"""Unit tests for DepthReel's pure functions.

These run without a model, without ffmpeg, and without any video files.
"""

import json
from pathlib import Path
import subprocess
from types import SimpleNamespace

import numpy as np
import pytest

from depthreel.core import (
    DepthReelError,
    check_model,
    default_output_path,
    even_size,
    main_guard,
    median_filter_1d,
    model_input_size,
    normalize_depth,
    percentile_range,
    probe_video,
    require_tools,
    smooth_ranges,
)


# --- model_input_size -------------------------------------------------------

def test_model_input_size_caps_long_side():
    w, h = model_input_size(1920, 1080)
    assert max(w, h) <= 518
    assert w % 14 == 0 and h % 14 == 0


def test_model_input_size_preserves_aspect_roughly():
    w, h = model_input_size(1920, 1080)  # 16:9
    assert abs(w / h - 16 / 9) < 0.06


def test_model_input_size_vertical_video():
    w, h = model_input_size(1080, 1920)  # 9:16 reel
    assert h > w
    assert max(w, h) <= 518
    assert w % 14 == 0 and h % 14 == 0


def test_model_input_size_small_video_not_upscaled():
    w, h = model_input_size(320, 180)
    assert w <= 320 + 14 and h <= 180 + 14
    assert w % 14 == 0 and h % 14 == 0


def test_model_input_size_square():
    assert model_input_size(1024, 1024) == (518, 518)


def test_model_input_size_tiny_video_minimum():
    w, h = model_input_size(16, 16)
    assert w >= 14 and h >= 14


def test_model_input_size_custom_cap():
    w, h = model_input_size(1920, 1080, max_long_side=280)
    assert max(w, h) <= 280


def test_model_input_size_rejects_bad_dims():
    with pytest.raises(ValueError):
        model_input_size(0, 1080)
    with pytest.raises(ValueError):
        model_input_size(1920, -1)


# --- even_size --------------------------------------------------------------

def test_even_size():
    assert even_size(1920, 1080) == (1920, 1080)
    assert even_size(1919, 1079) == (1918, 1078)
    assert even_size(1, 1) == (2, 2)


# --- median_filter_1d -------------------------------------------------------

def test_median_filter_removes_spike():
    a = np.array([1.0, 1.0, 100.0, 1.0, 1.0])
    out = median_filter_1d(a, 3)
    assert out[2] == 1.0


def test_median_filter_window_one_is_identity():
    a = np.array([3.0, 1.0, 4.0])
    assert np.allclose(median_filter_1d(a, 1), a)


def test_median_filter_even_window_forced_odd():
    a = np.arange(10, dtype=float)
    out = median_filter_1d(a, 4)
    assert len(out) == 10


def test_median_filter_empty_and_single():
    assert len(median_filter_1d(np.array([]), 5)) == 0
    assert np.allclose(median_filter_1d(np.array([7.0]), 5), [7.0])


def test_median_filter_rejects_2d():
    with pytest.raises(ValueError):
        median_filter_1d(np.zeros((2, 2)), 3)


# --- smooth_ranges ----------------------------------------------------------

def test_smooth_ranges_guarantees_hi_above_lo():
    los = np.array([5.0, 5.0, 5.0])
    his = np.array([5.0, 5.0, 5.0])  # flat/black frames
    lo_s, hi_s = smooth_ranges(los, his, 3)
    assert np.all(hi_s > lo_s)


def test_smooth_ranges_damps_flicker():
    los = np.array([0.0, 0.0, 10.0, 0.0, 0.0])
    his = np.array([1.0, 1.0, 11.0, 1.0, 1.0])
    lo_s, _ = smooth_ranges(los, his, 3)
    assert lo_s[2] < 10.0


# --- percentile_range / normalize_depth ------------------------------------

def test_percentile_range_ignores_outliers():
    depth = np.concatenate([np.linspace(0, 1, 1000), [1000.0, -1000.0]])
    lo, hi = percentile_range(depth)
    assert -0.1 < lo < 0.1
    assert 0.9 < hi < 1.1


def test_normalize_depth_near_is_white():
    depth = np.array([[0.0, 5.0, 10.0]])  # larger = nearer
    out = normalize_depth(depth, lo=0.0, hi=10.0)
    assert out.dtype == np.uint8
    assert out[0, 0] == 0
    assert out[0, 2] == 255
    assert 120 < out[0, 1] < 135


def test_normalize_depth_invert():
    depth = np.array([[0.0, 10.0]])
    out = normalize_depth(depth, lo=0.0, hi=10.0, invert=True)
    assert out[0, 0] == 255
    assert out[0, 1] == 0


def test_normalize_depth_clips_out_of_range():
    depth = np.array([[-50.0, 50.0]])
    out = normalize_depth(depth, lo=0.0, hi=10.0)
    assert out[0, 0] == 0 and out[0, 1] == 255


def test_normalize_depth_flat_frame_no_crash():
    depth = np.full((4, 4), 3.0)
    out = normalize_depth(depth, lo=3.0, hi=3.0)
    assert out.shape == (4, 4)


# --- default_output_path ----------------------------------------------------

def test_default_output_path():
    assert default_output_path("clip.mp4") == Path("clip-depth.mp4")
    assert default_output_path("/a/b/my.reel.mov") == Path("/a/b/my.reel-depth.mp4")


# --- probe_video / error paths ----------------------------------------------

def _mock_ffprobe(monkeypatch, payload: dict):
    def fake_run(cmd, capture_output, text, check):
        return SimpleNamespace(stdout=json.dumps(payload), stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)


def test_probe_video_parses_video_audio_and_fraction_fps(monkeypatch):
    _mock_ffprobe(
        monkeypatch,
        {
            "streams": [
                {"codec_type": "video", "width": 1920, "height": 1080, "avg_frame_rate": "24000/1001"},
                {"codec_type": "audio"},
            ],
            "format": {"duration": "12.5"},
        },
    )
    info = probe_video("clip.mp4")
    assert info.width == 1920
    assert info.height == 1080
    assert abs(info.fps - 24000 / 1001) < 1e-6
    assert info.duration == 12.5
    assert info.has_audio is True


def test_probe_video_zero_denominator_fps_and_missing_duration(monkeypatch):
    _mock_ffprobe(
        monkeypatch,
        {
            "streams": [
                {"codec_type": "video", "width": 1081, "height": 1919, "avg_frame_rate": "0/0"},
            ],
            "format": {},
        },
    )
    info = probe_video("odd.mp4")
    assert info.fps == 30.0
    assert info.duration is None
    assert info.has_audio is False
    assert even_size(info.width, info.height) == (1080, 1918)


def test_probe_video_no_video_stream_raises(monkeypatch):
    _mock_ffprobe(monkeypatch, {"streams": [{"codec_type": "audio"}], "format": {}})
    with pytest.raises(DepthReelError, match="No video stream found"):
        probe_video("audio_only.mp3")


def test_probe_video_ffprobe_failure_includes_stderr(monkeypatch):
    def fake_run(cmd, capture_output, text, check):
        raise subprocess.CalledProcessError(1, cmd, stderr="Invalid data found")

    monkeypatch.setattr(subprocess, "run", fake_run)
    with pytest.raises(DepthReelError, match="Invalid data found"):
        probe_video("corrupt.mp4")


def test_require_tools_reports_missing_ffmpeg(monkeypatch):
    monkeypatch.setattr("depthreel.core.shutil.which", lambda name: None)
    with pytest.raises(DepthReelError, match="ffmpeg and ffprobe not found"):
        require_tools()


def test_check_model_missing_and_present(tmp_path):
    missing = tmp_path / "missing.onnx"
    with pytest.raises(DepthReelError, match="Model file not found"):
        check_model(missing)

    present = tmp_path / "model.onnx"
    present.write_bytes(b"onnx")
    assert check_model(present) == present


def test_main_guard_handles_errors_and_interrupt(capsys):
    def fail():
        raise DepthReelError("boom")

    def interrupt():
        raise KeyboardInterrupt

    assert main_guard(fail) == 1
    assert "error: boom" in capsys.readouterr().err
    assert main_guard(interrupt) == 130
    assert "interrupted" in capsys.readouterr().err


def test_convert_verbose_logs_commands_and_timings(monkeypatch, tmp_path):
    import io

    from depthreel.core import ConvertOptions, VideoInfo, convert

    video = tmp_path / "in.mp4"
    video.write_bytes(b"fake")
    model = tmp_path / "model.onnx"
    model.write_bytes(b"onnx")
    out = tmp_path / "out.mp4"

    monkeypatch.setattr("depthreel.core.require_tools", lambda: None)
    monkeypatch.setattr(
        "depthreel.core.probe_video",
        lambda _p: VideoInfo(width=28, height=28, fps=2.0, duration=0.5, has_audio=False),
    )

    class FakeSession:
        def get_inputs(self):
            return [SimpleNamespace(name="pixel_values")]

        def run(self, _outputs, feed):
            x = feed["pixel_values"]
            b, _, h, w = x.shape
            return [np.linspace(0.0, 1.0, b * h * w, dtype=np.float32).reshape(b, 1, h, w)]

    monkeypatch.setattr("depthreel.core._load_session", lambda _m, _t: FakeSession())

    frame_bytes = 28 * 28 * 3

    class FakeProc:
        def __init__(self, cmd, stdout=None, stdin=None):
            self.cmd = cmd
            self.stdout = io.BytesIO(b"\x80" * frame_bytes) if stdout is not None else None
            self.stdin = io.BytesIO() if stdin is not None else None
            self.returncode = 0

        def wait(self):
            return 0

    monkeypatch.setattr(subprocess, "Popen", FakeProc)

    messages: list[str] = []
    opts = ConvertOptions(input=video, output=out, model=model, verbose=True)
    result = convert(opts, log=messages.append)
    assert result == out

    joined = "\n".join(messages)
    assert "probe:" in joined
    assert "model load:" in joined
    assert "decode cmd:" in joined
    assert "pass 1 timing:" in joined
    assert "smooth timing:" in joined
    assert "encode cmd:" in joined
    assert "pass 2 timing:" in joined


def test_side_by_side_filter_orientation():
    from depthreel.core import side_by_side_filter

    landscape = side_by_side_filter(1920, 1080, 30.0)
    assert "hstack=inputs=2:shortest=1" in landscape
    assert "scale=1920:1080" in landscape

    vertical = side_by_side_filter(1080, 1920, 30.0)
    assert "vstack=inputs=2:shortest=1" in vertical
    assert "scale=1080:1920" in vertical


@pytest.mark.parametrize(
    "width,height,expected_size",
    [(64, 36, (128, 36)), (36, 64, (36, 128))],
)
def test_convert_side_by_side_geometry_with_real_ffmpeg(
    monkeypatch, tmp_path, width, height, expected_size
):
    import shutil
    from depthreel.core import ConvertOptions, convert

    if shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None:
        pytest.skip("ffmpeg/ffprobe not installed")

    src = tmp_path / f"clip_{width}x{height}.mp4"
    out = tmp_path / f"sbs_{width}x{height}.mp4"
    model = tmp_path / "model.onnx"
    model.write_bytes(b"stub")

    subprocess.run(
        [
            "ffmpeg", "-v", "error", "-y",
            "-f", "lavfi", "-i", f"testsrc=duration=0.5:size={width}x{height}:rate=10",
            "-pix_fmt", "yuv420p", str(src),
        ],
        check=True,
    )

    class FakeSession:
        def get_inputs(self):
            return [SimpleNamespace(name="pixel_values")]

        def run(self, _outputs, feed):
            b, _, h, w = feed["pixel_values"].shape
            ramp = np.linspace(0.0, 1.0, w, dtype=np.float32)
            plane = np.broadcast_to(ramp, (h, w))
            return [np.broadcast_to(plane, (b, 1, h, w)).copy()]

    monkeypatch.setattr("depthreel.core._load_session", lambda _m, _t: FakeSession())

    opts = ConvertOptions(
        input=src, output=out, model=model, batch_size=4, side_by_side=True
    )
    result = convert(opts, log=lambda _m: None)
    assert result == out

    info = probe_video(out)
    assert (info.width, info.height) == expected_size


def test_default_frames_dir():
    from depthreel.core import default_frames_dir

    assert str(default_frames_dir("clip.mp4")) == "clip-depth-frames"
    assert default_frames_dir("sub/clip.mov").name == "clip-depth-frames"


def test_convert_frames_writes_numbered_pngs_with_real_ffmpeg(monkeypatch, tmp_path):
    import shutil
    from PIL import Image
    from depthreel.core import ConvertOptions, convert

    if shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None:
        pytest.skip("ffmpeg/ffprobe not installed")

    src = tmp_path / "clip.mp4"
    out_dir = tmp_path / "frames"
    model = tmp_path / "model.onnx"
    model.write_bytes(b"stub")

    subprocess.run(
        [
            "ffmpeg", "-v", "error", "-y",
            "-f", "lavfi", "-i", "testsrc=duration=1:size=64x48:rate=10",
            "-pix_fmt", "yuv420p", str(src),
        ],
        check=True,
    )

    class FakeSession:
        def get_inputs(self):
            return [SimpleNamespace(name="pixel_values")]

        def run(self, _outputs, feed):
            b, _, h, w = feed["pixel_values"].shape
            ramp = np.linspace(0.0, 1.0, w, dtype=np.float32)
            plane = np.broadcast_to(ramp, (h, w))
            return [np.broadcast_to(plane, (b, 1, h, w)).copy()]

    monkeypatch.setattr("depthreel.core._load_session", lambda _m, _t: FakeSession())

    opts = ConvertOptions(
        input=src, output=out_dir, model=model,
        start=0.2, end=0.7, frames=True, batch_size=4,
    )
    result = convert(opts, log=lambda _msg: None)
    assert result == out_dir

    files = sorted(p.name for p in out_dir.glob("*.png"))
    assert files[0] == "frame_000001.png"
    assert len(files) == 5
    assert files == [f"frame_{i:06d}.png" for i in range(1, 6)]

    with Image.open(out_dir / "frame_000001.png") as img:
        assert img.mode == "L"
        assert img.size == (64, 48)

    # Re-running a shorter clip into the same directory clears stale frame_*.png.
    stale = out_dir / "frame_000099.png"
    stale.write_bytes(b"stale")
    shorter = ConvertOptions(
        input=src, output=out_dir, model=model,
        start=0.2, end=0.4, frames=True, batch_size=4,
    )
    convert(shorter, log=lambda _msg: None)
    assert not stale.exists()
    assert sorted(p.name for p in out_dir.glob("*.png")) == ["frame_000001.png", "frame_000002.png"]


def test_convert_frames_rejects_existing_file_before_pass1(monkeypatch, tmp_path):
    from depthreel.core import ConvertOptions, convert

    src = tmp_path / "clip.mp4"
    src.write_bytes(b"video")
    existing_file = tmp_path / "not_a_dir.png"
    existing_file.write_bytes(b"file")
    model = tmp_path / "model.onnx"
    model.write_bytes(b"stub")

    called = False

    def fail_probe(_path):
        nonlocal called
        called = True
        raise AssertionError("probe_video should not be called")

    monkeypatch.setattr("depthreel.core.probe_video", fail_probe)
    with pytest.raises(DepthReelError, match="not a directory"):
        convert(ConvertOptions(input=src, output=existing_file, model=model, frames=True))
    assert not called
