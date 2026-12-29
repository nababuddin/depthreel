"""CLI argument-parsing tests (no model / ffmpeg needed)."""

import pytest

from depthreel.cli import parse_args


def test_minimal_args_default_output():
    args = parse_args(["clip.mp4"])
    assert str(args.input) == "clip.mp4"
    assert str(args.output) == "clip-depth.mp4"
    assert args.fps is None
    assert args.invert is False
    assert args.keep_audio is False
    assert args.batch_size == 8
    assert args.crf == 16
    assert args.quiet is False
    assert args.verbose is False


def test_all_flags():
    args = parse_args([
        "in.mp4", "-o", "out.mp4", "--model", "m.onnx", "--fps", "24",
        "--start", "3.9", "--end", "35.7", "--invert",
        "--batch-size", "4", "--threads", "2", "--crf", "20",
        "--keep-audio", "--max-model-side", "392",
    ])
    assert str(args.output) == "out.mp4"
    assert str(args.model) == "m.onnx"
    assert args.fps == 24.0
    assert args.start == 3.9 and args.end == 35.7
    assert args.invert is True
    assert args.batch_size == 4 and args.threads == 2 and args.crf == 20
    assert args.keep_audio is True
    assert args.max_model_side == 392


def test_end_must_be_after_start():
    with pytest.raises(SystemExit):
        parse_args(["in.mp4", "--start", "10", "--end", "5"])


def test_negative_fps_rejected():
    with pytest.raises(SystemExit):
        parse_args(["in.mp4", "--fps", "-30"])


def test_zero_batch_size_rejected():
    with pytest.raises(SystemExit):
        parse_args(["in.mp4", "--batch-size", "0"])


def test_crf_out_of_range_rejected():
    with pytest.raises(SystemExit):
        parse_args(["in.mp4", "--crf", "99"])


def test_missing_input_rejected():
    with pytest.raises(SystemExit):
        parse_args([])


def test_quiet_and_verbose_flags():
    q = parse_args(["in.mp4", "--quiet"])
    assert q.quiet is True and q.verbose is False

    v = parse_args(["in.mp4", "--verbose"])
    assert v.verbose is True and v.quiet is False


def test_quiet_and_verbose_mutually_exclusive():
    with pytest.raises(SystemExit):
        parse_args(["in.mp4", "--quiet", "--verbose"])


def test_main_quiet_prints_only_output_path(monkeypatch, capsys):
    from pathlib import Path

    from depthreel import cli

    def fake_convert(opts, log=lambda msg: print(msg, flush=True)):
        log("input 64x64 -> depth 64x64")
        log("done: 1 frames")
        return opts.output

    monkeypatch.setattr(cli, "convert", fake_convert)
    rc = cli.main(["clip.mp4", "--quiet"])
    captured = capsys.readouterr()
    assert rc == 0
    assert captured.out.strip() == str(Path("clip-depth.mp4"))
    assert captured.err == ""


def test_main_verbose_sets_option(monkeypatch):
    from depthreel import cli

    seen = {}

    def fake_convert(opts, log=lambda msg: print(msg, flush=True)):
        seen["verbose"] = opts.verbose
        return opts.output

    monkeypatch.setattr(cli, "convert", fake_convert)
    assert cli.main(["clip.mp4", "--verbose"]) == 0
    assert seen["verbose"] is True


def test_side_by_side_flag():
    default = parse_args(["clip.mp4"])
    assert default.side_by_side is False

    sbs = parse_args(["clip.mp4", "--side-by-side", "--keep-audio"])
    assert sbs.side_by_side is True
    assert sbs.keep_audio is True


def test_format_flag_and_default_extension():
    args = parse_args(["clip.mp4", "--format", "webm"])
    assert args.format == "webm"
    assert str(args.output) == "clip-depth.webm"

    inferred = parse_args(["clip.mp4", "-o", "out.webm"])
    assert inferred.format is None
    assert str(inferred.output) == "out.webm"


def test_invalid_format_rejected():
    with pytest.raises(SystemExit):
        parse_args(["clip.mp4", "--format", "avi"])


def test_format_extension_mismatch_rejected():
    with pytest.raises(SystemExit):
        parse_args(["clip.mp4", "--format", "mp4", "-o", "out.webm"])
    with pytest.raises(SystemExit):
        parse_args(["clip.mp4", "--format", "webm", "-o", "out.mp4"])
