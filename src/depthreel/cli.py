"""Command-line interface for DepthReel."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from . import __version__
from .core import (
    DEFAULT_MAX_MODEL_SIDE,
    ConvertOptions,
    convert,
    default_output_path,
    main_guard,
)

DEFAULT_MODEL = Path("models/model_quantized.onnx")


def _positive_float(value: str) -> float:
    v = float(value)
    if v <= 0:
        raise argparse.ArgumentTypeError(f"must be positive, got {value}")
    return v


def _non_negative_float(value: str) -> float:
    v = float(value)
    if v < 0:
        raise argparse.ArgumentTypeError(f"must be >= 0, got {value}")
    return v


def _positive_int(value: str) -> int:
    v = int(value)
    if v <= 0:
        raise argparse.ArgumentTypeError(f"must be positive, got {value}")
    return v


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="depthreel",
        description=(
            "Convert a video into a grayscale depth-map video "
            "(white = near, black = far) for AI video workflows: "
            "ControlNet depth, reference/motion guidance, VFX. "
            "Runs locally on CPU with Depth Anything V2 Small (ONNX)."
        ),
        epilog=(
            "Examples:\n"
            "  depthreel clip.mp4\n"
            "  depthreel clip.mp4 -o clip-depth.mp4 --fps 24\n"
            "  depthreel clip.mp4 --start 3.9 --end 35.7 --keep-audio\n"
            "  depthreel clip.mp4 --invert   # near = black instead\n"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("input", type=Path, help="input video file")
    p.add_argument(
        "-o", "--output", type=Path, default=None,
        help="output video (default: <input>-depth.mp4 next to the input)",
    )
    p.add_argument(
        "--model", type=Path, default=DEFAULT_MODEL,
        help=f"path to the Depth Anything V2 Small ONNX file "
             f"(default: {DEFAULT_MODEL}; see README 'Get the model')",
    )
    p.add_argument(
        "--fps", type=_positive_float, default=None,
        help="output frame rate (default: source frame rate)",
    )
    p.add_argument(
        "--start", type=_non_negative_float, default=None,
        help="trim: start time in seconds",
    )
    p.add_argument(
        "--end", type=_positive_float, default=None,
        help="trim: end time in seconds",
    )
    p.add_argument(
        "--invert", action="store_true",
        help="invert depth: near = black, far = white "
             "(default: near = white, far = black)",
    )
    p.add_argument(
        "--batch-size", type=_positive_int, default=8,
        help="frames per inference batch (default: 8)",
    )
    p.add_argument(
        "--threads", type=_positive_int, default=4,
        help="CPU threads for inference (default: 4)",
    )
    p.add_argument(
        "--crf", type=int, default=16, choices=range(0, 52),
        metavar="0-51",
        help="x264 quality, lower = better/larger (default: 16)",
    )
    p.add_argument(
        "--keep-audio", action="store_true",
        help="copy the source audio (trimmed to match) into the output",
    )
    p.add_argument(
        "--max-model-side", type=_positive_int,
        default=DEFAULT_MAX_MODEL_SIDE,
        help=f"cap the model input long side in pixels "
             f"(default: {DEFAULT_MAX_MODEL_SIDE}; lower = faster, "
             f"softer depth)",
    )
    verbosity = p.add_mutually_exclusive_group()
    verbosity.add_argument(
        "--quiet", action="store_true",
        help="print only errors and the final output path",
    )
    verbosity.add_argument(
        "--verbose", action="store_true",
        help="show ffmpeg commands and per-stage timings",
    )
    p.add_argument(
        "--side-by-side", action="store_true",
        help="combine original and depth in one video (left/right for "
             "landscape/square, top/bottom for vertical)",
    )
    p.add_argument(
        "--format", choices=["mp4", "webm"], default=None,
        help="output container/codec (default: inferred from -o extension, "
             "or mp4)",
    )
    p.add_argument(
        "--version", action="version", version=f"depthreel {__version__}"
    )
    return p


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.start is not None and args.end is not None and args.end <= args.start:
        parser.error("--end must be greater than --start")
    if args.output is None:
        args.output = default_output_path(args.input, fmt=args.format or "mp4")
    elif args.format is not None:
        suffix = args.output.suffix.lower()
        if suffix in (".mp4", ".webm") and suffix != f".{args.format}":
            parser.error(f"--format {args.format} does not match output extension {suffix}")
    return args


def main(argv: list[str] | None = None) -> int:
    def run() -> int:
        args = parse_args(argv)
        opts = ConvertOptions(
            input=args.input,
            output=args.output,
            model=args.model,
            fps=args.fps,
            start=args.start,
            end=args.end,
            invert=args.invert,
            batch_size=args.batch_size,
            threads=args.threads,
            crf=args.crf,
            keep_audio=args.keep_audio,
            max_model_side=args.max_model_side,
            verbose=args.verbose,
            side_by_side=args.side_by_side,
            output_format=args.format,
        )
        log = (lambda _msg: None) if args.quiet else (lambda msg: print(msg, flush=True))
        out = convert(opts, log=log)
        if args.quiet:
            print(out, flush=True)
        return 0

    return main_guard(run)


if __name__ == "__main__":
    sys.exit(main())
