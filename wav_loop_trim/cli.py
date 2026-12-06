"""Command line interface for wav-loop-trim."""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Dict, List, Optional, Sequence

from . import __version__
from .analysis import analyse
from .processing import (
    TrimInfo,
    crossfade_loop,
    dc_offsets,
    find_loop_points,
    remove_dc,
    trim_silence,
)
from .report import (
    format_inspect,
    format_inspect_batch,
    format_loop_points,
    format_loop_points_batch,
    format_trim,
)
from .wavio import SUPPORTED_BITS, WavError, read_wav, write_wav

EXIT_OK = 0
EXIT_ERROR = 1
SUBCOMMANDS = ("inspect", "trim", "loop-points")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="wav-loop-trim",
        description="Inspect and turn WAV files into click-free seamless loops. "
        "Standard library only; 8/16/24/32-bit PCM and 32-bit float, mono to multichannel.",
    )
    parser.add_argument("--version", action="version", version="%(prog)s " + __version__)
    subparsers = parser.add_subparsers(dest="command")

    inspect_parser = subparsers.add_parser(
        "inspect", help="report levels, DC offset, silence padding and the loop seam"
    )
    inspect_parser.add_argument("paths", nargs="+", help="WAV file or directory of WAV files")
    inspect_parser.add_argument(
        "--threshold-db", type=float, default=-60.0, help="silence threshold (default -60)"
    )
    inspect_parser.add_argument("--json", action="store_true", help="emit JSON")

    trim_parser = subparsers.add_parser("trim", help="write a loop-ready copy of a WAV file")
    trim_parser.add_argument("path", help="WAV file or directory of WAV files")
    trim_parser.add_argument("--out", help="output file, or output directory for a directory input")
    trim_parser.add_argument(
        "--trim-silence", action="store_true", help="remove leading/trailing silence"
    )
    trim_parser.add_argument(
        "--remove-dc", action="store_true", help="subtract the per-channel mean"
    )
    trim_parser.add_argument(
        "--crossfade-ms",
        type=float,
        default=0.0,
        help="fold this many ms of the tail into the head",
    )
    trim_parser.add_argument(
        "--crossfade-shape", choices=("equal-power", "linear"), default="equal-power"
    )
    trim_parser.add_argument(
        "--threshold-db", type=float, default=-60.0, help="silence threshold (default -60)"
    )
    trim_parser.add_argument(
        "--out-bits", type=int, choices=SUPPORTED_BITS, help="output bit depth"
    )
    trim_parser.add_argument("--json", action="store_true", help="emit JSON")

    points_parser = subparsers.add_parser(
        "loop-points", help="search clean loop start/end sample pairs"
    )
    points_parser.add_argument("path", help="WAV file or directory of WAV files")
    points_parser.add_argument(
        "--search-ms", type=float, default=100.0, help="window to search at each edge"
    )
    points_parser.add_argument("--top", type=int, default=5, help="candidates to show (default 5)")
    points_parser.add_argument(
        "--threshold-db", type=float, default=-60.0, help="silence threshold (default -60)"
    )
    points_parser.add_argument("--json", action="store_true", help="emit JSON")
    return parser


def _collect_paths(path: str) -> List[str]:
    if os.path.isdir(path):
        names = sorted(name for name in os.listdir(path) if name.lower().endswith(".wav"))
        return [os.path.join(path, name) for name in names]
    return [path]


def _default_target(source: str) -> str:
    stem, _extension = os.path.splitext(source)
    return stem + ".trimmed.wav"


def _cmd_inspect(args) -> int:
    files: List[str] = []
    for path in args.paths:
        found = _collect_paths(path)
        if os.path.isdir(path) and not found:
            sys.stderr.write("wav-loop-trim: no .wav files in %s\n" % path)
            return EXIT_ERROR
        files.extend(found)

    results = []
    for path in files:
        results.append((path, analyse(read_wav(path), args.threshold_db)))

    if args.json:
        payload = {"files": [dict(analysis.as_dict(), path=path) for path, analysis in results]}
        sys.stdout.write(json.dumps(payload, indent=2) + "\n")
    elif len(results) == 1:
        sys.stdout.write(format_inspect(results[0][0], results[0][1]))
    else:
        sys.stdout.write(format_inspect_batch(results))
    return EXIT_OK


def _cmd_trim(args) -> int:
    is_directory = os.path.isdir(args.path)
    files = _collect_paths(args.path)
    if is_directory and not files:
        sys.stderr.write("wav-loop-trim: no .wav files in %s\n" % args.path)
        return EXIT_ERROR
    if is_directory and not args.out:
        sys.stderr.write("wav-loop-trim: --out DIR is required when the input is a directory\n")
        return EXIT_ERROR
    if is_directory:
        os.makedirs(args.out, exist_ok=True)

    payload: List[Dict[str, object]] = []
    blocks: List[str] = []
    for source in files:
        target = (
            os.path.join(args.out, os.path.basename(source))
            if is_directory
            else (args.out or _default_target(source))
        )
        target_directory = os.path.dirname(os.path.abspath(target))
        os.makedirs(target_directory, exist_ok=True)

        wav = read_wav(source)
        before = analyse(wav, args.threshold_db)
        dc_for_report = list(before.dc_offset)
        work = wav
        dc_after_removal = list(before.dc_offset)
        if args.remove_dc:
            work = remove_dc(work)
            dc_after_removal = dc_offsets(work)

        info = TrimInfo(0, work.frame_count, 0, 0, 0, 0, args.threshold_db)
        if args.trim_silence:
            work, info = trim_silence(work, args.threshold_db)

        if args.crossfade_ms > 0:
            work = crossfade_loop(work, args.crossfade_ms, args.crossfade_shape)

        write_wav(target, work, args.out_bits)
        after = analyse(work, args.threshold_db)
        blocks.append(
            format_trim(
                source,
                target,
                info.as_dict(),
                before,
                after,
                args.crossfade_ms,
                args.crossfade_shape,
                dc_for_report,
                dc_after_removal,
            )
        )
        payload.append(
            {
                "source": source,
                "target": target,
                "trim": info.as_dict(),
                "before": before.as_dict(),
                "after": after.as_dict(),
                "crossfade_ms": args.crossfade_ms,
                "crossfade_shape": args.crossfade_shape if args.crossfade_ms > 0 else None,
                "remove_dc": bool(args.remove_dc),
            }
        )

    if args.json:
        sys.stdout.write(json.dumps({"files": payload}, indent=2) + "\n")
    else:
        sys.stdout.write("\n".join(blocks))
    return EXIT_OK


def _cmd_loop_points(args) -> int:
    files = _collect_paths(args.path)
    if os.path.isdir(args.path) and not files:
        sys.stderr.write("wav-loop-trim: no .wav files in %s\n" % args.path)
        return EXIT_ERROR

    results = []
    for path in files:
        wav = read_wav(path)
        candidates = find_loop_points(wav, args.threshold_db, args.search_ms, args.top)
        results.append((path, candidates))

    if args.json:
        payload = {
            "files": [{"path": path, "candidates": candidates} for path, candidates in results]
        }
        sys.stdout.write(json.dumps(payload, indent=2) + "\n")
    elif len(results) == 1:
        sys.stdout.write(format_loop_points(results[0][0], results[0][1]))
    else:
        sys.stdout.write(format_loop_points_batch(results))
    return EXIT_OK


def main(argv: Optional[Sequence[str]] = None) -> int:
    raw = list(sys.argv[1:] if argv is None else argv)
    if raw and raw[0] not in SUBCOMMANDS and raw[0] not in ("-h", "--help", "--version"):
        raw = ["inspect"] + raw
    parser = build_parser()
    args = parser.parse_args(raw)
    if not args.command:
        parser.print_help()
        return EXIT_OK

    handlers = {"inspect": _cmd_inspect, "trim": _cmd_trim, "loop-points": _cmd_loop_points}
    try:
        return handlers[args.command](args)
    except (WavError, ValueError) as exc:
        sys.stderr.write("wav-loop-trim: %s\n" % exc)
        return EXIT_ERROR


def cli() -> None:
    try:
        raise SystemExit(main())
    except BrokenPipeError:  # pragma: no cover - piping into head
        raise SystemExit(EXIT_OK) from None


if __name__ == "__main__":  # pragma: no cover
    cli()
