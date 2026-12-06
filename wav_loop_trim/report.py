"""Text rendering for the CLI reports."""

from __future__ import annotations

import math
import os
from typing import Dict, List, Sequence

from .analysis import Analysis


def fmt_db(value: float) -> str:
    if value == float("-inf") or value is None:
        return "-inf"
    return "%.1f" % value


def fmt_ms(value: float) -> str:
    return "%.1f" % value


def format_line(label: str, value: str) -> str:
    return "  %-10s %s" % (label, value)


def describe_format(analysis: Analysis) -> str:
    kind = "float" if analysis.is_float else "PCM"
    return "%d-bit %s, %d ch, %d Hz" % (
        analysis.bits,
        kind,
        analysis.channels,
        analysis.sample_rate,
    )


def format_inspect(path: str, analysis: Analysis) -> str:
    name = os.path.basename(path)
    dc = ", ".join("ch%d %+0.6f" % (index, value) for index, value in enumerate(analysis.dc_offset))
    lines = [
        name,
        format_line("format", describe_format(analysis)),
        format_line("length", "%.3f s (%d frames)" % (analysis.duration_s, analysis.frames)),
        format_line("peak", "%s dBFS" % fmt_db(analysis.peak_dbfs)),
        format_line("rms", "%s dBFS" % fmt_db(analysis.rms_dbfs)),
        format_line("dc offset", "%s (max %.6f)" % (dc or "n/a", analysis.dc_max_abs)),
        format_line(
            "silence",
            "leading %s ms (%d), trailing %s ms (%d) at %s dBFS"
            % (
                fmt_ms(analysis.leading_silence_ms),
                analysis.leading_silence_samples,
                fmt_ms(analysis.trailing_silence_ms),
                analysis.trailing_silence_samples,
                fmt_db(analysis.threshold_db),
            ),
        ),
        format_line(
            "loop seam",
            "jump %.4f (%s dBFS, %.1f%% of peak, %.1fx mean step)  %s"
            % (
                analysis.loop_jump,
                fmt_db(analysis.loop_jump_dbfs),
                analysis.loop_jump_ratio_of_peak * 100.0,
                analysis.step_ratio,
                analysis.loop_verdict,
            ),
        ),
    ]
    if analysis.smpl_loops:
        lines.append(format_line("smpl", _format_loops(analysis.smpl_loops)))
    for warning in analysis.warnings:
        lines.append(format_line("warning", warning))
    return "\n".join(lines) + "\n"


def _format_loops(loops: Sequence[Dict[str, int]]) -> str:
    parts = [
        "loop %d %d..%d" % (index, loop["start"], loop["end"]) for index, loop in enumerate(loops)
    ]
    return "%d loop(s): %s (end inclusive)" % (len(loops), ", ".join(parts))


def format_inspect_batch(results: Sequence[tuple]) -> str:
    blocks = [format_inspect(path, analysis) for path, analysis in results]
    counts = {"OK": 0, "WARN": 0, "CLICK": 0}
    for _path, analysis in results:
        counts[analysis.loop_verdict] = counts.get(analysis.loop_verdict, 0) + 1
    summary = "%d file%s: %d OK, %d WARN, %d CLICK" % (
        len(results),
        "" if len(results) == 1 else "s",
        counts["OK"],
        counts["WARN"],
        counts["CLICK"],
    )
    return "\n".join(blocks) + "\n" + summary + "\n"


def format_trim(
    source: str,
    target: str,
    info: Dict[str, object],
    before: Analysis,
    after: Analysis,
    crossfade_ms: float,
    crossfade_shape: str,
    dc_before: List[float],
    dc_after: List[float],
) -> str:
    lines = [
        "%s -> %s" % (os.path.basename(source), os.path.basename(target)),
        format_line("format", describe_format(after)),
        format_line("length", "%.3f s (%d frames)" % (after.duration_s, after.frames)),
    ]
    if info.get("all_silent"):
        lines.append(format_line("trim", "everything is below the threshold; file left as is"))
    else:
        lines.append(
            format_line(
                "removed",
                "leading %s ms (%d frames), trailing %s ms (%d frames) at %s dBFS"
                % (
                    fmt_ms(info["leading_removed"] / after.sample_rate * 1000.0),
                    info["leading_removed"],
                    fmt_ms(info["trailing_removed"] / after.sample_rate * 1000.0),
                    info["trailing_removed"],
                    fmt_db(before.threshold_db),
                ),
            )
        )
        if info["start_snap"] or info["end_snap"]:
            lines.append(
                format_line(
                    "snap",
                    "start %+d frames, end %+d frames (quietest nearby frame)"
                    % (info["start_snap"], info["end_snap"]),
                )
            )
    if dc_before != dc_after:
        lines.append(
            format_line(
                "dc",
                ", ".join(
                    "ch%d %+0.6f -> %+0.6f" % (index, old, new)
                    for index, (old, new) in enumerate(zip(dc_before, dc_after))
                ),
            )
        )
    if crossfade_ms > 0:
        lines.append(format_line("crossfade", "%.1f ms %s" % (crossfade_ms, crossfade_shape)))
    lines.append(
        format_line(
            "loop seam",
            "jump %.4f (%s dBFS)  %s"
            % (after.loop_jump, fmt_db(after.loop_jump_dbfs), after.loop_verdict),
        )
    )
    if after.smpl_loops:
        lines.append(format_line("smpl", _format_loops(after.smpl_loops)))
    elif before.smpl_loops:
        lines.append(
            format_line(
                "smpl",
                "%d loop point(s) dropped: outside the kept audio" % len(before.smpl_loops),
            )
        )
    return "\n".join(lines) + "\n"


def format_loop_points(path: str, candidates: List[Dict[str, object]]) -> str:
    lines = [os.path.basename(path)]
    if not candidates:
        lines.append("  file is too short to search loop points")
        return "\n".join(lines) + "\n"
    lines.append(
        "  %-3s %-10s %-10s %-9s %-10s %s" % ("#", "start", "end", "length_s", "jump_dB", "verdict")
    )
    for index, item in enumerate(candidates, start=1):
        lines.append(
            "  %-3d %-10d %-10d %-9.3f %-10s %s"
            % (
                index,
                item["start_sample"],
                item["end_sample"],
                item["length_s"],
                fmt_db(item["jump_dbfs"]),
                item["verdict"],
            )
        )
    return "\n".join(lines) + "\n"


def format_loop_points_batch(results: List[tuple]) -> str:
    return "\n".join(format_loop_points(path, candidates) for path, candidates in results)


def finite(value: float) -> bool:
    return not (math.isinf(value) or math.isnan(value))
