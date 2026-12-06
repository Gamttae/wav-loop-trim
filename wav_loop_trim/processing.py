"""Loop-shaping edits: DC removal, silence trimming, crossfade and loop-point search."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Dict, List, Sequence, Tuple

from .analysis import (
    amplitude_to_db,
    classify_loop_jump,
    db_to_amplitude,
    mean_frame_step,
    midpoint_centers,
)
from .wavio import Wav, shift_chunks

CROSSFADE_SHAPES = ("equal-power", "linear")


@dataclass
class TrimInfo:
    start_sample: int
    end_sample: int
    leading_removed: int
    trailing_removed: int
    start_snap: int
    end_snap: int
    threshold_db: float
    all_silent: bool = False

    def as_dict(self) -> Dict[str, object]:
        return asdict(self)


def dc_offsets(wav: Wav) -> List[float]:
    channels = wav.channels
    means = []
    for channel in range(channels):
        values = wav.samples[channel::channels]
        means.append(sum(values) / len(values) if values else 0.0)
    return means


def remove_dc(wav: Wav) -> Wav:
    """Subtract each channel's mean so the waveform sits on zero."""
    means = dc_offsets(wav)
    channels = wav.channels
    samples = [value - means[index % channels] for index, value in enumerate(wav.samples)]
    return wav.replace(samples)


def _centered_peak(wav: Wav, index: int, dc_offset: List[float]) -> float:
    base = index * wav.channels
    peak = 0.0
    for channel in range(wav.channels):
        value = wav.samples[base + channel] - dc_offset[channel]
        magnitude = value if value >= 0 else -value
        if magnitude > peak:
            peak = magnitude
    return peak


def dominant_channel(wav: Wav) -> int:
    """Index of the channel carrying the most energy (used for zero-crossing search)."""
    channels = wav.channels
    energy = [0.0] * channels
    for index, value in enumerate(wav.samples):
        energy[index % channels] += value * value
    best = 0
    for channel, value in enumerate(energy):
        if value > energy[best]:
            best = channel
    return best


def _snap_to_zero_crossing(wav: Wav, index: int, window: int, channel: int, direction: str) -> int:
    """Snap ``index`` to a zero crossing of ``channel`` within +/- window frames.

    ``direction="back"`` only looks at or before ``index`` (used for loop starts, so the
    attack is never clipped); ``direction="forward"`` only looks at or after it (used for
    loop ends, so the tail is never clipped).  Returns ``index`` unchanged when no crossing
    exists in that direction.
    """
    frames = wav.frame_count
    if window <= 0 or frames < 2 or wav.channels == 0:
        return min(max(index, 0), max(frames - 1, 0))
    index = min(max(index, 0), frames - 1)
    channels = wav.channels
    low = max(1, index - window)
    high = min(frames - 1, index + window)
    candidates: List[int] = []
    for candidate in range(low, high + 1):
        previous = wav.samples[(candidate - 1) * channels + channel]
        current = wav.samples[candidate * channels + channel]
        if (previous < 0 <= current) or (previous >= 0 > current):
            candidates.append(candidate)
    if direction == "back":
        before = [candidate for candidate in candidates if candidate <= index]
        return max(before) if before else index
    if direction == "forward":
        after = [candidate for candidate in candidates if candidate >= index]
        return min(after) if after else index
    if not candidates:
        return index
    return min(
        candidates, key=lambda candidate: (abs(candidate - index), wav.frame_peak(candidate))
    )


def trim_silence(
    wav: Wav, threshold_db: float = -60.0, snap_window_ms: float = 5.0
) -> Tuple[Wav, TrimInfo]:
    """Drop silence at both ends and snap the new edges to nearby zero crossings."""
    frames = wav.frame_count
    threshold = db_to_amplitude(threshold_db)
    channels = wav.channels

    if frames == 0:
        return wav, TrimInfo(0, 0, 0, 0, 0, 0, threshold_db, all_silent=True)

    dc = midpoint_centers(wav)
    first = None
    for index in range(frames):
        if _centered_peak(wav, index, dc) > threshold:
            first = index
            break
    if first is None:
        return wav, TrimInfo(0, frames, 0, 0, 0, 0, threshold_db, all_silent=True)

    last = first
    for index in range(frames - 1, first - 1, -1):
        if _centered_peak(wav, index, dc) > threshold:
            last = index
            break

    window = int(round(wav.sample_rate * snap_window_ms / 1000.0))
    channel = dominant_channel(wav)
    start = _snap_to_zero_crossing(wav, first, window, channel, "back")
    end_inclusive = _snap_to_zero_crossing(wav, last, window, channel, "forward")
    end = end_inclusive + 1
    if end - start < 2:
        start, end = first, last + 1

    trimmed = wav.replace(
        wav.samples[start * channels : end * channels],
        extra_chunks=shift_chunks(wav.extra_chunks, start, end - start),
    )
    return trimmed, TrimInfo(
        start_sample=start,
        end_sample=end,
        leading_removed=start,
        trailing_removed=frames - end,
        start_snap=start - first,
        end_snap=end_inclusive - last,
        threshold_db=threshold_db,
    )


def crossfade_loop(wav: Wav, ms: float = 20.0, shape: str = "equal-power") -> Wav:
    """Fold the tail of the file into its head so the loop seam is continuous.

    The output is shorter by the crossfade length.  Sample ``0`` of the output is the first
    sample of the folded tail, so playback continues straight from the new final sample into
    the new first sample.
    """
    if shape not in CROSSFADE_SHAPES:
        raise ValueError("unknown crossfade shape: %s" % shape)
    frames = wav.frame_count
    channels = wav.channels
    length = int(round(wav.sample_rate * ms / 1000.0))
    if length < 2:
        raise ValueError("crossfade must be at least 2 frames (got %d)" % length)
    if 2 * length >= frames:
        raise ValueError(
            "crossfade of %d frames does not fit in a %d frame file" % (length, frames)
        )

    out_length = frames - length
    samples = list(wav.samples[: out_length * channels])
    denominator = length - 1
    for index in range(length):
        t = index / denominator
        if shape == "equal-power":
            head_gain = math.sin(t * math.pi / 2.0)
            tail_gain = math.cos(t * math.pi / 2.0)
        else:
            head_gain = t
            tail_gain = 1.0 - t
        base = index * channels
        tail_base = (index + out_length) * channels
        for channel in range(channels):
            samples[base + channel] = (
                wav.samples[base + channel] * head_gain
                + wav.samples[tail_base + channel] * tail_gain
            )
    return wav.replace(samples, extra_chunks=shift_chunks(wav.extra_chunks, 0, out_length))


def _frame_values(wav: Wav, index: int) -> Sequence[float]:
    base = index * wav.channels
    return wav.samples[base : base + wav.channels]


def _candidate_frames(wav: Wav, start: int, stop: int, limit: int, threshold: float) -> List[int]:
    """Quiet frames in ``[start, stop)``: below-threshold ones first, then the quietest."""
    below = [index for index in range(start, stop) if wav.frame_peak(index) <= threshold]
    ranked = sorted(below, key=lambda index: (wav.frame_peak(index), index))[:limit]
    if len(ranked) < limit:
        rest = sorted(range(start, stop), key=lambda index: (wav.frame_peak(index), index))
        for index in rest:
            if index not in ranked:
                ranked.append(index)
            if len(ranked) >= limit:
                break
    picked = set(ranked[:limit])
    picked.add(start)
    picked.add(stop - 1)
    return sorted(picked)


def find_loop_points(
    wav: Wav,
    threshold_db: float = -60.0,
    search_ms: float = 100.0,
    top: int = 5,
    candidates: int = 12,
) -> List[Dict[str, object]]:
    """Search loop start/end pairs near the edges that minimise the seam discontinuity.

    ``end_sample`` is inclusive, so the loop length is ``end_sample - start_sample + 1``.
    """
    frames = wav.frame_count
    if frames < 4 or top < 1:
        return []
    window = max(2, int(round(wav.sample_rate * search_ms / 1000.0)))
    window = min(window, frames // 2)
    threshold = db_to_amplitude(threshold_db)
    starts = _candidate_frames(wav, 0, window, candidates, threshold)
    ends = _candidate_frames(wav, frames - window, frames, candidates, threshold)
    min_length = max(2, frames // 10)

    mean_step = mean_frame_step(wav)

    results: List[Tuple[float, Dict[str, object]]] = []
    for start in starts:
        if start + min_length - 1 >= frames:
            continue
        first = _frame_values(wav, start)
        following = _frame_values(wav, start + 1)
        start_slope = [b - a for a, b in zip(first, following)]
        for end in ends:
            if end - start + 1 < min_length:
                continue
            last = _frame_values(wav, end)
            previous = _frame_values(wav, end - 1)
            end_slope = [b - a for a, b in zip(previous, last)]
            jump = max(abs(a - b) for a, b in zip(last, first))
            slope_error = max(abs(a - b) for a, b in zip(end_slope, start_slope))
            score = jump + 0.25 * slope_error
            results.append(
                (
                    score,
                    {
                        "start_sample": start,
                        "end_sample": end,
                        "length_s": (end - start + 1) / wav.sample_rate,
                        "jump": jump,
                        "jump_dbfs": amplitude_to_db(jump),
                        "slope_error": slope_error,
                        "score": score,
                        "verdict": classify_loop_jump(
                            jump, jump / mean_step if mean_step > 1e-9 else 0.0
                        ),
                    },
                )
            )
    results.sort(key=lambda item: (item[0], item[1]["start_sample"], item[1]["end_sample"]))
    seen = set()
    unique: List[Dict[str, object]] = []
    for _score, item in results:
        key = (item["start_sample"], item["end_sample"])
        if key in seen:
            continue
        seen.add(key)
        unique.append(item)
        if len(unique) >= top:
            break
    return unique
