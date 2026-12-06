"""Measurement: levels, DC offset, silence padding and loop-seam discontinuity."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List

from .wavio import Wav

SILENCE_FLOOR = 1e-9


def db_to_amplitude(db: float) -> float:
    return 10.0 ** (db / 20.0)


def amplitude_to_db(amplitude: float) -> float:
    if amplitude <= 0.0:
        return float("-inf")
    return 20.0 * math.log10(amplitude)


def classify_loop_jump(jump: float, step_ratio: float) -> str:
    """Grade the seam step against the file's own mean sample-to-sample step.

    A seamless loop still steps between its last and first sample, so the size that matters
    is the step compared with normal motion inside the file: up to 2x the mean step is OK,
    up to 5x is a warning, above that it is an audible click.  A jump below 1e-4 (about
    -80 dBFS) is inaudible whatever the signal.
    """
    if jump <= 1e-4:
        return "OK"
    if step_ratio <= 2.0:
        return "OK"
    if step_ratio <= 5.0:
        return "WARN"
    return "CLICK"


def mean_frame_step(wav: Wav) -> float:
    """Mean absolute sample-to-sample step, taking the loudest channel of each frame."""
    frames = wav.frame_count
    channels = wav.channels
    if frames < 2 or channels == 0:
        return 0.0
    total = 0.0
    for index in range(1, frames):
        base = index * channels
        previous = base - channels
        step = 0.0
        for channel in range(channels):
            difference = wav.samples[base + channel] - wav.samples[previous + channel]
            if difference < 0:
                difference = -difference
            if difference > step:
                step = difference
        total += step
    return total / (frames - 1)


@dataclass
class Analysis:
    sample_rate: int
    channels: int
    bits: int
    is_float: bool
    frames: int
    duration_s: float
    peak_dbfs: float
    rms_dbfs: float
    dc_offset: List[float]
    dc_max_abs: float
    leading_silence_samples: int
    trailing_silence_samples: int
    leading_silence_ms: float
    trailing_silence_ms: float
    threshold_db: float
    loop_jump: float
    loop_jump_dbfs: float
    loop_jump_ratio_of_peak: float
    step_ratio: float
    loop_verdict: str
    silent: bool = False
    smpl_loops: List[Dict[str, int]] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)

    def as_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _rms(samples: List[float]) -> float:
    if not samples:
        return 0.0
    total = 0.0
    for value in samples:
        total += value * value
    return math.sqrt(total / len(samples))


def midpoint_centers(wav: Wav) -> List[float]:
    """Per-channel midpoint ``(min + max) / 2``.

    Used to measure silence: unlike the mean it is not dragged by a partial cycle, a single
    transient, or padding that covers only part of the file.
    """
    channels = wav.channels
    if channels == 0 or not wav.samples:
        return [0.0] * max(channels, 1)
    lows = [wav.samples[channel] for channel in range(channels)]
    highs = list(lows)
    for index, value in enumerate(wav.samples):
        channel = index % channels
        if value < lows[channel]:
            lows[channel] = value
        elif value > highs[channel]:
            highs[channel] = value
    return [(low + high) / 2.0 for low, high in zip(lows, highs)]


def _centered_level(wav: Wav, index: int, dc_offset: List[float]) -> float:
    """Frame level with the channel mean removed, so DC-offset silence still counts."""
    base = index * wav.channels
    level = 0.0
    for channel in range(wav.channels):
        value = wav.samples[base + channel] - dc_offset[channel]
        magnitude = value if value >= 0 else -value
        if magnitude > level:
            level = magnitude
    return level


def _mean(values: List[float]) -> float:
    if not values:
        return 0.0
    return sum(values) / len(values)


def analyse(wav: Wav, threshold_db: float = -60.0) -> Analysis:
    """Measure everything the report shows for one file."""
    channels = wav.channels
    frames = wav.frame_count
    samples = wav.samples

    dc_offset = [_mean(samples[channel::channels]) for channel in range(channels)]
    dc_max_abs = max((abs(value) for value in dc_offset), default=0.0)

    peak = 0.0
    for value in samples:
        magnitude = value if value >= 0 else -value
        if magnitude > peak:
            peak = magnitude
    rms = _rms(samples)

    threshold = db_to_amplitude(threshold_db)
    centers = midpoint_centers(wav)
    leading = 0
    while leading < frames and _centered_level(wav, leading, centers) <= threshold:
        leading += 1
    trailing = 0
    while (
        trailing < frames - leading
        and _centered_level(wav, frames - 1 - trailing, centers) <= threshold
    ):
        trailing += 1
    silent = frames > 0 and leading == frames

    if frames >= 2:
        first = wav.frame(0)
        last = wav.frame(frames - 1)
        jump = max(abs(a - b) for a, b in zip(last, first))
        mean_step = mean_frame_step(wav)
        ratio = jump / mean_step if mean_step > SILENCE_FLOOR else 0.0
    else:
        jump = 0.0
        mean_step = 0.0
        ratio = 0.0

    warnings: List[str] = []
    if dc_max_abs >= 0.01:
        warnings.append(
            "DC offset is %.4f (%.1f dBFS); remove it with --remove-dc"
            % (dc_max_abs, amplitude_to_db(dc_max_abs))
        )
    if silent:
        warnings.append("file is entirely below the silence threshold")
    verdict = classify_loop_jump(jump, ratio)

    return Analysis(
        sample_rate=wav.sample_rate,
        channels=channels,
        bits=wav.bits,
        is_float=wav.is_float,
        frames=frames,
        duration_s=wav.duration,
        peak_dbfs=amplitude_to_db(peak),
        rms_dbfs=amplitude_to_db(rms),
        dc_offset=dc_offset,
        dc_max_abs=dc_max_abs,
        leading_silence_samples=leading,
        trailing_silence_samples=trailing,
        leading_silence_ms=leading / wav.sample_rate * 1000.0 if wav.sample_rate else 0.0,
        trailing_silence_ms=trailing / wav.sample_rate * 1000.0 if wav.sample_rate else 0.0,
        threshold_db=threshold_db,
        loop_jump=jump,
        loop_jump_dbfs=amplitude_to_db(jump),
        loop_jump_ratio_of_peak=jump / peak if peak > 0.0 else 0.0,
        step_ratio=ratio,
        loop_verdict=verdict,
        silent=silent,
        smpl_loops=[loop.as_dict() for loop in wav.loops()],
        warnings=warnings,
    )
