"""Measurement: levels, DC offset, silence padding and loop-seam discontinuity."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional

from .wavio import DEFAULT_CHUNK_FRAMES, FileSource, Wav, WavSource, loops_in_chunks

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


@dataclass
class Scan:
    """Result of the streaming pass over one file's samples.

    Only per-channel aggregates and the two edge frames are kept, so the size of this object
    does not grow with the length of the file.
    """

    frames: int
    channels: int
    sample_rate: int
    bits: int
    is_float: bool
    dc_offset: List[float]
    min_values: List[float]
    max_values: List[float]
    peak: float
    rms: float
    mean_step: float
    first_frame: List[float]
    last_frame: List[float]
    energy: List[float]
    threshold_db: float
    leading_silence: int
    trailing_silence: int
    first_active: Optional[int]
    last_active: Optional[int]

    @property
    def silent(self) -> bool:
        return self.frames > 0 and self.first_active is None

    @property
    def centers(self) -> List[float]:
        """Midpoint ``(min + max) / 2`` per channel, used for silence measurement."""
        if self.frames == 0:
            return [0.0] * max(self.channels, 1)
        return [(low + high) / 2.0 for low, high in zip(self.min_values, self.max_values)]

    @property
    def dominant_channel(self) -> int:
        best = 0
        for channel, value in enumerate(self.energy):
            if value > self.energy[best]:
                best = channel
        return best


def scan_source(
    source, threshold_db: float = -60.0, chunk_frames: int = DEFAULT_CHUNK_FRAMES
) -> Scan:
    """Stream the samples twice and keep only aggregates.

    Pass one collects per-channel sums, min/max, energy, peak, RMS and the mean frame step;
    pass two repeats the level check against the midpoint centres derived from that min/max,
    which is what makes DC-offset silence count as silence.  Nothing proportional to the file
    length is retained.
    """
    channels = source.channels
    frames = source.frame_count
    sums = [0.0] * channels
    # Neumaier compensation: ``sum()`` of a float list uses the same trick, so the DC means
    # here match the ones an in-memory analysis produces to the last ulp.
    corrections = [0.0] * channels
    energy = [0.0] * channels
    lows = [float("inf")] * channels
    highs = [float("-inf")] * channels
    peak = 0.0
    sum_squares = 0.0
    step_total = 0.0
    previous: Optional[List[float]] = None
    first_frame: List[float] = []
    last_frame: List[float] = []
    seen = 0

    for chunk in source.chunks(chunk_frames=chunk_frames):
        for offset in range(0, len(chunk), channels):
            frame = chunk[offset : offset + channels]
            if seen == 0:
                first_frame = list(frame)
            for channel in range(channels):
                value = frame[channel]
                total = sums[channel] + value
                if abs(sums[channel]) >= abs(value):
                    corrections[channel] += (sums[channel] - total) + value
                else:
                    corrections[channel] += (value - total) + sums[channel]
                sums[channel] = total
                energy[channel] += value * value
                if value < lows[channel]:
                    lows[channel] = value
                if value > highs[channel]:
                    highs[channel] = value
                magnitude = value if value >= 0 else -value
                if magnitude > peak:
                    peak = magnitude
                sum_squares += value * value
            if previous is not None:
                step = 0.0
                for channel in range(channels):
                    difference = frame[channel] - previous[channel]
                    if difference < 0:
                        difference = -difference
                    if difference > step:
                        step = difference
                step_total += step
            previous = list(frame)
            last_frame = previous
            seen += 1

    centers = (
        [0.0] * max(channels, 1)
        if frames == 0
        else [(low + high) / 2.0 for low, high in zip(lows, highs)]
    )
    threshold = db_to_amplitude(threshold_db)
    first_active: Optional[int] = None
    last_active: Optional[int] = None
    index = 0
    for chunk in source.chunks(chunk_frames=chunk_frames):
        for offset in range(0, len(chunk), channels):
            level = 0.0
            for channel in range(channels):
                value = chunk[offset + channel] - centers[channel]
                magnitude = value if value >= 0 else -value
                if magnitude > level:
                    level = magnitude
            if level > threshold:
                if first_active is None:
                    first_active = index
                last_active = index
            index += 1

    total_samples = frames * channels
    return Scan(
        frames=frames,
        channels=channels,
        sample_rate=source.sample_rate,
        bits=source.bits,
        is_float=source.is_float,
        dc_offset=[
            (total + correction) / frames if frames else 0.0
            for total, correction in zip(sums, corrections)
        ],
        min_values=[value for value in lows],
        max_values=[value for value in highs],
        peak=peak,
        rms=math.sqrt(sum_squares / total_samples) if total_samples else 0.0,
        mean_step=step_total / (frames - 1) if frames >= 2 else 0.0,
        first_frame=first_frame,
        last_frame=last_frame,
        energy=energy,
        threshold_db=threshold_db,
        leading_silence=first_active if first_active is not None else frames,
        trailing_silence=0 if first_active is None else frames - 1 - last_active,
        first_active=first_active,
        last_active=last_active,
    )


def analysis_from_scan(scan: Scan, source) -> Analysis:
    """Build the report object from a scan; same numbers as the old whole-file analysis."""
    frames = scan.frames
    channels = scan.channels
    dc_offset = list(scan.dc_offset)
    dc_max_abs = max((abs(value) for value in dc_offset), default=0.0)

    if frames >= 2:
        jump = max(abs(a - b) for a, b in zip(scan.last_frame, scan.first_frame))
        ratio = jump / scan.mean_step if scan.mean_step > SILENCE_FLOOR else 0.0
    else:
        jump = 0.0
        ratio = 0.0

    warnings: List[str] = []
    if dc_max_abs >= 0.01:
        warnings.append(
            "DC offset is %.4f (%.1f dBFS); remove it with --remove-dc"
            % (dc_max_abs, amplitude_to_db(dc_max_abs))
        )
    if scan.silent:
        warnings.append("file is entirely below the silence threshold")

    return Analysis(
        sample_rate=scan.sample_rate,
        channels=channels,
        bits=scan.bits,
        is_float=scan.is_float,
        frames=frames,
        duration_s=frames / scan.sample_rate if scan.sample_rate else 0.0,
        peak_dbfs=amplitude_to_db(scan.peak),
        rms_dbfs=amplitude_to_db(scan.rms),
        dc_offset=dc_offset,
        dc_max_abs=dc_max_abs,
        leading_silence_samples=scan.leading_silence,
        trailing_silence_samples=scan.trailing_silence,
        leading_silence_ms=(
            scan.leading_silence / scan.sample_rate * 1000.0 if scan.sample_rate else 0.0
        ),
        trailing_silence_ms=(
            scan.trailing_silence / scan.sample_rate * 1000.0 if scan.sample_rate else 0.0
        ),
        threshold_db=scan.threshold_db,
        loop_jump=jump,
        loop_jump_dbfs=amplitude_to_db(jump),
        loop_jump_ratio_of_peak=jump / scan.peak if scan.peak > 0.0 else 0.0,
        step_ratio=ratio,
        loop_verdict=classify_loop_jump(jump, ratio),
        silent=scan.silent,
        smpl_loops=[loop.as_dict() for loop in loops_in_chunks(source.extra_chunks)],
        warnings=warnings,
    )


def analyse_source(
    source, threshold_db: float = -60.0, chunk_frames: int = DEFAULT_CHUNK_FRAMES
) -> Analysis:
    return analysis_from_scan(scan_source(source, threshold_db, chunk_frames), source)


def analyse(
    wav: Wav, threshold_db: float = -60.0, chunk_frames: int = DEFAULT_CHUNK_FRAMES
) -> Analysis:
    """Measure everything the report shows for one in-memory file."""
    return analyse_source(WavSource(wav), threshold_db, chunk_frames)


def analyse_file(
    path: str, threshold_db: float = -60.0, chunk_frames: int = DEFAULT_CHUNK_FRAMES
) -> Analysis:
    """Measure a file from disk without loading its sample body into memory."""
    return analyse_source(FileSource(path), threshold_db, chunk_frames)
