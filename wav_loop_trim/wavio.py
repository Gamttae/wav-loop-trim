"""PCM WAV reading and writing with the standard library only.

Samples are kept as interleaved floats in ``[-1.0, 1.0)``; the original bit depth is kept on
the :class:`Wav` so the file can be written back at the same width.
"""

from __future__ import annotations

import struct
import wave
from dataclasses import dataclass
from typing import List, Optional, Sequence

SUPPORTED_BITS = (8, 16, 24, 32)


class WavError(Exception):
    """Raised for unreadable or unsupported WAV files."""


@dataclass
class Wav:
    """An in-memory PCM waveform: interleaved float samples plus format metadata."""

    sample_rate: int
    channels: int
    bits: int
    samples: List[float]

    @property
    def frame_count(self) -> int:
        return len(self.samples) // self.channels if self.channels else 0

    @property
    def duration(self) -> float:
        return self.frame_count / self.sample_rate if self.sample_rate else 0.0

    def frame(self, index: int) -> List[float]:
        start = index * self.channels
        return self.samples[start : start + self.channels]

    def frame_peak(self, index: int) -> float:
        start = index * self.channels
        peak = 0.0
        for value in self.samples[start : start + self.channels]:
            magnitude = value if value >= 0 else -value
            if magnitude > peak:
                peak = magnitude
        return peak

    def replace(self, samples: Sequence[float], sample_rate: Optional[int] = None) -> Wav:
        return Wav(
            sample_rate=sample_rate or self.sample_rate,
            channels=self.channels,
            bits=self.bits,
            samples=list(samples),
        )


def _decode(raw: bytes, width: int) -> List[float]:
    if width == 1:
        return [(byte - 128) / 128.0 for byte in raw]
    if width == 2:
        count = len(raw) // 2
        return [value / 32768.0 for value in struct.unpack("<%dh" % count, raw[: count * 2])]
    if width == 3:
        out: List[float] = []
        for offset in range(0, len(raw) - 2, 3):
            value = raw[offset] | (raw[offset + 1] << 8) | (raw[offset + 2] << 16)
            if value & 0x800000:
                value -= 1 << 24
            out.append(value / 8388608.0)
        return out
    count = len(raw) // 4
    return [value / 2147483648.0 for value in struct.unpack("<%di" % count, raw[: count * 4])]


def _clip_int(value: float, low: int, high: int) -> int:
    rounded = int(round(value))
    if rounded < low:
        return low
    if rounded > high:
        return high
    return rounded


def _encode(samples: Sequence[float], width: int) -> bytes:
    if width == 1:
        return bytes(_clip_int(value * 127.0, -128, 127) + 128 for value in samples)
    if width == 2:
        ints = [_clip_int(value * 32767.0, -32768, 32767) for value in samples]
        return struct.pack("<%dh" % len(ints), *ints)
    if width == 3:
        buffer = bytearray()
        for value in samples:
            encoded = _clip_int(value * 8388607.0, -8388608, 8388607)
            if encoded < 0:
                encoded += 1 << 24
            buffer += bytes((encoded & 0xFF, (encoded >> 8) & 0xFF, (encoded >> 16) & 0xFF))
        return bytes(buffer)
    ints = [_clip_int(value * 2147483647.0, -2147483648, 2147483647) for value in samples]
    return struct.pack("<%di" % len(ints), *ints)


def read_wav(path: str) -> Wav:
    """Read a PCM WAV file (8/16/24/32-bit, any channel count)."""
    try:
        reader = wave.open(str(path), "rb")
    except (wave.Error, OSError, EOFError) as exc:
        raise WavError("cannot read %s: %s" % (path, exc)) from exc
    try:
        channels = reader.getnchannels()
        width = reader.getsampwidth()
        rate = reader.getframerate()
        frame_count = reader.getnframes()
        if width not in (1, 2, 3, 4):
            raise WavError("%s: unsupported sample width %d bytes" % (path, width))
        if reader.getcomptype() != "NONE":
            raise WavError("%s: compressed WAV is not supported" % path)
        if channels < 1 or rate < 1:
            raise WavError("%s: invalid header (channels=%d, rate=%d)" % (path, channels, rate))
        raw = reader.readframes(frame_count)
    except (wave.Error, EOFError) as exc:
        raise WavError(
            "%s: not a PCM WAV file (%s). Float and compressed WAVs are not supported."
            % (path, exc)
        ) from exc
    finally:
        reader.close()

    samples = _decode(raw, width)
    usable = (len(samples) // channels) * channels
    return Wav(sample_rate=rate, channels=channels, bits=width * 8, samples=samples[:usable])


def write_wav(path: str, wav: Wav, bits: Optional[int] = None) -> None:
    """Write ``wav`` as a plain PCM WAV, optionally converting the bit depth."""
    target = bits if bits is not None else wav.bits
    if target not in SUPPORTED_BITS:
        raise WavError("unsupported output bit depth: %s" % target)
    width = target // 8
    if wav.samples and (len(wav.samples) % wav.channels) != 0:
        raise WavError("sample count is not a multiple of the channel count")
    try:
        writer = wave.open(str(path), "wb")
    except (wave.Error, OSError) as exc:
        raise WavError("cannot write %s: %s" % (path, exc)) from exc
    try:
        writer.setnchannels(wav.channels)
        writer.setsampwidth(width)
        writer.setframerate(wav.sample_rate)
        writer.writeframes(_encode(wav.samples, width))
    finally:
        writer.close()
