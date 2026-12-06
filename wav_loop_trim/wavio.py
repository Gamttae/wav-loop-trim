"""PCM and IEEE float WAV reading/writing with the standard library only.

Samples are kept as interleaved floats in ``[-1.0, 1.0)`` for integer PCM and as the raw
sample value for IEEE float files; the original format is kept on the :class:`Wav` so the
file can be written back the same way.  Chunks other than ``fmt ``/``data`` (``smpl`` loop
points, ``cue `` points, ``LIST`` metadata) are carried through a rewrite, and both ``smpl``
loop points and ``cue `` sample positions are shifted when the audio is trimmed or
crossfaded.
"""

from __future__ import annotations

import os
import struct
from dataclasses import dataclass, field
from typing import Iterator, List, Optional, Sequence, Tuple

SUPPORTED_BITS = (8, 16, 24, 32)
FLOAT_BITS = (32, 64)
# 65536 frames is 256 KiB per chunk at 16-bit stereo, and keeps peak memory independent of
# the file length: inspect and trim read a big file a window at a time.
DEFAULT_CHUNK_FRAMES = 65536
FORMAT_PCM = 1
FORMAT_FLOAT = 3
FORMAT_EXTENSIBLE = 0xFFFE
_KSDATAFORMAT_TAIL = b"\x00\x00\x00\x00\x10\x00\x80\x00\x00\xaa\x00\x38\x9b\x71"

_SMPL_HEADER = struct.Struct("<9I")
_SMPL_LOOP = struct.Struct("<6I")
SMPL_CHUNK_ID = "smpl"
_CUE_POINT = struct.Struct("<II4sIII")
CUE_CHUNK_ID = "cue "


class WavError(Exception):
    """Raised for unreadable or unsupported WAV files."""


@dataclass
class SampleLoop:
    """One loop entry of a ``smpl`` chunk (sample offsets, end inclusive)."""

    cue_point_id: int
    type: int
    start: int
    end: int
    fraction: int
    play_count: int

    def as_dict(self) -> dict:
        return {
            "cue_point_id": self.cue_point_id,
            "type": self.type,
            "start": self.start,
            "end": self.end,
            "fraction": self.fraction,
            "play_count": self.play_count,
        }


@dataclass
class Wav:
    """An in-memory waveform: interleaved float samples plus format metadata."""

    sample_rate: int
    channels: int
    bits: int
    samples: List[float]
    is_float: bool = False
    extra_chunks: List[Tuple[str, bytes]] = field(default_factory=list)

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

    def replace(
        self,
        samples: Sequence[float],
        sample_rate: Optional[int] = None,
        extra_chunks: Optional[List[Tuple[str, bytes]]] = None,
    ) -> Wav:
        return Wav(
            sample_rate=sample_rate or self.sample_rate,
            channels=self.channels,
            bits=self.bits,
            samples=list(samples),
            is_float=self.is_float,
            extra_chunks=list(self.extra_chunks if extra_chunks is None else extra_chunks),
        )

    def loops(self) -> List[SampleLoop]:
        """Loop points from the ``smpl`` chunk, if the file has one."""
        for chunk_id, body in self.extra_chunks:
            if chunk_id == SMPL_CHUNK_ID:
                parsed = parse_smpl(body)
                if parsed is not None:
                    return parsed[1]
        return []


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


def _decode_float(raw: bytes, width: int = 4) -> List[float]:
    count = len(raw) // width
    code = "d" if width == 8 else "f"
    return list(struct.unpack("<%d%s" % (count, code), raw[: count * width]))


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


def _encode_float(samples: Sequence[float], width: int = 4) -> bytes:
    code = "d" if width == 8 else "f"
    return struct.pack("<%d%s" % (len(samples), code), *samples)


def parse_smpl(data: bytes) -> Optional[Tuple[List[int], List[SampleLoop], bytes]]:
    """Split a ``smpl`` chunk into ``(header words, loops, sampler data)``."""
    if len(data) < _SMPL_HEADER.size:
        return None
    header = list(_SMPL_HEADER.unpack(data[: _SMPL_HEADER.size]))
    count = header[7]
    offset = _SMPL_HEADER.size
    if offset + count * _SMPL_LOOP.size > len(data):
        return None
    loops = []
    for _index in range(count):
        values = _SMPL_LOOP.unpack(data[offset : offset + _SMPL_LOOP.size])
        loops.append(SampleLoop(*values))
        offset += _SMPL_LOOP.size
    return header, loops, data[offset:]


def build_smpl(header: List[int], loops: List[SampleLoop], sampler_data: bytes) -> bytes:
    """Rebuild a ``smpl`` chunk from its parts, with a consistent loop count."""
    head = list(header)
    head[7] = len(loops)
    out = bytearray(_SMPL_HEADER.pack(*head[:9]))
    for loop in loops:
        out += _SMPL_LOOP.pack(
            loop.cue_point_id,
            loop.type,
            loop.start,
            loop.end,
            loop.fraction,
            loop.play_count,
        )
    out += sampler_data
    return bytes(out)


def shift_smpl_chunk(data: bytes, offset: int, new_frames: int) -> Optional[bytes]:
    """Move loop points by ``-offset`` frames and clamp them into ``[0, new_frames)``.

    Loops that fall entirely outside the kept range are dropped; the loop count in the
    chunk header follows.  Returns ``None`` when the chunk must be removed altogether.
    """
    parsed = parse_smpl(data)
    if parsed is None:
        return data
    header, loops, sampler_data = parsed
    kept: List[SampleLoop] = []
    last = max(new_frames - 1, 0)
    for loop in loops:
        start = loop.start - offset
        end = loop.end - offset
        if end < 0 or start > last:
            continue
        start = min(max(start, 0), last)
        end = min(max(end, 0), last)
        if end < start:
            start, end = end, start
        kept.append(
            SampleLoop(loop.cue_point_id, loop.type, start, end, loop.fraction, loop.play_count)
        )
    if not kept and loops:
        return None
    return build_smpl(header, kept, sampler_data)


def parse_cue(data: bytes) -> Optional[Tuple[List[List[int]], bytes]]:
    """Split a ``cue `` chunk into ``(cue points, trailing bytes)``."""
    if len(data) < 4:
        return None
    count = int.from_bytes(data[:4], "little")
    end = 4 + count * _CUE_POINT.size
    if end > len(data):
        return None
    points: List[List[int]] = []
    for index in range(count):
        offset = 4 + index * _CUE_POINT.size
        name, position, chunk_id, chunk_start, block_start, sample_offset = _CUE_POINT.unpack(
            data[offset : offset + _CUE_POINT.size]
        )
        points.append([name, position, chunk_id, chunk_start, block_start, sample_offset])
    return points, data[end:]


def build_cue(points: List[List[int]], tail: bytes = b"") -> bytes:
    """Rebuild a ``cue `` chunk, with the point count taken from the list."""
    out = bytearray(struct.pack("<I", len(points)))
    for point in points:
        out += _CUE_POINT.pack(*point)
    out += tail
    return bytes(out)


def shift_cue_chunk(data: bytes, offset: int, new_frames: int) -> bytes:
    """Move every cue point's ``dwPosition``/``dwSampleOffset`` by ``-offset`` frames.

    A position that ends up outside the kept samples is clamped to the first or last kept
    sample, so the cue count never changes.  ``fccChunk``, ``dwChunkStart`` and
    ``dwBlockStart`` are file-read fields and stay as they were, like the rest of the chunk's
    trailing bytes.
    """
    parsed = parse_cue(data)
    if parsed is None:
        return data
    points, tail = parsed
    last = max(new_frames - 1, 0)
    moved: List[List[int]] = []
    for point in points:
        name, position, chunk_id, chunk_start, block_start, sample_offset = point
        moved.append(
            [
                name,
                min(max(position - offset, 0), last),
                chunk_id,
                chunk_start,
                block_start,
                min(max(sample_offset - offset, 0), last),
            ]
        )
    return build_cue(moved, tail)


def shift_chunks(
    chunks: List[Tuple[str, bytes]], offset: int, new_frames: int
) -> List[Tuple[str, bytes]]:
    """Re-time the ``smpl`` and ``cue `` chunks in a chunk list after an edit.

    ``smpl`` loop points are shifted, clamped, and dropped when they fall outside the kept
    audio; ``cue `` points are shifted and clamped (see :func:`shift_cue_chunk`).
    """
    out: List[Tuple[str, bytes]] = []
    for chunk_id, body in chunks:
        if chunk_id == SMPL_CHUNK_ID:
            shifted = shift_smpl_chunk(body, offset, new_frames)
            if shifted is not None:
                out.append((chunk_id, shifted))
        elif chunk_id == CUE_CHUNK_ID:
            out.append((chunk_id, shift_cue_chunk(body, offset, new_frames)))
        else:
            out.append((chunk_id, body))
    return out


@dataclass
class WavHeader:
    """Everything a WAV header says, without the audio body.

    ``data_segments`` holds ``(file offset, byte length)`` for each ``data`` chunk, so a file
    written with more than one data chunk reads back in the same order.
    """

    path: str
    sample_rate: int
    channels: int
    bits: int
    is_float: bool
    width: int
    data_segments: List[Tuple[int, int]]
    frame_count: int
    extra_chunks: List[Tuple[str, bytes]] = field(default_factory=list)

    @property
    def block_align(self) -> int:
        return self.channels * self.width

    @property
    def data_bytes(self) -> int:
        return sum(size for _offset, size in self.data_segments)


def _resolve_format(audio_format: int, channels: int, rate: int, bits: int, path: str) -> int:
    """Validate a parsed ``fmt `` header and return the bytes per sample."""
    if audio_format == FORMAT_FLOAT:
        if bits not in FLOAT_BITS:
            raise WavError(
                "%s: %d-bit IEEE float is not supported; only 32-bit and 64-bit float and "
                "integer PCM" % (path, bits)
            )
        width = bits // 8
    elif audio_format == FORMAT_PCM:
        if bits not in (8, 16, 24, 32):
            raise WavError("%s: unsupported sample width %d bits" % (path, bits))
        width = bits // 8
    else:
        raise WavError(
            "%s: unsupported WAV format tag %d; only PCM (1) and IEEE float (3) are "
            "supported (compressed WAVs are not)" % (path, audio_format)
        )
    if channels < 1 or rate < 1:
        raise WavError("%s: invalid header (channels=%d, rate=%d)" % (path, channels, rate))
    return width


def read_header(path: str) -> WavHeader:
    """Read only the header and chunk table of a WAV file; the audio body stays on disk."""
    try:
        with open(str(path), "rb") as handle:
            file_size = os.fstat(handle.fileno()).st_size
            head = handle.read(12)
            if len(head) < 12 or head[:4] != b"RIFF" or head[8:12] != b"WAVE":
                raise WavError("%s: not a RIFF/WAVE file" % path)
            position = 12
            fmt_body: Optional[bytes] = None
            data_segments: List[Tuple[int, int]] = []
            extra: List[Tuple[str, bytes]] = []
            while position + 8 <= file_size:
                handle.seek(position)
                chunk_header = handle.read(8)
                if len(chunk_header) < 8:
                    break
                chunk_id = chunk_header[:4].decode("latin-1")
                size = int.from_bytes(chunk_header[4:8], "little")
                start = position + 8
                end = start + size
                if end > file_size:
                    raise WavError("%s: truncated %r chunk" % (path, chunk_id))
                if chunk_id == "data":
                    data_segments.append((start, size))
                else:
                    body = handle.read(size)
                    if chunk_id == "fmt ":
                        fmt_body = body
                    else:
                        extra.append((chunk_id, body))
                position = end + (size & 1)
    except OSError as exc:
        raise WavError("cannot read %s: %s" % (path, exc)) from exc

    if fmt_body is None:
        raise WavError("%s: missing fmt chunk" % path)
    audio_format, channels, rate, bits = _parse_fmt(fmt_body, path)
    width = _resolve_format(audio_format, channels, rate, bits, path)
    block_align = channels * width
    data_bytes = sum(size for _offset, size in data_segments)
    return WavHeader(
        path=str(path),
        sample_rate=rate,
        channels=channels,
        bits=bits,
        is_float=audio_format == FORMAT_FLOAT,
        width=width,
        data_segments=data_segments,
        frame_count=data_bytes // block_align,
        extra_chunks=extra,
    )


def _read_logical(handle, header: WavHeader, start_byte: int, length: int) -> bytes:
    """Read ``length`` bytes starting ``start_byte`` into the concatenated data chunks."""
    out = bytearray()
    remaining = length
    position = start_byte
    consumed = 0
    for offset, size in header.data_segments:
        if remaining <= 0:
            break
        if position >= consumed + size:
            consumed += size
            continue
        within = position - consumed
        take = min(size - within, remaining)
        if take > 0:
            handle.seek(offset + within)
            out += handle.read(take)
            remaining -= take
            position += take
        consumed += size
    return bytes(out)


def _decode_body(header: WavHeader, raw: bytes) -> List[float]:
    if header.is_float:
        return _decode_float(raw, header.width)
    return _decode(raw, header.width)


def read_wav(path: str) -> Wav:
    """Read a PCM (8/16/24/32-bit) or IEEE float (32/64-bit) WAV, any channel count."""
    header = read_header(path)
    try:
        with open(header.path, "rb") as handle:
            pieces = []
            for offset, size in header.data_segments:
                handle.seek(offset)
                pieces.append(handle.read(size))
    except OSError as exc:
        raise WavError("cannot read %s: %s" % (path, exc)) from exc
    data = b"".join(pieces)
    samples = _decode_body(header, data)
    usable = (len(samples) // header.channels) * header.channels
    return Wav(
        sample_rate=header.sample_rate,
        channels=header.channels,
        bits=header.bits,
        samples=samples[:usable],
        is_float=header.is_float,
        extra_chunks=list(header.extra_chunks),
    )


class WavSource:
    """Frame-wise access to an in-memory :class:`Wav` for the scanning code."""

    def __init__(self, wav: Wav) -> None:
        self.wav = wav
        self.path = ""
        self.extra_chunks = list(wav.extra_chunks)

    @property
    def channels(self) -> int:
        return self.wav.channels

    @property
    def sample_rate(self) -> int:
        return self.wav.sample_rate

    @property
    def bits(self) -> int:
        return self.wav.bits

    @property
    def is_float(self) -> bool:
        return self.wav.is_float

    @property
    def frame_count(self) -> int:
        return self.wav.frame_count

    def chunks(
        self, start: int = 0, stop: Optional[int] = None, chunk_frames: int = DEFAULT_CHUNK_FRAMES
    ) -> Iterator[List[float]]:
        channels = self.channels
        limit = self.frame_count if stop is None else min(stop, self.frame_count)
        start = max(0, start)
        step = max(1, chunk_frames)
        for begin in range(start, limit, step):
            end = min(begin + step, limit)
            yield self.wav.samples[begin * channels : end * channels]

    def read_frames(self, start: int, stop: int) -> List[float]:
        channels = self.channels
        start = min(max(start, 0), self.frame_count)
        stop = min(max(stop, start), self.frame_count)
        return list(self.wav.samples[start * channels : stop * channels])


class FileSource:
    """Frame-wise access to a WAV on disk, reading chunk-by-chunk and never the whole body."""

    def __init__(self, path: str) -> None:
        self.header = read_header(path)
        self.path = self.header.path
        self.extra_chunks = list(self.header.extra_chunks)

    @property
    def channels(self) -> int:
        return self.header.channels

    @property
    def sample_rate(self) -> int:
        return self.header.sample_rate

    @property
    def bits(self) -> int:
        return self.header.bits

    @property
    def is_float(self) -> bool:
        return self.header.is_float

    @property
    def frame_count(self) -> int:
        return self.header.frame_count

    def chunks(
        self, start: int = 0, stop: Optional[int] = None, chunk_frames: int = DEFAULT_CHUNK_FRAMES
    ) -> Iterator[List[float]]:
        limit = self.frame_count if stop is None else min(stop, self.frame_count)
        position = min(max(start, 0), self.frame_count)
        step = max(1, chunk_frames)
        block = self.header.block_align
        try:
            with open(self.path, "rb") as handle:
                while position < limit:
                    count = min(step, limit - position)
                    raw = _read_logical(handle, self.header, position * block, count * block)
                    yield _decode_body(self.header, raw)
                    position += count
        except OSError as exc:
            raise WavError("cannot read %s: %s" % (self.path, exc)) from exc

    def read_frames(self, start: int, stop: int) -> List[float]:
        start = min(max(start, 0), self.frame_count)
        stop = min(max(stop, start), self.frame_count)
        if stop <= start:
            return []
        block = self.header.block_align
        try:
            with open(self.path, "rb") as handle:
                raw = _read_logical(handle, self.header, start * block, (stop - start) * block)
        except OSError as exc:
            raise WavError("cannot read %s: %s" % (self.path, exc)) from exc
        return _decode_body(self.header, raw)


class ShiftedSource:
    """Wrap a source and subtract a per-channel offset from every sample (DC removal)."""

    def __init__(self, source, offsets: Sequence[float]) -> None:
        self.source = source
        self.offsets = [float(value) for value in offsets]
        self.path = source.path
        self.extra_chunks = list(source.extra_chunks)

    @property
    def channels(self) -> int:
        return self.source.channels

    @property
    def sample_rate(self) -> int:
        return self.source.sample_rate

    @property
    def bits(self) -> int:
        return self.source.bits

    @property
    def is_float(self) -> bool:
        return self.source.is_float

    @property
    def frame_count(self) -> int:
        return self.source.frame_count

    def _shift(self, samples: Sequence[float]) -> List[float]:
        channels = self.channels
        offsets = self.offsets
        return [value - offsets[index % channels] for index, value in enumerate(samples)]

    def chunks(
        self, start: int = 0, stop: Optional[int] = None, chunk_frames: int = DEFAULT_CHUNK_FRAMES
    ) -> Iterator[List[float]]:
        for chunk in self.source.chunks(start, stop, chunk_frames):
            yield self._shift(chunk)

    def read_frames(self, start: int, stop: int) -> List[float]:
        return self._shift(self.source.read_frames(start, stop))


def _parse_fmt(body: bytes, path: str) -> Tuple[int, int, int, int]:
    """Return ``(format tag, channels, sample rate, bits)`` from a ``fmt `` chunk."""
    if len(body) < 16:
        raise WavError("%s: fmt chunk is too short" % path)
    audio_format, channels, rate, _byte_rate, _block_align, bits = struct.unpack(
        "<HHIIHH", body[:16]
    )
    if audio_format == FORMAT_EXTENSIBLE:
        if len(body) < 40:
            raise WavError("%s: extensible fmt chunk is too short" % path)
        subformat = body[24:40]
        if not subformat.endswith(_KSDATAFORMAT_TAIL):
            raise WavError("%s: unknown extensible subformat" % path)
        audio_format = int.from_bytes(subformat[:2], "little")
    return audio_format, channels, rate, bits


def _chunk(chunk_id: str, body: bytes) -> bytes:
    padding = b"\x00" if len(body) & 1 else b""
    return chunk_id.encode("latin-1") + struct.pack("<I", len(body)) + body + padding


def write_wav(path: str, wav: Wav, bits: Optional[int] = None) -> None:
    """Write ``wav`` as a RIFF/WAVE file, keeping extra chunks.

    The format follows the source: an IEEE float file stays float at its own depth (32 or
    64 bit) unless ``bits`` is given, in which case the samples are converted to integer PCM
    at that depth.
    """
    float_format = wav.is_float and bits is None
    target = bits if bits is not None else wav.bits
    if float_format:
        if target not in FLOAT_BITS:
            raise WavError("unsupported float output depth: %s" % target)
        width = target // 8
    else:
        if target not in SUPPORTED_BITS:
            raise WavError("unsupported output bit depth: %s" % target)
        width = target // 8
    if wav.samples and (len(wav.samples) % wav.channels) != 0:
        raise WavError("sample count is not a multiple of the channel count")
    if not 1 <= wav.channels <= 0xFFFF:
        raise WavError("unsupported channel count: %d" % wav.channels)

    block_align = wav.channels * width
    fmt_body = struct.pack(
        "<HHIIHH",
        FORMAT_FLOAT if float_format else FORMAT_PCM,
        wav.channels,
        wav.sample_rate,
        wav.sample_rate * block_align,
        block_align,
        target,
    )
    encoder = _encode_float if float_format else _encode
    body = encoder(wav.samples, width)

    chunks = [_chunk("fmt ", fmt_body)]
    if float_format:
        chunks.append(_chunk("fact", struct.pack("<I", wav.frame_count)))
    for chunk_id, chunk_body in wav.extra_chunks:
        if chunk_id in ("fmt ", "data", "fact"):
            continue
        chunks.append(_chunk(chunk_id, chunk_body))
    chunks.append(_chunk("data", body))

    payload = b"WAVE" + b"".join(chunks)
    try:
        with open(str(path), "wb") as handle:
            handle.write(b"RIFF" + struct.pack("<I", len(payload)) + payload)
    except OSError as exc:
        raise WavError("cannot write %s: %s" % (path, exc)) from exc


def loops_in_chunks(chunks: Sequence[Tuple[str, bytes]]) -> List[SampleLoop]:
    """Loop points from a chunk list (empty when there is no usable ``smpl`` chunk)."""
    for chunk_id, body in chunks:
        if chunk_id == SMPL_CHUNK_ID:
            parsed = parse_smpl(body)
            if parsed is not None:
                return parsed[1]
    return []


def write_wav_stream(
    path: str,
    *,
    sample_rate: int,
    channels: int,
    bits: int,
    is_float: bool,
    extra_chunks: Sequence[Tuple[str, bytes]],
    frames_iter,
    total_frames: int,
    out_bits: Optional[int] = None,
) -> None:
    """Write a WAV while pulling frames from ``frames_iter``, never building the whole body.

    ``frames_iter`` yields flat, interleaved sample lists, each a whole number of frames;
    together they must hold exactly ``total_frames``.  The header (``fmt ``, ``fact`` and any
    carried chunks) is small and written first with the final sizes already in it.
    """
    float_format = is_float and out_bits is None
    target = out_bits if out_bits is not None else bits
    if float_format:
        if target not in FLOAT_BITS:
            raise WavError("unsupported float output depth: %s" % target)
    elif target not in SUPPORTED_BITS:
        raise WavError("unsupported output bit depth: %s" % target)
    if not 1 <= channels <= 0xFFFF:
        raise WavError("unsupported channel count: %d" % channels)
    width = target // 8
    block_align = channels * width

    fmt_body = struct.pack(
        "<HHIIHH",
        FORMAT_FLOAT if float_format else FORMAT_PCM,
        channels,
        sample_rate,
        sample_rate * block_align,
        block_align,
        target,
    )
    header_chunks = [_chunk("fmt ", fmt_body)]
    if float_format:
        header_chunks.append(_chunk("fact", struct.pack("<I", total_frames)))
    for chunk_id, chunk_body in extra_chunks:
        if chunk_id in ("fmt ", "data", "fact"):
            continue
        header_chunks.append(_chunk(chunk_id, chunk_body))
    header = b"".join(header_chunks)

    data_bytes = total_frames * block_align
    payload_size = 4 + len(header) + 8 + data_bytes + (data_bytes & 1)
    encoder = _encode_float if float_format else _encode

    written_frames = 0
    try:
        with open(str(path), "wb") as handle:
            handle.write(b"RIFF" + struct.pack("<I", payload_size) + b"WAVE")
            handle.write(header)
            handle.write(b"data" + struct.pack("<I", data_bytes))
            for chunk in frames_iter:
                if len(chunk) % channels:
                    raise WavError("sample count is not a multiple of the channel count")
                written_frames += len(chunk) // channels
                handle.write(encoder(chunk, width))
            if data_bytes & 1:
                handle.write(b"\x00")
    except OSError as exc:
        raise WavError("cannot write %s: %s" % (path, exc)) from exc
    if written_frames != total_frames:
        raise WavError("wrote %d frames but the header says %d" % (written_frames, total_frames))
