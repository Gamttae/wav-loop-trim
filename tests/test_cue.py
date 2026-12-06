"""``cue `` chunk re-timing on trim and crossfade."""

from __future__ import annotations

import struct

from wav_loop_trim.processing import crossfade_loop, trim_silence
from wav_loop_trim.wavio import (
    Wav,
    build_cue,
    parse_cue,
    read_wav,
    shift_cue_chunk,
    write_wav,
)

from .conftest import SR, silence_samples, sine_samples

PAD = 480  # 10 ms of leading/trailing silence at 48 kHz


def cue_bytes(points):
    """``points`` is a list of ``(name, position, sample_offset)`` triples."""
    return build_cue([[name, pos, b"data", 0, 0, off] for name, pos, off in points])


def cue_wav(tmp_path, points=((0, 1000, 1000), (1, 4000, 4000)), name="cue.wav"):
    samples = silence_samples(PAD) + sine_samples(seconds=0.08) + silence_samples(PAD)
    wav = Wav(
        sample_rate=SR,
        channels=1,
        bits=16,
        samples=samples,
        extra_chunks=[("cue ", cue_bytes(points))],
    )
    path = str(tmp_path / name)
    write_wav(path, wav)
    return path, wav


def positions(body):
    points, _tail = parse_cue(body)
    return [(point[1], point[5]) for point in points]


def cue_body(wav):
    return next(body for chunk_id, body in wav.extra_chunks if chunk_id == "cue ")


def test_parse_cue_roundtrip():
    body = cue_bytes([(0, 10, 10), (7, 20, 20)])
    points, tail = parse_cue(body)
    assert [(point[0], point[1], point[5]) for point in points] == [(0, 10, 10), (7, 20, 20)]
    assert points[0][2] == b"data"
    assert tail == b""
    assert build_cue(points, tail) == body


def test_shift_cue_subtracts_offset():
    body = cue_bytes([(0, 1000, 1000), (1, 4000, 4000)])
    assert positions(shift_cue_chunk(body, 480, 4000)) == [(520, 520), (3520, 3520)]


def test_shift_cue_clamps_below_zero_to_first_sample():
    body = cue_bytes([(0, 100, 100)])
    assert positions(shift_cue_chunk(body, 480, 3000)) == [(0, 0)]


def test_shift_cue_clamps_past_new_end_to_last_sample():
    body = cue_bytes([(0, 9000, 9000)])
    assert positions(shift_cue_chunk(body, 0, 3000)) == [(2999, 2999)]


def test_shift_cue_keeps_count_and_names():
    body = cue_bytes([(3, 100, 100), (4, 9000, 9000)])
    points, _tail = parse_cue(shift_cue_chunk(body, 0, 500))
    assert [point[0] for point in points] == [3, 4]
    assert struct.unpack("<I", shift_cue_chunk(body, 0, 500)[:4])[0] == 2


def test_shift_cue_without_header_passes_through():
    raw = b"\x00\x01"
    assert shift_cue_chunk(raw, 10, 100) == raw


def test_trim_moves_cue_positions(tmp_path):
    path, _wav = cue_wav(tmp_path)
    wav = read_wav(path)
    trimmed, info = trim_silence(wav, threshold_db=-60.0, snap_window_ms=0.0)
    assert info.start_sample > 0
    assert positions(cue_body(trimmed)) == [
        (1000 - info.start_sample, 1000 - info.start_sample),
        (4000 - info.start_sample, 4000 - info.start_sample),
    ]


def test_trim_clamps_cue_at_new_end(tmp_path):
    path, _wav = cue_wav(tmp_path, points=((0, 4000, 4000), (1, 9000, 9000)))
    wav = read_wav(path)
    trimmed, info = trim_silence(wav, threshold_db=-60.0, snap_window_ms=0.0)
    assert info.trailing_removed > 0
    last = trimmed.frame_count - 1
    assert positions(cue_body(trimmed)) == [(4000 - info.start_sample,) * 2, (last, last)]


def test_crossfade_clamps_cue_to_shortened_file(tmp_path):
    path, _wav = cue_wav(tmp_path, points=((0, 100, 100), (1, 9000, 9000)))
    wav = read_wav(path)
    faded = crossfade_loop(wav, ms=20.0)
    assert faded.frame_count == wav.frame_count - 960
    last = faded.frame_count - 1
    assert positions(cue_body(faded)) == [(100, 100), (last, last)]


def test_written_file_keeps_shifted_cue(tmp_path):
    path, _wav = cue_wav(tmp_path)
    wav = read_wav(path)
    trimmed, info = trim_silence(wav, threshold_db=-60.0, snap_window_ms=0.0)
    target = str(tmp_path / "out.wav")
    write_wav(target, trimmed)
    reloaded = read_wav(target)
    assert positions(cue_body(reloaded))[0] == (1000 - info.start_sample,) * 2
