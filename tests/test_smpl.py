"""``smpl`` chunk preservation and loop-point adjustment."""

from __future__ import annotations

import json

from wav_loop_trim.cli import EXIT_OK, main
from wav_loop_trim.processing import crossfade_loop, trim_silence
from wav_loop_trim.wavio import (
    SampleLoop,
    Wav,
    build_smpl,
    parse_smpl,
    read_wav,
    shift_smpl_chunk,
    write_wav,
)

from .conftest import SR, silence_samples, sine_samples

PAD = 480  # 10 ms of leading/trailing silence at 48 kHz


def smpl_bytes(loops):
    header = [0, 0, 0, 60, 0, 0, 0, 0, 0]
    entries = [SampleLoop(index, 0, start, end, 0, 0) for index, (start, end) in enumerate(loops)]
    return build_smpl(header, entries, b"")


def looped_wav(tmp_path, loops=((1000, 4000),), name="loop.wav"):
    samples = silence_samples(PAD) + sine_samples(seconds=0.08) + silence_samples(PAD)
    wav = Wav(
        sample_rate=SR,
        channels=1,
        bits=16,
        samples=samples,
        extra_chunks=[("smpl", smpl_bytes(loops))],
    )
    path = str(tmp_path / name)
    write_wav(path, wav)
    return path, wav


def test_parse_smpl_roundtrip():
    body = smpl_bytes([(10, 200), (30, 90)])
    parsed = parse_smpl(body)
    assert parsed is not None
    header, loops, sampler_data = parsed
    assert header[7] == 2
    assert [(loop.start, loop.end) for loop in loops] == [(10, 200), (30, 90)]
    assert sampler_data == b""
    assert build_smpl(header, loops, sampler_data) == body


def test_read_exposes_loop_points(tmp_path):
    path, _wav = looped_wav(tmp_path)
    loaded = read_wav(path)
    loops = loaded.loops()
    assert len(loops) == 1
    assert (loops[0].start, loops[0].end) == (1000, 4000)


def test_write_keeps_smpl_chunk(tmp_path):
    path, wav = looped_wav(tmp_path)
    target = str(tmp_path / "copy.wav")
    write_wav(target, read_wav(path))
    loops = read_wav(target).loops()
    assert [(loop.start, loop.end) for loop in loops] == [(1000, 4000)]
    assert len(wav.samples) == read_wav(target).samples.__len__()


def test_trim_shifts_loop_points(tmp_path):
    path, _wav = looped_wav(tmp_path)
    wav = read_wav(path)
    trimmed, info = trim_silence(wav, threshold_db=-60.0, snap_window_ms=0.0)
    assert info.start_sample > 0
    (loop,) = trimmed.loops()
    assert loop.start == 1000 - info.start_sample
    assert loop.end == 4000 - info.start_sample


def test_trim_clamps_loop_at_new_end(tmp_path):
    path, _wav = looped_wav(tmp_path, loops=((4000, 10_000),))
    wav = read_wav(path)
    trimmed, info = trim_silence(wav, threshold_db=-60.0, snap_window_ms=0.0)
    assert info.trailing_removed > 0
    (loop,) = trimmed.loops()
    assert loop.end == trimmed.frame_count - 1
    assert loop.start == 4000 - info.start_sample


def test_trim_drops_loop_outside_kept_audio(tmp_path):
    path, _wav = looped_wav(tmp_path, loops=((0, 100),))
    wav = read_wav(path)
    trimmed, info = trim_silence(wav, threshold_db=-60.0, snap_window_ms=0.0)
    assert info.start_sample >= 400
    assert trimmed.loops() == []
    assert all(chunk_id != "smpl" for chunk_id, _body in trimmed.extra_chunks)


def test_shift_smpl_keeps_partial_overlap():
    body = smpl_bytes([(0, 900)])
    shifted = shift_smpl_chunk(body, 480, 400)
    assert shifted is not None
    (_header, loops, _data) = parse_smpl(shifted)
    assert [(loop.start, loop.end) for loop in loops] == [(0, 399)]


def test_shift_smpl_without_header_passes_through():
    raw = b"\x00\x01\x02"
    assert shift_smpl_chunk(raw, 10, 100) == raw


def test_crossfade_clamps_loop_end(tmp_path):
    path, _wav = looped_wav(tmp_path, loops=((0, 7999),))
    wav = read_wav(path)
    faded = crossfade_loop(wav, ms=20.0)
    assert faded.frame_count == wav.frame_count - 960
    (loop,) = faded.loops()
    assert loop.end == faded.frame_count - 1


def test_no_smpl_means_no_loops(tmp_path):
    path = str(tmp_path / "plain.wav")
    write_wav(path, Wav(sample_rate=SR, channels=1, bits=16, samples=[0.0] * 1000))
    assert read_wav(path).loops() == []


def test_cli_trim_keeps_smpl_chunk(tmp_path, capsys):
    path, _wav = looped_wav(tmp_path)
    target = str(tmp_path / "trimmed.wav")
    assert main(["trim", path, "--out", target, "--trim-silence", "--json"]) == EXIT_OK
    payload = json.loads(capsys.readouterr().out)["files"][0]
    start = payload["trim"]["start_sample"]
    assert start > 0
    (loop,) = read_wav(target).loops()
    assert loop.start == 1000 - start
    assert payload["after"]["smpl_loops"] == [
        {
            "cue_point_id": 0,
            "type": 0,
            "start": loop.start,
            "end": loop.end,
            "fraction": 0,
            "play_count": 0,
        }
    ]


def test_cli_trim_text_reports_smpl(tmp_path, capsys):
    path, _wav = looped_wav(tmp_path)
    target = str(tmp_path / "trimmed.wav")
    assert main(["trim", path, "--out", target, "--trim-silence"]) == EXIT_OK
    out = capsys.readouterr().out
    assert "smpl" in out
    assert "loop 0" in out
    assert "end inclusive" in out


def test_cli_inspect_reports_loop_points(tmp_path, capsys):
    path, _wav = looped_wav(tmp_path)
    assert main(["inspect", path]) == EXIT_OK
    out = capsys.readouterr().out
    assert "1 loop(s): loop 0 1000..4000" in out
