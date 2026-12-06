"""Processing tests: DC removal, silence trim with zero-crossing snap, crossfade, loop points."""

from __future__ import annotations

import pytest

from wav_loop_trim.analysis import analyse, mean_frame_step
from wav_loop_trim.processing import (
    crossfade_loop,
    dc_offsets,
    dominant_channel,
    find_loop_points,
    remove_dc,
    trim_file,
    trim_silence,
)
from wav_loop_trim.wavio import FileSource, Wav, parse_cue, read_wav, write_wav

from .conftest import (
    SR,
    interleave,
    periodic_sine,
    silence_samples,
    sine_samples,
    wav_of,
)

# ------------------------------------------------------------------ DC


def test_remove_dc_zeroes_the_mean():
    wav = wav_of(sine_samples(amp=0.3, offset=0.2, seconds=0.05))
    fixed = remove_dc(wav)
    assert abs(dc_offsets(fixed)[0]) < 1e-12


def test_remove_dc_stereo_per_channel():
    left = sine_samples(amp=0.2, offset=0.1, seconds=0.02)
    right = sine_samples(amp=0.2, offset=-0.05, seconds=0.02)
    fixed = remove_dc(wav_of(interleave(left, right), channels=2))
    assert abs(dc_offsets(fixed)[0]) < 1e-12
    assert abs(dc_offsets(fixed)[1]) < 1e-12


def test_remove_dc_keeps_signal_shape():
    wav = wav_of(sine_samples(amp=0.3, offset=0.2, seconds=0.05))
    before = analyse(wav)
    fixed = remove_dc(wav)
    after = analyse(fixed)
    # the DC part was carrying the extra amplitude and energy
    assert before.peak_dbfs == pytest.approx(-6.02, abs=0.05)
    assert after.peak_dbfs == pytest.approx(-10.46, abs=0.05)
    assert after.rms_dbfs < before.rms_dbfs
    assert after.dc_max_abs < 1e-12


def test_remove_dc_leaves_zero_signal_alone():
    fixed = remove_dc(wav_of([0.0] * 100))
    assert all(value == 0.0 for value in fixed.samples)


def test_dominant_channel_picked_by_energy():
    quiet = [0.01] * 100
    loud = [0.5] * 100
    wav = wav_of(interleave(quiet, loud), channels=2)
    assert dominant_channel(wav) == 1


# ------------------------------------------------------------------ trim


def test_trim_removes_leading_and_trailing_silence():
    samples = silence_samples(1200) + sine_samples(amp=0.5, seconds=0.05) + silence_samples(2400)
    trimmed, info = trim_silence(wav_of(samples))
    assert info.leading_removed >= 1200
    assert info.trailing_removed >= 2390
    assert info.leading_removed == info.start_sample
    assert trimmed.frame_count == info.end_sample - info.start_sample


def test_trim_start_snaps_to_zero_crossing_at_or_before_signal():
    samples = silence_samples(480) + sine_samples(freq=300.0, amp=0.5, seconds=0.05)
    _trimmed, info = trim_silence(wav_of(samples))
    assert info.start_snap <= 0


def test_trim_end_snaps_forward_not_cutting_the_tail():
    samples = sine_samples(freq=300.0, amp=0.5, seconds=0.05) + silence_samples(480)
    _trimmed, info = trim_silence(wav_of(samples))
    assert info.end_snap >= 0


def test_trim_result_starts_near_zero():
    samples = silence_samples(96) + sine_samples(freq=440.0, amp=0.5, seconds=0.05)
    trimmed, _info = trim_silence(wav_of(samples))
    assert abs(trimmed.samples[0]) < 0.05


def test_trim_all_silent_is_flagged_and_untouched():
    wav = wav_of(silence_samples(1000))
    trimmed, info = trim_silence(wav)
    assert info.all_silent is True
    assert trimmed.frame_count == 1000


def test_trim_threshold_changes_result():
    samples = silence_samples(200, 0.005) + sine_samples(amp=0.5, seconds=0.02)
    loose, _ = trim_silence(wav_of(samples), threshold_db=-60.0)
    strict, _ = trim_silence(wav_of(samples), threshold_db=-40.0)
    assert strict.frame_count < loose.frame_count


def test_trim_preserves_format():
    wav = wav_of(sine_samples(amp=0.5, seconds=0.02), channels=1, bits=24)
    trimmed, _ = trim_silence(wav)
    assert trimmed.bits == 24
    assert trimmed.sample_rate == SR


def test_trim_stereo_keeps_frames_aligned():
    left = silence_samples(240) + sine_samples(amp=0.3, seconds=0.02)
    right = silence_samples(240) + sine_samples(amp=0.3, seconds=0.02, phase=0.5)
    trimmed, info = trim_silence(wav_of(interleave(left, right), channels=2))
    assert trimmed.channels == 2
    assert len(trimmed.samples) == (info.end_sample - info.start_sample) * 2


def test_trim_empty_file():
    trimmed, info = trim_silence(wav_of([]))
    assert info.all_silent is True
    assert trimmed.frame_count == 0


# ------------------------------------------------------------------ crossfade


def test_crossfade_shortens_by_the_fade_length():
    wav = wav_of(periodic_sine(freq=440.0, cycles=20), bits=16)
    out = crossfade_loop(wav, ms=10.0)
    expected = wav.frame_count - int(round(SR * 0.010))
    assert out.frame_count == expected


def test_crossfade_removes_the_click():
    samples = sine_samples(freq=441.0, seconds=0.25, amp=0.6)
    wav = wav_of(samples)
    assert analyse(wav).loop_verdict == "CLICK"
    out = crossfade_loop(wav, ms=20.0)
    assert analyse(out).loop_jump < analyse(wav).loop_jump / 10.0


def test_crossfade_continuity_at_the_new_start():
    wav = wav_of(sine_samples(freq=440.0, seconds=0.25, amp=0.6))
    length = int(round(SR * 0.02))
    out = crossfade_loop(wav, ms=20.0)
    assert out.frame_count == wav.frame_count - length
    # The first output frame is the first folded tail frame, so it continues the old end.
    first = out.samples[0]
    tail_start = wav.samples[(wav.frame_count - length)]
    assert first == pytest.approx(tail_start, abs=1e-9)


def test_crossfade_junction_is_smooth():
    wav = wav_of(sine_samples(freq=440.0, seconds=0.25, amp=0.6))
    length = int(round(SR * 0.02))
    out = crossfade_loop(wav, ms=20.0)
    # At the fade end the head takes over: out[L-1] == x[L-1]
    assert out.samples[length - 1] == pytest.approx(wav.samples[length - 1], abs=1e-6)


def test_crossfade_linear_shape():
    wav = wav_of([0.5] * 1000)
    out = crossfade_loop(wav, ms=5.0, shape="linear")
    assert out.frame_count == 1000 - int(round(SR * 0.005))
    assert out.samples[0] == pytest.approx(0.5)


def test_crossfade_too_long_raises():
    with pytest.raises(ValueError, match="does not fit"):
        crossfade_loop(wav_of([0.1] * 100), ms=10.0)


def test_crossfade_too_short_raises():
    with pytest.raises(ValueError, match="at least 2 frames"):
        crossfade_loop(wav_of([0.1] * 10000), ms=0.0)


def test_crossfade_unknown_shape_raises():
    with pytest.raises(ValueError, match="unknown crossfade shape"):
        crossfade_loop(wav_of([0.1] * 10000), ms=5.0, shape="cosine")


def test_crossfade_stereo_channels_independent():
    left = sine_samples(freq=440.0, amp=0.5, seconds=0.2)
    right = sine_samples(freq=220.0, amp=0.3, seconds=0.2)
    out = crossfade_loop(wav_of(interleave(left, right), channels=2), ms=10.0)
    assert out.channels == 2
    left_peak = max(abs(out.samples[index]) for index in range(0, len(out.samples), 2))
    right_peak = max(abs(out.samples[index]) for index in range(1, len(out.samples), 2))
    assert left_peak > right_peak


# ------------------------------------------------------------------ loop points


def test_loop_points_found_for_periodic_signal():
    candidates = find_loop_points(wav_of(periodic_sine(freq=440.0, cycles=20)), top=3)
    assert candidates
    assert all(item["end_sample"] > item["start_sample"] for item in candidates)


def test_loop_points_are_sorted_by_score():
    candidates = find_loop_points(wav_of(periodic_sine(freq=440.0, cycles=20)), top=5)
    scores = [item["score"] for item in candidates]
    assert scores == sorted(scores)


def test_loop_points_length_is_inclusive():
    candidates = find_loop_points(wav_of(periodic_sine(freq=440.0, cycles=20)), top=1)
    item = candidates[0]
    expected = (item["end_sample"] - item["start_sample"] + 1) / SR
    assert item["length_s"] == pytest.approx(expected)


def test_loop_points_respect_top():
    candidates = find_loop_points(wav_of(periodic_sine(freq=440.0, cycles=20)), top=2)
    assert len(candidates) <= 2


def test_loop_points_short_file_is_empty():
    assert find_loop_points(wav_of([0.1, 0.2])) == []


def test_loop_points_prefers_low_jump():
    candidates = find_loop_points(wav_of(periodic_sine(freq=440.0, cycles=20)), top=1)
    assert candidates[0]["jump"] < 0.05


def test_loop_points_report_verdict():
    candidates = find_loop_points(wav_of(periodic_sine(freq=440.0, cycles=20)), top=1)
    assert candidates[0]["verdict"] in ("OK", "WARN", "CLICK")


def test_loop_points_custom_window():
    candidates = find_loop_points(
        wav_of(periodic_sine(freq=440.0, cycles=20)), search_ms=20.0, top=3
    )
    assert all(item["start_sample"] < SR * 0.02 for item in candidates)


def test_loop_points_mean_step_guard():
    # A signal with no movement must not divide by zero.
    candidates = find_loop_points(wav_of([0.0] * 5000), top=2)
    assert candidates
    assert mean_frame_step(wav_of([0.0] * 5000)) == 0.0


# ------------------------------------------------------------------ streaming


def _same_bytes(path_a, path_b):
    with open(path_a, "rb") as first, open(path_b, "rb") as second:
        return first.read() == second.read()


def test_trim_file_matches_the_in_memory_pipeline(tmp_path):
    samples = silence_samples(1200) + sine_samples(amp=0.4, seconds=0.05) + silence_samples(2400)
    source = str(tmp_path / "source.wav")
    write_wav(source, wav_of(samples, bits=16))

    # The in-memory pipeline sees the same quantised samples the streaming one reads.
    wav = read_wav(source)
    expected = remove_dc(wav)
    expected, info = trim_silence(expected, -60.0)
    expected = crossfade_loop(expected, 10.0, "equal-power")
    target_old = str(tmp_path / "old.wav")
    write_wav(target_old, expected)

    target_new = str(tmp_path / "new.wav")
    new_info = trim_file(
        FileSource(source),
        target_new,
        threshold_db=-60.0,
        remove_dc=True,
        crossfade_ms=10.0,
    )
    assert _same_bytes(target_old, target_new)
    assert new_info.as_dict() == info.as_dict()


@pytest.mark.parametrize("bits,is_float", [(16, False), (24, False), (32, True), (64, True)])
def test_trim_file_keeps_the_sample_format(tmp_path, bits, is_float):
    samples = silence_samples(200) + sine_samples(amp=0.3, seconds=0.03) + silence_samples(400)
    wav = Wav(sample_rate=SR, channels=1, bits=bits, samples=samples, is_float=is_float)
    source = str(tmp_path / "source.wav")
    write_wav(source, wav)
    target = str(tmp_path / "out.wav")
    trim_file(FileSource(source), target, trim=True)
    loaded = read_wav(target)
    assert loaded.bits == bits
    assert loaded.is_float is is_float


def test_trim_file_without_trim_copies_every_frame(tmp_path):
    samples = silence_samples(500) + sine_samples(amp=0.2, seconds=0.02) + silence_samples(700)
    wav = wav_of(samples)
    source = str(tmp_path / "source.wav")
    write_wav(source, wav)
    target = str(tmp_path / "out.wav")
    info = trim_file(FileSource(source), target, trim=False)
    assert info.start_sample == 0
    assert info.end_sample == len(samples)
    assert read_wav(target).frame_count == len(samples)


def test_trim_file_keeps_smpl_and_cue_when_streaming(tmp_path):
    from wav_loop_trim.wavio import SampleLoop, build_cue, build_smpl

    samples = silence_samples(480) + sine_samples(amp=0.3, seconds=0.05) + silence_samples(480)
    smpl = build_smpl([0, 0, 0, 60, 0, 0, 0, 0, 0], [SampleLoop(0, 0, 1000, 4000, 0, 0)], b"")
    cue = build_cue([[0, 1000, b"data", 0, 0, 1000]])
    wav = Wav(
        sample_rate=SR,
        channels=1,
        bits=16,
        samples=samples,
        extra_chunks=[("smpl", smpl), ("cue ", cue)],
    )
    source = str(tmp_path / "source.wav")
    write_wav(source, wav)
    target = str(tmp_path / "out.wav")
    info = trim_file(FileSource(source), target, trim=True)
    loaded = read_wav(target)
    assert info.start_sample > 0
    (loop,) = loaded.loops()
    assert loop.start == 1000 - info.start_sample
    cue_points, _tail = parse_cue(
        next(body for chunk_id, body in loaded.extra_chunks if chunk_id == "cue ")
    )
    assert cue_points[0][1] == 1000 - info.start_sample


def test_trim_file_rejects_a_crossfade_that_does_not_fit(tmp_path):
    wav = wav_of(sine_samples(seconds=0.01))
    source = str(tmp_path / "tiny.wav")
    write_wav(source, wav)
    with pytest.raises(ValueError, match="does not fit"):
        trim_file(FileSource(source), str(tmp_path / "o.wav"), crossfade_ms=100.0)


def test_trim_file_rejects_an_unknown_crossfade_shape(tmp_path):
    wav = wav_of(sine_samples(seconds=0.1))
    source = str(tmp_path / "in.wav")
    write_wav(source, wav)
    with pytest.raises(ValueError, match="unknown crossfade shape"):
        trim_file(FileSource(source), str(tmp_path / "o.wav"), crossfade_ms=5.0, shape="cosine")


def test_analyse_file_peak_memory_does_not_follow_file_size(tmp_path):
    import tracemalloc

    from wav_loop_trim.analysis import analyse_file
    from wav_loop_trim.wavio import write_wav_stream

    source = str(tmp_path / "big.wav")
    frames = 80_000

    def blocks():
        block = []
        for index in range(frames):
            block.append(0.01 if index % 2 else -0.01)
            if len(block) >= 4096:
                yield block
                block = []
        if block:
            yield block

    write_wav_stream(
        source,
        sample_rate=SR,
        channels=1,
        bits=16,
        is_float=False,
        extra_chunks=[],
        frames_iter=blocks(),
        total_frames=frames,
    )

    tracemalloc.start()
    analysis = analyse_file(source, chunk_frames=2048)
    _current, stream_peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert analysis.frames == frames

    tracemalloc.start()
    read_wav(source)
    _current, load_peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert stream_peak < load_peak / 2
    assert stream_peak < 8 * 1024 * 1024
