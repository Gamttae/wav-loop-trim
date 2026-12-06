"""Measurement tests: levels, DC, silence, seam grading."""

from __future__ import annotations

import math

import pytest

from wav_loop_trim.analysis import (
    amplitude_to_db,
    analyse,
    analyse_file,
    classify_loop_jump,
    db_to_amplitude,
    mean_frame_step,
)
from wav_loop_trim.wavio import Wav, read_wav, write_wav

from .conftest import (
    SR,
    interleave,
    periodic_sine,
    silence_samples,
    sine_samples,
    square_samples,
    wav_of,
)


def test_zero_db_is_full_scale():
    assert amplitude_to_db(1.0) == pytest.approx(0.0)


def test_half_amplitude_is_minus_six_db():
    assert amplitude_to_db(0.5) == pytest.approx(-6.0206, abs=1e-3)


def test_zero_amplitude_is_minus_infinity():
    assert amplitude_to_db(0.0) == float("-inf")


def test_db_to_amplitude_roundtrip():
    assert db_to_amplitude(-6.0206) == pytest.approx(0.5, abs=1e-4)


def test_db_to_amplitude_zero_db():
    assert db_to_amplitude(0.0) == pytest.approx(1.0)


def test_peak_of_half_scale_sine():
    analysis = analyse(wav_of(sine_samples(amp=0.5, seconds=0.05)))
    assert analysis.peak_dbfs == pytest.approx(-6.02, abs=0.05)


def test_rms_of_sine_is_peak_minus_three_db():
    analysis = analyse(wav_of(sine_samples(amp=0.5, seconds=0.05)))
    assert analysis.rms_dbfs == pytest.approx(analysis.peak_dbfs - 3.01, abs=0.15)


def test_dc_offset_detected():
    analysis = analyse(wav_of(sine_samples(amp=0.3, offset=0.1, seconds=0.05)))
    assert analysis.dc_offset[0] == pytest.approx(0.1, abs=0.005)
    assert analysis.dc_max_abs == pytest.approx(0.1, abs=0.005)
    assert any("DC offset" in warning for warning in analysis.warnings)


def test_dc_offset_per_channel():
    left = sine_samples(amp=0.2, offset=0.05, seconds=0.02)
    right = sine_samples(amp=0.2, offset=-0.05, seconds=0.02)
    analysis = analyse(wav_of(interleave(left, right), channels=2))
    assert analysis.dc_offset[0] == pytest.approx(0.05, abs=0.01)
    assert analysis.dc_offset[1] == pytest.approx(-0.05, abs=0.01)


def test_no_dc_warning_for_clean_sine():
    analysis = analyse(wav_of(sine_samples(amp=0.5, seconds=0.05)))
    assert not any("DC offset" in warning for warning in analysis.warnings)


def test_leading_silence_counted():
    samples = silence_samples(480) + sine_samples(amp=0.5, seconds=0.01)
    analysis = analyse(wav_of(samples))
    # the sine starts at sin(0) == 0, so the first signal sample also counts as silence
    assert analysis.leading_silence_samples >= 480
    assert analysis.leading_silence_ms >= 10.0


def test_trailing_silence_counted():
    samples = sine_samples(amp=0.5, seconds=0.01) + silence_samples(960)
    analysis = analyse(wav_of(samples))
    assert analysis.trailing_silence_samples >= 960
    assert analysis.trailing_silence_ms == pytest.approx(20.0)


def test_silence_threshold_is_respected():
    # quiet padding just above the -60 dBFS floor, detected once the threshold is raised
    samples = silence_samples(100, 0.005) + sine_samples(amp=0.5, seconds=0.01)
    default = analyse(wav_of(samples), threshold_db=-60.0)
    raised = analyse(wav_of(samples), threshold_db=-30.0)
    assert default.leading_silence_samples == 0
    assert raised.leading_silence_samples >= 100


def test_all_silent_file_is_flagged():
    analysis = analyse(wav_of(silence_samples(1000)))
    assert analysis.silent is True
    assert analysis.leading_silence_samples == 1000
    assert analysis.peak_dbfs == float("-inf")
    assert any("entirely below" in warning for warning in analysis.warnings)


def test_seamless_periodic_sine_is_ok():
    analysis = analyse(wav_of(periodic_sine(freq=440.0, cycles=20)))
    assert analysis.loop_jump < 0.03
    assert analysis.step_ratio < 2.0
    assert analysis.loop_verdict == "OK"


def test_cut_sine_is_a_click():
    # 441 Hz over 0.25 s is 110.25 cycles, so the file ends mid-cycle
    samples = sine_samples(freq=441.0, seconds=0.25, amp=0.6)
    analysis = analyse(wav_of(samples))
    assert analysis.loop_verdict == "CLICK"


def test_square_wave_seam_is_a_click():
    analysis = analyse(wav_of(square_samples(freq=220.0, seconds=0.05)))
    assert analysis.loop_verdict in ("WARN", "CLICK")


def test_classify_thresholds():
    assert classify_loop_jump(0.5, 1.0) == "OK"
    assert classify_loop_jump(0.5, 3.0) == "WARN"
    assert classify_loop_jump(0.5, 9.0) == "CLICK"


def test_classify_inaudible_floor():
    assert classify_loop_jump(1e-5, 100.0) == "OK"


def test_step_ratio_matches_manual_calculation():
    samples = [0.0, 0.1, 0.2, 0.3]
    assert mean_frame_step(wav_of(samples)) == pytest.approx(0.1)


def test_step_ratio_of_constant_is_zero():
    assert mean_frame_step(wav_of([0.3] * 10)) == 0.0


def test_analysis_reports_format():
    analysis = analyse(wav_of(sine_samples(seconds=0.01), bits=24))
    assert analysis.bits == 24
    assert analysis.channels == 1
    assert analysis.sample_rate == SR
    assert analysis.frames == 480


def test_analysis_dict_has_expected_keys():
    payload = analyse(wav_of(periodic_sine(cycles=4))).as_dict()
    for key in (
        "peak_dbfs",
        "rms_dbfs",
        "dc_offset",
        "leading_silence_ms",
        "trailing_silence_ms",
        "loop_jump",
        "loop_verdict",
        "step_ratio",
    ):
        assert key in payload


def test_short_file_has_no_jump():
    analysis = analyse(wav_of([0.2]))
    assert analysis.loop_jump == 0.0
    assert analysis.loop_verdict == "OK"


def test_peak_of_24bit_full_scale():
    analysis = analyse(wav_of([-1.0, 1.0] * 10, bits=24))
    assert math.isclose(analysis.peak_dbfs, 0.0, abs_tol=1e-6)


def test_midpoint_centers_ignores_partial_cycles():
    wav = wav_of(sine_samples(amp=0.5, offset=0.1, seconds=0.01))
    from wav_loop_trim.analysis import midpoint_centers

    assert midpoint_centers(wav)[0] == pytest.approx(0.1, abs=0.01)


def test_dc_offset_padding_still_counts_as_silence():
    from wav_loop_trim.analysis import midpoint_centers

    samples = [0.02] * 480 + [value + 0.02 for value in sine_samples(amp=0.5, seconds=0.01)]
    wav = wav_of(samples)
    assert midpoint_centers(wav)[0] == pytest.approx(0.02, abs=0.01)
    assert analyse(wav).leading_silence_samples >= 480


def test_midpoint_centers_stereo():
    from wav_loop_trim.analysis import midpoint_centers

    left = sine_samples(amp=0.2, offset=0.05, seconds=0.01)
    right = sine_samples(amp=0.2, offset=-0.05, seconds=0.01)
    centers = midpoint_centers(wav_of(interleave(left, right), channels=2))
    assert centers[0] == pytest.approx(0.05, abs=0.01)
    assert centers[1] == pytest.approx(-0.05, abs=0.01)


# ------------------------------------------------------------------ streaming


def _fields(analysis):
    data = analysis.as_dict()
    return data


def test_analyse_file_matches_in_memory_for_pcm(wav_factory):
    samples = (
        silence_samples(300) + sine_samples(amp=0.4, seconds=0.05) + silence_samples(700, 0.01)
    )
    path = wav_factory(samples, name="pcm16.wav")
    assert _fields(analyse_file(path)) == _fields(analyse(read_wav(path)))


def test_analyse_file_matches_in_memory_for_float(wav_factory):
    samples = silence_samples(200) + sine_samples(amp=0.3, seconds=0.04, sr=8000)
    path = wav_factory(samples, name="f32.wav", sr=8000, bits=32)
    # rewrite as float to exercise the float decoder in the stream path
    write_wav(path, Wav(sample_rate=8000, channels=1, bits=32, samples=samples, is_float=True))
    assert _fields(analyse_file(path)) == _fields(analyse(read_wav(path)))


def test_analyse_file_matches_in_memory_for_stereo_24_bit(wav_factory):
    left = silence_samples(120) + sine_samples(amp=0.3, seconds=0.03)
    right = silence_samples(120) + sine_samples(amp=0.2, seconds=0.03, phase=0.4)
    samples = interleave(left, right)
    path = wav_factory(samples, name="st24.wav", channels=2, bits=24)
    assert _fields(analyse_file(path)) == _fields(analyse(read_wav(path)))


@pytest.mark.parametrize("chunk_frames", [1, 3, 7, 128, 100000])
def test_analyse_file_is_independent_of_chunk_size(wav_factory, chunk_frames):
    samples = silence_samples(64) + sine_samples(amp=0.5, seconds=0.01) + silence_samples(37)
    path = wav_factory(samples, name="chunk.wav")
    expected = _fields(analyse(read_wav(path)))
    assert _fields(analyse_file(path, chunk_frames=chunk_frames)) == expected


def test_analyse_file_handles_an_empty_file(wav_factory):
    path = wav_factory([], name="empty.wav")
    result = analyse_file(path)
    assert result.frames == 0
    assert result.silent is False
    assert result.peak_dbfs == float("-inf")


def test_analyse_file_reports_a_missing_file():
    from wav_loop_trim.wavio import WavError

    with pytest.raises(WavError, match="cannot read"):
        analyse_file("/nonexistent/nope.wav")
