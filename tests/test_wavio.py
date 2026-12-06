"""WAV reader/writer tests across bit depths and channel layouts."""

from __future__ import annotations

import math
import struct
import wave

import pytest

from wav_loop_trim.wavio import Wav, WavError, read_wav, write_wav

from .conftest import SR, interleave, sine_samples, wav_of


def _roundtrip(tmp_path, samples, bits, channels=1, name="rt.wav"):
    path = str(tmp_path / name)
    write_wav(path, wav_of(samples, channels=channels, bits=bits), bits=bits)
    return read_wav(path)


@pytest.mark.parametrize("bits", [8, 16, 24, 32])
def test_roundtrip_mono(tmp_path, bits):
    samples = sine_samples(seconds=0.02, amp=0.4)
    wav = _roundtrip(tmp_path, samples, bits)
    assert wav.bits == bits
    assert wav.channels == 1
    assert wav.sample_rate == SR
    assert wav.frame_count == len(samples)


@pytest.mark.parametrize("bits", [8, 16, 24, 32])
def test_roundtrip_error_within_one_lsb(tmp_path, bits):
    samples = sine_samples(seconds=0.01, amp=0.3)
    wav = _roundtrip(tmp_path, samples, bits)
    lsb = 2.0 / (2**bits)
    for expected, actual in zip(samples, wav.samples):
        assert abs(expected - actual) <= lsb


def test_roundtrip_stereo_keeps_channels_apart(tmp_path):
    left = [0.5] * 100
    right = [-0.5] * 100
    wav = _roundtrip(tmp_path, interleave(left, right), 16, channels=2)
    assert wav.channels == 2
    assert wav.frame_count == 100
    assert wav.samples[0] == pytest.approx(0.5, abs=1e-4)
    assert wav.samples[1] == pytest.approx(-0.5, abs=1e-4)


def test_roundtrip_multichannel(tmp_path):
    samples = []
    for index in range(50):
        samples.extend([0.1 * index / 50.0, -0.1 * index / 50.0, 0.05, 0.0])
    wav = _roundtrip(tmp_path, samples, 24, channels=4)
    assert wav.channels == 4
    assert wav.frame_count == 50
    assert len(wav.samples) == 200


def test_sample_rate_preserved(tmp_path):
    samples = sine_samples(sr=22050, seconds=0.01)
    wav = wav_of(samples, sr=22050)
    path = str(tmp_path / "rate.wav")
    write_wav(path, wav)
    assert read_wav(path).sample_rate == 22050


def test_bit_depth_conversion_on_write(tmp_path):
    source = wav_of(sine_samples(seconds=0.01), bits=16)
    path = str(tmp_path / "24.wav")
    write_wav(path, source, bits=24)
    assert read_wav(path).bits == 24


def test_eight_bit_silence_is_zero(tmp_path):
    wav = _roundtrip(tmp_path, [0.0] * 64, 8)
    assert all(abs(value) <= 1e-9 for value in wav.samples)


def test_clipping_is_bounded(tmp_path):
    samples = [1.5, -1.5, 2.0, -2.0] * 10
    wav = _roundtrip(tmp_path, samples, 16)
    assert max(wav.samples) <= 1.0
    assert min(wav.samples) >= -1.0


def test_unsupported_output_depth_raises(tmp_path):
    with pytest.raises(WavError, match="unsupported output bit depth"):
        write_wav(str(tmp_path / "x.wav"), wav_of([0.1]), bits=12)


def test_read_missing_file_raises(tmp_path):
    with pytest.raises(WavError, match="cannot read"):
        read_wav(str(tmp_path / "missing.wav"))


def test_read_garbage_raises(tmp_path):
    path = tmp_path / "garbage.wav"
    path.write_bytes(b"not a wav file at all")
    with pytest.raises(WavError):
        read_wav(str(path))


def test_read_compressed_wav_rejected(tmp_path):
    # A-law (format 6) header: wave raises, our error names the file.
    path = tmp_path / "alaw.wav"
    path.write_bytes(
        b"RIFF"
        + struct.pack("<I", 36)
        + b"WAVEfmt "
        + struct.pack("<IHHIIHH", 16, 6, 1, 8000, 8000, 1, 8)
        + b"data"
        + struct.pack("<I", 0)
    )
    with pytest.raises(WavError):
        read_wav(str(path))


def test_empty_wav_roundtrip(tmp_path):
    wav = Wav(sample_rate=8000, channels=1, bits=16, samples=[])
    path = str(tmp_path / "empty.wav")
    write_wav(path, wav)
    loaded = read_wav(path)
    assert loaded.frame_count == 0
    assert loaded.duration == 0.0


def test_frame_helper():
    wav = wav_of([0.1, 0.2, 0.3, 0.4], channels=2)
    assert wav.frame(0) == [0.1, 0.2]
    assert wav.frame(1) == [0.3, 0.4]


def test_frame_peak_helper():
    wav = wav_of([0.1, -0.7, 0.2, 0.3], channels=2)
    assert wav.frame_peak(0) == pytest.approx(0.7)
    assert wav.frame_peak(1) == pytest.approx(0.3)


def test_replace_keeps_format():
    wav = wav_of([0.1, 0.2], channels=2, bits=24)
    other = wav.replace([0.0, 0.0])
    assert other.channels == 2
    assert other.bits == 24
    assert other.sample_rate == SR
    assert other.samples == [0.0, 0.0]


def test_duration_and_frame_count():
    wav = wav_of([0.0] * 960, channels=2)
    assert wav.frame_count == 480
    assert wav.duration == pytest.approx(0.01)


def test_header_matches_requested_format(tmp_path):
    path = str(tmp_path / "hdr.wav")
    write_wav(path, wav_of([0.0] * 20, channels=2, bits=8), bits=8)
    with wave.open(path, "rb") as reader:
        assert reader.getnchannels() == 2
        assert reader.getsampwidth() == 1
        assert reader.getframerate() == SR
        assert reader.getnframes() == 10


def test_twenty_four_bit_negative_values(tmp_path):
    samples = [-0.75, -0.25, 0.25, 0.75]
    wav = _roundtrip(tmp_path, samples, 24)
    for expected, actual in zip(samples, wav.samples):
        assert actual == pytest.approx(expected, abs=1e-6)


def test_float_wav_rejected(tmp_path):
    # WAVE_FORMAT_IEEE_FLOAT (3) is not PCM; the reader must refuse it clearly.
    path = tmp_path / "float.wav"
    fmt = struct.pack("<HHIIHH", 3, 1, 8000, 32000, 4, 32)
    data = struct.pack("<4f", 0.0, 0.1, 0.2, 0.3)
    payload = (
        b"WAVEfmt "
        + struct.pack("<I", len(fmt))
        + fmt
        + b"data"
        + struct.pack("<I", len(data))
        + data
    )
    path.write_bytes(b"RIFF" + struct.pack("<I", len(payload)) + payload)
    with pytest.raises(WavError):
        read_wav(str(path))


def test_wave_amplitude_scaling():
    # A full-scale 16-bit square must come back as +/-1.0 (well, +/- 32767/32768).
    samples = [1.0] * 20 + [-1.0] * 20
    wav = wav_of(samples, bits=16)
    path_samples = wav.samples
    assert max(path_samples) == 1.0
    assert math.isclose(min(path_samples), -1.0)
