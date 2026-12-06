"""WAV reader/writer tests across bit depths and channel layouts."""

from __future__ import annotations

import math
import struct
import wave

import pytest

from wav_loop_trim.wavio import (
    FileSource,
    Wav,
    WavError,
    read_header,
    read_wav,
    write_wav,
    write_wav_stream,
)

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


def test_wave_amplitude_scaling():
    # A full-scale 16-bit square must come back as +/-1.0 (well, +/- 32767/32768).
    samples = [1.0] * 20 + [-1.0] * 20
    wav = wav_of(samples, bits=16)
    path_samples = wav.samples
    assert max(path_samples) == 1.0
    assert math.isclose(min(path_samples), -1.0)


# ------------------------------------------------------------------ streaming


def test_read_header_describes_the_file_without_the_body(tmp_path):
    samples = sine_samples(seconds=0.02, amp=0.4)
    path = str(tmp_path / "hdr.wav")
    write_wav(path, wav_of(samples, bits=16))
    header = read_header(path)
    assert header.channels == 1
    assert header.sample_rate == SR
    assert header.bits == 16
    assert header.is_float is False
    assert header.frame_count == len(samples)
    assert header.width == 2
    assert len(header.data_segments) == 1
    assert header.data_bytes == len(samples) * 2


def test_read_header_keeps_extra_chunk_order(tmp_path):
    wav = Wav(
        sample_rate=SR,
        channels=1,
        bits=16,
        samples=[0.0] * 10,
        extra_chunks=[("cue ", b"\x00\x00\x00\x00"), ("LIST", b"INFOxxxx")],
    )
    path = str(tmp_path / "meta.wav")
    write_wav(path, wav)
    header = read_header(path)
    assert [chunk_id for chunk_id, _body in header.extra_chunks] == ["cue ", "LIST"]


def test_file_source_streams_whole_frames_in_chunk_order(tmp_path):
    samples = [index / 1000.0 for index in range(200)]
    path = str(tmp_path / "src.wav")
    write_wav(path, wav_of(samples, bits=16))
    source = FileSource(path)
    chunks = list(source.chunks(chunk_frames=7))
    assert [len(chunk) for chunk in chunks] == [7] * 28 + [4]
    flattened = [value for chunk in chunks for value in chunk]
    assert flattened == pytest.approx(samples, abs=1e-4)


def test_file_source_read_frames_window(tmp_path):
    samples = [index / 100.0 for index in range(50)]
    path = str(tmp_path / "src.wav")
    write_wav(path, wav_of(samples, bits=16))
    source = FileSource(path)
    assert source.read_frames(10, 14) == pytest.approx(samples[10:14], abs=1e-4)
    assert source.read_frames(45, 999) == pytest.approx(samples[45:], abs=1e-4)
    assert source.read_frames(7, 7) == []


def test_file_source_of_a_float_file_matches_read_wav(tmp_path):
    samples = [0.0, 0.25, -0.5, 1.5, -2.0]
    wav = Wav(sample_rate=8000, channels=1, bits=64, samples=samples, is_float=True)
    path = str(tmp_path / "f64.wav")
    write_wav(path, wav)
    source = FileSource(path)
    assert source.is_float is True
    assert source.bits == 64
    assert [v for chunk in source.chunks(chunk_frames=2) for v in chunk] == samples


def test_write_wav_stream_matches_write_wav_bytes(tmp_path):
    samples = sine_samples(seconds=0.01, amp=0.3)
    wav = wav_of(samples, bits=16)
    reference = str(tmp_path / "ref.wav")
    streamed = str(tmp_path / "stream.wav")
    write_wav(reference, wav)

    def blocks():
        for start in range(0, len(samples), 137):
            yield samples[start : start + 137]

    write_wav_stream(
        streamed,
        sample_rate=SR,
        channels=1,
        bits=16,
        is_float=False,
        extra_chunks=[],
        frames_iter=blocks(),
        total_frames=len(samples),
    )
    assert open(reference, "rb").read() == open(streamed, "rb").read()


def test_write_wav_stream_matches_float_writer_and_fact_chunk(tmp_path):
    samples = [0.1, -0.25, 1.5]
    wav = Wav(sample_rate=8000, channels=1, bits=32, samples=samples, is_float=True)
    reference = str(tmp_path / "ref.wav")
    streamed = str(tmp_path / "stream.wav")
    write_wav(reference, wav)
    write_wav_stream(
        streamed,
        sample_rate=8000,
        channels=1,
        bits=32,
        is_float=True,
        extra_chunks=[],
        frames_iter=iter([samples]),
        total_frames=len(samples),
    )
    raw = open(streamed, "rb").read()
    assert b"fact" in raw
    assert raw == open(reference, "rb").read()


def test_write_wav_stream_rejects_a_frame_count_mismatch(tmp_path):
    with pytest.raises(WavError, match="but the header says"):
        write_wav_stream(
            str(tmp_path / "bad.wav"),
            sample_rate=SR,
            channels=1,
            bits=16,
            is_float=False,
            extra_chunks=[],
            frames_iter=iter([[0.0, 1.0]]),
            total_frames=3,
        )


def test_write_wav_stream_converts_float_to_pcm(tmp_path):
    path = str(tmp_path / "out.wav")
    write_wav_stream(
        path,
        sample_rate=SR,
        channels=1,
        bits=32,
        is_float=True,
        extra_chunks=[],
        frames_iter=iter([[0.5, -0.5]]),
        total_frames=2,
        out_bits=16,
    )
    loaded = read_wav(path)
    assert loaded.is_float is False
    assert loaded.bits == 16
    assert loaded.samples == pytest.approx([0.5, -0.5], abs=1e-4)
