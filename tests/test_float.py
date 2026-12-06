"""IEEE float WAV support, 32- and 64-bit (read, write, inspect, trim)."""

from __future__ import annotations

import struct

import pytest

from wav_loop_trim.cli import EXIT_OK, main
from wav_loop_trim.wavio import Wav, WavError, read_wav, write_wav

from .conftest import SR, silence_samples, sine_samples

FLOAT_SAMPLES = [0.0, 0.1, -0.25, 0.9999, -1.0, 0.0001]


def _float_wav(samples=FLOAT_SAMPLES, sr=8000, channels=1, bits=32):
    return Wav(
        sample_rate=sr,
        channels=channels,
        bits=bits,
        samples=list(samples),
        is_float=True,
    )


def _fmt_tag(path):
    raw = open(path, "rb").read()
    position = raw.index(b"fmt ")
    return struct.unpack("<H", raw[position + 8 : position + 10])[0]


def test_read_float_wav_keeps_values(tmp_path):
    path = str(tmp_path / "f.wav")
    write_wav(path, _float_wav())
    loaded = read_wav(path)
    assert loaded.is_float is True
    assert loaded.bits == 32
    assert loaded.samples == pytest.approx(FLOAT_SAMPLES, abs=1e-6)


def test_write_float_wav_uses_format_tag_three(tmp_path):
    path = str(tmp_path / "f.wav")
    write_wav(path, _float_wav())
    assert _fmt_tag(path) == 3


def test_float_wav_has_fact_chunk(tmp_path):
    path = str(tmp_path / "f.wav")
    write_wav(path, _float_wav())
    assert b"fact" in open(path, "rb").read()


def test_float_wav_roundtrip_is_lossless(tmp_path):
    samples = [((index % 200) - 100) / 100.0 for index in range(400)]
    path = str(tmp_path / "f.wav")
    write_wav(path, _float_wav(samples))
    assert read_wav(path).samples == pytest.approx(samples, abs=1e-7)


def test_float_values_outside_unit_range_survive(tmp_path):
    samples = [1.5, -2.25, 0.5]
    path = str(tmp_path / "f.wav")
    write_wav(path, _float_wav(samples))
    assert read_wav(path).samples == pytest.approx(samples, abs=1e-6)


def test_float_to_pcm_on_request(tmp_path):
    path = str(tmp_path / "f.wav")
    write_wav(path, _float_wav([0.5, -0.5], sr=SR), bits=16)
    loaded = read_wav(path)
    assert loaded.is_float is False
    assert loaded.bits == 16
    assert loaded.samples == pytest.approx([0.5, -0.5], abs=1e-4)


def test_read_hand_written_64_bit_float(tmp_path):
    path = tmp_path / "f64.wav"
    fmt = struct.pack("<HHIIHH", 3, 1, 8000, 64000, 8, 64)
    data = struct.pack("<2d", 0.0, 0.5)
    payload = b"WAVEfmt " + struct.pack("<I", len(fmt)) + fmt
    payload += b"data" + struct.pack("<I", len(data)) + data
    path.write_bytes(b"RIFF" + struct.pack("<I", len(payload)) + payload)
    loaded = read_wav(str(path))
    assert loaded.is_float is True
    assert loaded.bits == 64
    assert loaded.samples == pytest.approx([0.0, 0.5])


def test_64_bit_float_roundtrip(tmp_path):
    samples = [0.0, 0.1, -0.25, 1.0000000001, -1.0, 1e-12]
    path = str(tmp_path / "f64.wav")
    write_wav(path, _float_wav(samples, bits=64))
    loaded = read_wav(path)
    assert loaded.bits == 64
    assert loaded.is_float is True
    assert loaded.samples == pytest.approx(samples, abs=0)


def test_64_bit_float_keeps_double_bytes(tmp_path):
    path = str(tmp_path / "f64.wav")
    write_wav(path, _float_wav([0.1, 0.2], bits=64))
    raw = open(path, "rb").read()
    position = raw.index(b"data") + 8
    assert len(raw) - position == 16
    assert struct.unpack("<2d", raw[position:]) == pytest.approx([0.1, 0.2], abs=0)


def test_64_bit_float_inspect(tmp_path, capsys):
    path = str(tmp_path / "f64.wav")
    write_wav(path, _float_wav([0.0] * 100, sr=SR, bits=64))
    assert main(["inspect", path]) == EXIT_OK
    assert "64-bit float" in capsys.readouterr().out


def test_64_bit_float_trim_stays_64_bit(tmp_path):
    samples = silence_samples(100) + sine_samples(seconds=0.05, sr=8000) + silence_samples(100)
    source = str(tmp_path / "in.wav")
    target = str(tmp_path / "out.wav")
    write_wav(source, _float_wav(samples, sr=8000, bits=64))
    assert main(["trim", source, "--out", target, "--trim-silence"]) == EXIT_OK
    loaded = read_wav(target)
    assert loaded.is_float is True
    assert loaded.bits == 64
    assert loaded.frame_count < len(samples)


def test_odd_float_width_rejected(tmp_path):
    path = tmp_path / "f16.wav"
    fmt = struct.pack("<HHIIHH", 3, 1, 8000, 16000, 2, 16)
    data = struct.pack("<2H", 0, 0)
    payload = b"WAVEfmt " + struct.pack("<I", len(fmt)) + fmt
    payload += b"data" + struct.pack("<I", len(data)) + data
    path.write_bytes(b"RIFF" + struct.pack("<I", len(payload)) + payload)
    with pytest.raises(WavError, match="16-bit IEEE float"):
        read_wav(str(path))


def test_inspect_reports_float(tmp_path, capsys):
    path = str(tmp_path / "f.wav")
    write_wav(path, _float_wav([0.0] * 100, sr=SR))
    assert main(["inspect", path]) == EXIT_OK
    out = capsys.readouterr().out
    assert "32-bit float" in out


def test_trim_preserves_float_format(tmp_path, capsys):
    samples = silence_samples(100) + sine_samples(seconds=0.05, sr=8000) + silence_samples(100)
    source = str(tmp_path / "in.wav")
    target = str(tmp_path / "out.wav")
    write_wav(source, _float_wav(samples, sr=8000))
    assert main(["trim", source, "--out", target, "--trim-silence"]) == EXIT_OK
    loaded = read_wav(target)
    assert loaded.is_float is True
    assert loaded.frame_count < len(samples)
    assert "32-bit float" in capsys.readouterr().out


def test_trim_float_to_pcm_with_out_bits(tmp_path):
    source = str(tmp_path / "in.wav")
    target = str(tmp_path / "out.wav")
    write_wav(source, _float_wav([0.25, -0.25, 0.1, 0.2], sr=8000))
    assert main(["trim", source, "--out", target, "--out-bits", "16"]) == EXIT_OK
    loaded = read_wav(target)
    assert loaded.is_float is False
    assert loaded.bits == 16
