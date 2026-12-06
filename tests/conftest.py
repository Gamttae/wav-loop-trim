"""Shared synthetic-WAV helpers for the wav-loop-trim test suite."""

from __future__ import annotations

import math

import pytest

from wav_loop_trim.wavio import Wav, write_wav

SR = 48000


def sine_samples(freq=440.0, seconds=0.25, sr=SR, amp=0.5, offset=0.0, phase=0.0):
    count = int(round(sr * seconds))
    return [
        amp * math.sin(2 * math.pi * freq * index / sr + phase) + offset for index in range(count)
    ]


def square_samples(freq=220.0, seconds=0.25, sr=SR, amp=0.5, offset=0.0):
    count = int(round(sr * seconds))
    return [
        (amp if math.sin(2 * math.pi * freq * index / sr) >= 0 else -amp) + offset
        for index in range(count)
    ]


def silence_samples(count, level=0.0):
    return [level] * count


def interleave(left, right):
    out = []
    for a, b in zip(left, right):
        out.append(a)
        out.append(b)
    return out


def wav_of(samples, sr=SR, channels=1, bits=16):
    return Wav(sample_rate=sr, channels=channels, bits=bits, samples=list(samples))


def periodic_sine(freq=440.0, cycles=44, sr=SR, amp=0.5):
    """A sine whose length is an exact whole number of periods (seamless by construction)."""
    period = sr / freq
    count = int(round(period * cycles))
    return [amp * math.sin(2 * math.pi * index / period) for index in range(count)]


@pytest.fixture
def wav_factory(tmp_path):
    def _make(samples, name="fixture.wav", sr=SR, channels=1, bits=16):
        path = tmp_path / name
        write_wav(str(path), wav_of(samples, sr=sr, channels=channels, bits=bits), bits=bits)
        return str(path)

    return _make


@pytest.fixture
def tmp_wav_path(tmp_path):
    return str(tmp_path / "out.wav")
