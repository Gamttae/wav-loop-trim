"""End-to-end CLI tests for wav-loop-trim."""

from __future__ import annotations

import json
import os
import subprocess
import sys

import pytest

from wav_loop_trim.cli import EXIT_ERROR, EXIT_OK, main
from wav_loop_trim.wavio import read_wav

from .conftest import SR, periodic_sine, silence_samples, sine_samples

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _trimmed_wav(wav_factory, name="input.wav"):
    samples = (
        silence_samples(2400)
        + sine_samples(freq=440.0, amp=0.5, seconds=0.2)
        + silence_samples(4800)
    )
    return wav_factory(samples, name=name)


def test_inspect_text(wav_factory, capsys):
    path = wav_factory(periodic_sine(cycles=20), name="inspect.wav")
    assert main(["inspect", path]) == EXIT_OK
    out = capsys.readouterr().out
    assert "inspect.wav" in out
    assert "format" in out
    assert "loop seam" in out
    assert "OK" in out


def test_inspect_default_subcommand(wav_factory, capsys):
    path = wav_factory(periodic_sine(cycles=20), name="bare.wav")
    assert main([path]) == EXIT_OK
    assert "bare.wav" in capsys.readouterr().out


def test_inspect_json(wav_factory, capsys):
    path = wav_factory(periodic_sine(cycles=20), name="json.wav")
    assert main(["inspect", path, "--json"]) == EXIT_OK
    payload = json.loads(capsys.readouterr().out)
    assert payload["files"][0]["path"] == path
    assert payload["files"][0]["sample_rate"] == SR
    assert "loop_verdict" in payload["files"][0]


def test_inspect_directory_batch(wav_factory, tmp_path, capsys):
    wav_factory(periodic_sine(cycles=10), name="a.wav")
    wav_factory(periodic_sine(cycles=12), name="b.wav")
    assert main(["inspect", str(tmp_path)]) == EXIT_OK
    out = capsys.readouterr().out
    assert "a.wav" in out and "b.wav" in out
    assert "2 files:" in out


def test_inspect_missing_file(wav_factory, tmp_path, capsys):
    assert main(["inspect", str(tmp_path / "nope.wav")]) == EXIT_ERROR
    assert "cannot read" in capsys.readouterr().err


def test_inspect_empty_directory(tmp_path, capsys):
    assert main(["inspect", str(tmp_path)]) == EXIT_ERROR
    assert "no .wav files" in capsys.readouterr().err


def test_inspect_threshold_flag(wav_factory, capsys):
    samples = silence_samples(480, 0.001) + sine_samples(amp=0.5, seconds=0.02)
    path = wav_factory(samples, name="thr.wav")
    assert main(["inspect", path, "--json", "--threshold-db", "-20"]) == EXIT_OK
    payload = json.loads(capsys.readouterr().out)
    assert payload["files"][0]["leading_silence_samples"] >= 480


def test_trim_writes_output(wav_factory, tmp_path, capsys):
    source = _trimmed_wav(wav_factory)
    target = str(tmp_path / "out.wav")
    assert main(["trim", source, "--out", target, "--trim-silence", "--remove-dc"]) == EXIT_OK
    assert os.path.exists(target)
    out = capsys.readouterr().out
    assert "out.wav" in out
    assert "removed" in out
    assert read_wav(target).frame_count < read_wav(source).frame_count


def test_trim_default_target_name(wav_factory, capsys):
    source = _trimmed_wav(wav_factory)
    assert main(["trim", source, "--trim-silence"]) == EXIT_OK
    capsys.readouterr()
    assert os.path.exists(os.path.splitext(source)[0] + ".trimmed.wav")


def test_trim_json(wav_factory, tmp_path, capsys):
    source = _trimmed_wav(wav_factory)
    target = str(tmp_path / "out.wav")
    assert main(["trim", source, "--out", target, "--crossfade-ms", "10", "--json"]) == EXIT_OK
    payload = json.loads(capsys.readouterr().out)
    entry = payload["files"][0]
    assert entry["source"] == source
    assert entry["crossfade_ms"] == 10
    assert entry["after"]["frames"] < entry["before"]["frames"]


def test_trim_directory_requires_out(wav_factory, tmp_path, capsys):
    _trimmed_wav(wav_factory, name="a.wav")
    assert main(["trim", str(tmp_path)]) == EXIT_ERROR
    assert "--out DIR is required" in capsys.readouterr().err


def test_trim_directory_batch(wav_factory, tmp_path, capsys):
    _trimmed_wav(wav_factory, name="a.wav")
    _trimmed_wav(wav_factory, name="b.wav")
    out_dir = tmp_path / "out"
    assert main(["trim", str(tmp_path), "--out", str(out_dir), "--trim-silence"]) == EXIT_OK
    assert sorted(os.listdir(out_dir)) == ["a.wav", "b.wav"]


def test_trim_out_bits(wav_factory, tmp_path, capsys):
    source = _trimmed_wav(wav_factory)
    target = str(tmp_path / "out24.wav")
    assert main(["trim", source, "--out", target, "--out-bits", "24"]) == EXIT_OK
    assert read_wav(target).bits == 24


def test_trim_invalid_crossfade(wav_factory, tmp_path, capsys):
    source = wav_factory(sine_samples(seconds=0.01), name="tiny.wav")
    assert (
        main(["trim", source, "--out", str(tmp_path / "o.wav"), "--crossfade-ms", "100"])
        == EXIT_ERROR
    )
    assert "does not fit" in capsys.readouterr().err


def test_loop_points_text(wav_factory, capsys):
    path = wav_factory(periodic_sine(cycles=20), name="points.wav")
    assert main(["loop-points", path, "--top", "3"]) == EXIT_OK
    out = capsys.readouterr().out
    assert "points.wav" in out
    assert "start" in out and "verdict" in out


def test_loop_points_json(wav_factory, capsys):
    path = wav_factory(periodic_sine(cycles=20), name="points.wav")
    assert main(["loop-points", path, "--json"]) == EXIT_OK
    payload = json.loads(capsys.readouterr().out)
    candidates = payload["files"][0]["candidates"]
    assert candidates
    assert "start_sample" in candidates[0]


def test_loop_points_directory(wav_factory, tmp_path, capsys):
    wav_factory(periodic_sine(cycles=10), name="a.wav")
    assert main(["loop-points", str(tmp_path)]) == EXIT_OK
    assert "a.wav" in capsys.readouterr().out


def test_version():
    with pytest.raises(SystemExit) as excinfo:
        main(["--version"])
    assert excinfo.value.code == 0


def test_help_lists_subcommands(capsys):
    with pytest.raises(SystemExit):
        main(["--help"])
    out = capsys.readouterr().out
    assert "inspect" in out and "trim" in out and "loop-points" in out


def test_module_entrypoint_version():
    from wav_loop_trim import __version__

    proc = subprocess.run(
        [sys.executable, "-m", "wav_loop_trim", "--version"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0
    assert "wav-loop-trim %s" % __version__ in proc.stdout


def test_module_entrypoint_inspect(wav_factory):
    path = wav_factory(periodic_sine(cycles=8), name="run.wav")
    proc = subprocess.run(
        [sys.executable, "-m", "wav_loop_trim", "inspect", path],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0
    assert "loop seam" in proc.stdout


def test_trim_without_processing_flags_copies(wav_factory, tmp_path, capsys):
    source = wav_factory(periodic_sine(cycles=8), name="copy.wav")
    target = str(tmp_path / "copy.out.wav")
    assert main(["trim", source, "--out", target]) == EXIT_OK
    assert read_wav(target).frame_count == read_wav(source).frame_count


# ------------------------------------------------------------------ streaming


def test_inspect_streams_a_file_larger_than_one_chunk(wav_factory, capsys):
    samples = silence_samples(1000) + sine_samples(amp=0.4, seconds=1.5) + silence_samples(500)
    path = wav_factory(samples, name="long.wav")
    assert main(["inspect", path, "--json"]) == EXIT_OK
    payload = json.loads(capsys.readouterr().out)["files"][0]
    assert payload["frames"] == len(samples)
    assert payload["leading_silence_samples"] >= 1000


def test_trim_streams_a_file_larger_than_one_chunk(wav_factory, tmp_path, capsys):
    samples = silence_samples(1000) + sine_samples(amp=0.4, seconds=1.5) + silence_samples(500)
    source = wav_factory(samples, name="long.wav")
    target = str(tmp_path / "out.wav")
    assert main(["trim", source, "--out", target, "--trim-silence", "--json"]) == EXIT_OK
    payload = json.loads(capsys.readouterr().out)["files"][0]
    loaded = read_wav(target)
    assert loaded.frame_count == payload["after"]["frames"]
    assert loaded.frame_count < len(samples)


def test_trim_reports_the_written_bit_depth(wav_factory, tmp_path, capsys):
    source = wav_factory(periodic_sine(cycles=8), name="src24.wav", bits=24)
    target = str(tmp_path / "out.wav")
    assert main(["trim", source, "--out", target, "--out-bits", "16"]) == EXIT_OK
    assert read_wav(target).bits == 16
    assert "16-bit PCM" in capsys.readouterr().out
