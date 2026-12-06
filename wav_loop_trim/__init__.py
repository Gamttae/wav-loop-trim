"""wav-loop-trim: inspect and turn WAV files into click-free seamless loops."""

from __future__ import annotations

from .analysis import (
    Analysis,
    amplitude_to_db,
    analyse,
    analyse_file,
    classify_loop_jump,
    db_to_amplitude,
)
from .processing import (
    TrimInfo,
    crossfade_loop,
    dc_offsets,
    find_loop_points,
    remove_dc,
    trim_file,
    trim_silence,
)
from .wavio import FileSource, Wav, WavError, read_wav, write_wav

__version__ = "0.1.3"

__all__ = [
    "Analysis",
    "TrimInfo",
    "Wav",
    "WavError",
    "__version__",
    "amplitude_to_db",
    "FileSource",
    "analyse",
    "analyse_file",
    "classify_loop_jump",
    "crossfade_loop",
    "db_to_amplitude",
    "dc_offsets",
    "find_loop_points",
    "read_wav",
    "remove_dc",
    "trim_file",
    "trim_silence",
    "write_wav",
]
