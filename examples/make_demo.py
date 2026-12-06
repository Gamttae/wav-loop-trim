"""Generate a deliberately awkward demo WAV: DC offset, silence padding, a cut loop seam."""

from __future__ import annotations

import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from wav_loop_trim.wavio import Wav, write_wav  # noqa: E402

SR = 48000
SECONDS = 0.25
FREQ = 440.0


def main(out_path: str = "examples/demo.wav") -> None:
    count = int(SR * SECONDS)
    tone = [0.5 * math.sin(2 * math.pi * FREQ * index / SR) for index in range(count)]
    tone = tone[:-37]  # cut mid-cycle: the seam now jumps
    samples = [0.0] * 4800 + tone  # 100 ms of silence at the start only
    samples = [value + 0.02 for value in samples]  # constant DC offset
    write_wav(out_path, Wav(sample_rate=SR, channels=1, bits=16, samples=samples))
    print("wrote %s (%d frames, %.3f s)" % (out_path, len(samples), len(samples) / SR))


if __name__ == "__main__":
    main(*sys.argv[1:])
