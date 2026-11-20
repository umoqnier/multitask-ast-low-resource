"""Self-check for scripts/dataset_audio_stats.py (duration parsing).

Run: uv run --extra cpu python tests/test_dataset_audio_stats.py
"""

import struct
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import soundfile as sf
from scripts.dataset_audio_stats import audio_duration, sph_duration

with tempfile.TemporaryDirectory() as tmp:
    tmp = Path(tmp)
    sr = 16000

    wav = tmp / "a.wav"
    sf.write(wav, np.zeros(sr, dtype="float32"), sr)  # exactly 1 s
    assert abs(sf.info(wav).duration - 1.0) < 0.01

    # SPHERE header: 218-byte prefix, then int32 samples, int16 channels, int16 rate.
    sph = tmp / "a.sph"
    sph.write_bytes(
        b"sphinx:24-bit-mu-law" + b"\x00" * 198 + struct.pack("<iHh", 2 * sr, 1, sr)
    )  # 2 s
    assert abs(sph_duration(sph) - 2.0) < 1e-6
    assert abs(audio_duration(sph) - 2.0) < 1e-6
    assert audio_duration(tmp / "missing.wav") is None

print("OK")
