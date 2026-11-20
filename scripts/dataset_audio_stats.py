"""Report the downloaded audio under datasets/: files, size, and hours per dataset.

Run from the repo root: uv run --extra cpu python scripts/dataset_audio_stats.py
"""

import struct
import sys
from pathlib import Path

import soundfile as sf
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1] / "datasets"

# soundfile reads these; .sph needs its own header parse (see sph_duration)
AUDIO_EXTS = {".wav", ".flac", ".mp3", ".ogg", ".sph"}


def sph_duration(path: Path) -> float:
    """Seconds from a SPHERE header: 218-byte prefix, then int32 samples,
    int16 channels, int16 rate (all little-endian)."""
    with open(path, "rb") as f:
        f.seek(218)
        n_samples, _channels, rate = struct.unpack("<iHh", f.read(8))
    return n_samples / rate


def audio_duration(path: Path) -> float | None:
    """Duration in seconds, or None if the file header can't be read."""
    try:
        return sph_duration(path) if path.suffix == ".sph" else sf.info(path).duration
    except Exception:
        return None


def main():
    if not ROOT.is_dir():
        sys.exit(f"datasets dir not found: {ROOT}")

    files = [
        p for p in ROOT.rglob("*") if p.is_file() and p.suffix.lower() in AUDIO_EXTS
    ]
    stats: dict[str, list] = {}  # dataset -> [files, bytes, seconds, unreadable]
    for path in tqdm(files, desc="Scanning audio", unit="file"):
        s = stats.setdefault(path.relative_to(ROOT).parts[0], [0, 0, 0.0, 0])
        s[0] += 1
        s[1] += path.stat().st_size
        dur = audio_duration(path)
        if dur is None:
            s[3] += 1
        else:
            s[2] += dur

    def row(name, s):
        n, nbytes, secs, bad = s
        extra = f"  ({bad} unreadable)" if bad else ""
        return f"{name:<12} {n:>8} files  {nbytes / 2**30:>7.2f} GB  {secs / 3600:>7.2f} h{extra}"

    print(f"Downloaded audio under {ROOT}\n")
    for name in sorted(stats):
        print(row(name, stats[name]))
    total = [sum(s[i] for s in stats.values()) for i in range(4)]
    print("-" * 62)
    print(row("TOTAL", total))


if __name__ == "__main__":
    main()
