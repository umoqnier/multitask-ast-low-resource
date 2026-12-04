"""Manifest audio deduplication and conflict filtering.

Detects byte-identical audio files across train/val/test splits whose
transcripts disagree for the same task (e.g. off-by-one ELAN annotations)
and drops all conflicting entries, as well as cross-split exact duplicates.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

SPLIT_FILES = (
    ("train", "train_manifest.json"),
    ("validation", "val_manifest.json"),
    ("test", "test_manifest.json"),
)


def file_sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def dedupe_manifests(
    src_base: str | Path,
    dst_base: str | Path,
    language_mode: str,
    task: str,
) -> dict:
    """Inspect manifests under ``src_base`` and write cleaned copies if needed.

    Conflicting items are grouped by ``(audio_sha256, entry_task)`` so that
    multitask runs can keep legitimate ASR + AST pairs sharing the same audio
    while still dropping same-task audio collisions with differing text.

    If zero conflicting or duplicate entries exist, nothing is written and
    ``cleaned_dir`` is ``None``.
    """
    src_base = Path(src_base)
    hash_cache: dict[str, str] = {}
    entries_by_split: dict[str, list[tuple[dict, str]]] = {}
    texts_by_key: dict[tuple[str, str], set[str]] = {}

    total_in = 0
    for split, fname in SPLIT_FILES:
        src = src_base / fname
        rows: list[tuple[dict, str]] = []
        with open(src, encoding="utf-8") as fin:
            for line in fin:
                if not line.strip():
                    continue
                entry = json.loads(line)
                audio = os.path.abspath(entry["audio_filepath"])
                h = hash_cache.get(audio)
                if h is None:
                    h = hash_cache[audio] = file_sha256(audio)
                t = entry.get("task", task)
                key = (h, t)
                texts_by_key.setdefault(key, set()).add(
                    (entry.get("text") or "").strip()
                )
                rows.append((entry, h))
                total_in += 1
        entries_by_split[split] = rows

    conflicting_keys = {k for k, vals in texts_by_key.items() if len(vals) > 1}

    seen_exact: set[tuple[str, str, str]] = set()
    kept_by_split: dict[str, list[dict]] = {}
    dropped_conflicts = 0
    dropped_exact_dups = 0
    counts: dict[str, int] = {}
    durations: dict[str, float] = {}

    for split, _ in SPLIT_FILES:
        kept: list[dict] = []
        dur = 0.0
        for entry, h in entries_by_split[split]:
            t = entry.get("task", task)
            text_norm = (entry.get("text") or "").strip()
            if (h, t) in conflicting_keys:
                dropped_conflicts += 1
                continue
            exact_key = (h, t, text_norm)
            if exact_key in seen_exact:
                dropped_exact_dups += 1
                continue
            seen_exact.add(exact_key)
            kept.append(entry)
            dur += float(entry.get("duration", 0.0))
        kept_by_split[split] = kept
        counts[split] = len(kept)
        durations[split] = dur

    if dropped_conflicts == 0 and dropped_exact_dups == 0:
        return {
            "cleaned_dir": None,
            "total_in": total_in,
            "total_out": total_in,
            "conflicting_audio_keys": 0,
            "dropped_conflicts": 0,
            "dropped_exact_dups": 0,
            "counts": counts,
            "durations": durations,
        }

    out_dir = Path(dst_base) / language_mode / task
    out_dir.mkdir(parents=True, exist_ok=True)
    for split, fname in SPLIT_FILES:
        out_path = out_dir / fname
        with open(out_path, "w", encoding="utf-8") as fout:
            for entry in kept_by_split[split]:
                fout.write(json.dumps(entry, ensure_ascii=False) + "\n")

    return {
        "cleaned_dir": str(dst_base),
        "total_in": total_in,
        "total_out": sum(counts.values()),
        "conflicting_audio_keys": len(conflicting_keys),
        "dropped_conflicts": dropped_conflicts,
        "dropped_exact_dups": dropped_exact_dups,
        "counts": counts,
        "durations": durations,
    }
