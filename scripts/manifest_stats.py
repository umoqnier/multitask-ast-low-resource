"""Report counts, durations and audio availability for built manifests.

Complements scripts/dataset_audio_stats.py (which inventories raw datasets/):
this reads the manifests that training consumes, the same three checks
scripts/train_nemo_multitask.py runs as a preflight.

Run from the repo root:
    uv run python scripts/manifest_stats.py --language-mode azz --task asr
"""

import json
import os
import sys

import click

SPLITS = [
    ("train", "train_manifest.json"),
    ("val", "val_manifest.json"),
    ("test", "test_manifest.json"),
]


@click.command()
@click.option("--manifests-dir", default="manifests")
@click.option("--language-mode", default="azz")
@click.option("--task", type=click.Choice(["asr", "ast", "multitask"]), default="asr")
def main(manifests_dir, language_mode, task):
    base = os.path.join(manifests_dir, language_mode, task)
    failed = False
    for name, fname in SPLITS:
        path = os.path.join(base, fname)
        if not os.path.exists(path):
            print(f"{name:5s}: MISSING ({path})")
            failed = True
            continue
        n = 0
        dur = 0.0
        missing = 0
        with open(path, encoding="utf-8") as fin:
            for line in fin:
                if not line.strip():
                    continue
                entry = json.loads(line)
                n += 1
                dur += float(entry.get("duration", 0.0))
                if not os.path.exists(entry["audio_filepath"]):
                    missing += 1
        tail = f", {missing} audio MISSING" if missing else ""
        print(f"{name:5s}: {n} utts, {dur:.0f}s / {dur / 3600:.2f} h{tail}")
        failed = failed or missing > 0
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
