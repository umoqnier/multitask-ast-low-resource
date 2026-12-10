"""Self-check for manifest validation in scripts/train_nemo_multitask.py.

Run directly: python tests/test_manifest_norm.py
"""

import json
import sys
import tempfile
import types
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

# The training script only needs click for its CLI; stub it so this check runs
# without the training environment installed.
if "click" not in sys.modules:
    _click = types.ModuleType("click")
    _click.command = lambda *a, **k: lambda f: f
    _click.option = lambda *a, **k: lambda f: f
    _click.Choice = lambda choices: choices
    sys.modules["click"] = _click

from scripts.train_nemo_multitask import (
    check_manifests,
    langs_for_task,
    prompt_tokens_for_task,
)

assert langs_for_task("asr", "nah") == ["nah"]
assert langs_for_task("ast", "nah") == ["es"]
assert langs_for_task("multitask", "nah") == ["nah", "es"]

# |en| is the AST source prompt token: needed in spl_tokens, with no sub-tokenizer.
assert prompt_tokens_for_task("ast", "azz") == ["en"]
assert prompt_tokens_for_task("asr", "azz") == []
assert prompt_tokens_for_task("multitask", "azz") == ["en"]
# a task that already has an `en` sub-tokenizer needs no extra prompt token
assert prompt_tokens_for_task("multitask", "en") == []


def write_manifests(root, rows, lang="azz", task="multitask"):
    base = Path(root) / lang / task
    base.mkdir(parents=True, exist_ok=True)
    body = "\n".join(json.dumps(r) for r in rows)
    for name in ("train_manifest.json", "val_manifest.json", "test_manifest.json"):
        (base / name).write_text(body)
    return base


def expect_exit(root, task, lang="azz"):
    try:
        check_manifests(root, lang, task)
        raise AssertionError(f"expected SystemExit for --task {task}")
    except SystemExit:
        pass


with tempfile.TemporaryDirectory() as tmp:
    audio = Path(tmp) / "a.wav"
    audio.write_bytes(b"RIFF")
    # What build_datasets.py now writes: text plus task and language IDs.
    rows = [
        {
            "text": "tlahtoz",
            "duration": 1.0,
            "task": "asr",
            "source_lang": "azz",
            "target_lang": "azz",
            "audio_filepath": str(audio),
        },
        {
            "text": "hola",
            "duration": 1.0,
            "task": "ast",
            "lang": "azz",
            "source_lang": "en",
            "target_lang": "es",
            "audio_filepath": str(audio),
        },
    ]

    base = write_manifests(tmp, rows)
    original = (base / "train_manifest.json").read_text()
    got_base, counts, durations = check_manifests(tmp, "azz", "multitask")
    assert Path(got_base) == base, "manifests must be read in place, never copied"
    assert counts == {"train": 2, "validation": 2, "test": 2}
    assert durations["train"] == 2.0
    assert (base / "train_manifest.json").read_text() == original

    # A single-task run must reject a manifest built for the other task.
    write_manifests(
        Path(tmp) / "strict",
        [next(r for r in rows if r["task"] == "asr")],
        task="ast",
    )
    expect_exit(Path(tmp) / "strict", "ast")

    # Stale manifests: AST built before the en->es prompt convention (source is
    # the spoken language) contradicts the prompt the trainer will emit.
    stale = dict(rows[1], source_lang="azz", target_lang="es")
    write_manifests(Path(tmp) / "stale", [stale])
    expect_exit(Path(tmp) / "stale", "multitask")

    # Missing audio must fail fast, not starve training.
    write_manifests(Path(tmp) / "noaudio", [dict(rows[0], audio_filepath="/nope.wav")])
    expect_exit(Path(tmp) / "noaudio", "multitask")

    # Zero durations make lhotse drop every cut.
    write_manifests(Path(tmp) / "zerodur", [dict(rows[0], duration=0.0)])
    expect_exit(Path(tmp) / "zerodur", "multitask")

print("OK")
