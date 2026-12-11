"""Tests for the training, LoRA, prompt mapping, and deduplication fixes.

Run directly: .venv/bin/python tests/test_training_fixes.py
"""

import json
import math
import sys
import tempfile
import types
from pathlib import Path

import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from utils.lora import (
    SLIM_KEY,
    apply_lora,
    lora_layers,
    patch_checkpoints,
    patch_save_to,
)
from utils.manifest_clean import dedupe_manifests

# 1. Test manifest deduplication (conflicting same-task vs valid multitask reuse)
with tempfile.TemporaryDirectory() as tmp:
    tmp_path = Path(tmp)
    wav_a = tmp_path / "a.wav"
    wav_b = tmp_path / "b.wav"
    wav_c = tmp_path / "c.wav"
    wav_a.write_bytes(b"RIFF-SAME-AUDIO-1")
    wav_b.write_bytes(b"RIFF-SAME-AUDIO-1")  # byte-identical to wav_a
    wav_c.write_bytes(b"RIFF-UNIQUE-AUDIO")

    src = tmp_path / "src" / "azz" / "multitask"
    src.mkdir(parents=True)
    # Conflict on ASR: wav_a and wav_b share bytes but have different ASR texts -> both dropped.
    # Valid AST on wav_a -> kept because task="ast" differs from task="asr".
    # Exact dup of wav_c in val -> dropped from val, kept in train.
    train_rows = [
        {
            "audio_filepath": str(wav_a),
            "duration": 2.0,
            "text": "uno",
            "task": "asr",
            "source_lang": "azz",
            "target_lang": "azz",
        },
        {
            "audio_filepath": str(wav_b),
            "duration": 2.0,
            "text": "dos",
            "task": "asr",
            "source_lang": "azz",
            "target_lang": "azz",
        },
        {
            "audio_filepath": str(wav_a),
            "duration": 2.0,
            "text": "hola",
            "task": "ast",
            "source_lang": "azz",
            "target_lang": "es",
        },
        {
            "audio_filepath": str(wav_c),
            "duration": 3.0,
            "text": "tres",
            "task": "asr",
            "source_lang": "azz",
            "target_lang": "azz",
        },
    ]
    val_rows = [
        {
            "audio_filepath": str(wav_c),
            "duration": 3.0,
            "text": "tres",
            "task": "asr",
            "source_lang": "azz",
            "target_lang": "azz",
        },
    ]
    test_rows = []
    for fname, rows in [
        ("train_manifest.json", train_rows),
        ("val_manifest.json", val_rows),
        ("test_manifest.json", test_rows),
    ]:
        (src / fname).write_text(
            "\n".join(json.dumps(r) for r in rows) + ("\n" if rows else "")
        )

    rep = dedupe_manifests(src, tmp_path / "clean", "azz", "multitask")
    assert rep["cleaned_dir"] is not None
    assert rep["dropped_conflicts"] == 2
    assert rep["dropped_exact_dups"] == 1
    assert rep["counts"] == {"train": 2, "validation": 0, "test": 0}
    assert math.isclose(rep["durations"]["train"], 5.0)

    # Already-clean directory should be a no-op (cleaned_dir=None)
    rep2 = dedupe_manifests(
        Path(rep["cleaned_dir"]) / "azz" / "multitask",
        tmp_path / "clean2",
        "azz",
        "multitask",
    )
    assert rep2["cleaned_dir"] is None

# Real check on repo's manifests/azz/asr if present on disk
azz_asr = Path(__file__).resolve().parents[1] / "manifests" / "azz" / "asr"
if azz_asr.exists():
    with tempfile.TemporaryDirectory() as tmp:
        rep_azz = dedupe_manifests(azz_asr, Path(tmp) / "clean", "azz", "asr")
        assert rep_azz["dropped_conflicts"] > 0, (
            "Expected conflicting duplicate clips in azz/asr"
        )
        assert rep_azz["counts"]["train"] < 4800


# 2. Test LoRA wrapping, zero-init, merging on save_to, and slim checkpoints
class DummyCanary(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Module()
        self.encoder.layers = nn.ModuleList([nn.Module()])
        self.encoder.layers[0].self_attn = nn.Module()
        self.encoder.layers[0].self_attn.linear_q = nn.Linear(8, 8)
        self.encoder.layers[0].feed_forward1 = nn.Module()
        self.encoder.layers[0].feed_forward1.linear1 = nn.Linear(8, 16)
        self.transf_decoder = nn.Module()
        self.transf_decoder._decoder = nn.Module()
        self.transf_decoder._decoder.layers = nn.ModuleList([nn.Module()])
        self.transf_decoder._decoder.layers[0].first_sub_layer = nn.Module()
        self.transf_decoder._decoder.layers[0].first_sub_layer.query_net = nn.Linear(
            8, 8
        )
        self.transf_decoder._decoder.layers[0].third_sub_layer = nn.Module()
        self.transf_decoder._decoder.layers[0].third_sub_layer.dense_in = nn.Linear(
            8, 16
        )
        self.register_buffer("step_buf", torch.tensor(1.0))
        self.saved_sd = None

    def forward(self, x):
        return self.encoder.layers[0].self_attn.linear_q(x)

    def save_to(self, path):
        self.saved_sd = {k: v.clone() for k, v in self.state_dict().items()}

    def on_save_checkpoint(self, checkpoint):
        pass

    def on_load_checkpoint(self, checkpoint):
        pass


m = DummyCanary()
x = torch.randn(2, 8)
out_before = m(x).detach()
info = apply_lora(m, preset="attn-ffn-r16", r=4, alpha=5.5)
m.eval()
assert info["layers"] == 4
assert len(lora_layers(m)) == 4
assert torch.allclose(m(x), out_before), "LoRA B=0 must start identical to base model"

# Mutate lora_B so output changes, verify merge + restore
with torch.no_grad():
    m.encoder.layers[0].self_attn.linear_q.lora_B.weight.fill_(0.25)
out_lora = m(x).detach()
assert not torch.allclose(out_lora, out_before)

patch_save_to(m)
patch_checkpoints(m, lora_config=info)
m.save_to("ignored.nemo")
assert not any("lora_" in k for k in m.saved_sd), (
    "Merged .nemo must not contain lora_* keys"
)
assert len(lora_layers(m)) == 4, "LoRA modules must be restored after merged save_to"

# Verify slim checkpoint drops frozen base weights and restores cleanly
ckpt = {"state_dict": {k: v.clone() for k, v in m.state_dict().items()}}
m.on_save_checkpoint(ckpt)
assert SLIM_KEY in ckpt
assert ckpt[SLIM_KEY]["dropped"] > 0
assert ckpt[SLIM_KEY]["lora_config"] == {
    "preset": "attn-ffn-r16",
    "r": 4,
    "alpha": 5.5,
}
assert not any(k.endswith("linear_q.weight") for k in ckpt["state_dict"])

m.on_load_checkpoint(ckpt)
m.load_state_dict(ckpt["state_dict"], strict=True)
assert torch.allclose(m(x), out_lora)

# 3. Test prompt_lang temporary mapping in MyCanaryPromptedAudioToTextLhotseDataset
from data.dataset import MyCanaryPromptedAudioToTextLhotseDataset

fake_tok = types.SimpleNamespace(
    pad_id=0,
    tokenizers_dict={"spl_tokens": object(), "es": object()},
)
seen_langs = []


def fake_prompt_fn(cut, prompt):
    seen_langs.append(
        (
            cut.custom["source_lang"],
            cut.custom["target_lang"],
            cut.supervisions[0].language,
        )
    )
    return {"context_ids": [1, 2], "answer_ids": [3, 4], "input_ids": [1, 2, 3, 4]}


ds = MyCanaryPromptedAudioToTextLhotseDataset.__new__(
    MyCanaryPromptedAudioToTextLhotseDataset
)
ds.tokenizer = fake_tok
ds.prompt = None
ds.prompt_format_fn = fake_prompt_fn
ds.prompt_lang = "es"
ds.prompt_only_langs = []
ds.supported_langs = {"es"}

cut = types.SimpleNamespace(
    id="c1",
    custom={"source_lang": "azz", "target_lang": "es", "task": "ast"},
    supervisions=[types.SimpleNamespace(language="azz")],
)
ds._format_cut(cut)
assert seen_langs == [("es", "es", "es")], (
    f"Expected mapped prompt langs, got {seen_langs}"
)
assert cut.custom["source_lang"] == "azz" and cut.custom["target_lang"] == "es", (
    "Original cut langs must be restored for MultiTaskMetric"
)

# Without prompt_lang, unsupported language must fail loudly
ds.prompt_lang = None
try:
    ds._format_cut(cut)
    raise AssertionError(
        "Expected ValueError for unsupported language without prompt_lang"
    )
except ValueError:
    pass

# 3b. AST manifests declare Canary's own en->es pair, so with |en| registered as
# a prompt-only language (spl_tokens vocab, no sub-tokenizer) nothing needs
# remapping and the cut keeps its real en->es pair for the metric constraints.
ds.prompt_only_langs = ["en"]
ds.supported_langs = {"es"} | set(ds.prompt_only_langs)
ast_cut = types.SimpleNamespace(
    id="c2",
    custom={"source_lang": "en", "target_lang": "es", "task": "ast"},
    supervisions=[types.SimpleNamespace(language="es")],
)
ds._format_cut(ast_cut)
assert seen_langs[-1] == ("en", "es", "es"), f"got {seen_langs[-1]}"
assert ast_cut.custom["source_lang"] == "en" and ast_cut.custom["target_lang"] == "es"

# 4. Test _restore_best_weights and _build_exp_name in train_nemo_multitask.py
from scripts.train_nemo_multitask import _build_exp_name, _restore_best_weights

assert (
    _build_exp_name(
        None, "azz", "asr", 256, "nvidia/canary-1b-flash", "attn-ffn-r16", False
    )
    == "canary_1b_flash_azz_asr_lora_attn-ffn-r16"
)
assert (
    _build_exp_name(None, "azz", "asr", 256, None, None, False)
    == "fastconformer_aed_azz_asr_bpe256"
)

with tempfile.TemporaryDirectory() as tmp:
    ckpt_path = Path(tmp) / "best.ckpt"
    lin = nn.Linear(4, 2)
    with torch.no_grad():
        lin.weight.fill_(7.0)
        lin.bias.fill_(3.0)
    # Add stub Lightning hooks expected by _restore_best_weights
    lin.on_load_checkpoint = lambda c: None
    torch.save({"state_dict": lin.state_dict()}, ckpt_path)
    with torch.no_grad():
        lin.weight.zero_()
        lin.bias.zero_()
    import logging

    assert _restore_best_weights(lin, str(ckpt_path), logging.getLogger("test"))
    assert torch.all(lin.weight == 7.0) and torch.all(lin.bias == 3.0)

print("OK")
