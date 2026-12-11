"""Self-checks for scripts/evaluate_nemo.py."""

import json
import sys
import tempfile
import types
from pathlib import Path

import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.evaluate_nemo import (
    _infer_lora_config,
    eval_model_by_task,
    load_cached_predictions,
    load_eval_samples,
    preprocess_text,
    run_evaluation,
    run_predictions,
    save_predictions_jsonl,
)
from utils.lora import apply_lora


class FakeModel:
    def __init__(self, prompt_format="canary", tokenizers_dict=None):
        self.calls = []
        self.prompt_format = prompt_format
        if tokenizers_dict is not None:
            self.tokenizer = types.SimpleNamespace(tokenizers_dict=tokenizers_dict)

    def cuda(self):
        return self

    def cpu(self):
        return self

    def to(self, dtype):
        return self

    def transcribe(self, paths, batch_size, **kwargs):
        self.calls.append((paths, batch_size, kwargs))
        return [types.SimpleNamespace(text=f"Prediction {path}!") for path in paths]


# 1. Mixed-task prediction ordering and canary v1 prompt kwargs (both task & taskname, target_lang on ASR)
model_v1 = FakeModel(prompt_format="canary")
predictions = run_predictions(
    model_v1,
    ["first.wav", "second.wav", "third.wav"],
    ["ast", "asr", "ast"],
    batch_size=4,
    source_lang=["en", "azz", "en"],
    target_lang=["es", "azz", "es"],
)
assert predictions == [
    "Prediction first.wav!",
    "Prediction second.wav!",
    "Prediction third.wav!",
]
assert [call[2]["task"] for call in model_v1.calls] == ["asr", "ast"]
assert model_v1.calls[0][2] == {
    "pnc": "no",
    "source_lang": "azz",
    "target_lang": "azz",
    "task": "asr",
    "taskname": "asr",
}
assert model_v1.calls[1][2] == {
    "pnc": "no",
    "source_lang": "en",
    "target_lang": "es",
    "task": "ast",
    "taskname": "ast",
}

# 2. Canary2 (canary-1b-flash) with prompt_lang='es' on multitask manifest (azz ASR + en->es AST)
canary2_tok = {
    "spl_tokens": types.SimpleNamespace(vocab=["<|en|>", "<|es|>"]),
    "en": object(),
    "es": object(),
}
model_v2 = FakeModel(prompt_format="canary2", tokenizers_dict=canary2_tok)
preds_v2 = run_predictions(
    model_v2,
    ["asr.wav", "ast.wav"],
    ["asr", "ast"],
    batch_size=2,
    source_lang=["azz", "en"],
    target_lang=["azz", "es"],
    prompt_lang="es",
)
assert preds_v2 == ["Prediction asr.wav!", "Prediction ast.wav!"]
assert model_v2.calls[0][2] == {
    "pnc": "no",
    "source_lang": "es",
    "target_lang": "es",
}
assert model_v2.calls[1][2] == {
    "pnc": "no",
    "source_lang": "en",
    "target_lang": "es",
}

# 3. Missing --prompt-lang on unsupported language must raise a helpful ValueError
try:
    run_predictions(
        model_v2,
        ["asr.wav"],
        ["asr"],
        batch_size=1,
        source_lang=["azz"],
        target_lang=["azz"],
        prompt_lang=None,
    )
    raise AssertionError(
        "Expected ValueError for unsupported language without prompt_lang"
    )
except ValueError:
    pass

# 4. From-scratch tokenizer with azz + <|en|> in spl_tokens works without --prompt-lang
scratch_tok = {
    "spl_tokens": types.SimpleNamespace(vocab=["<|en|>", "<|azz|>"]),
    "azz": object(),
    "es": object(),
}
model_scratch = FakeModel(prompt_format="canary", tokenizers_dict=scratch_tok)
run_predictions(
    model_scratch,
    ["asr.wav", "ast.wav"],
    ["asr", "ast"],
    batch_size=2,
    source_lang=["azz", "en"],
    target_lang=["azz", "es"],
)
assert model_scratch.calls[0][2]["source_lang"] == "azz"
assert model_scratch.calls[0][2]["target_lang"] == "azz"
assert model_scratch.calls[1][2]["source_lang"] == "en"
assert model_scratch.calls[1][2]["target_lang"] == "es"

# 5. Text normalization (normalized vs case+punct), manifest loading, and JSONL prediction caching
assert preprocess_text("¡Hola,   Mundo!") == "hola mundo"
assert preprocess_text("Ekintsi:n 'te:ch!", pnc=False) == "ekintsi n 'te ch"
assert preprocess_text("  ¡Hola, Mundo!  ", pnc=True) == "¡Hola, Mundo!"

with tempfile.TemporaryDirectory() as tmp:
    tmp_dir = Path(tmp)
    mpath = tmp_dir / "test_manifest.json"
    rows = [
        {
            "audio_filepath": "a.wav",
            "text": "bueno",
            "task": "asr",
            "source_lang": "azz",
            "target_lang": "azz",
            "pnc": "no",
        },
        {
            "audio_filepath": "b.wav",
            "text": "Hola, Mundo!",
            "task": "ast",
            "source_lang": "en",
            "target_lang": "es",
            "pnc": "no",
        },
    ]
    mpath.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    loaded = load_eval_samples(str(mpath))
    assert loaded["tasks"] == ["asr", "ast"]
    assert loaded["source_langs"] == ["azz", "en"]
    assert loaded["target_langs"] == ["azz", "es"]
    assert len(loaded["entries"]) == 2

    jsonl_pred_path = tmp_dir / "preds.json"
    save_predictions_jsonl(
        jsonl_pred_path, ["Bueno!", "hola mundo"], entries=rows, cache_key="model-a"
    )
    jsonl_lines = [
        json.loads(line)
        for line in jsonl_pred_path.read_text(encoding="utf-8").splitlines()
    ]
    assert len(jsonl_lines) == 2
    assert jsonl_lines[0]["audio_filepath"] == "a.wav"
    assert jsonl_lines[0]["pred_text"] == "Bueno!"
    assert load_cached_predictions(jsonl_pred_path, 2) == ["Bueno!", "hola mundo"]

    legacy_pred_path = tmp_dir / "legacy_preds.json"
    legacy_pred_path.write_text(json.dumps(["Bueno!", "hola mundo"]), encoding="utf-8")
    assert load_cached_predictions(legacy_pred_path, 2) == ["Bueno!", "hola mundo"]

    cached_metrics, cached_preds = run_evaluation(
        model=None,
        file_paths=loaded["file_paths"],
        gt_texts=loaded["gt_texts"],
        tasks=loaded["tasks"],
        batch_size=2,
        pred_path=jsonl_pred_path,
        entries=loaded["entries"],
        skip_bertscore=True,
        cache_key="model-a",
    )
    assert cached_preds == ["Bueno!", "hola mundo"]
    assert cached_metrics["asr"]["wer"] == 0.0
    assert cached_metrics["ast"]["wer"] == 0.0

    changed_model = FakeModel()
    _, changed_preds = run_evaluation(
        model=changed_model,
        file_paths=loaded["file_paths"],
        gt_texts=loaded["gt_texts"],
        tasks=loaded["tasks"],
        batch_size=2,
        pred_path=jsonl_pred_path,
        entries=loaded["entries"],
        skip_bertscore=True,
        cache_key="model-b",
    )
    assert changed_model.calls, "A stale cache must be regenerated for another model."
    assert changed_preds != cached_preds

# 6. Metrics calculation (WER, CER, SacreBLEU, chrF2++, scoring mode)
metrics = eval_model_by_task(
    ["hola mundo", "bueno"],
    ["¡Hola, Mundo!", "bueno"],
    ["ast", "asr"],
    skip_bertscore=True,
)
assert metrics["asr"]["wer"] == 0.0 and metrics["asr"]["cer"] == 0.0
assert metrics["ast"]["wer"] == 0.0 and metrics["ast"]["num_samples"] == 1
assert metrics["ast"]["scoring"] == "normalized"

metrics_pnc = eval_model_by_task(
    ["hola mundo"],
    ["¡Hola, Mundo!"],
    ["ast"],
    pnc=True,
    skip_bertscore=True,
)
assert metrics_pnc["ast"]["wer"] > 0.0
assert metrics_pnc["ast"]["scoring"] == "case+punct"


# 7. Slim LoRA preset/rank inference from state_dict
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


dummy = DummyCanary()
apply_lora(dummy, preset="attn-ffn-r16", r=16)
sd = {k: v for k, v in dummy.state_dict().items() if "lora_" in k}
preset, r, alpha = _infer_lora_config(DummyCanary(), sd)
assert preset == "attn-ffn-r16" and r == 16 and alpha == 32.0

print("OK")
