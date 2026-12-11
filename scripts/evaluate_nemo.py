"""Evaluate a Canary ASR/AST/multitask model (.nemo, .ckpt, or HuggingFace ID).

Supports:
- Pretrained Canary models (e.g. ``nvidia/canary-1b-flash``, ``nvidia/canary-180m-flash``)
- Fine-tuned ``.nemo`` archives (full fine-tuning, frozen-encoder, merged LoRA, or from-scratch)
- Lightning ``.ckpt`` checkpoints (full fine-tuning, from-scratch, or slim LoRA via ``utils/lora.py``)
- Single-task ASR, single-task AST, and mixed multitask manifests with ``--prompt-lang`` mapping

Example:
    uv run python scripts/evaluate_nemo.py \\
        --model models/canary_1b_flash_azz_asr_lora_attn-ffn-r16/azz_asr_best.nemo \\
        --manifest manifests/azz/asr/test_manifest.json \\
        --prompt-lang es \\
        --output-json results/azz_asr.json
"""

import hashlib
import json
import os
import random
import re
import sys
import unicodedata
from collections import Counter
from pathlib import Path

import click

# Allow running as `python scripts/evaluate_nemo.py` from the repo root.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

# Set before importing torch: evaluation checkpoints may contain full objects.
os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")

import sacrebleu
import torch
from bert_score import score as bert_score_fn
from nemo.collections.asr.metrics.wer import word_error_rate
from nemo.collections.asr.models import EncDecMultiTaskModel
from nemo.collections.asr.parts.utils.manifest_utils import read_manifest
from omegaconf import OmegaConf, open_dict
from rich.console import Console
from rich.markup import escape
from rich.table import Table

from utils.configs import AST_SOURCE_LANG, AST_TARGET_LANG, CANARY_FLASH_MODEL_ID
from utils.lora import LORA_PRESETS, SLIM_KEY, apply_lora, patch_checkpoints


def preprocess_text(text: str, pnc: bool = False) -> str:
    """Normalize text for scoring unless ``pnc=True`` (preserve case & punctuation)."""
    cleaned = (text or "").strip()
    if pnc:
        return cleaned
    normalized = unicodedata.normalize("NFC", cleaned.lower())
    normalized = re.sub(r"[^\w\s']", " ", normalized)
    return " ".join(normalized.split())


def load_eval_samples(manifest_path: str, max_samples: int | None = None) -> dict:
    """Load entries, audio paths, references, tasks, and prompt metadata from a manifest."""
    data = read_manifest(manifest_path)
    if max_samples is not None:
        data = data[:max_samples]

    file_paths: list[str] = []
    gt_texts: list[str] = []
    tasks: list[str] = []
    source_langs: list[str | None] = []
    target_langs: list[str | None] = []
    pncs: list[str] = []

    for item in data:
        task = item.get("task") or "ast"
        file_paths.append(item["audio_filepath"])
        gt_texts.append(item["text"])
        tasks.append(task)
        source_langs.append(item.get("source_lang"))
        target_langs.append(item.get("target_lang"))
        pncs.append(str(item.get("pnc", "no")))

    return {
        "entries": data,
        "file_paths": file_paths,
        "gt_texts": gt_texts,
        "tasks": tasks,
        "source_langs": source_langs,
        "target_langs": target_langs,
        "pncs": pncs,
    }


def get_eval_data(manifest_path: str, max_samples: int | None = None):
    """Load audio paths, reference texts, and task labels from a manifest."""
    samples = load_eval_samples(manifest_path, max_samples=max_samples)
    return samples["file_paths"], samples["gt_texts"], samples["tasks"]


def get_supported_langs(model) -> set[str] | None:
    """Return promptable language codes known to ``model.tokenizer``, or ``None``."""
    tokenizer = getattr(model, "tokenizer", None)
    if tokenizer is None:
        return None

    tok_dict = getattr(tokenizer, "tokenizers_dict", None)
    if isinstance(tok_dict, dict):
        langs = {k for k in tok_dict if k != "spl_tokens"}
        spl = tok_dict.get("spl_tokens")
        spl_vocab = set(getattr(spl, "vocab", None) or ())
        if f"<|{AST_SOURCE_LANG}|>" in spl_vocab:
            langs.add(AST_SOURCE_LANG)
        return langs

    langs_attr = getattr(tokenizer, "langs", None)
    if langs_attr:
        return {lang for lang in langs_attr if lang != "spl_tokens"}
    return None


def map_prompt_lang(
    lang: str, supported_langs: set[str] | None, prompt_lang: str | None
) -> str:
    """Map an unsupported language code to ``prompt_lang`` (matching training)."""
    if supported_langs is None or lang in supported_langs:
        return lang
    if prompt_lang is not None:
        if prompt_lang not in supported_langs:
            raise ValueError(
                f"--prompt-lang {prompt_lang!r} is not in model tokenizer languages "
                f"{sorted(supported_langs)}."
            )
        return prompt_lang
    raise ValueError(
        f"Language {lang!r} is not in model tokenizer languages {sorted(supported_langs)}. "
        "Pass --prompt-lang (e.g. --prompt-lang es) when evaluating a pretrained Canary model."
    )


def _resolve_sample_langs(
    tasks: list[str],
    source_langs: list[str] | str | None,
    target_langs: list[str] | str | None,
    supported_langs: set[str] | None,
    prompt_lang: str | None,
    override_source_lang: str | None = None,
    override_target_lang: str | None = None,
) -> tuple[list[str], list[str]]:
    """Resolve and validate effective (source_lang, target_lang) per sample."""
    n = len(tasks)
    if isinstance(source_langs, str):
        raw_sources: list[str | None] = [source_langs] * n
    elif source_langs is None:
        raw_sources = [None] * n
    else:
        raw_sources = list(source_langs)

    if isinstance(target_langs, str):
        raw_targets: list[str | None] = [target_langs] * n
    elif target_langs is None:
        raw_targets = [None] * n
    else:
        raw_targets = list(target_langs)

    if len(raw_sources) != n or len(raw_targets) != n:
        raise ValueError(
            "Tasks, source_langs, and target_langs must have equal lengths."
        )

    resolved_src: list[str] = []
    resolved_tgt: list[str] = []
    for task, raw_src, raw_tgt in zip(tasks, raw_sources, raw_targets):
        if override_source_lang is not None:
            src = override_source_lang
        elif raw_src is not None:
            src = raw_src
        elif task == "ast":
            src = AST_SOURCE_LANG
        else:
            src = prompt_lang or AST_SOURCE_LANG

        if override_target_lang is not None:
            tgt = override_target_lang
        elif task == "asr" and override_source_lang is not None:
            tgt = override_source_lang
        elif raw_tgt is not None:
            tgt = raw_tgt
        elif task == "ast":
            tgt = AST_TARGET_LANG
        else:
            tgt = src

        resolved_src.append(map_prompt_lang(src, supported_langs, prompt_lang))
        resolved_tgt.append(map_prompt_lang(tgt, supported_langs, prompt_lang))

    return resolved_src, resolved_tgt


def run_predictions(
    model,
    file_paths: list[str],
    tasks: list[str],
    batch_size: int,
    source_lang: str | list[str] | None = None,
    target_lang: str | list[str] | None = None,
    prompt_lang: str | None = None,
    pnc: str | list[str] = "no",
    override_source_lang: str | None = None,
    override_target_lang: str | None = None,
) -> list[str]:
    """Run each (task, source_lang, target_lang, pnc) group and return raw predictions."""
    n = len(file_paths)
    if n != len(tasks):
        raise ValueError("Audio paths and task labels must have the same length.")

    pnc_list = [pnc] * n if isinstance(pnc, str) else list(pnc)
    if len(pnc_list) != n:
        raise ValueError("Audio paths and pnc flags must have the same length.")

    supported_langs = get_supported_langs(model)
    resolved_src, resolved_tgt = _resolve_sample_langs(
        tasks=tasks,
        source_langs=source_lang,
        target_langs=target_lang,
        supported_langs=supported_langs,
        prompt_lang=prompt_lang,
        override_source_lang=override_source_lang,
        override_target_lang=override_target_lang,
    )

    if torch.cuda.is_available():
        model = model.cuda()
        model = model.to(torch.bfloat16)

    prompt_format = getattr(model, "prompt_format", "canary")
    predictions: list[str | None] = [None] * n
    groups: dict[tuple[str, str, str, str], list[int]] = {}
    for i, key in enumerate(zip(tasks, resolved_src, resolved_tgt, pnc_list)):
        groups.setdefault(key, []).append(i)

    for (task, src, tgt, pnc_val), indices in sorted(groups.items()):
        kwargs = {
            "pnc": pnc_val,
            "source_lang": src,
            "target_lang": tgt,
        }
        if prompt_format != "canary2":
            # NeMo's _may_be_make_dict_and_fix_paths reads `taskname` while
            # CanaryPromptFormatter checks `task`/`taskname`; pass both.
            kwargs["task"] = task
            kwargs["taskname"] = task

        task_predictions = model.transcribe(
            [file_paths[i] for i in indices], batch_size=batch_size, **kwargs
        )
        if len(task_predictions) != len(indices):
            raise ValueError(
                f"Model returned {len(task_predictions)} predictions for "
                f"{len(indices)} {task!r} samples."
            )
        for i, prediction in zip(indices, task_predictions):
            text = prediction.text if hasattr(prediction, "text") else str(prediction)
            predictions[i] = text.strip()

    if torch.cuda.is_available() and hasattr(model, "cpu"):
        model.cpu()
        torch.cuda.empty_cache()

    return [p if p is not None else "" for p in predictions]


def _cfg_uses_nemo_artifacts(cfg) -> bool:
    """Return True if a checkpoint config references embedded ``nemo:...`` artifacts."""
    if cfg is None:
        return False
    langs = OmegaConf.select(cfg, "tokenizer.langs", default=None)
    if not langs:
        return False
    for lang_cfg in langs.values():
        for key in ("model_path", "vocab_path", "spe_tokenizer_vocab"):
            val = (
                lang_cfg.get(key)
                if isinstance(lang_cfg, dict)
                else getattr(lang_cfg, key, None)
            )
            if isinstance(val, str) and val.startswith("nemo:"):
                return True
    return False


def _infer_lora_config(model, state_dict: dict) -> tuple[str, int, float]:
    """Infer LoRA preset, rank, and alpha from a slim LoRA checkpoint state_dict."""
    lora_a_keys = [k for k in state_dict if k.endswith(".lora_A.weight")]
    if not lora_a_keys:
        raise ValueError("Slim LoRA checkpoint contains no lora_A.weight parameters.")

    target_names = {k[: -len(".lora_A.weight")] for k in lora_a_keys}
    inferred_r = int(state_dict[lora_a_keys[0]].shape[0])

    matched_presets: list[str] = []
    for preset_name, cfg in LORA_PRESETS.items():
        patterns = [re.compile(pat) for pat in cfg["targets"]]
        preset_targets = {
            mod_name
            for mod_name, mod in model.named_modules()
            if isinstance(mod, torch.nn.Linear)
            and any(pat.search(mod_name) for pat in patterns)
        }
        if preset_targets == target_names:
            matched_presets.append(preset_name)

    if not matched_presets:
        raise ValueError(
            "Could not match checkpoint LoRA layers to any preset in LORA_PRESETS; "
            "pass --lora-preset explicitly."
        )

    chosen = next(
        (name for name in matched_presets if LORA_PRESETS[name]["r"] == inferred_r),
        matched_presets[0],
    )
    inferred_alpha = float(2 * inferred_r)
    return chosen, inferred_r, inferred_alpha


def _prediction_cache_key(
    model_ref: str,
    base_model: str,
    manifest_path: str,
    prompt_lang: str | None,
    source_lang: str | None,
    target_lang: str | None,
    beam_size: int | None,
    pnc: bool,
    lora_preset: str | None,
    lora_r: int | None,
    lora_alpha: float | None,
) -> str:
    def model_identity(ref: str) -> dict:
        identity = {"ref": ref}
        path = Path(ref)
        if path.is_file():
            stat = path.stat()
            identity.update(size=stat.st_size, mtime_ns=stat.st_mtime_ns)
        return identity

    payload = {
        "model": model_identity(model_ref),
        "base_model": model_identity(base_model),
        "manifest_sha256": hashlib.sha256(Path(manifest_path).read_bytes()).hexdigest(),
        "prompt_lang": prompt_lang,
        "source_lang": source_lang,
        "target_lang": target_lang,
        "beam_size": beam_size,
        "pnc": pnc,
        "lora_preset": lora_preset,
        "lora_r": lora_r,
        "lora_alpha": lora_alpha,
    }
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True).encode("utf-8")
    ).hexdigest()


def _prediction_cache_metadata_path(pred_path: str | Path) -> Path:
    return Path(f"{pred_path}.meta.json")


def _prediction_cache_matches(
    pred_path: str | Path, expected_count: int, cache_key: str
) -> bool:
    path = Path(pred_path)
    metadata_path = _prediction_cache_metadata_path(path)
    if not path.is_file() or not metadata_path.is_file():
        return False
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    return metadata == {"cache_key": cache_key, "count": expected_count}


def _load_base_model(model_ref: str) -> EncDecMultiTaskModel:
    """Load a HuggingFace Canary ID or a local ``.nemo`` archive on CPU."""
    path = Path(model_ref)
    if path.exists():
        return EncDecMultiTaskModel.restore_from(str(path), map_location="cpu")
    return EncDecMultiTaskModel.from_pretrained(model_ref, map_location="cpu")


def load_model(
    model_ref: str | None,
    base_model: str = CANARY_FLASH_MODEL_ID,
    lora_preset: str | None = None,
    lora_r: int | None = None,
    lora_alpha: float | None = None,
    beam_size: int | None = None,
) -> tuple[EncDecMultiTaskModel, dict]:
    """Load a Canary model from HF ID, ``.nemo`` archive, or ``.ckpt`` checkpoint."""
    target = model_ref or base_model
    path = Path(target)
    if not path.exists() and (
        target.endswith((".nemo", ".ckpt")) or target.startswith(("/", "./", "../"))
    ):
        raise click.ClickException(f"Model file not found: {target}")

    if path.is_file() and path.suffix == ".ckpt":
        click.echo(f"Loading Lightning checkpoint from: {path}...")
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        if SLIM_KEY in ckpt:
            click.echo(
                f"Detected slim LoRA checkpoint; loading base model: {base_model}..."
            )
            model = _load_base_model(base_model)
            inferred_preset, inferred_r, inferred_alpha = _infer_lora_config(
                model, ckpt["state_dict"]
            )
            saved_lora = ckpt[SLIM_KEY].get("lora_config", {})
            eff_preset = lora_preset or saved_lora.get("preset") or inferred_preset
            eff_r = (
                lora_r
                if lora_r is not None
                else saved_lora.get("r", inferred_r)
            )
            eff_alpha = (
                lora_alpha
                if lora_alpha is not None
                else (
                    saved_lora["alpha"]
                    if saved_lora.get("r") == eff_r and "alpha" in saved_lora
                    else (float(2 * eff_r) if lora_r is not None else inferred_alpha)
                )
            )
            rep = apply_lora(
                model,
                preset=eff_preset,
                r=eff_r,
                alpha=eff_alpha,
                dropout=0.0,
            )
            patch_checkpoints(model)
            model.on_load_checkpoint(ckpt)
            missing, unexpected = model.load_state_dict(ckpt["state_dict"], strict=True)
            if missing or unexpected:
                raise RuntimeError(
                    f"LoRA checkpoint mismatch for {path}: "
                    f"missing={missing[:5]}, unexpected={unexpected[:5]}"
                )
            info = {
                "model_type": "ckpt_lora",
                "model_path": str(path),
                "base_model": base_model,
                "lora": {
                    "preset": rep["preset"],
                    "r": rep["r"],
                    "alpha": rep["alpha"],
                    "layers": rep["layers"],
                },
            }
        else:
            ckpt_cfg = ckpt.get("hyper_parameters", {}).get("cfg")
            if _cfg_uses_nemo_artifacts(ckpt_cfg):
                click.echo(
                    f"Detected fine-tuned checkpoint; loading base model: {base_model}..."
                )
                model = _load_base_model(base_model)
                model.on_load_checkpoint(ckpt)
                missing, unexpected = model.load_state_dict(
                    ckpt["state_dict"], strict=True
                )
                if missing or unexpected:
                    raise RuntimeError(
                        f"Checkpoint mismatch for {path}: "
                        f"missing={missing[:5]}, unexpected={unexpected[:5]}"
                    )
                info = {
                    "model_type": "ckpt_full",
                    "model_path": str(path),
                    "base_model": base_model,
                }
            else:
                model = EncDecMultiTaskModel.load_from_checkpoint(
                    str(path), map_location="cpu"
                )
                info = {"model_type": "ckpt_scratch", "model_path": str(path)}
    elif path.exists():
        click.echo(f"Restoring .nemo model from: {path}...")
        model = EncDecMultiTaskModel.restore_from(str(path), map_location="cpu")
        info = {"model_type": "nemo", "model_path": str(path)}
    else:
        click.echo(f"Loading pretrained model: {target}...")
        model = EncDecMultiTaskModel.from_pretrained(target, map_location="cpu")
        info = {"model_type": "pretrained", "model_path": target}

    model.eval()

    if beam_size is not None:
        decoding_cfg = OmegaConf.create(
            OmegaConf.to_container(model.cfg.decoding, resolve=True)
        )
        with open_dict(decoding_cfg):
            decoding_cfg.beam.beam_size = beam_size
        model.change_decoding_strategy(decoding_cfg)
        info["beam_size"] = beam_size

    return model, info


def calculate_bertscore(
    predictions: list[str],
    gt_texts: list[str],
    model_type: str = "xlm-roberta-large",
    device: str | None = None,
    batch_size: int = 32,
) -> dict:
    """Calculate BERTScore, skipping empty prediction/reference pairs."""
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    pairs = [
        (pred, ref)
        for pred, ref in zip(predictions, gt_texts)
        if pred.strip() and ref.strip()
    ]
    n_skipped = len(predictions) - len(pairs)
    if n_skipped:
        click.echo(
            f"Warning: BERTScore skipped {n_skipped} empty prediction/reference(s)."
        )

    nan = float("nan")
    if not pairs:
        return {
            "bertscore_precision": nan,
            "bertscore_recall": nan,
            "bertscore_f1": nan,
            "bertscore_skipped_empty": n_skipped,
        }

    precision, recall, f1 = bert_score_fn(
        cands=[pred for pred, _ in pairs],
        refs=[ref for _, ref in pairs],
        model_type=model_type,
        device=device,
        batch_size=batch_size,
        verbose=False,
    )
    return {
        "bertscore_precision": precision.mean().item(),
        "bertscore_recall": recall.mean().item(),
        "bertscore_f1": f1.mean().item(),
        "bertscore_skipped_empty": n_skipped,
    }


def eval_model(
    predictions: list[str],
    gt_texts: list[str],
    pnc: bool = False,
    skip_bertscore: bool = False,
) -> dict:
    """Calculate WER, CER, SacreBLEU, chrF2++, and optionally BERTScore."""
    preds = [preprocess_text(p, pnc=pnc) for p in predictions]
    refs = [preprocess_text(r, pnc=pnc) for r in gt_texts]
    wer = word_error_rate(preds, refs)
    cer = word_error_rate(preds, refs, use_cer=True)
    bleu = sacrebleu.corpus_bleu(preds, [refs], tokenize="13a").score
    chrf2pp = sacrebleu.corpus_chrf(
        preds, [refs], char_order=6, word_order=2, beta=2
    ).score
    metrics = {
        "wer": wer,
        "cer": cer,
        "bleu": bleu,
        "chrf2++": chrf2pp,
        "scoring": "case+punct" if pnc else "normalized",
    }
    if not skip_bertscore:
        metrics.update(calculate_bertscore(preds, refs))
    return metrics


def eval_model_by_task(
    predictions: list[str],
    gt_texts: list[str],
    tasks: list[str],
    pnc: bool = False,
    skip_bertscore: bool = False,
) -> dict:
    """Calculate metrics per task, including each task's sample count."""
    if not (len(predictions) == len(gt_texts) == len(tasks)):
        raise ValueError(
            "Predictions, references, and task labels must have equal lengths."
        )

    results = {}
    for task in sorted(set(tasks)):
        indices = [i for i, current_task in enumerate(tasks) if current_task == task]
        results[task] = {
            **eval_model(
                [predictions[i] for i in indices],
                [gt_texts[i] for i in indices],
                pnc=pnc,
                skip_bertscore=skip_bertscore,
            ),
            "num_samples": len(indices),
        }
    return results


def load_cached_predictions(pred_path: str | Path, expected_count: int) -> list[str]:
    """Load cached predictions from JSONL (``pred_text``) or legacy JSON list."""
    raw = Path(pred_path).read_text(encoding="utf-8").strip()
    if raw.startswith("["):
        data = json.loads(raw)
        if not isinstance(data, list):
            raise ValueError(
                f"Cached predictions must be a list; got {type(data).__name__}."
            )
        predictions = [
            item["pred_text"] if isinstance(item, dict) else str(item) for item in data
        ]
    else:
        predictions = []
        for line in raw.splitlines():
            if not line.strip():
                continue
            item = json.loads(line)
            if isinstance(item, dict):
                if "pred_text" not in item:
                    raise ValueError(
                        f"JSONL row missing 'pred_text' key in {pred_path}."
                    )
                predictions.append(str(item["pred_text"]))
            else:
                predictions.append(str(item))

    if len(predictions) != expected_count:
        raise ValueError(
            f"Cached predictions must contain {expected_count} items; got {len(predictions)}."
        )
    return predictions


def save_predictions_jsonl(
    pred_path: str | Path,
    predictions: list[str],
    entries: list[dict] | None = None,
    file_paths: list[str] | None = None,
    gt_texts: list[str] | None = None,
    tasks: list[str] | None = None,
    cache_key: str | None = None,
) -> Path:
    """Save predictions as JSONL manifest records with ``pred_text`` preserved."""
    path = Path(pred_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if entries is None:
        entries = [
            {"audio_filepath": fp, "text": gt, "task": task}
            for fp, gt, task in zip(file_paths or [], gt_texts or [], tasks or [])
        ]
    with open(path, "w", encoding="utf-8") as f:
        for entry, pred in zip(entries, predictions):
            f.write(json.dumps({**entry, "pred_text": pred}, ensure_ascii=False) + "\n")
    if cache_key is not None:
        _prediction_cache_metadata_path(path).write_text(
            json.dumps({"cache_key": cache_key, "count": len(predictions)}) + "\n",
            encoding="utf-8",
        )
    return path


def run_evaluation(
    model,
    file_paths,
    gt_texts,
    tasks,
    batch_size,
    pred_path=None,
    entries=None,
    source_langs=None,
    target_langs=None,
    pncs="no",
    prompt_lang=None,
    override_source_lang=None,
    override_target_lang=None,
    score_pnc=False,
    skip_bertscore=False,
    cache_key=None,
):
    """Run or reuse predictions and calculate metrics per task."""
    if pred_path and cache_key is None:
        raise ValueError("A cache key is required when using a predictions path.")
    if pred_path and _prediction_cache_matches(pred_path, len(gt_texts), cache_key):
        click.echo(f"Reusing cached transcriptions from: {pred_path}")
        predictions = load_cached_predictions(pred_path, len(gt_texts))
    else:
        if pred_path and Path(pred_path).exists():
            click.echo(f"Ignoring stale prediction cache: {pred_path}")
        effective_pncs = "yes" if score_pnc else pncs
        predictions = run_predictions(
            model,
            file_paths,
            tasks,
            batch_size,
            source_lang=source_langs,
            target_lang=target_langs,
            prompt_lang=prompt_lang,
            pnc=effective_pncs,
            override_source_lang=override_source_lang,
            override_target_lang=override_target_lang,
        )
        if pred_path:
            saved = save_predictions_jsonl(
                pred_path,
                predictions,
                entries=entries,
                file_paths=file_paths,
                gt_texts=gt_texts,
                tasks=tasks,
                cache_key=cache_key,
            )
            click.echo(f"Transcriptions saved to: {saved}")

    return (
        eval_model_by_task(
            predictions, gt_texts, tasks, pnc=score_pnc, skip_bertscore=skip_bertscore
        ),
        predictions,
    )


def save_results_json(
    results: dict, output_path: str | Path, config: dict | None = None
):
    """Save per-task metrics and run configuration to JSON."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"metrics_by_task": results, "config": config or {}}
    output_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return output_path


def print_results_table(
    manifest: str,
    model_rows: list[tuple[str, str, dict]],
) -> None:
    """Render evaluation metrics in a Rich table."""
    has_bert = any(
        "bertscore_f1" in metrics
        for _, _, results in model_rows
        for metrics in results.values()
    )
    console = Console(highlight=False, soft_wrap=True)
    table = Table(
        title=f"eval · {escape(Path(manifest).name)}",
        title_justify="left",
        header_style="bold",
        border_style="dim",
    )
    columns = [
        ("label", "left"),
        ("model", "left"),
        ("task", "left"),
        ("utts", "right"),
        ("WER", "right"),
        ("CER", "right"),
        ("BLEU", "right"),
        ("chrF2++", "right"),
    ]
    if has_bert:
        columns.append(("BERTScore F1", "right"))
    columns.append(("scoring", "left"))
    for name, justify in columns:
        table.add_column(name, justify=justify, no_wrap=(name != "model"))

    for label, model_name, results in model_rows:
        display_name = Path(model_name).name if Path(model_name).exists() else model_name
        for task, m in results.items():
            row = [
                escape(label),
                escape(display_name),
                escape(task),
                str(m["num_samples"]),
                f"{m['wer']:.2%}",
                f"{m['cer']:.2%}",
                f"{m['bleu']:.2f}",
                f"{m['chrf2++']:.2f}",
            ]
            if has_bert:
                row.append(f"{m['bertscore_f1']:.4f}" if "bertscore_f1" in m else "-")
            row.append(escape(str(m.get("scoring", "normalized"))))
            table.add_row(*row)

    console.print(table)


@click.command()
@click.option(
    "--manifest",
    required=True,
    type=click.Path(exists=True),
    help="Path to the JSON manifest for evaluation.",
)
@click.option(
    "--model",
    "--model-path",
    "--checkpoint",
    "model_path",
    type=str,
    default=None,
    help="Path to a fine-tuned .nemo/.ckpt file or HuggingFace model ID. Omit to evaluate --base-model.",
)
@click.option(
    "--base-model",
    default=CANARY_FLASH_MODEL_ID,
    show_default=True,
    help="Pretrained HuggingFace model ID or .nemo path (used for --baseline or .ckpt loading).",
)
@click.option(
    "--prompt-lang",
    default=None,
    help="Fallback Canary prompt language for languages absent from the model tokenizer (e.g. 'es' for azz).",
)
@click.option(
    "--source-lang",
    default=None,
    help="Override manifest source_lang for all samples.",
)
@click.option(
    "--target-lang",
    default=None,
    help="Override manifest target_lang for all samples.",
)
@click.option(
    "--lora-preset",
    type=click.Choice(sorted(LORA_PRESETS)),
    default=None,
    help="Optional LoRA preset override when loading a slim LoRA .ckpt.",
)
@click.option(
    "--lora-r", type=int, default=None, help="Override LoRA rank for slim .ckpt."
)
@click.option(
    "--lora-alpha", type=float, default=None, help="Override LoRA alpha for slim .ckpt."
)
@click.option(
    "--beam-size",
    type=int,
    default=None,
    help="Optional beam size override for decoding (e.g. 4; defaults to model config).",
)
@click.option(
    "--pnc/--no-pnc",
    default=False,
    show_default=True,
    help="Evaluate with punctuation & capitalization preserved (default scores normalized text).",
)
@click.option("--batch-size", default=16, type=int, help="Reduce this if you hit OOM.")
@click.option(
    "--max-samples",
    default=None,
    type=int,
    help="Maximum samples for a quick evaluation.",
)
@click.option(
    "--print-examples", default=5, type=int, help="Number of random examples to print."
)
@click.option(
    "--output-json",
    type=click.Path(),
    default=None,
    help="Optional metrics output path.",
)
@click.option(
    "--baseline",
    is_flag=True,
    default=False,
    help="Also evaluate --base-model and save baseline metrics separately.",
)
@click.option(
    "--predictions-path",
    type=click.Path(),
    default=None,
    help="Read/write cached JSONL transcriptions; defaults beside --output-json.",
)
@click.option(
    "--skip-bertscore",
    is_flag=True,
    default=False,
    help="Skip BERTScore calculation (useful offline or on CPU).",
)
def main(
    manifest,
    model_path,
    base_model,
    prompt_lang,
    source_lang,
    target_lang,
    lora_preset,
    lora_r,
    lora_alpha,
    beam_size,
    pnc,
    batch_size,
    max_samples,
    print_examples,
    output_json,
    baseline,
    predictions_path,
    skip_bertscore,
):
    """Evaluate a Canary ASR/AST/multitask model (.nemo, .ckpt, or HF model ID)."""
    click.echo(f"Loading evaluation data from: {manifest}...")
    samples = load_eval_samples(manifest, max_samples=max_samples)
    entries = samples["entries"]
    file_paths = samples["file_paths"]
    gt_texts = samples["gt_texts"]
    tasks = samples["tasks"]
    source_langs = samples["source_langs"]
    target_langs = samples["target_langs"]
    pncs = samples["pncs"]

    task_counts = Counter(tasks)
    click.echo(
        "Tasks in manifest: "
        + ", ".join(f"{task} ({count})" for task, count in sorted(task_counts.items()))
    )

    if predictions_path:
        eval_pred_path = Path(predictions_path)
    elif output_json:
        output_path = Path(output_json)
        eval_pred_path = output_path.with_name(
            f"{output_path.stem}_predictions{output_path.suffix}"
        )
    else:
        eval_pred_path = None
    baseline_pred_path = (
        eval_pred_path.with_name(
            f"{eval_pred_path.stem}_baseline{eval_pred_path.suffix}"
        )
        if baseline and eval_pred_path
        else None
    )

    baseline_metrics = baseline_preds = baseline_info = None
    baseline_cache_key = _prediction_cache_key(
        base_model,
        base_model,
        manifest,
        prompt_lang,
        source_lang,
        target_lang,
        beam_size,
        pnc,
        None,
        None,
        None,
    )
    eval_cache_key = _prediction_cache_key(
        model_path or base_model,
        base_model,
        manifest,
        prompt_lang,
        source_lang,
        target_lang,
        beam_size,
        pnc,
        lora_preset,
        lora_r,
        lora_alpha,
    )
    if baseline:
        click.echo("\n--- Phase 1: Baseline Evaluation (Base Model) ---")
        if baseline_pred_path and _prediction_cache_matches(
            baseline_pred_path, len(gt_texts), baseline_cache_key
        ):
            base_loaded = None
            baseline_info = {"model_type": "cached", "model_path": base_model}
        else:
            base_loaded, baseline_info = load_model(
                base_model, base_model=base_model, beam_size=beam_size
            )
        baseline_metrics, baseline_preds = run_evaluation(
            base_loaded,
            file_paths,
            gt_texts,
            tasks,
            batch_size,
            pred_path=baseline_pred_path,
            entries=entries,
            source_langs=source_langs,
            target_langs=target_langs,
            pncs=pncs,
            prompt_lang=prompt_lang,
            override_source_lang=source_lang,
            override_target_lang=target_lang,
            score_pnc=pnc,
            skip_bertscore=skip_bertscore,
            cache_key=baseline_cache_key,
        )
        del base_loaded
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if baseline and not model_path:
        eval_metrics, eval_preds, eval_info = (
            baseline_metrics,
            baseline_preds,
            baseline_info,
        )
        click.echo("No --model provided; reusing baseline evaluation.")
    else:
        click.echo("\n--- Phase 2: Main Evaluation ---")
        if eval_pred_path and _prediction_cache_matches(
            eval_pred_path, len(gt_texts), eval_cache_key
        ):
            eval_loaded = None
            eval_info = {"model_type": "cached", "model_path": model_path or base_model}
        else:
            eval_loaded, eval_info = load_model(
                model_path,
                base_model=base_model,
                lora_preset=lora_preset,
                lora_r=lora_r,
                lora_alpha=lora_alpha,
                beam_size=beam_size,
            )
        eval_metrics, eval_preds = run_evaluation(
            eval_loaded,
            file_paths,
            gt_texts,
            tasks,
            batch_size,
            pred_path=eval_pred_path,
            entries=entries,
            source_langs=source_langs,
            target_langs=target_langs,
            pncs=pncs,
            prompt_lang=prompt_lang,
            override_source_lang=source_lang,
            override_target_lang=target_lang,
            score_pnc=pnc,
            skip_bertscore=skip_bertscore,
            cache_key=eval_cache_key,
        )
        del eval_loaded
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    click.echo("Main evaluation metrics calculated.")

    if output_json:
        output_path = Path(output_json)
        common_config = {
            "base_model": base_model,
            "manifest": manifest,
            "batch_size": batch_size,
            "max_samples": max_samples,
            "prompt_lang": prompt_lang,
            "source_lang": source_lang,
            "target_lang": target_lang,
            "beam_size": beam_size,
            "pnc": pnc,
            "scoring": "case+punct" if pnc else "normalized",
        }
        if baseline:
            baseline_file = output_path.with_name(
                f"{output_path.stem}_baseline{output_path.suffix}"
            )
            save_results_json(
                baseline_metrics,
                baseline_file,
                config={
                    **common_config,
                    **(baseline_info or {}),
                    "model_path": None,
                    "baseline": True,
                    "num_samples": len(baseline_preds),
                },
            )
            click.echo(f"Baseline results saved to: {baseline_file}")

            finetuned_file = output_path.with_name(
                f"{output_path.stem}_finetuned{output_path.suffix}"
            )
            save_results_json(
                eval_metrics,
                finetuned_file,
                config={
                    **common_config,
                    **(eval_info or {}),
                    "baseline": False,
                    "num_samples": len(eval_preds),
                },
            )
            click.echo(f"Model results saved to: {finetuned_file}")
        else:
            written = save_results_json(
                eval_metrics,
                output_json,
                config={
                    **common_config,
                    **(eval_info or {}),
                    "baseline": False,
                    "num_samples": len(eval_preds),
                },
            )
            click.echo(f"Results saved to: {written}")

    table_rows: list[tuple[str, str, dict]] = []
    if baseline_metrics is not None:
        table_rows.append(("baseline", base_model, baseline_metrics))
    table_rows.append(
        ("finetuned" if baseline else "eval", model_path or base_model, eval_metrics)
    )
    click.echo()
    print_results_table(manifest, table_rows)

    if print_examples > 0 and eval_preds:
        click.echo(
            f"\nPrinting {min(print_examples, len(eval_preds))} random examples "
            "(Evaluated Model):\n"
        )
        examples = list(zip(gt_texts, eval_preds))
        random.shuffle(examples)
        for i, (reference, prediction) in enumerate(examples[:print_examples], start=1):
            click.echo(f"--- Example {i} ---")
            click.echo(f"GT:   {reference}")
            click.echo(f"Pred: {prediction}\n")


if __name__ == "__main__":
    main()
