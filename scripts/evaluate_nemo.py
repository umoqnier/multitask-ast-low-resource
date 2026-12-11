"""Evaluate a Canary ASR/AST model, optionally with a trained adapter.

Example:
    uv run python scripts/evaluate_nemo.py \
        --manifest manifests/azz/ast/test_manifest.json \
        --output-json results/azz_ast.json
"""

import json
import os
import random
import re
from collections import Counter
from pathlib import Path

import click

# Set before importing torch: evaluation checkpoints may contain full objects.
os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"

import nemo.collections.asr as nemo_asr
import sacrebleu
import torch
from bert_score import score as bert_score_fn
from nemo.collections.asr.metrics.wer import word_error_rate
from nemo.collections.asr.parts.utils.manifest_utils import read_manifest


def preprocess_text(text: str) -> str:
    """Remove punctuation and convert to lowercase."""
    return re.sub(r"[^\w\s]", "", text).lower()


def get_eval_data(manifest_path: str, max_samples: int | None = None):
    """Load audio paths, reference texts, and task labels from a manifest."""
    data = read_manifest(manifest_path)
    if max_samples is not None:
        data = data[:max_samples]

    return (
        [item["audio_filepath"] for item in data],
        [item["text"] for item in data],
        [item.get("task", "ast") for item in data],
    )


def run_predictions(
    model,
    file_paths: list[str],
    tasks: list[str],
    batch_size: int,
    source_lang: str,
    target_lang: str,
) -> list[str]:
    """Run each task separately and return predictions in manifest order."""
    if len(file_paths) != len(tasks):
        raise ValueError("Audio paths and task labels must have the same length.")

    if torch.cuda.is_available():
        model = model.cuda()
        model = model.to(torch.bfloat16)

    predictions: list[str | None] = [None] * len(file_paths)
    for task in sorted(set(tasks)):
        indices = [i for i, current_task in enumerate(tasks) if current_task == task]
        kwargs = {"pnc": "no", "task": task, "source_lang": source_lang}
        if task == "ast":
            kwargs["target_lang"] = target_lang

        task_predictions = model.transcribe(
            [file_paths[i] for i in indices], batch_size=batch_size, **kwargs
        )
        if len(task_predictions) != len(indices):
            raise ValueError(
                f"Model returned {len(task_predictions)} predictions for "
                f"{len(indices)} {task!r} samples."
            )
        for i, prediction in zip(indices, task_predictions):
            predictions[i] = preprocess_text(prediction.text)

    return predictions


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


def eval_model(predictions: list[str], gt_texts: list[str]) -> dict:
    """Calculate WER, SacreBLEU, chrF2++, and BERTScore."""
    wer = word_error_rate(predictions, gt_texts)
    bleu = sacrebleu.corpus_bleu(predictions, [gt_texts], tokenize="13a").score
    chrf2pp = sacrebleu.corpus_chrf(
        predictions, [gt_texts], char_order=6, word_order=2, beta=2
    ).score
    return {
        "wer": wer,
        "bleu": bleu,
        "chrf2++": chrf2pp,
        **calculate_bertscore(predictions, gt_texts),
    }


def eval_model_by_task(
    predictions: list[str], gt_texts: list[str], tasks: list[str]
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
                [predictions[i] for i in indices], [gt_texts[i] for i in indices]
            ),
            "num_samples": len(indices),
        }
    return results


def run_evaluation(model, file_paths, gt_texts, tasks, batch_size, pred_path=None):
    """Run or reuse predictions and calculate metrics per task."""
    if pred_path and Path(pred_path).exists():
        click.echo(f"Reusing cached transcriptions from: {pred_path}")
        predictions = json.loads(Path(pred_path).read_text(encoding="utf-8"))
        if not isinstance(predictions, list) or len(predictions) != len(gt_texts):
            cached_count = (
                len(predictions) if isinstance(predictions, list) else type(predictions).__name__
            )
            raise ValueError(
                f"Cached predictions must be a list of {len(gt_texts)} items; "
                f"got {cached_count}."
            )
    else:
        predictions = run_predictions(model, file_paths, tasks, batch_size, "en", "es")
        if pred_path:
            path = Path(pred_path)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(
                json.dumps(predictions, indent=2, ensure_ascii=False), encoding="utf-8"
            )
            click.echo(f"Transcriptions saved to: {path}")

    return eval_model_by_task(predictions, gt_texts, tasks), predictions


def save_results_json(
    results: dict, output_path: str | Path, config: dict | None = None
):
    """Save per-task metrics and run configuration to JSON."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"metrics_by_task": results, "config": config or {}}
    output_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return output_path


@click.command()
@click.option(
    "--manifest",
    required=True,
    type=click.Path(exists=True),
    help="Path to the JSON manifest for evaluation.",
)
@click.option(
    "--adapter-path",
    type=click.Path(exists=True),
    default=None,
    help="Path to a trained adapter .pt file. Omit to evaluate the base model.",
)
@click.option(
    "--base-model", default="nvidia/canary-1b-v2", help="HuggingFace model name."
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
    help="Save baseline metrics separately from adapted metrics.",
)
@click.option(
    "--predictions-path",
    type=click.Path(),
    default=None,
    help="Read/write cached transcriptions; defaults beside --output-json.",
)
def main(
    manifest,
    adapter_path,
    base_model,
    batch_size,
    max_samples,
    print_examples,
    output_json,
    baseline,
    predictions_path,
):
    """Evaluate a Canary AST model with or without adapters."""
    click.echo(f"Loading base model: {base_model}...")
    model = nemo_asr.models.ASRModel.from_pretrained(base_model)
    model.eval()

    click.echo(f"Loading evaluation data from: {manifest}...")
    file_paths, gt_texts, tasks = get_eval_data(manifest, max_samples=max_samples)
    task_counts = Counter(tasks)
    click.echo(
        "Tasks in manifest: "
        + ", ".join(f"{task} ({count})" for task, count in sorted(task_counts.items()))
    )

    if predictions_path:
        adapted_pred_path = Path(predictions_path)
    elif output_json:
        output_path = Path(output_json)
        adapted_pred_path = output_path.with_name(
            f"{output_path.stem}_predictions{output_path.suffix}"
        )
    else:
        adapted_pred_path = None
    baseline_pred_path = (
        adapted_pred_path.with_name(
            f"{adapted_pred_path.stem}_baseline{adapted_pred_path.suffix}"
        )
        if baseline and adapted_pred_path
        else None
    )

    baseline_metrics = baseline_preds = None
    if baseline:
        click.echo("\n--- Phase 1: Baseline Evaluation (Vanilla Model) ---")
        baseline_metrics, baseline_preds = run_evaluation(
            model, file_paths, gt_texts, tasks, batch_size, baseline_pred_path
        )

    if baseline and not adapter_path:
        adapted_metrics, adapted_preds = baseline_metrics, baseline_preds
        click.echo("No adapter provided; reusing baseline evaluation.")
    else:
        click.echo("\n--- Phase 2: Main Evaluation ---")
        if adapter_path:
            click.echo("Configuring architecture for adapters...")
            model.replace_adapter_compatible_modules()
            click.echo(f"Loading adapters from: {adapter_path}...")
            model.load_adapters(adapter_path)
        elif not baseline:
            click.echo("No adapter path provided. Evaluating base model only.")

        adapted_metrics, adapted_preds = run_evaluation(
            model, file_paths, gt_texts, tasks, batch_size, adapted_pred_path
        )
    click.echo("Main evaluation metrics calculated.")

    if output_json:
        output_path = Path(output_json)
        common_config = {
            "base_model": base_model,
            "manifest": manifest,
            "batch_size": batch_size,
            "max_samples": max_samples,
            "source_lang": "en",
            "target_lang": "es",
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
                    "adapter_path": None,
                    "baseline": True,
                    "num_samples": len(baseline_preds),
                },
            )
            click.echo(f"Baseline results saved to: {baseline_file}")

            adapted_file = output_path.with_name(
                f"{output_path.stem}_adapted{output_path.suffix}"
            )
            save_results_json(
                adapted_metrics,
                adapted_file,
                config={
                    **common_config,
                    "adapter_path": adapter_path,
                    "baseline": False,
                    "num_samples": len(adapted_preds),
                },
            )
            click.echo(f"Adapted results saved to: {adapted_file}")
        else:
            written = save_results_json(
                adapted_metrics,
                output_json,
                config={
                    **common_config,
                    "adapter_path": adapter_path,
                    "baseline": False,
                    "num_samples": len(adapted_preds),
                },
            )
            click.echo(f"Results saved to: {written}")

    def print_metric_block(metrics):
        click.echo(f" WER (Word Error Rate): {metrics['wer']:.4f}")
        click.echo(f" SacreBLEU Score:       {metrics['bleu']:.4f}")
        click.echo(f" chrF2++ Score:         {metrics['chrf2++']:.4f}")
        click.echo(f" BERTScore F1:          {metrics['bertscore_f1']:.4f}")
        click.echo(
            f" BERTScore P / R:       {metrics['bertscore_precision']:.4f} / "
            f"{metrics['bertscore_recall']:.4f}"
        )
        skipped = metrics.get("bertscore_skipped_empty", 0)
        if skipped:
            click.echo(f" BERTScore skipped:   {skipped} empty prediction(s)/ref(s)")

    def print_metrics(label, results):
        if results is not None:
            for task, metrics in results.items():
                click.echo(
                    f"\n--- {label} RESULTS (task: {task}, n={metrics['num_samples']}) ---"
                )
                print_metric_block(metrics)

    print_metrics("BASELINE", baseline_metrics)
    print_metrics("ADAPTED", adapted_metrics)
    click.echo("\n" + "=" * 40)

    if print_examples > 0 and adapted_preds:
        click.echo(
            f"Printing {min(print_examples, len(adapted_preds))} random examples "
            "(Adapted Model):\n"
        )
        examples = list(zip(gt_texts, adapted_preds))
        random.shuffle(examples)
        for i, (reference, prediction) in enumerate(examples[:print_examples], start=1):
            click.echo(f"--- Example {i} ---")
            click.echo(f"GT:   {reference}")
            click.echo(f"Pred: {prediction}\n")

    click.echo("=" * 40 + "\n")


if __name__ == "__main__":
    main()
