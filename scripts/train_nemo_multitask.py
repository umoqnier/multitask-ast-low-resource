"""Quick training entry for a Canary-style prompted AED multitask model.

Trains a small FastConformer-Transformer `EncDecMultiTaskModel` from scratch on
the manifests produced by build_datasets.py, reusing the existing
CanaryMultilingualDataModule (lhotse batching + prompted minibatches).

Supports single-task ASR, single-task AST, or joint multitask via --task.

Example (Nahuatl ASR smoke run):
    python scripts/train_nemo_multitask.py --task asr --language-mode azz --max-epochs 20
"""

import json
import math
import os
import sys
from pathlib import Path

# Allow running as `python scripts/train_nemo_multitask.py` from the repo root
# (data.* / utils.* imports resolve against the repo root, not scripts/).
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

# Cap PyTorch's CUDA caching allocator so DDP can't hoard system RAM.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import click

from utils.configs import AST_TARGET_LANG, LANG_CODES

SPECIAL_TASK_TOKENS = ["transcribe", "translate"]


def langs_for_task(task: str, lang: str) -> list[str]:
    """Sub-tokenizers needed for a task (prompt control tokens live in spl_tokens)."""
    if task == "asr":
        return [lang]
    if task == "ast":
        return [AST_TARGET_LANG]
    return [lang, AST_TARGET_LANG]


def check_manifests(manifests_dir: str, language_mode: str, task: str):
    """Validate build_datasets.py manifests in place; returns (dir, counts, durations).

    Manifests are the single source of truth: build_datasets.py writes text,
    transcription, task and the language IDs, so training only reads them. A
    manifest that disagrees with the requested task or with the language IDs is a
    stale build, and training on it silently optimises the wrong target.
    """
    lang = LANG_CODES[language_mode]
    base = os.path.join(manifests_dir, language_mode, task)
    counts = {}
    durations = {}
    for split, fname in [
        ("train", "train_manifest.json"),
        ("validation", "val_manifest.json"),
        ("test", "test_manifest.json"),
    ]:
        src = os.path.join(base, fname)
        if not os.path.exists(src):
            sys.exit(f"Manifest not found: {src}. Run build_datasets.py first.")
        # A manifest under <lang>/<task>/ must actually contain entries for that task:
        # manifests/azz/asr was once built with --task ast, which trained Nahuatl audio
        # against Spanish targets while every prompt said "transcribe into azz".
        allowed_tasks = {"asr", "ast"} if task == "multitask" else {task}
        n = 0
        dur = 0.0
        with open(src, encoding="utf-8") as fin:
            for line in fin:
                if not line.strip():
                    continue
                entry = json.loads(line)
                t = entry.get("task")
                if t not in allowed_tasks:
                    sys.exit(
                        f"Manifest {src}: entry task={t!r} is not usable for "
                        f"--task {task!r}. Rebuild with build_datasets.py --task {task}."
                    )
                # Preflight: manifests hold absolute paths from the machine that
                # built them; lhotse drops unloadable cuts silently (fault-tolerant
                # loading), which starves training. Fail loudly instead.
                want = (lang, lang if t == "asr" else AST_TARGET_LANG)
                got = (entry.get("source_lang"), entry.get("target_lang"))
                if got != want:
                    sys.exit(
                        f"Manifest {src}: entry langs {got[0]!r}->{got[1]!r} contradict "
                        f"task {t!r} (expected {want[0]!r}->{want[1]!r}). Rebuild with "
                        "build_datasets.py; manifests from older versions carry "
                        "placeholder language fields."
                    )
                audio = entry.get("audio_filepath")
                if not audio or not os.path.exists(audio):
                    sys.exit(
                        f"Manifest {src} references missing audio: {audio!r}. "
                        "Copy the audio tree to this host or rebuild manifests here."
                    )
                n += 1
                dur += float(entry.get("duration", 0.0))
        if dur == 0:
            sys.exit(
                f"Manifest {src} has zero total duration — lhotse needs 'duration' per entry."
            )
        counts[split] = n
        durations[split] = dur
    return base, counts, durations


def ensure_tokenizers(
    tokenizer_root: str, langs: list[str], train_manifest: str, vocab_size: int
):
    """Build the spl_tokens tokenizer and, if missing, per-language SentencePiece models.

    Tokenizer is trained only on the TRAIN manifest (never val/test), per NeMo
    fine-tuning guidance.
    """
    from nemo.collections.common.tokenizers.canary_tokenizer import CanaryTokenizer
    from nemo.collections.common.tokenizers.sentencepiece_tokenizer import (
        create_spt_model,
    )

    CanaryTokenizer.build_special_tokenizer(
        SPECIAL_TASK_TOKENS + langs, os.path.join(tokenizer_root, "spl_tokens")
    )
    for lang in langs:
        model_dir = os.path.join(tokenizer_root, lang)
        if os.path.exists(os.path.join(model_dir, "tokenizer.model")):
            continue
        texts = [
            json.loads(line)["text"]
            # TODO: Use context manager here
            for line in open(train_manifest, encoding="utf-8")
            if line.strip()
            and json.loads(line).get("target_lang") == lang
            and json.loads(line).get("text")
        ]
        if not texts:
            sys.exit(
                f"No training text found for language '{lang}' in {train_manifest}; "
                "check --task and the manifests."
            )
        os.makedirs(model_dir, exist_ok=True)
        text_path = os.path.join(model_dir, "train_text.txt")
        with open(text_path, "w", encoding="utf-8") as f:
            f.write("\n".join(texts) + "\n")
        create_spt_model(
            text_path,
            vocab_size=vocab_size,
            sample_size=-1,
            do_lower_case=False,
            output_dir=model_dir,
        )


@click.command()
@click.option("--task", type=click.Choice(["asr", "ast", "multitask"]), default="asr")
@click.option(
    "--language-mode", default="azz", help="Manifest dir name from build_datasets.py."
)
@click.option("--config", default="configs/nemo/multitask_nah_es.yaml")
@click.option("--max-epochs", type=int, default=50)
@click.option("--lr", type=float, default=3e-4)
@click.option("--vocab-size", type=int, default=256)
@click.option(
    "--batch-size", type=int, default=8, help="Static batch size for val/test."
)
@click.option(
    "--batch-duration",
    type=float,
    default=60.0,
    help="Seconds of audio per GPU train batch.",
)
@click.option("--val-check-interval", type=int, default=100)
@click.option("--num-data-workers", type=int, default=4)
@click.option("--devices", type=int, default=1)
@click.option("--models-dir", default="models")
@click.option("--manifests-dir", default="manifests")
@click.option(
    "--tokenizer-root", default=None, help="Defaults to tokenizers/<language-mode>."
)
@click.option("--no-resume", is_flag=True, help="Ignore an existing last.ckpt.")
@click.option(
    "--strict-audio",
    is_flag=True,
    help="Raise instead of silently dropping cuts whose audio cannot be decoded.",
)
@click.option(
    "--print-batches",
    type=int,
    default=0,
    help="Print prompt/answer ids and text for the first N train minibatches.",
)
@click.option(
    "--no-early-stopping",
    is_flag=True,
    help="Run all --max-epochs: val_wer plateaus while an overfit test is still learning.",
)
def main(
    task,
    language_mode,
    config,
    max_epochs,
    lr,
    vocab_size,
    batch_size,
    batch_duration,
    val_check_interval,
    num_data_workers,
    devices,
    models_dir,
    manifests_dir,
    tokenizer_root,
    no_resume,
    strict_audio,
    print_batches,
    no_early_stopping,
):
    os.makedirs("logs", exist_ok=True)
    from utils.logging_utils import get_logger, setup_logging

    setup_logging(
        log_file=f"logs/train_{language_mode}_{task}.log",
        level=os.environ.get("LOG_LEVEL", "INFO"),
    )
    logger = get_logger(__name__)

    import lightning.pytorch as L
    import nemo
    import torch
    from lightning.pytorch.callbacks import (
        EarlyStopping,
        LearningRateMonitor,
        ModelCheckpoint,
    )
    from lightning.pytorch.loggers import TensorBoardLogger
    from nemo.collections.asr.models import EncDecMultiTaskModel
    from omegaconf import OmegaConf

    from data.datamodule import CanaryMultilingualDataModule

    logger.info("Setting up torch float32 matmul precision to medium")
    torch.set_float32_matmul_precision("medium")
    logger.info(
        f"Versions: nemo={nemo.__version__}, torch={torch.__version__}, "
        f"lightning={L.__version__}"
    )
    torch.set_float32_matmul_precision("medium")

    lang = LANG_CODES[language_mode]
    langs = langs_for_task(task, lang)

    man_base, counts, durations = check_manifests(manifests_dir, language_mode, task)
    logger.info(
        f"Manifests {man_base} "
        f"(train: {counts['train']} utts, {durations['train']:.0f}s)"
    )

    # Keyed by task+vocab: reusing tokenizers/<lang>/ would silently keep a stale
    # tokenizer (e.g. a 2000-unit one) after --vocab-size changed.
    tokenizer_root = tokenizer_root or os.path.join(
        "tokenizers", language_mode, task, f"bpe_{vocab_size}"
    )

    ensure_tokenizers(
        tokenizer_root,
        langs,
        os.path.join(man_base, "train_manifest.json"),
        vocab_size,
    )
    logger.info(
        f"Tokenizers ready under {tokenizer_root} for langs: spl_tokens + {langs}"
    )

    cfg = OmegaConf.load(config)
    mdl = cfg.model
    mdl.tokenizer.langs = OmegaConf.create(
        {
            "spl_tokens": {
                "dir": os.path.join(tokenizer_root, "spl_tokens"),
                "type": "bpe",
            },
            **{
                l: {"dir": os.path.join(tokenizer_root, l), "type": "bpe"}
                for l in langs
            },
        }
    )
    mdl.optim.lr = lr
    accum_grad_batches = 4
    # NeMo injects t_max_epochs when trainer.max_steps<0 (modelPT.py:677), but that
    # path needs the model's own train dataloader -- with an external
    # LightningDataModule it is None and the scheduler is silently skipped
    # (lr_scheduler.py:916-923). Setting sched.max_steps takes the explicit branch
    # (lr_scheduler.py:906) instead. Scheduler steps are OPTIMIZER steps: divide by
    # ranks and grad accumulation.
    # shortcut: estimate from the duration budget; verify vs real step count in TB.
    est_microbatches_per_epoch = max(
        1, math.ceil(durations["train"] / (batch_duration * max(1, devices)))
    )
    est_steps_per_epoch = max(
        1, math.ceil(est_microbatches_per_epoch / accum_grad_batches)
    )
    mdl.optim.sched.warmup_steps = int(0.05 * max_epochs * est_steps_per_epoch)
    mdl.optim.sched.max_steps = max_epochs * est_steps_per_epoch
    logger.info(
        f"Est. {est_microbatches_per_epoch} microbatches/epoch -> {est_steps_per_epoch} "
        f"opt-steps/epoch -> {mdl.optim.sched.max_steps} total, "
        f"warmup={mdl.optim.sched.warmup_steps}"
    )

    # Lhotse loaders are unsized, so Lightning only validates when
    # (batch_idx + 1) % val_check_interval == 0: an interval longer than the epoch means
    # validation never runs, leaving no val_wer to checkpoint, early-stop or plot on.
    if est_microbatches_per_epoch <= val_check_interval:
        logger.info(
            f"val_check_interval {val_check_interval} >= {est_microbatches_per_epoch} "
            "microbatches/epoch -> validating every batch"
        )
        val_check_interval = 1

    # Experiment-specific output dir: a shared models/last.ckpt was being resumed by
    # unrelated runs (different language, task, vocab, architecture).
    exp_name = f"fastconformer_aed_{language_mode}_{task}_bpe{vocab_size}"
    run_dir = os.path.join(models_dir, exp_name)
    os.makedirs(run_dir, exist_ok=True)
    OmegaConf.save(cfg, os.path.join(run_dir, "resolved_config.yaml"), resolve=True)

    use_gpu = torch.cuda.is_available()
    precision = "bf16-mixed" if use_gpu else "32-true"
    strategy = "ddp" if devices > 1 else "auto"
    logger.info(
        f"Trainer: devices={devices}, strategy={strategy}, "
        f"precision={precision}, "
        f"accumulate_grad_batches={accum_grad_batches}"
    )
    callbacks = [
        ModelCheckpoint(
            dirpath=run_dir,
            filename=f"{exp_name}_{{step:06d}}",
            every_n_train_steps=val_check_interval,
            save_top_k=3,
            monitor="val_wer",
            mode="min",
            save_last=True,
        ),
        LearningRateMonitor(logging_interval="step"),
    ]
    if not no_early_stopping:
        # patience counts validation passes, not epochs, and lhotse's cadence is ~1-2
        # per epoch: patience=3 aborted a 6.5h run at step 114 while val_wer was still
        # flat at 1.0 in the decoder's degenerate phase.
        es_patience = max(10, max_epochs // 5)
        logger.info(f"EarlyStopping patience={es_patience} validation passes")
        callbacks.insert(
            1, EarlyStopping(monitor="val_wer", patience=es_patience, mode="min")
        )

    trainer = L.Trainer(
        devices=devices,
        accelerator="gpu" if use_gpu else "cpu",
        strategy=strategy,
        max_epochs=max_epochs,
        val_check_interval=val_check_interval,
        precision=precision,
        accumulate_grad_batches=accum_grad_batches,
        gradient_clip_val=1.0,
        logger=TensorBoardLogger(save_dir="logs", name=exp_name),
        callbacks=callbacks,
        use_distributed_sampler=False,
    )

    logger.info(f"Building model from {config}")
    model = EncDecMultiTaskModel(cfg=mdl, trainer=trainer)
    logger.info(model.summarize())

    data_module = CanaryMultilingualDataModule(
        tokenizer=model.tokenizer,
        prompt_formatter=model.prompt,
        language_mode=language_mode,
        task=task,
        manifests_dir=manifests_dir,
        num_workers=num_data_workers,
        batch_size=batch_size,
        batch_duration=batch_duration,
        fault_tolerant=not strict_audio,
        print_batches=print_batches,
    )

    last_ckpt = os.path.join(run_dir, "last.ckpt")
    ckpt_path = (
        None if no_resume else (last_ckpt if os.path.exists(last_ckpt) else None)
    )
    if ckpt_path:
        logger.info(f"Resuming from {ckpt_path}")
    trainer.fit(model, data_module, ckpt_path=ckpt_path)

    final_model_path = os.path.join(run_dir, f"{language_mode}_{task}_final.nemo")
    logger.info(f"FINISHED TRAINING. Saving final model at {final_model_path}")
    model.save_to(final_model_path)


if __name__ == "__main__":
    main()
