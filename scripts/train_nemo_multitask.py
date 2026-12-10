"""Training entry for Canary-style prompted AED ASR/AST/multitask models.

Supports:
- Fine-tuning pretrained Canary models (``--init-from-pretrained nvidia/canary-1b-flash``
  or ``nvidia/canary-180m-flash``), optionally with LoRA (``--lora-preset attn-ffn-r16``)
  for 24 GB GPUs or ``--freeze-encoder``.
- From-scratch FastConformer-Transformer baselines via ``--config``.
- Single-task ASR, single-task AST, or joint multitask via ``--task``.

Example (Nahuatl ASR LoRA fine-tuning on 24 GB GPU):
    python scripts/train_nemo_multitask.py \\
        --init-from-pretrained nvidia/canary-1b-flash \\
        --lora-preset attn-ffn-r16 \\
        --task asr --language-mode azz --prompt-lang es \\
        --batch-duration 90 --accumulate-grad-batches 10 \\
        --max-steps 800 --val-check-interval 80
"""

import json
import math
import os
import shutil
import sys
from pathlib import Path

# Allow running as `python scripts/train_nemo_multitask.py` from the repo root
# (data.* / utils.* imports resolve against the repo root, not scripts/).
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

# Cap PyTorch's CUDA caching allocator so DDP can't hoard system RAM.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import click

from utils.configs import AST_SOURCE_LANG, AST_TARGET_LANG, LANG_CODES
from utils.logging_utils import get_logger

# Root-logger proxy: setup_logging() in main() configures it; module scope only
# needs the handle for helpers like ensure_tokenizers.
logger = get_logger(__name__)

SPECIAL_TASK_TOKENS = ["transcribe", "translate"]


def langs_for_task(task: str, lang: str) -> list[str]:
    """Sub-tokenizers needed for a task (prompt control tokens live in spl_tokens)."""
    if task == "asr":
        return [lang]
    if task == "ast":
        return [AST_TARGET_LANG]
    return [lang, AST_TARGET_LANG]


def prompt_tokens_for_task(task: str, lang: str) -> list[str]:
<<<<<<< HEAD
    """Extra spl_tokens prompt tokens a task needs without a sub-tokenizer.

    AST manifests declare the Canary-native pair en->es (the source slot of a
    low-resource language has no Canary token, so the prompt says |en|). |en|
    is a Canary default token, not a new one: it needs the prompt token in the
    vocab but no BPE model (there is no English text to train on).
=======
    """Language prompt tokens a task needs in spl_tokens without a sub-tokenizer.

    AST manifests declare the Canary-native pair en->es: no <|azz|> token
    exists, so the source slot is |en| (the prompt formatter encodes the
    source_lang/target_lang slots through spl_tokens, and Canary's own
    que/fleurs builders in cli_speech_runpod do the same). |en| is a Canary
    default token, not a new one, and needs no BPE model: nothing emits English
    text, so it must never enter langs_for_task().

    Who consumes the result:
    - from-scratch runs (no --init-from-pretrained): this is the whole point.
      We build spl_tokens ourselves from SPECIAL_TASK_TOKENS + langs, so |en|
      is absent and the prompt formatter dies on it (KeyError in
      CanaryTokenizer._tokenize_special_prompt). ensure_tokenizers() adds it to
      the vocab; prompt_only_langs tells the dataset |en| is a legal prompt
      language with no sub-tokenizer.
    - pretrained runs: inert. The tokenizer comes from the .nemo file, whose
      spl_tokens already ships ~1150 language tokens (incl. |en| and |es|), and
      ensure_tokenizers() is not even called on that path.
>>>>>>> 74e2537 (feat(ast): prompt the AST source with Canary's own |en| token)
    """
    extra = []
    if task in ("ast", "multitask") and AST_SOURCE_LANG not in langs_for_task(
        task, lang
    ):
        extra.append(AST_SOURCE_LANG)
    return extra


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
                want = (
                    (lang, lang) if t == "asr" else (AST_SOURCE_LANG, AST_TARGET_LANG)
                )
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
    tokenizer_root: str,
    langs: list[str],
    train_manifest: str,
    vocab_size: int,
    prompt_tokens: list[str] | None = None,
):
    """Build the spl_tokens tokenizer and, if missing, per-language SentencePiece models.

    Tokenizer is trained only on the TRAIN manifest (never val/test), per NeMo
    fine-tuning guidance. `prompt_tokens` are language tokens the prompt uses
    with no text to train on (the AST |en| source slot): they go in the
    spl_tokens vocab only, never in `langs`.
    """
    from nemo.collections.common.tokenizers.canary_tokenizer import CanaryTokenizer
    from nemo.collections.common.tokenizers.sentencepiece_tokenizer import (
        create_spt_model,
    )

    spl_tokens = (
        SPECIAL_TASK_TOKENS
        + langs
        + [t for t in (prompt_tokens or []) if t not in langs]
    )
    # NeMo reuses an existing tokenizer.model silently, so a spl_tokens vocab
    # built by an older run (e.g. without the AST |en| slot) must be rebuilt
    # when it lacks a token this run prompts with.
    spl_dir = os.path.join(tokenizer_root, "spl_tokens")
    vocab_file = os.path.join(spl_dir, "tokenizer.vocab")
    if os.path.exists(vocab_file):
        with open(vocab_file, encoding="utf-8") as fin:
            have = {line.split("\t")[0] for line in fin}
        missing = [t for t in spl_tokens if f"<|{t}|>" not in have]
        if missing:
            logger.info(f"Rebuilding {spl_dir}: missing prompt tokens {missing}")
            shutil.rmtree(spl_dir)
    CanaryTokenizer.build_special_tokenizer(spl_tokens, spl_dir)
    with open(train_manifest, encoding="utf-8") as fin:
        entries = [json.loads(line) for line in fin if line.strip()]

    for lang in langs:
        model_dir = os.path.join(tokenizer_root, lang)
        if os.path.exists(os.path.join(model_dir, "tokenizer.model")):
            continue
        texts = [
            e["text"] for e in entries if e.get("target_lang") == lang and e.get("text")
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


def _restore_best_weights(model, best_ckpt_path: str, logger) -> bool:
    """Load the best ModelCheckpoint weights into ``model`` before .nemo export."""
    if not best_ckpt_path or not os.path.isfile(best_ckpt_path):
        logger.warning("No best checkpoint recorded; exporting current model weights.")
        return False

    import torch

    logger.info(f"Restoring best checkpoint for .nemo export: {best_ckpt_path}")
    ckpt = torch.load(best_ckpt_path, map_location="cpu", weights_only=False)
    model.on_load_checkpoint(ckpt)
    missing, unexpected = model.load_state_dict(ckpt["state_dict"], strict=True)
    if missing or unexpected:
        raise RuntimeError(
            f"Checkpoint mismatch restoring {best_ckpt_path}: "
            f"missing={missing[:5]}, unexpected={unexpected[:5]}"
        )
    return True


def _build_exp_name(
    exp_name: str | None,
    language_mode: str,
    task: str,
    vocab_size: int,
    init_from_pretrained: str | None,
    lora_preset: str | None,
    freeze_encoder: bool,
) -> str:
    if exp_name:
        return exp_name
    if init_from_pretrained:
        tag = init_from_pretrained.split("/")[-1].replace("-", "_")
        mode = (
            f"lora_{lora_preset}"
            if lora_preset
            else ("freeze_enc" if freeze_encoder else "ft")
        )
        return f"{tag}_{language_mode}_{task}_{mode}"
    return f"fastconformer_aed_{language_mode}_{task}_bpe{vocab_size}"


@click.command()
@click.option("--task", type=click.Choice(["asr", "ast", "multitask"]), default="asr")
@click.option(
    "--language-mode", default="azz", help="Manifest dir name from build_datasets.py."
)
@click.option("--config", default="configs/nemo/multitask_nah_es.yaml")
@click.option(
    "--init-from-pretrained",
    default=None,
    help="Pretrained Canary ID or .nemo path (e.g. nvidia/canary-1b-flash, nvidia/canary-180m-flash). "
    "When omitted, trains from scratch using --config.",
)
@click.option(
    "--freeze-encoder",
    is_flag=True,
    help="Freeze the audio encoder (only with --init-from-pretrained without LoRA).",
)
@click.option(
    "--lora-preset",
    type=click.Choice(
        ["attn-r8", "attn-ffn-r16", "attn-ffn-r32", "decoder-r16", "encoder-r16"]
    ),
    default=None,
    help="Apply LoRA adapters to matching Linear layers (requires --init-from-pretrained).",
)
@click.option("--lora-r", type=int, default=None, help="Override LoRA rank.")
@click.option("--lora-alpha", type=float, default=None, help="Override LoRA alpha.")
@click.option("--lora-dropout", type=float, default=None, help="Override LoRA dropout.")
@click.option(
    "--prompt-lang",
    default=None,
    help="Fallback Canary prompt/tokenizer language (e.g. 'es' for azz with pretrained Canary).",
)
@click.option(
    "--max-steps",
    type=int,
    default=None,
    help="Total optimizer steps (recommended; drives CosineAnnealing exactly).",
)
@click.option(
    "--max-epochs", type=int, default=50, help="Used only when --max-steps is unset."
)
@click.option(
    "--warmup-steps", type=int, default=None, help="LR warmup in optimizer steps."
)
@click.option(
    "--scheduler",
    type=click.Choice(["CosineAnnealing", "InverseSquareRootAnnealing"]),
    default="CosineAnnealing",
)
@click.option(
    "--lr",
    type=float,
    default=None,
    help="Peak LR (defaults: 1e-3 LoRA, 1e-4 pretrained FT, 3e-4 from scratch).",
)
@click.option("--vocab-size", type=int, default=256)
@click.option(
    "--batch-size", type=int, default=8, help="Static batch size for val/test."
)
@click.option(
    "--batch-duration",
    type=float,
    default=60.0,
    help="Seconds of audio per GPU microbatch.",
)
@click.option(
    "--accumulate-grad-batches",
    type=int,
    default=1,
    help="Microbatches accumulated per optimizer step (e.g. 10 x 90s = 900s effective batch).",
)
@click.option(
    "--limit-train-batches",
    type=int,
    default=None,
    help="Optional microbatch cap per pseudo-epoch (validation still follows --val-check-interval).",
)
@click.option(
    "--val-check-interval",
    type=int,
    default=100,
    help="Run validation every N optimizer steps (continuous across epochs).",
)
@click.option("--num-data-workers", type=int, default=4)
@click.option("--devices", type=int, default=1)
@click.option("--models-dir", default="models")
@click.option("--manifests-dir", default="manifests")
@click.option(
    "--tokenizer-root",
    default=None,
    help="Defaults to tokenizers/<language-mode>/<task>/bpe_<vocab>.",
)
@click.option(
    "--exp-name", default=None, help="Override experiment directory/log name."
)
@click.option(
    "--dedupe-audio/--no-dedupe-audio",
    default=True,
    help="Drop byte-identical audio clips with conflicting transcripts across splits.",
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
    help="Disable EarlyStopping (recommended for --max-steps runs where best .ckpt is kept).",
)
def main(
    task,
    language_mode,
    config,
    init_from_pretrained,
    freeze_encoder,
    lora_preset,
    lora_r,
    lora_alpha,
    lora_dropout,
    prompt_lang,
    max_steps,
    max_epochs,
    warmup_steps,
    scheduler,
    lr,
    vocab_size,
    batch_size,
    batch_duration,
    accumulate_grad_batches,
    limit_train_batches,
    val_check_interval,
    num_data_workers,
    devices,
    models_dir,
    manifests_dir,
    tokenizer_root,
    exp_name,
    dedupe_audio,
    no_resume,
    strict_audio,
    print_batches,
    no_early_stopping,
):
    if lora_preset and not init_from_pretrained:
        raise click.UsageError("--lora-preset requires --init-from-pretrained.")
    if lora_preset and freeze_encoder:
        raise click.UsageError(
            "--lora-preset already freezes base weights; omit --freeze-encoder."
        )
    if freeze_encoder and not init_from_pretrained:
        raise click.UsageError("--freeze-encoder requires --init-from-pretrained.")
    if accumulate_grad_batches < 1:
        raise click.UsageError("--accumulate-grad-batches must be >= 1.")
    if val_check_interval < 1:
        raise click.UsageError("--val-check-interval must be >= 1.")

    os.makedirs("logs", exist_ok=True)
    from utils.logging_utils import get_logger, setup_logging

    exp_name = _build_exp_name(
        exp_name,
        language_mode,
        task,
        vocab_size,
        init_from_pretrained,
        lora_preset,
        freeze_encoder,
    )
    setup_logging(
        log_file=f"logs/{exp_name}.log",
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
    from omegaconf import OmegaConf, open_dict

    from data.datamodule import CanaryMultilingualDataModule
    from utils.lora import LORA_PRESETS, apply_lora, patch_checkpoints, patch_save_to
    from utils.manifest_clean import dedupe_manifests

    torch.set_float32_matmul_precision("medium")
    logger.info(
        f"Versions: nemo={nemo.__version__}, torch={torch.__version__}, "
        f"lightning={L.__version__}"
    )

    lang = LANG_CODES[language_mode]
    langs = langs_for_task(task, lang)

    man_base, counts, durations = check_manifests(manifests_dir, language_mode, task)
    logger.info(
        f"Manifests {man_base} "
        f"(train: {counts['train']} utts, {durations['train']:.0f}s / {durations['train'] / 3600:.2f}h)"
    )

    run_dir = os.path.join(models_dir, exp_name)
    os.makedirs(run_dir, exist_ok=True)

    active_manifests_dir = manifests_dir
    if dedupe_audio:
        clean_root = os.path.join(run_dir, "clean_manifests")
        rep = dedupe_manifests(man_base, clean_root, language_mode, task)
        if rep["cleaned_dir"] is not None:
            active_manifests_dir = rep["cleaned_dir"]
            man_base = os.path.join(active_manifests_dir, language_mode, task)
            counts = rep["counts"]
            durations = rep["durations"]
            logger.info(
                f"Deduplicated audio -> {man_base}: dropped {rep['dropped_conflicts']} conflicting "
                f"({rep['conflicting_audio_keys']} keys) and {rep['dropped_exact_dups']} exact duplicates; "
                f"clean train: {counts['train']} utts, {durations['train']:.0f}s / {durations['train'] / 3600:.2f}h"
            )

    if lr is None:
        if lora_preset:
            lr = LORA_PRESETS[lora_preset]["lr"]
        elif init_from_pretrained:
            lr = 1e-4
        else:
            lr = 3e-4

    if max_steps is not None:
        sched_max_steps = max_steps
        sched_warmup = (
            warmup_steps if warmup_steps is not None else max(1, int(0.1 * max_steps))
        )
        logger.info(
            f"Step-based training: max_steps={max_steps}, warmup={sched_warmup}, "
            f"sched={scheduler}, lr={lr}, accum={accumulate_grad_batches}"
        )
    else:
        est_microbatches_per_epoch = max(
            1, math.ceil(durations["train"] / (batch_duration * max(1, devices)))
        )
        est_steps_per_epoch = max(
            1, math.ceil(est_microbatches_per_epoch / accumulate_grad_batches)
        )
        sched_max_steps = max_epochs * est_steps_per_epoch
        sched_warmup = (
            warmup_steps
            if warmup_steps is not None
            else max(1, int(0.05 * sched_max_steps))
        )
        logger.info(
            f"Epoch-based training: est {est_microbatches_per_epoch} microbatches/epoch -> "
            f"{est_steps_per_epoch} opt-steps/epoch -> {sched_max_steps} total, "
            f"warmup={sched_warmup}, sched={scheduler}, lr={lr}"
        )

    # Lightning's int val_check_interval counts training microbatches when
    # check_val_every_n_epoch=None; scale by accumulate_grad_batches so the CLI
    # flag consistently denotes optimizer steps.
    val_check_batches = val_check_interval * accumulate_grad_batches
    logger.info(
        f"Validation cadence: every {val_check_interval} opt-steps "
        f"({val_check_batches} microbatches), check_val_every_n_epoch=None"
    )

    monitor_metric = "val_bleu" if task == "ast" else "val_wer"
    monitor_mode = "max" if monitor_metric == "val_bleu" else "min"

    use_gpu = torch.cuda.is_available()
    precision = "bf16-mixed" if use_gpu else "32-true"
    strategy = "ddp" if devices > 1 else "auto"
    logger.info(
        f"Trainer: devices={devices}, strategy={strategy}, precision={precision}, "
        f"accumulate_grad_batches={accumulate_grad_batches}"
    )

    checkpoint_cb = ModelCheckpoint(
        dirpath=run_dir,
        filename=f"{exp_name}_{{step:06d}}",
        save_top_k=1,
        monitor=monitor_metric,
        mode=monitor_mode,
        save_last=True,
        save_on_train_epoch_end=False,
    )
    callbacks = [
        checkpoint_cb,
        LearningRateMonitor(logging_interval="step"),
    ]
    if not no_early_stopping and max_steps is None:
        es_patience = max(10, max_epochs // 5)
        logger.info(
            f"EarlyStopping on {monitor_metric} patience={es_patience} validation passes"
        )
        callbacks.insert(
            1,
            EarlyStopping(
                monitor=monitor_metric, patience=es_patience, mode=monitor_mode
            ),
        )

    trainer_kwargs = dict(
        devices=devices,
        accelerator="gpu" if use_gpu else "cpu",
        strategy=strategy,
        val_check_interval=val_check_batches,
        check_val_every_n_epoch=None,
        precision=precision,
        accumulate_grad_batches=accumulate_grad_batches,
        gradient_clip_val=1.0,
        logger=TensorBoardLogger(save_dir="logs", name=exp_name),
        callbacks=callbacks,
        use_distributed_sampler=False,
    )
    if max_steps is not None:
        trainer_kwargs["max_steps"] = max_steps
        trainer_kwargs["max_epochs"] = -1
    else:
        trainer_kwargs["max_epochs"] = max_epochs
    if limit_train_batches is not None:
        trainer_kwargs["limit_train_batches"] = limit_train_batches

    trainer = L.Trainer(**trainer_kwargs)

    if init_from_pretrained:
        logger.info(f"Loading pretrained model: {init_from_pretrained}")
        if os.path.isfile(init_from_pretrained):
            model = EncDecMultiTaskModel.restore_from(init_from_pretrained)
        else:
            model = EncDecMultiTaskModel.from_pretrained(init_from_pretrained)

        if lora_preset:
            rep = apply_lora(
                model,
                preset=lora_preset,
                r=lora_r,
                alpha=lora_alpha,
                dropout=lora_dropout,
            )
            patch_save_to(model)
            patch_checkpoints(model)
            logger.info(
                f"LoRA {rep['preset']}: r={rep['r']} alpha={rep['alpha']} (scale {rep['scaling']:g}) "
                f"on {rep['layers']} layers; {rep['trainable_params'] / 1e6:.2f}M of "
                f"{rep['base_params'] / 1e6:.0f}M params trainable ({rep['trainable_pct']:.2f}%)"
            )
        elif freeze_encoder:
            model.encoder.freeze()
            logger.info("Encoder frozen: training decoder/head only")

        model.set_trainer(trainer)
        with open_dict(model.cfg):
            model.cfg.optim = OmegaConf.create(
                {
                    "name": "adamw",
                    "lr": lr,
                    "betas": [0.9, 0.98],
                    "weight_decay": 1e-3,
                    "sched": {
                        "name": scheduler,
                        "warmup_steps": sched_warmup,
                        "warmup_ratio": None,
                        "max_steps": sched_max_steps,
                        "min_lr": 1e-6,
                    },
                }
            )
        model.setup_optimization(model.cfg.optim)
        OmegaConf.save(
            model.cfg, os.path.join(run_dir, "resolved_config.yaml"), resolve=True
        )
    else:
        tokenizer_root = tokenizer_root or os.path.join(
            "tokenizers", language_mode, task, f"bpe_{vocab_size}"
        )
        ensure_tokenizers(
            tokenizer_root,
            langs,
            os.path.join(man_base, "train_manifest.json"),
            vocab_size,
            prompt_tokens=prompt_tokens_for_task(task, lang),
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
        mdl.optim.sched.name = scheduler
        mdl.optim.sched.warmup_steps = sched_warmup
        mdl.optim.sched.max_steps = sched_max_steps

        OmegaConf.save(cfg, os.path.join(run_dir, "resolved_config.yaml"), resolve=True)
        logger.info(f"Building model from {config}")
        model = EncDecMultiTaskModel(cfg=mdl, trainer=trainer)

    logger.info(model.summarize())

    data_module = CanaryMultilingualDataModule(
        tokenizer=model.tokenizer,
        prompt_formatter=model.prompt,
        language_mode=language_mode,
        task=task,
        manifests_dir=active_manifests_dir,
        num_workers=num_data_workers,
        batch_size=batch_size,
        batch_duration=batch_duration,
        fault_tolerant=not strict_audio,
        print_batches=print_batches,
        prompt_lang=prompt_lang,
        # The AST |en| source slot: a prompt token with no sub-tokenizer.
        prompt_only_langs=prompt_tokens_for_task(task, lang),
    )

    last_ckpt = os.path.join(run_dir, "last.ckpt")
    ckpt_path = (
        None if no_resume else (last_ckpt if os.path.exists(last_ckpt) else None)
    )
    if ckpt_path:
        logger.info(f"Resuming from {ckpt_path}")
    trainer.fit(model, data_module, ckpt_path=ckpt_path)

    best_nemo_path = os.path.join(run_dir, f"{language_mode}_{task}_best.nemo")
    _restore_best_weights(model, checkpoint_cb.best_model_path, logger)
    logger.info(f"FINISHED TRAINING. Saving best model at {best_nemo_path}")
    model.save_to(best_nemo_path)


if __name__ == "__main__":
    main()
