# Audit of `scripts/train_nemo_multitask.py` vs. the researcher's `cli_speech_runpod/` pipeline

Findings from comparing our from-scratch FastConformer pipeline against the researcher's
Canary fine-tuning pipeline. All claims below were verified against the **installed** runtime
(NeMo **3.0.0**, Lightning 2.4.0, lhotse 1.33.0 in `.venv/lib/python3.12/site-packages/` — *not*
the vendored 3.1.0 `nemo_speech/` tree), our manifests in `manifests/azz/asr/`, and our
TensorBoard logs in `logs/fastconformer_aed_azz_asr_bpe256/version_1`.

**TL;DR:** The pipeline is structurally correct (dataset/collation faithfully mirrors NeMo's
`PromptedAudioToTextLhotseDataset`; optimizer/precision/clip match the researcher's recipe). The
result gap is **dominated by model choice** (from-scratch 24.5M vs. fine-tuned 884M Canary), but
there is one **real data bug** (31% of train entries are duplicate audio with conflicting
transcripts), one **confirmed scheduler bug** (lr pinned to the floor for the back ~45% of the
run), and a **validation/checkpoint cadence misconfiguration** that hurts best-model selection.

---

## 1. Key differences (ranked by expected impact)

| # | Difference | Ours | Researcher | Expected impact |
|---|------------|------|------------|-----------------|
| 1 | **Model** | FastConformer-Transformer ~24.5M params, **trained from scratch** ([`train_nemo_multitask.py`](scripts/train_nemo_multitask.py) `EncDecMultiTaskModel(cfg=mdl)`) | `nvidia/canary-1b-flash` (884M) **fine-tuned** (or LoRA r16 @ lr 1e-3, 3.4× faster, same WER) | **Dominant.** Our own TB: best `val_wer` **0.98** @ step 1951, ending **1.29** (>100% = degenerate insertions). Their [`docs/caveats.md`](cli_speech_runpod/docs/caveats.md) documents a from-scratch attempt failing identically (~97%+ val WER). |
| 2 | **Duplicate-label contamination** | none | `drop_duplicate_audio: true` ([`src/asr/data.py`](cli_speech_runpod/src/asr/data.py)) | **Real bug** — see §2.1. Measured in `manifests/azz/asr/`: **1490/4799 (31.0%)** train, **128/599 (21.3%)** val, **268/599 (44.7%)** test entries are byte-identical audio with *conflicting* transcripts (947 duplicated recordings, 1894 entries involved; OpenSLR 92 ELAN off-by-one). They drop **all** copies of every conflicting audio; we train and eval on them. |
| 3 | **Tokenizer / language token** | self-trained BPE-256 on 6.5 h + a fresh `azz` spl-token (`ensure_tokenizers`) | pretrained `es` tokenizer via `prompt_lang: es` in [`configs/data/azz.yaml`](cli_speech_runpod/configs/data/azz.yaml) (full char coverage, ~3.4 tok/word) | Medium-high. A 256-symbol BPE learned from 6.5 h of duplicate-plagued text is a weak target space; Canary's `es` tokenizer already segments Nahuatl cleanly. |
| 4 | **LR schedule length** | `sched.max_steps` *estimated* from raw durations → too short (bug §2.2) | explicit `max_steps: 800` cap | Medium. |
| 5 | **Batch/val cadence** | `batch_duration: 60` s, val every 100 microbatches on 600 utts | 360–900 s, val every 80 steps | Throughput + GPU idle during frequent small-val passes (their caveat #1 is about exactly this). |
| 6 | **Seeding** | none | `seed_everything(1234)` | Reproducibility only, not quality. |

Splits themselves are clean: I MD5-hashed the audio files — **zero** recording leakage between
train/val/test. The duplicates are *within* each split. Split durations: 6.56 h / 1.01 h / 0.91 h.

---

## 2. Bugs found in `scripts/train_nemo_multitask.py`

### 2.1 Duplicate audio with conflicting transcripts (data, not script)

Reproduction (hash audio files across all three manifests):

- 947 distinct recordings appear more than once (always exactly 2 entries).
- Entries whose audio also appears with a **different** transcript:
  train **1490/4799**, val **128/599**, test **268/599**.
- Effect at eval: up to ~45% of the test set is inherently ambiguous — the reference may
  contradict itself for the same waveform. Researcher's `docs/caveats.md` describes the same
  947 pairs and drops all copies of conflicting audios before training/eval.

### 2.2 Scheduler `max_steps` underestimate — **confirmed in TB** (L296–303)

```python
est_microbatches_per_epoch = max(
    1, math.ceil(durations["train"] / (batch_duration * max(1, devices)))
)
```

This divides **raw** audio seconds by the batch budget, but lhotse's `TimeConstraint` is built
with `quadratic_duration=15` (NeMo 3.0.0
`nemo/collections/common/data/lhotse/dataloader.py` ~L795), which charges each cut
`dur + dur²/15` against the budget (lhotse `dataset/sampling/base.py` L443–449). With our
duration distribution the real microbatches/epoch are **~1.3–1.8×** the estimate, so the cosine
schedule believes the run ends at step 5000 when it actually runs to ~9063.

**Evidence** (`logs/fastconformer_aed_azz_asr_bpe256/version_1`, warmup 250 / max_steps 5000 per
`models/azz_asr_5h_bpe256/.../resolved_config.yaml`): lr reaches `min_lr` = 1e-6 at step **5049**
and is dead flat for the last **~4000 of 9063 steps**. The L296 comment ("verify vs real step
count in TB") — it did not match.

### 2.3 Validation/checkpoint unit mismatch (L339)

`val_check_interval` counts **microbatches** (Lightning `_should_check_val_fx`,
`loops/training_epoch_loop.py` L418–444), but `ModelCheckpoint(every_n_train_steps=val_check_interval)`
compares against `trainer.global_step` = **optimizer steps**
(`callbacks/model_checkpoint.py` L298), which is ÷4 with `accum_grad_batches = 4`. So "every 100"
means *validate* every 100 microbatches but *candidate-save* every 100 optimizer steps = every
400 microbatches — 3 of every 4 validations can never produce a best-ckpt candidate.

### 2.4 `check_val_every_n_epoch` left at Lightning default `1`

The researcher explicitly sets `null` (their caveat: otherwise cadence is per-epoch). Related
risk: `loops/fit_loop.py` L274–282 **raises** `ValueError` when int `val_check_interval` > actual
batches/epoch while `check_val_every_n_epoch` is not `None` — the NeMo-lhotse *train* dataloader
here is sized, so when the §2.2 estimate overshoots the real epoch length, the L313–318 fallback
(which rides on the same bad estimate) fails to catch it and setup crashes.

### 2.5 Stale resume: `exp_name` omits hyperparameters (L322)

```python
exp_name = f"fastconformer_aed_{language_mode}_{task}_bpe{vocab_size}"
```

Changing lr / batch_duration / scheduler silently resumes the old optimizer + global step from
the same `models/<exp_name>/`. The researcher's `docs/caveats.md` documents hitting this exact trap.

### 2.6 Cosmetic

- `torch.set_float32_matmul_precision("medium")` twice (L241 and L246).
- `ensure_tokenizers` L128–135: three separate `json.loads(line)` passes per line + open() `TODO`
  (no context manager).

---

## 3. Checked and cleared (not bugs — do not re-litigate)

- `data/dataset.py` collation, EOS handling, prompt formatting match installed NeMo 3.0.0
  (`nemo/collections/asr/data/audio_to_text_lhotse_prompted.py` `__getitem__` /
  `_collate_tokens`, `collate_vectors` right-pad) — plus we add a sensible empty-prompt guard.
- `build_special_tokenizer` correctly prepends `DEFAULT_TOKENS`
  (`nemo/collections/asr/parts/tokenizers/canary_tokenizer.py` L36/L176).
- `val_wer` metric key exists (`multi_validation_epoch_end` in `aed_multitask_models.py`) —
  `monitor=` works.
- SpecAugment **is** applied (model-side, `aed_multitask_models.py` installed L776) despite the
  dataset TODO.
- Explicit `sched.max_steps` correctly sidesteps NeMo's `t_max_epochs`/None-dataloader
  silent-skip path (`nemo/core/optim/lr_scheduler.py` ~L906) — the L292 comment is right.
- Custom `bucket_duration_bins` don't drop cuts (`bucket_batch_size` unset → plain
  `TimeConstraint`, no `BucketingFilter` in NeMo 3.0.0 `dataloader.py` L789–799); all durations
  (min 0.31 s, max 29.8 s) are inside the 0.1/40 filters.
- Optimizer/betas/weight-decay/gradient-clipping/precision identical to the researcher's recipe.

---

## 4. Honest caveat when comparing numbers

Our val WER is on normalized lowercase text (pnc=no); the researcher's **37.2% test WER /
15.7% CER** ([`docs/results.md`](cli_speech_runpod/docs/results.md)) is on their normalized test
set too, but their *val* WER is on cased text (their own caveat) — don't compare that number to
ours. Even so, 37% vs. 98–129% is mostly the 1B-pretrained-vs-24M-scratch gap.

A fair statement of the audit: **fixing everything above probably will not close the gap by
itself; switching to Canary fine-tuning will.** The bugs matter because they make the
from-scratch numbers worse *and less reproducible* than they need to be.

Environment wrinkle: the vendored `nemo_speech/` tree is 3.1.0 and the researcher's pod ran
NeMo 2.4.1, but **our runs use installed 3.0.0** in `.venv` — all line references above are
against the installed copy.

---

## 5. Suggested minimal fixes (priority order)

1. **Dedup** in `data/processors.py` / `build_datasets.py`: group manifest entries by
   (audio hash, `num_samples`); drop **all** entries whose audio has ≥2 distinct transcripts
   (researcher semantics). Regenerate manifests so val/test are deduped too.
2. **Scheduler**: set `trainer.max_steps = mdl.optim.sched.max_steps` so estimate and reality
   can't diverge (pick a deliberate budget), or measure real cadence from epoch 1 via a callback
   and set the schedule from that. Keep warmup = 5% of the total.
3. Pass `check_val_every_n_epoch=None` and align checkpoint cadence with validation
   (`every_n_train_steps = val_check_interval // accum_grad_batches`), or drop
   `every_n_train_steps` and rely purely on `monitor="val_wer"` + `save_top_k`.
4. `L.seed_everything(args.seed)` before model/data setup.
5. Include lr / batch_duration / schedule in `exp_name` (or timestamp it and point
   `last_version` deliberately).
6. Optional experiment knob: `--prompt-lang es` — train the azz target through the existing
   Spanish language token to approximate the researcher's tokenizer advantage while staying
   from-scratch.
