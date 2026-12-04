# Audit, Model Details, and Local Reproduction Plan

This document summarizes:
1. **Problems spotted** when auditing [`scripts/train_nemo_multitask.py`](file:///home/umoqnier/devel/master/multitask-ast-low-resource/scripts/train_nemo_multitask.py) and [`configs/nemo/multitask_nah_es.yaml`](file:///home/umoqnier/devel/master/multitask-ast-low-resource/configs/nemo/multitask_nah_es.yaml) against the researcher’s setup in [`cli_speech_runpod/`](file:///home/umoqnier/devel/master/multitask-ast-low-resource/cli_speech_runpod).
2. **Model & training details** across your local models and the researcher’s Canary models.
3. **Step-by-step instructions** to reproduce the researcher’s results locally on your **RTX 3090 (24 GB VRAM)** using the NeMo container image (`docker.io/ivanvladimir/canary-asr:0.1.1`).

---

## 1. Problems Spotted (Code & Experimental Audit)

### 1.1 Training From Scratch on Low-Resource Data (4–9 h)
- [`scripts/train_nemo_multitask.py`](file:///home/umoqnier/devel/master/multitask-ast-low-resource/scripts/train_nemo_multitask.py#L372) instantiates `EncDecMultiTaskModel(cfg=mdl, trainer=trainer)` from random weights.
- The researcher’s controlled baseline [`canary_scratch_fleurs_es.yaml`](file:///home/umoqnier/devel/master/multitask-ast-low-resource/cli_speech_runpod/configs/train/canary_scratch_fleurs_es.yaml) (`nvidia/canary-180m-flash` re-initialized from scratch on 8.8 h FLEURS Spanish, run `6rih6ma9` in [`docs/results.md`](file:///home/umoqnier/devel/master/multitask-ast-low-resource/cli_speech_runpod/docs/results.md#L19)) drove training loss down to `0.15` while `val_wer` stayed at **`96.76%`** and `test_wer` degraded to **`121.87%`** after 10,000 steps. Attention-based Conformer-Transformer AED models memorize rather than generalize at <10 h without pretraining.
- By contrast, fine-tuning pretrained `nvidia/canary-1b-flash` reached **`37.08%–37.19%` test WER** on Nahuatl (4.0 h) and **`3.37%–3.70%` test WER** on FLEURS Spanish (8.8 h).

### 1.2 `val_check_interval = 1` Collapse & Missing `check_val_every_n_epoch: null`
- In [`scripts/train_nemo_multitask.py`](file:///home/umoqnier/devel/master/multitask-ast-low-resource/scripts/train_nemo_multitask.py#L313-L318):
  ```python
  if est_microbatches_per_epoch <= val_check_interval:
      val_check_interval = 1
  ```
  Whenever `val_check_interval` exceeds the estimated microbatches per epoch, validation is forced **every single batch**, stalling training with autoregressive decoding.
- Furthermore, [`L.Trainer(...)`](file:///home/umoqnier/devel/master/multitask-ast-low-resource/scripts/train_nemo_multitask.py#L357-L369) does **not** pass `check_val_every_n_epoch=None`. Because Lhotse iterables are unsized, [`canary_1b_ft.yaml`](file:///home/umoqnier/devel/master/multitask-ast-low-resource/cli_speech_runpod/configs/train/canary_1b_ft.yaml#L48-L53) explicitly sets `check_val_every_n_epoch: null` and counts `val_check_interval` in global steps across epochs.

### 1.3 Approximate Step Budgeting & Scheduler Mismatch
- [`scripts/train_nemo_multitask.py`](file:///home/umoqnier/devel/master/multitask-ast-low-resource/scripts/train_nemo_multitask.py#L288-L303) hardcodes `accum_grad_batches = 4`, estimates `est_microbatches_per_epoch = ceil(durations["train"] / batch_duration)`, and sets `sched.max_steps` from that estimate while running the trainer with `max_epochs`. Because Lhotse dynamic bucketing drops/pads clips unpredictably, real step counts drift from the schedule.
- [`configs/nemo/multitask_nah_es.yaml`](file:///home/umoqnier/devel/master/multitask-ast-low-resource/configs/nemo/multitask_nah_es.yaml#L170-L174) uses `InverseSquareRootAnnealing`, whereas [`canary_1b_ft.yaml`](file:///home/umoqnier/devel/master/multitask-ast-low-resource/cli_speech_runpod/configs/train/canary_1b_ft.yaml#L33-L49) drives everything directly in optimizer `max_steps` with `CosineAnnealing`.

### 1.4 Saving Final Weights Instead of Best Checkpoint
- [`scripts/train_nemo_multitask.py`](file:///home/umoqnier/devel/master/multitask-ast-low-resource/scripts/train_nemo_multitask.py#L396-L398) exports `model.save_to(final_model_path)` using the **last** in-memory step after `trainer.fit()`, even if `val_wer` drifted up after peaking mid-run (as happened on FLEURS at step 749).
- [`canary_1b_ft.yaml`](file:///home/umoqnier/devel/master/multitask-ast-low-resource/cli_speech_runpod/configs/train/canary_1b_ft.yaml#L74-L76) sets `always_save_nemo: false`, `save_best_model: true`, and `save_nemo_on_train_end: true` so the final `.nemo` artifact is exported from the **lowest `val_wer` `.ckpt`**.

### 1.5 `use_loss_mask_for_prompt: false`
- [`configs/nemo/multitask_nah_es.yaml`](file:///home/umoqnier/devel/master/multitask-ast-low-resource/configs/nemo/multitask_nah_es.yaml#L15) sets `use_loss_mask_for_prompt: false`, forcing cross-entropy loss to supervise the prompt control tokens as well as the transcript. Canary fine-tuning keeps the checkpoint’s prompt loss masking enabled.

### 1.6 Nahuatl (`azz`) Duplicate/Conflicting Clips & Tokenizer Choice
- [`manifests/azz/asr/train_manifest.json`](file:///home/umoqnier/devel/master/multitask-ast-low-resource/manifests/azz/asr/train_manifest.json) contains 4,800 clips (`23,633 s` / `6.56 h`), but [`cli_speech_runpod/docs/caveats.md`](file:///home/umoqnier/devel/master/multitask-ast-low-resource/cli_speech_runpod/docs/caveats.md#L168-L171) and [`configs/data/azz.yaml`](file:///home/umoqnier/devel/master/multitask-ast-low-resource/cli_speech_runpod/configs/data/azz.yaml#L9-L11) identified **947 pairs of byte-identical audio files** with **943 conflicting transcripts** (from off-by-one ELAN time slots cut to the same range). [`data.py`](file:///home/umoqnier/devel/master/multitask-ast-low-resource/cli_speech_runpod/src/asr/data.py#L150-L159) drops conflicting duplicates (`drop_duplicate_audio: true`), yielding **4.0 h** clean training audio (and `0.73 h` dev / `0.39 h` test).
- Training from scratch also builds a fresh `azz` BPE-256 tokenizer ([`ensure_tokenizers`](file:///home/umoqnier/devel/master/multitask-ast-low-resource/scripts/train_nemo_multitask.py#L106)), losing all pretrained decoder embeddings. The researcher sets `prompt_lang: es` so Canary decodes Nahuatl through its pretrained Spanish subword vocabulary (zero `<unk>` tokens, and ~1/3 of clips code-switch to Spanish).

### 1.7 Environment & Checkpoint Merge Differences
- Your local `.venv` runs **NeMo `3.0.0`** (`torch 2.15.0+cu132`), while the researcher’s container (`nvcr.io/nvidia/nemo:25.07`) runs **NeMo `2.4.1`**.
- Pretrained Canary `.nemo` checkpoints ship with `text_field: answer` and strict 2D bucketing keys (`bucket_duration_bins`, etc.) that silently produce empty targets or drop short clips if not stripped/overridden as [`train.py:_merge_ds`](file:///home/umoqnier/devel/master/multitask-ast-low-resource/cli_speech_runpod/src/asr/train.py#L19-L31) does.

---

## 2. Model Details

### 2.1 Comparison of Architectures & Parameter Counts

| Model / Config | Init | Total Params | Trainable Params | Architecture Details | Tokenizer / Vocab |
|---|---|---|---|---|---|
| **Your Nahuatl config**<br>([`multitask_nah_es.yaml`](file:///home/umoqnier/devel/master/multitask-ast-low-resource/configs/nemo/multitask_nah_es.yaml), [`train_azz_asr.log`](file:///home/umoqnier/devel/master/multitask-ast-low-resource/logs/train_azz_asr.log#L24-L38)) | Scratch | `24.5 M` | `24.5 M` (100%) | **Encoder:** FastConformer (`12` layers, `d_model=256`, `4` heads, `dw_striding` 8x, conv kernel `9`) — `20.2 M`<br>**Transf. Enc:** `0` layers<br>**Decoder:** Transformer (`4` layers, `hidden=256`, `inner=1024`, `4` heads) — `4.3 M`<br>**Head:** `TokenClassifier` — `69.9 K` | Custom aggregate BPE:<br>`spl_tokens` (`11`) + `azz` (`256`) = `267` |
| **Your FLEURS-es config**<br>([`train_fleurs_asr.log`](file:///home/umoqnier/devel/master/multitask-ast-low-resource/logs/train_fleurs_asr.log#L22-L38)) | Scratch | `214 M` | `214 M` (100%) | **Encoder:** `153 M`<br>**Transf. Enc:** `9.5 M`<br>**Decoder:** `51.0 M`<br>**Head:** `TokenClassifier` — `533 K` | Custom aggregate BPE:<br>`spl_tokens` (`11`) + `es` (`1024`) = `1,035` |
| **`nvidia/canary-1b-flash`**<br>(Researcher full FT: [`canary_1b_ft.yaml`](file:///home/umoqnier/devel/master/multitask-ast-low-resource/cli_speech_runpod/configs/train/canary_1b_ft.yaml)) | Pretrained | `884 M` | `884 M` (100%) | FastConformer encoder + Transformer encoder/decoder (8x subsampling, 128-mel features, Canary prompt format, `bf16-mixed`). Merged `.nemo` ~`3.5 GB`; full `.ckpt` ~`10.6 GB`. | Pretrained Canary aggregate BPE (`es` + multilingual + special tokens) |
| **`nvidia/canary-1b-flash` + LoRA**<br>(`attn-ffn-r16`: [`canary_1b_azz_lora.yaml`](file:///home/umoqnier/devel/master/multitask-ast-low-resource/cli_speech_runpod/configs/train/canary_1b_azz_lora.yaml), [`presets.yaml`](file:///home/umoqnier/devel/master/multitask-ast-low-resource/cli_speech_runpod/configs/lora/presets.yaml)) | Pretrained (base frozen) | `884 M` base + `16.4 M` LoRA | `16.4 M` (**1.9%**) | **296** wrapped `nn.Linear` layers:<br>• Encoder `self_attn.linear_{q,k,v,out}` & `feed_forward{1,2}.linear{1,2}`<br>• Decoder `first/second_sub_layer.{query_net,key_net,value_net,out_projection}` & `third_sub_layer.dense_{in,out}`<br>**Hyperparams:** `r=16`, `alpha=32` (scale `2.0`), `dropout=0.05`, `lr=1.0e-3`. Resumable `.ckpt` ~`200 MB`; merged `.nemo` ~`3.5 GB`. | Same pretrained Canary `es` tokenizer (`prompt_lang: es`) |
| **`nvidia/canary-180m-flash`**<br>([`canary_scratch_fleurs_es.yaml`](file:///home/umoqnier/devel/master/multitask-ast-low-resource/cli_speech_runpod/configs/train/canary_scratch_fleurs_es.yaml) / LoRA [`presets.yaml`](file:///home/umoqnier/devel/master/multitask-ast-low-resource/cli_speech_runpod/configs/lora/presets.yaml#L30-L31)) | Pretrained or Re-init (`reinit_weights`) | `183 M` | `183 M` (full) or `5.6 M` (**3.1%**, LoRA `176` layers) | Same FastConformer-Transformer AED structure scaled down to ~183 M. LoRA `.ckpt` ~`72 MB`. | Same pretrained Canary aggregate BPE |

### 2.2 VRAM Scaling & Optimizer/Hyperparameter Profile
From [`canary_1b_ft.yaml`](file:///home/umoqnier/devel/master/multitask-ast-low-resource/cli_speech_runpod/configs/train/canary_1b_ft.yaml#L15-L23) and [`docs/results.md`](file:///home/umoqnier/devel/master/multitask-ast-low-resource/cli_speech_runpod/docs/results.md#L13-L25):
- **VRAM formula (1B Full FT, `bf16-mixed`):** `~18.6 GB` fixed (weights + FP32 master grads + AdamW states) + **`~54 MB` per second of audio** in `batch_duration`:
  - `360 s` → `37.6–38.1 GB` peak
  - `720 s` → `57.6–58.7 GB` peak
  - `900 s` → `66.1 GB` peak
- **VRAM formula (1B LoRA `attn-ffn-r16`):** Eliminates `~10.6 GB` of frozen base gradients/AdamW states (`58.9 GB` peak at `900 s` → ~`8–10 GB` fixed + `~54 MB/s` activations).
  - At **`batch_duration: 90 s` + `accumulate_grad_batches: 10`** (same `900 s` effective step), peak VRAM is ~`13–15 GB`, fitting comfortably inside your **24 GB RTX 3090**.
- **VRAM (180M Full FT/Scratch):** `20.3–22.0 GB` peak at `720 s` (`~200 s` fits easily under `12 GB`).

### 2.3 Researcher Benchmark Targets ([`docs/results.md`](file:///home/umoqnier/devel/master/multitask-ast-low-resource/cli_speech_runpod/docs/results.md))

| Run | Dataset | Model | Effective Batch × Steps | Best `val_wer` | Test WER / CER | Peak VRAM |
|---|---|---|---|---|---|---|
| `om0peboe` | FLEURS `es_419` (8.8 h) | `canary-1b-flash` Full FT (`lr=5e-5`) | `360 s × 500` | `5.98%` (step 499) | **3.37% / 1.35%** | `37.9 GB` |
| `rbriary3` | FLEURS `es_419` (8.8 h) | `canary-1b-flash` Full FT (`lr=5e-5`) | `720 s × 1,500` | `6.11%` (step 749) | `3.70% / 1.45%` | `58.7 GB` |
| `6rih6ma9` | FLEURS `es_419` (8.8 h) | `canary-180m-flash` **Scratch** (`lr=1e-3`) | `720 s × 10,000` | `96.76%` (step 2999) | `121.87% / 112.13%` | `22.0 GB` |
| `vry23xru` | Nahuatl `azz` (4.0 h clean) | `canary-1b-flash` Full FT (`lr=1e-4`) | `900 s × 800` | `37.24%` (step 759) | **37.19% / 15.74%** | `66.1 GB` |
| `b1pjbmf4` | Nahuatl `azz` (4.0 h clean) | `canary-1b-flash` **LoRA `attn-ffn-r16`** (`lr=1e-3`) | `900 s × 800` | `37.00%` (step 799) | **37.08% / 15.40%** | `58.9 GB` |

*(Note: on FLEURS, `val_wer` is scored with punctuation/case while `asr eval` test WER strips punctuation/case unless `--pnc` is passed; on `azz`, transcripts are already lowercase without punctuation so `val_wer` and `test_wer` match.)*

---

## 3. Local Machine Constraints & Adjustments

Verified on this host:
- **GPU:** `NVIDIA GeForce RTX 3090` (`24,576 MiB` VRAM, Ampere compute `8.6`, supports `bf16-mixed`). Close other GPU processes (e.g., `unsloth_studio` holding ~344 MiB) before training.
- **System RAM:** `31 GiB` total (`~14 GiB` available) → override `model.train_ds.num_workers=4` (down from `8`).
- **Disk:** `/mnt/7ea6676a-0ff8-4bd5-9d9a-b8bbb20671cf` (Docker `data-root`) has `1.7 TB` free; `/home` has `245 GB` free.
- **Container runtime:** Only `docker` (`+ nvidia-ctk`) is installed, not `podman`. Replace `podman` + `--device nvidia.com/gpu=all` with `docker run --gpus all --shm-size=8g`.
- **Disable `localdisk` staging:** Set `-e ASR_LOCAL_DIR=""` so [`localdisk.py`](file:///home/umoqnier/devel/master/multitask-ast-low-resource/cli_speech_runpod/src/asr/localdisk.py#L37-L39) reads/writes `/workspace` directly without redundant NVMe copies.

---

## 4. Step-by-Step Local Reproduction Guide

All commands below assume you start in `cli_speech_runpod/`:

```bash
cd /home/umoqnier/devel/master/multitask-ast-low-resource/cli_speech_runpod
mkdir -p workspace
```

### Step 1: Pull and Verify the NeMo Container Image
```bash
docker pull docker.io/ivanvladimir/canary-asr:0.1.1

# Verify CUDA/GPU visibility inside Docker
docker run --rm --gpus all docker.io/ivanvladimir/canary-asr:0.1.1 nvidia-smi
```
*(To build from source after local edits: `make image CONTAINER=docker` using [`Containerfile`](file:///home/umoqnier/devel/master/multitask-ast-low-resource/cli_speech_runpod/Containerfile).)*

### Step 2: Run Smoke & Overfit Sanity Checks Inside the Container
```bash
# 2a. Build small CIEMPIESS smoke data into ./workspace/data/smoke
docker run --rm \
  -v "$PWD/workspace:/workspace" -v "$PWD:/src" -w /src \
  -e ASR_WORKSPACE=/workspace -e HF_HOME=/workspace/cache/hf \
  docker.io/ivanvladimir/canary-asr:0.1.1 \
  python -m asr.cli prepare configs/data/smoke.yaml

# 2b. Smoke train + eval inside the RunPod image
docker run --rm --gpus all --shm-size=8g \
  -v "$PWD/workspace:/workspace" -v "$PWD:/src" -w /src \
  -e EXP_CFG=configs/train/smoke.yaml \
  -e EXP_NAME=smoke \
  -e WANDB_MODE=offline -e ASR_LOCAL_DIR="" -e PRUNE_CKPTS=0 -e IOBENCH_MB=0 \
  docker.io/ivanvladimir/canary-asr:0.1.1

# 2c. Overfit check (32 clips, 200 steps; val_wer should approach 0)
docker run --rm --gpus all --shm-size=8g \
  -v "$PWD/workspace:/workspace" -v "$PWD:/src" -w /src \
  -e EXP_CFG=configs/train/overfit.yaml \
  -e EXP_NAME=overfit \
  -e WANDB_MODE=offline -e ASR_LOCAL_DIR="" -e PRUNE_CKPTS=0 -e IOBENCH_MB=0 \
  docker.io/ivanvladimir/canary-asr:0.1.1
```

### Step 3: Prepare the Datasets (`fleurs_es` and `azz`)

#### A. FLEURS Spanish (`fleurs_es`)
Streams `google/fleurs` (`es_419`, ~2.9 GB parquet) and writes 16 kHz WAVs + Canary manifests into `/workspace/data/fleurs_es`:
```bash
docker run --rm \
  -v "$PWD/workspace:/workspace" -v "$PWD:/src" -w /src \
  -e ASR_WORKSPACE=/workspace -e HF_HOME=/workspace/cache/hf \
  docker.io/ivanvladimir/canary-asr:0.1.1 \
  bash -c "python -m asr.cli prepare configs/data/fleurs_es.yaml && python -m asr.cli stats /workspace/data/fleurs_es"
```

#### B. Highland Puebla Nahuatl (`azz`)
[`configs/data/azz.yaml`](file:///home/umoqnier/devel/master/multitask-ast-low-resource/cli_speech_runpod/configs/data/azz.yaml) points to `data/azz_asr/manifests/*.jsonl`, which is absent locally. Create `cli_speech_runpod/configs/data/azz_local.yaml` pointing to your parent repo’s manifests while keeping all researcher cleaning flags (`prompt_lang: es`, `pnc: false`, `write_audio: true`, `drop_duplicate_audio: true`, `relative_paths: true`):

```yaml
language: azz
prompt_lang: es
pnc: false
sample_rate: 16000
write_audio: true
drop_duplicate_audio: true
min_duration: 0.3
max_duration: 40.0
source: manifest
text_field: text
output_dir: /workspace/data/azz
relative_paths: true
splits:
  train: { path: /repo/manifests/azz/asr/train_manifest.json }
  dev:   { path: /repo/manifests/azz/asr/val_manifest.json }
  test:  { path: /repo/manifests/azz/asr/test_manifest.json }
```

Because `manifests/azz/asr/*.json` contains absolute host paths (`/home/umoqnier/...`), bind-mount `$REPO_ROOT` at both `/repo` and `$REPO_ROOT` during `prepare` so it emits portable relative-path 16 kHz WAVs under `workspace/data/azz/`:

```bash
REPO_ROOT="$(dirname "$PWD")"
docker run --rm \
  -v "$PWD/workspace:/workspace" \
  -v "$PWD:/src" \
  -v "$REPO_ROOT:/repo:ro" \
  -v "$REPO_ROOT:$REPO_ROOT:ro" \
  -w /src \
  docker.io/ivanvladimir/canary-asr:0.1.1 \
  bash -c "python -m asr.cli prepare configs/data/azz_local.yaml && python -m asr.cli stats /workspace/data/azz"
```

### Step 4: Reproduce the Researcher’s Experiments (24 GB VRAM Overrides)

Note on gradient accumulation: in Lightning, `max_steps`, `val_check_interval`, and `sched.warmup_steps` count **optimizer steps** (so they stay unchanged), whereas `limit_train_batches` counts **microbatches** (multiply it by `accumulate_grad_batches`).

#### Experiment 1 — Nahuatl (`azz`) 1B LoRA (`b1pjbmf4`, target `~37.1%` test WER)
First run a quick 20-step VRAM sanity check (`trainer.max_steps=20`), delete `workspace/runs/canary1b-azz-lora-attn-ffn-r16`, then run the full 800 steps:

```bash
docker run --rm --gpus all --shm-size=8g \
  -v "$PWD/workspace:/workspace" -v "$PWD:/src" -w /src \
  -e EXP_CFG=configs/train/canary_1b_azz_lora.yaml \
  -e EXP_NAME=canary1b-azz-lora-attn-ffn-r16 \
  -e EVAL_MANIFESTS=/workspace/data/azz/test_manifest.json \
  -e HYDRA_OVERRIDES="model.train_ds.batch_duration=90 model.train_ds.num_workers=4 trainer.accumulate_grad_batches=10 trainer.limit_train_batches=400" \
  -e WANDB_MODE=offline -e ASR_LOCAL_DIR="" -e PRUNE_CKPTS=0 -e IOBENCH_MB=0 \
  docker.io/ivanvladimir/canary-asr:0.1.1
```
*(If VRAM is tight with `batch_duration=90`, use `batch_duration=60 trainer.accumulate_grad_batches=15 trainer.limit_train_batches=600`.)*

#### Experiment 2 — FLEURS Spanish (`fleurs_es`)
- **2a. Zero-shot baseline (`nvidia/canary-1b-flash` without fine-tuning):**
  ```bash
  docker run --rm --gpus all \
    -v "$PWD/workspace:/workspace" -v "$PWD:/src" -w /src \
    -e HF_HOME=/workspace/cache/hf -e NEMO_CACHE_DIR=/workspace/cache/nemo \
    docker.io/ivanvladimir/canary-asr:0.1.1 \
    python -m asr.cli eval nvidia/canary-1b-flash /workspace/data/fleurs_es/test_manifest.json \
      --out /workspace/runs/eval/canary1b-base-fleurs-es/test_pred.json
  ```

- **2b. 1B LoRA fine-tuning (24 GB equivalent of `canary_1b_fleurs_es.yaml`):**
  ```bash
  docker run --rm --gpus all --shm-size=8g \
    -v "$PWD/workspace:/workspace" -v "$PWD:/src" -w /src \
    -e EXP_CFG=configs/train/canary_1b_fleurs_es.yaml \
    -e EXP_NAME=canary1b-fleurs-es-lora \
    -e EVAL_MANIFESTS=/workspace/data/fleurs_es/test_manifest.json \
    -e HYDRA_OVERRIDES="name=canary1b-fleurs-es-lora lora.preset=attn-ffn-r16 model.train_ds.batch_duration=90 model.train_ds.num_workers=4 trainer.accumulate_grad_batches=10 trainer.limit_train_batches=1000" \
    -e WANDB_MODE=offline -e ASR_LOCAL_DIR="" -e PRUNE_CKPTS=0 -e IOBENCH_MB=0 \
    docker.io/ivanvladimir/canary-asr:0.1.1
  ```
  *(Optional: swap `init_from_pretrained=nvidia/canary-180m-flash` without `lora.preset` to test full fine-tuning of the 183M model on 24 GB.)*

- **2c. 180M from-scratch baseline (`canary_scratch_fleurs_es.yaml`):**
  ```bash
  docker run --rm --gpus all --shm-size=8g \
    -v "$PWD/workspace:/workspace" -v "$PWD:/src" -w /src \
    -e EXP_CFG=configs/train/canary_scratch_fleurs_es.yaml \
    -e EXP_NAME=canary180m-scratch-fleurs-es \
    -e EVAL_MANIFESTS=/workspace/data/fleurs_es/test_manifest.json \
    -e HYDRA_OVERRIDES="model.train_ds.batch_duration=180 model.train_ds.num_workers=4 trainer.accumulate_grad_batches=5 trainer.limit_train_batches=2500" \
    -e WANDB_MODE=offline -e ASR_LOCAL_DIR="" -e PRUNE_CKPTS=0 -e IOBENCH_MB=0 \
    docker.io/ivanvladimir/canary-asr:0.1.1
  ```

### Step 5: Inspect & Sync Results
- Best `.nemo` checkpoints land in `cli_speech_runpod/workspace/runs/<exp_name>/.../checkpoints/*.nemo`.
- Evaluation predictions and WER/CER scores land in `cli_speech_runpod/workspace/runs/eval/<exp_name>/test_manifest_pred.json`.
- Upload offline W&B logs later with:
  ```bash
  uv run --project cli_speech_runpod wandb sync --sync-all cli_speech_runpod/workspace/runs/wandb/
  ```

---

## 5. Best Practices to Port Back to Your Multitask (`asr` + `ast`) Pipeline

1. **Standardize on the NeMo 25.07 container** (`NeMo 2.4.1`) for all training and evaluation.
2. **Start from pretrained Canary + LoRA (or full FT on ≥80 GB GPUs)** instead of training 24M–214M models from random initialization on <10 h datasets.
3. **Deduplicate conflicting audio** before training (`drop_duplicate_audio: true`) and resample once to 16 kHz WAVs.
4. **Fix trainer mechanics** in [`scripts/train_nemo_multitask.py`](file:///home/umoqnier/devel/master/multitask-ast-low-resource/scripts/train_nemo_multitask.py):
   - Set `check_val_every_n_epoch=None` and remove the `val_check_interval = 1` fallback.
   - Drive training and `CosineAnnealing` directly with explicit optimizer `max_steps` (and `trainer.accumulate_grad_batches`) instead of `max_epochs` duration estimates.
   - Export `.nemo` from `checkpoint_callback.best_model_path`, never the final step.
   - Keep `use_loss_mask_for_prompt: true`.
