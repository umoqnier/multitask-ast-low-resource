# multitask-ast-low-resource

Repositorio with scripts that build multitask (ASR + AST) models focusing in low-resource languages.

## Quick start (Makefile)

Run `make help` for the full target list. The Makefile assumes the repo's `.venv`
for the lightweight targets (`uv sync` once; `make sync` re-syncs it).

**Training runs inside the researcher's container image**
(`docker.io/ivanvladimir/canary-asr:0.1.1`, NeMo **2.4.1**), so results are
comparable with theirs. The repo `.venv` has NeMo 3.0.0 — use it only on
purpose: `make train USE_IMAGE=0`. Container runs mount the repo at `/src`
(plus the host paths the manifests/audio resolve through — `datasets/nahuatl`
is a per-host symlink whose target must be in `DATA_ROOTS` for container
runs) and reuse the host Hugging Face cache + exported `HF_TOKEN`.

Training knobs (defaults are desktop-sized; override per command or in a
git-ignored `make.conf` — the research server's full contents are in the
"Run on the server" section). Targets ending in `-server` run the same
command on both server GPUs:

`TASK` `LANG_MODE` `DEVICES` `NUM_WORKERS` `BATCH_DUR` `VAL_EVERY` `ACCUM`
`VAL_BATCH` `TRAIN_ARGS`, and for pretrained runs `INIT` `LORA` `PROMPT_LANG`.
`TRAIN_ARGS` is appended last and always wins (click takes the last flag), so
use it to override anything a preset sets.

```bash
make test                       # self-check suites (data, manifests, training fixes)
make stats LANG_MODE=azz TASK=asr   # manifest counts/hours/missing-audio

# From scratch (FastConformer baseline)
make train TRAIN_ARGS='--max-steps 5000'
make train-server               # same on both server GPUs

# Pretrained Canary fine-tuning (in-image; export HF_TOKEN in your shell first)
make canary-lora TRAIN_ARGS='--max-steps 150 --val-check-interval 25'   # small LoRA test
make canary-lora                # researcher recipe: 800 steps, batch 10x90 s
make canary-lora-server         # same on 2 GPUs (pass --accumulate-grad-batches 5
                                # in TRAIN_ARGS to keep the effective batch at ~900 s)
make canary-server TASK=ast     # full FT, 24 GB-safe defaults (see "Fitting a full
                                # fine-tune in 24 GB"); pilot it first with
                                # make canary-pilot TASK=ast
make canary INIT=nvidia/canary-180m-flash TRAIN_ARGS='--max-steps 150'   # full FT, 180m

# Data
make build LANG_MODE=azz TASK=asr
make package                    # reproducible audio+manifest tarballs
```

### Evaluate a Canary model

Run per-task WER, CER, SacreBLEU, chrF2++, and multilingual BERTScore against a
test manifest. Pass a fine-tuned `.nemo` archive (full fine-tune, merged LoRA,
or from-scratch), a Lightning `.ckpt` (full or slim LoRA), or omit `--model`
to evaluate `--base-model`:

```bash
make eval EVAL_ARGS='--manifest manifests/azz/asr/test_manifest.json \
  --model models/canary_1b_flash_azz_asr_lora_attn-ffn-r16/azz_asr_best.nemo \
  --prompt-lang es \
  --output-json results/azz_asr.json'
```

Omit `--model` to evaluate `--base-model` (`nvidia/canary-1b-flash` by default).
Pass `--prompt-lang es` for ASR manifests whose language (e.g. `azz`) is absent
from pretrained Canary's tokenizer, matching training. By default evaluation scores
normalized text (`no-pnc`) and writes per-utterance JSONL predictions (`pred_text`)
alongside `--output-json`; pass `--pnc` to preserve punctuation & capitalization,
`--baseline` to evaluate and save base-model vs fine-tuned results separately,
and `--max-samples` to limit quick runs.
Prediction caches are reused only when the model, manifest, and decoding options
match the cache metadata; stale caches are regenerated.

Runs resume automatically from `models/<exp_name>/last.ckpt`; use `--no-resume`
(in `TRAIN_ARGS`) for a fresh run, and `--exp-name` to isolate experiments.

AST manifests prompt the Canary-native pair `en->es` (`source_lang: en`,
`target_lang: es`): Canary has no `<|azz|>` token and none are added, so the
source slot uses the default `|en|` (the researcher's own que/fleurs builders
do the same). The spoken language is kept in the manifest's `lang` field; ASR
manifests use the real language on both slots and need `--prompt-lang es` only
when fine-tuning a pretrained Canary (`make canary*` passes it).

`|en|` is already in Canary's vocabulary, so the pretrained path needs nothing
extra. Only **from-scratch AST** (`make train TASK=ast`, the FastConformer
baseline) builds its own `spl_tokens`, and `prompt_tokens_for_task()` is what
puts `|en|` in it — the AST smoke run is the test that covers it.

### Training curves & logs

Each run is keyed by its experiment name (`<exp>` below, printed at startup):

- **Curves** — TensorBoard events in `logs/<exp>/version_N/` (val_wer/val_bleu,
  train/val loss, learning rate). Open them with `make board` →
  http://localhost:6006 (on the server: `ssh -L 6006:localhost:6006 server`,
  then run `make board` there).
- **Console log** — `logs/<exp>.log` (dedup report, cadence info, per-step
  progress, resume notices).
- **Artifacts** — `models/<exp>/`: `resolved_config.yaml` (exact hyperparams of
  the run), the best `.ckpt`, `last.ckpt` (resume point), the deduped manifests
  under `clean_manifests/`, and `<lang>_<task>_best.nemo` (the exported model,
  LoRA merged in).

`make clean` removes caches, `smoke_*` and `pilot_*` runs only.

Container runs need a GPU visible to podman/docker (`nvidia-container-toolkit`;
`GPU=` forces CPU-only). `make smoke` is the fast from-scratch pipeline check
in the same image.

### Run on the server (2× RTX A5000 24 GB, i9-14900)

Data gets to the server via the packager. On the desktop, build the manifests
and the tarball, then copy it over:

```bash
make build LANG_MODE=azz TASK=ast
make package LANG_MODE=azz TASK=ast
scp packages/azz_ast.tar server:multitask-ast-low-resource/packages/
```

One-time setup on the server:

```bash
git clone <this repo> && cd multitask-ast-low-resource && uv sync
podman pull docker.io/ivanvladimir/canary-asr:0.1.1
# one-time GPU setup for rootless podman (CDI device list; regenerate after
# driver updates). Verify: podman run --rm --device nvidia.com/gpu=all <image> nvidia-smi
sudo nvidia-ctk cdi generate --output=/etc/cdi/nvidia.yaml
export HF_TOKEN=...                 # in ~/.zshrc
cat > make.conf <<'EOF'
DEVICES = 2
DATA_ROOTS =            # see below: the dir the datasets/nahuatl symlink resolves to
NUM_WORKERS = 4         # 2 DDP procs x 4 workers; drop to 1 if the kernel OOM-kills
                        # dataloader workers (33 GB RAM is the tight constraint)
ENV = OMP_NUM_THREADS=4 # intra-op threads per proc (24 cores / 2 GPUs)
NET = host              # rootless podman + no /dev/net/tun (see below)
EOF
make unpack LANG_MODE=azz TASK=ast  # extract the tarball -> audio/ + manifests/azz/ast/
make test
make stats TASK=ast                 # then: sanity check on the AST data
make smoke TASK=ast LANG_MODE=azz
```

`datasets/nahuatl` is **not tracked** — it's a per-host symlink to wherever
the raw recordings live (create it yourself: `ln -s /path/to/nahuatl
datasets/nahuatl`, or `make unpack` and point it at `audio/datasets/nahuatl`
under the repo). Container runs get bind mounts, not symlinks, so `DATA_ROOTS`
in `make.conf` must list the directory that `readlink -f datasets/nahuatl`
resolves to (or its mount root) — otherwise `make stats` passes on the host,
which follows symlinks, and the container run dies on "references missing
audio". With `make unpack` the audio lives inside the repo and `DATA_ROOTS`
stays empty.

`NET = host` is needed when rootless podman cannot create its userspace
network: without the `tun` kernel module the run dies before Python starts with
`pasta failed ... Failed to open() /dev/net/tun`. The container only needs the
network to download the `.nemo` checkpoints, and those are cached in the mounted
`~/.cache/huggingface`, so a warm cache works offline. (To keep podman's default
networking instead: `sudo modprobe tun` and add `tun` to `/etc/modules-load.d/`.)

Full fine-tune, AST (`make canary-server` presets the 24 GB-safe sizing below):

```bash
make canary-server TASK=ast   # 30s x 2 accumulation, val batch 4, 6000 steps, val every 600
```

If GPU utilization looks starved (no NVLink → PCIe all-reduce), run two
independent single-GPU runs instead: drop `-server` and double to
`--max-steps 12000 --val-check-interval 1200`.

### Fitting a full fine-tune in 24 GB

A full fine-tune of Canary-1B costs **~18.6 GB per GPU** (fp32 master weights +
fp32 grads + AdamW moments + bf16 weights) *before any activations*, and **DDP
does not shard that** — each A5000 holds a full copy, then adds gradient buckets
(~1.8 GB bf16) and NCCL buffers. That is why batch sizes that work on one card
OOM under DDP, and why the researcher's cloud recipe (900 s audio batches, needs
≥ 80 GB) has to shrink: their 24 GB config
(`cli_speech_runpod/configs/train/canary_1b_azz_local.yaml`) uses 60 s and
estimates ~22 GB peak, which a bare 3090 tolerates and a DDP rank does not.

`make canary` / `canary-server` therefore default to **`--batch-duration 30
--accumulate-grad-batches 2`** (120 s of audio per optimizer step on 2 GPUs, 60 s
on 1) plus **`--batch-size 4`** for validation, which is a separate limit: val
uses static-size batching, so it pads every utterance to the longest in its batch
and OOMs independently of `batch_duration`. The knobs are `BATCH_DUR` /
`VAL_EVERY` / `ACCUM` / `VAL_BATCH`; the preset flags land in `ACC_ARGS` *after*
them, so override through `TRAIN_ARGS`.

Ladder when it still runs out of memory:

| Symptom | Next knob |
|---|---|
| OOM in a train step at 30 s | `TRAIN_ARGS='--batch-duration 20 --accumulate-grad-batches 3'` (accumulation costs no VRAM) |
| Need the full FT to fit | add `--freeze-encoder` (drops encoder grads + AdamW state; prompts unchanged, decoder/head learns the translation) |
| Want a bigger audio batch | `make canary-lora-server` — base frozen (~10 GB less), fits 180 s batches, `--lr 1e-3` |
| `DataLoader worker (pid …) is killed by signal: Killed` / `DefaultCPUAllocator: not enough memory` | **system** RAM, not VRAM → `NUM_WORKERS = 1` in `make.conf` (train dataloader pins memory; 2 DDP ranks × N workers on 33 GB) |

Always pilot before a long run and read s/step — it scales linearly with
`--accumulate-grad-batches`:

```bash
make canary-pilot TASK=ast    # 20 steps of the exact server preset: exp name pilot_<lang>_<task>
make clean                    # drops smoke_* and pilot_* runs (keeps real runs)
```

For the A5000s with 5.6 h of AST data, expect roughly 15–20 h for the 6000-step
run at 30 s batches; if the pilot shows ≳ 8 s/step, budget `--max-steps 4000
--val-check-interval 600` instead.

### Regenerated vs. source of truth

Everything below is **derived** — safe to delete; the commands rebuild it:

| Path | Rebuilt by | Notes |
|---|---|---|
| `models/<exp>/clean_manifests/` | any training run (`--dedupe-audio`) | sha256 dedup cache; delete to re-scan the audio |
| `tokenizers/<lang>/<task>/bpe_<vocab>/` | any from-scratch run | SentencePiece trained on the train manifest only |
| `logs/<exp>/` and `logs/<exp>.log` | every run | TensorBoard curves + console log |
| `models/<exp>/` (ckpts, `resolved_config.yaml`, `*_best.nemo`) | every run | `last.ckpt` is the resume point — delete it to force a fresh run (or pass `--no-resume`) |
| `manifests/<lang>/<task>/` | `make build` | derived from the raw data under `datasets/` |
| `datasets/fleurs/`, audio chunks under `datasets/nahuatl/audio_chunks/` | `make build BUILD_ARGS='--download'` (FLEURS: `make build-fleurs`) | resampled/segmented audio derived from the raw recordings |
| `packages/*.tar` (and the `audio/` + `manifests/` it unpacks) | `make package` / `make unpack` | audio+manifests snapshot with sha256 checksums |
| `.venv/` | `make sync` | the local NeMo 3.0.0 env (inert inside the container) |

**Source of truth** (not regenerable — back this up): the raw recordings the
per-host `datasets/nahuatl` symlink points at (the symlink itself is ignored;
`packages/*.tar` are portable copies of the derived audio), the original ELAN
/ manifest files, this repo's code and configs, and the nested
`cli_speech_runpod/` checkout (its own repository/remote — never commit it
from here).

Do not commit run artifacts: `models/`, `logs/<exp>/`, `tokenizers/`,
`manifests/`, `datasets/` audio, and `packages/` are machine-specific and
regenerable (kept out of git; the historical logs live in `logs/legacy/`).
