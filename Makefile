# Local harness for multitask-ast-low-resource (structure adapted from
# cli_speech_runpod/Makefile; RunPod/SkyPilot/wandb/notification plumbing dropped —
# this runs on the desktop (1 GPU) or the research server (2 GPUs)).
#
# TRAINING RUNS IN THE RESEARCHER'S CONTAINER IMAGE by default, so every number
# is comparable with their results (NeMo 2.4.1 + its torch). The repo .venv has
# NeMo 3.0.0; use it only on purpose: `make train USE_IMAGE=0`.
#
# Environment overrides (put them in a `make.conf` at the repo root, it is
# auto-included):
#   DEVICES = 2                  # research server
#   NUM_WORKERS = 2              # ~14 GiB RAM free on the desktop; keep low
#   DATA_ROOTS = /mnt/<uuid>     # wherever the audio really lives on this host
#                                # (readlink -f datasets/nahuatl)
#   NET = host                   # hosts without /dev/net/tun (see NET below)
#
# Mounts for container runs (this is what the researcher's run_job.sh does, and
# why training works from inside the image at all):
#   $(PWD) -> /src          the code the run uses (model dirs, tokenizers and
#                           logs stay in the repo, shared with local runs)
#   $(PWD) -> $(PWD)        manifests store HOST-ABSOLUTE audio paths
#   DATA_ROOTS -> same path  datasets/nahuatl is a per-host (untracked)
#                           symlink outside the repo; a bind mount does not
#                           follow symlinks, so mount its target too
# The image's own /app copy is never used; podman is rootless here, so artifacts
# the run writes are owned by you.
#
# User knobs: TASK LANG_MODE DEVICES NUM_WORKERS BATCH_DUR VAL_EVERY ACCUM
# VAL_BATCH TRAIN_ARGS INIT LORA PROMPT_LANG IMAGE CONTAINER GPU GPUS USE_IMAGE
# NET DATA_ROOTS HF_CACHE.
# INIT_OPT/ACC_ARGS/SMOKE_ARGS are internal (set by the targets below);
# TRAIN_ARGS is yours and always wins.

CONTAINER ?= podman
IMAGE     ?= docker.io/ivanvladimir/canary-asr:0.1.1
# nvidia-container-toolkit + CDI (`nvidia-ctk cdi generate`) provide the device.
# GPU= disables the device (CPU-only test).
GPU       ?= 1
GPUS      ?= all
GPU_FLAGS  = $(if $(GPU),--device nvidia.com/gpu=$(GPUS),)
# DataLoader workers share batches through /dev/shm; podman's 64 MB default kills
# them with "Bus error ... insufficient shared memory".
SHM       ?= 8g
# Rootless podman networks containers with pasta (passt), which needs
# /dev/net/tun; on a kernel without the tun module the run dies before Python
# starts ("pasta failed ... Failed to open() /dev/net/tun"). NET=host skips the
# tap device. Network is only needed to download the .nemo checkpoints, and they
# land in the mounted HF cache, so a warm cache needs no network at all.
# (The permanent fix on the host is `sudo modprobe tun` + /etc/modules-load.d.)
NET       ?=
NET_FLAGS  = $(if $(NET),--network $(NET),)
# Container runs reuse the host Hugging Face cache (31 GB here) and the exported
# HF_TOKEN, so a 3.5 GB .nemo downloads once. Bare `-e HF_TOKEN` forwards the
# host value without putting it on the command line (visible in `podman inspect`).
HF_CACHE  ?= $(HOME)/.cache/huggingface
HF_FLAGS   = -v $(HF_CACHE):/hf_cache -e HF_HOME=/hf_cache \
             $(if $(HF_TOKEN),-e HF_TOKEN,)

# Local (repo .venv) entrypoint for the non-training targets (tests, stats, TB).
# --no-sync: uv sync reinstalls torch from the lockfile; only run a plain
# `uv sync` when dependencies genuinely change.
RUN ?= uv run --no-sync

# 1 = train inside $(IMAGE) (NeMo 2.4.1, comparable to the researcher); 0 = .venv.
USE_IMAGE ?= 1
# Extra env for container runs, e.g. make.conf: ENV = OMP_NUM_THREADS=2
# (torch defaults to one intra-op thread per core per process; with DDP x
# DataLoader workers on a 24-core box that oversubscribes badly).
ENV       ?=
ENV_FLAGS  = $(foreach v,$(ENV),-e $(v))
# Absolute host dirs the audio resolves through (datasets/nahuatl -> here).
DATA_ROOTS ?= /mnt/7ea6676a-0ff8-4bd5-9d9a-b8bbb20671cf
MOUNTS = -v $(PWD):/src:Z -v $(PWD):$(PWD):Z \
         $(foreach d,$(DATA_ROOTS),-v $(d):$(d):ro) $(HF_FLAGS)

# The command that launches a training script: in-image or in-venv.
ifeq ($(USE_IMAGE),1)
RUN_TRAIN = $(CONTAINER) run --rm $(GPU_FLAGS) --shm-size $(SHM) $(NET_FLAGS) \
            $(MOUNTS) $(ENV_FLAGS) -w /src $(IMAGE) python
else
RUN_TRAIN = $(RUN) python
endif

# Training defaults — desktop-sized. make.conf overrides these wholesale.
TASK        ?= asr
LANG_MODE   ?= azz
DEVICES     ?= 1
NUM_WORKERS ?= 2
BATCH_DUR   ?= 60
VAL_EVERY   ?= 100
# Microbatches accumulated per optimizer step. Free in VRAM: same peak memory,
# more audio per optimizer step, so it is the knob to raise when BATCH_DUR has
# to shrink (see the pretrained-Canary section below).
ACCUM       ?= 1
# Val/test batch size. Static (non-duration) batching pads every utterance to
# the longest in the batch, so validation OOMs independently of BATCH_DUR.
VAL_BATCH   ?= 8
TRAIN_ARGS  ?=
# Pretrained entry: make canary-lora INIT=nvidia/canary-1b-flash LORA=attn-ffn-r16
INIT        ?= nvidia/canary-1b-flash
LORA        ?= attn-ffn-r16
PROMPT_LANG ?= es

-include make.conf

# INIT_OPT/ACC_ARGS/SMOKE_ARGS are empty for plain `make train`; your TRAIN_ARGS
# comes last so it wins over ACC_ARGS on repeated flags (click: last flag wins).
TRAIN = $(RUN_TRAIN) scripts/train_nemo_multitask.py \
  --task $(TASK) --language-mode $(LANG_MODE) \
  --devices $(DEVICES) --num-data-workers $(NUM_WORKERS) \
  --batch-duration $(BATCH_DUR) --val-check-interval $(VAL_EVERY) \
  --accumulate-grad-batches $(ACCUM) --batch-size $(VAL_BATCH) \
  $(INIT_OPT) $(ACC_ARGS) $(TRAIN_ARGS) $(SMOKE_ARGS)

.PHONY: help sync test train train-server smoke canary canary-lora \
        canary-lora-server canary-server canary-pilot build build-fleurs stats audio-stats \
        eval board package package-dry unpack clean

help: ## list targets
	@grep -hE '^[a-zA-Z0-9_.-]+:.*?## ' $(MAKEFILE_LIST) \
	  | awk 'BEGIN{FS=":.*?## "}{printf "  \033[36m%-19s\033[0m %s\n", $$1, $$2}'

sync: ## reinstall the .venv from the lockfile (only when deps change)
	uv sync

test: ## run the self-check suites (data, manifests, evaluation, training fixes)
	$(RUN) python tests/test_data_processors.py
	$(RUN) python tests/test_manifest_norm.py
	$(RUN) python tests/test_dataset_audio_stats.py
	$(RUN) python tests/test_evaluate_nemo.py
	$(RUN) python tests/test_training_fixes.py

# ---- training (local .venv, NeMo 3.0.0) ------------------------------------

# `mkdir -p logs` on the host: the container runs as root-in-the-namespace and
# the repo dirs it writes (logs/, models/) must already exist and be yours.
train: ## train in the image; e.g. make train TRAIN_ARGS='--max-steps 800 --lr 3e-4'
	mkdir -p logs
	$(TRAIN)

train-server: ## train on both research-server GPUs (DEVICES=2)
	$(MAKE) train DEVICES=2

smoke: ## ~20-step from-scratch pipeline check (dedup + val + best .nemo export)
	$(MAKE) train SMOKE_ARGS='--exp-name smoke_$(LANG_MODE)_$(TASK) --max-steps 20 --val-check-interval 10 --batch-duration 30 --no-resume'

# ---- pretrained Canary -------------------------------------------------------
# HF_TOKEN must be exported (it lives in ~/.zshrc; a new shell picks it up).
# The flash repos are not gated, but keep the token: some nvidia models are.
# The script defaults lr to 1e-3 (LoRA) / 1e-4 (full FT); warmup is auto = 10% of
# --max-steps.
#
# Sizing a FULL fine-tune of the 1B: each GPU keeps its own copy of weights +
# grads + AdamW state, ~18.6 GB before any activations, and DDP does NOT shard
# that. The researcher's cloud recipe (900 s batches) needs >=80 GB; their 24 GB
# config (cli_speech_runpod/configs/train/canary_1b_azz_local.yaml) drops to 60 s
# and estimates ~22 GB peak — what a bare 3090 tolerates. Under DDP add gradient
# buckets + NCCL buffers on top, so the preset here uses 30 s x 2 accumulation
# (= 120 s of audio per optimizer step on 2 GPUs, 60 s on 1) and caps validation
# batches. Preset flags live in ACC_ARGS, which comes after the knob defaults, so
# always override them through TRAIN_ARGS (click: last flag wins), e.g.
#   make canary-server TASK=ast TRAIN_ARGS='--max-steps 20 --val-check-interval 10 --exp-name pilot --no-resume'
#   make canary-server TASK=ast TRAIN_ARGS='--batch-duration 20 --accumulate-grad-batches 3'   # still OOM
#   make canary-server TASK=ast TRAIN_ARGS='--freeze-encoder'      # more headroom
#   make canary-lora-server ...                                    # base frozen, 180 s batches
# On a >=80 GB card use the researcher's cloud recipe:
#   TRAIN_ARGS='--batch-duration 90 --accumulate-grad-batches 10 --max-steps 800 --val-check-interval 80'

# 24 GB-safe sizing + a step budget for ~5 h of data (6000 steps x 120 s/step
# = 200 h of audio, ~36 passes over 5.6 h deduped).
canary: ## full fine-tune of INIT, 24 GB-safe (1B needs >=24 GB; 180m fits anywhere)
	$(MAKE) train \
	  INIT_OPT='--init-from-pretrained $(INIT) --prompt-lang $(PROMPT_LANG)' \
	  ACC_ARGS='--batch-duration 30 --accumulate-grad-batches 2 --batch-size 4 --max-steps 6000 --val-check-interval 600'

canary-lora: ## LoRA fine-tune of INIT on one GPU (24 GB)
	$(MAKE) train \
	  INIT_OPT='--init-from-pretrained $(INIT) --lora-preset $(LORA) --prompt-lang $(PROMPT_LANG)' \
	  ACC_ARGS='--batch-duration 90 --accumulate-grad-batches 10 --max-steps 800 --val-check-interval 80'

canary-server: ## full fine-tune of INIT on the 2-GPU server
	$(MAKE) canary DEVICES=2

canary-pilot: ## 20-step timing probe of the full-FT preset (read s/step, then `make clean`)
	$(MAKE) canary-server SMOKE_ARGS='--exp-name pilot_$(LANG_MODE)_$(TASK) --max-steps 20 --val-check-interval 10 --no-resume'

canary-lora-server: ## LoRA fine-tune of INIT on the 2-GPU server
	$(MAKE) canary-lora DEVICES=2

# ---- data -------------------------------------------------------------------

build: ## build manifests: make build LANG_MODE=azz TASK=asr [BUILD_ARGS='--download']
	$(RUN) python build_datasets.py \
	  --language-mode $(LANG_MODE) --task $(TASK) $(BUILD_ARGS)

build-fleurs: ## small FLEURS-es manifests for quick pipeline tests
	$(MAKE) build LANG_MODE=fleurs TASK=asr BUILD_ARGS='--target-hours 1 --streaming'

stats: ## manifest counts/durations/audio presence for the current LANG_MODE/TASK
	# Runs with $(RUN_TRAIN), i.e. inside the image when USE_IMAGE=1, so the
	# audio-presence preflight sees exactly the bind mounts the training run sees
	# (the host follows the datasets/nahuatl symlink; the container does not).
	$(RUN_TRAIN) scripts/manifest_stats.py \
	  --manifests-dir manifests --language-mode $(LANG_MODE) --task $(TASK)

audio-stats: ## raw audio inventory under datasets/ (files, size, hours)
	$(RUN) python scripts/dataset_audio_stats.py

eval: ## evaluate a Canary model; e.g. make eval EVAL_ARGS='--manifest manifests/azz/ast/test_manifest.json'
	$(RUN) python scripts/evaluate_nemo.py $(EVAL_ARGS)

board: ## TensorBoard over logs/ (curves: val_wer/bleu, losses, lr; http://localhost:6006)
	$(RUN) tensorboard --logdir logs --port 6006

package: ## build reproducible per-(lang,task) audio+manifest tarballs
	$(RUN) python scripts/package_audio_by_lang_task.py --lang $(LANG_MODE) --task $(TASK)

# The tarball stores package-relative audio paths (audio/<repo-relative path>)
# and flat manifests; the trainer wants manifests/<lang>/<task>/<split>_manifest.json
# and resolves audio relative to the repo root (the container's /src), so
# extracting at the repo root + this rename is all a new host needs.
unpack: ## extract packages/<lang>_<task>.tar into repo-relative audio/ + manifests/
	@test -f packages/$(LANG_MODE)_$(TASK).tar || { echo "no packages/$(LANG_MODE)_$(TASK).tar - copy it from the desktop (scp packages/azz_ast.tar .)"; exit 1; }
	tar -xf packages/$(LANG_MODE)_$(TASK).tar
	mkdir -p manifests/$(LANG_MODE)/$(TASK)
	$(foreach s,train val test,mv -f manifests/$(s)_manifest.jsonl manifests/$(LANG_MODE)/$(TASK)/$(s)_manifest.json ;)
	@$(MAKE) --no-print-directory stats LANG_MODE=$(LANG_MODE) TASK=$(TASK)

package-dry: ## report tarball groups without writing anything
	$(RUN) python scripts/package_audio_by_lang_task.py --dry-run

clean: ## remove caches, smoke runs and pilot runs (keeps real model/tokenizer artifacts)
	rm -rf .pytest_cache __pycache__ */__pycache__
	rm -rf models/smoke_* models/container_smoke_* models/pilot_*
	rm -f logs/smoke_*.log logs/container_smoke_*.log logs/pilot_*.log
	rm -rf logs/pilot_*
