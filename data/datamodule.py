import os
import sys

import lightning.pytorch as L
from nemo.collections.common.data.lhotse import get_lhotse_dataloader_from_config
from nemo.collections.common.prompts import PromptFormatter
from omegaconf import OmegaConf

from utils.logging_utils import get_logger

from .dataset import MyCanaryPromptedAudioToTextLhotseDataset, TokenizerSpec

logger = get_logger(__name__)

_LHOTSE_BASE = {
    "sample_rate": 16000,
    "text_field": "text",
    "lang_field": "target_lang",
    "use_bucketing": True,
    # Bins from the ASR corpus duration percentiles (81914 segs, 109.5 h:
    # p10 2.0 / p50 4.3 / p90 8.2 / p99 14 s; max_duration caps the rest). The
    # previous 5..40 bins left ~57% of cuts in one bucket and padded the rest.
    "bucket_duration_bins": [1.0, 2.0, 3.0, 4.0, 5.0, 7.0, 10.0, 15.0, 30.0],
    "num_buckets": 9,
    "shuffle_buffer_size": 10000,
    "bucket_buffer_size": 20000,
}


class CanaryMultilingualDataModule(L.LightningDataModule):
    def __init__(
        self,
        tokenizer: TokenizerSpec,
        prompt_formatter: PromptFormatter,
        language_mode: str,
        task: str,
        manifests_dir: str = "./manifests/",
        batch_size: int = 8,
        num_workers: int = 4,
        batch_duration: float = 60.0,
        fault_tolerant: bool = True,
        print_batches: int = 0,
        prompt_lang: str | None = None,
        prompt_only_langs: list[str] | None = None,
    ):
        super().__init__()
        self.tokenizer = tokenizer
        self.prompt_formatter = prompt_formatter
        self.manifests_dir = manifests_dir
        self.language_mode = language_mode
        self.task = task
        self.batch_size = batch_size
        self.num_workers = num_workers
        # Seconds of audio per GPU batch during training: the per-env memory knob
        # (12GB ~45-60, 24GB ~120-180). Under DDP it applies per rank.
        self.batch_duration = batch_duration
        self.fault_tolerant = fault_tolerant
        self.print_batches = print_batches
        self.prompt_lang = prompt_lang
        self.prompt_only_langs = prompt_only_langs

    @property
    def manifests(self):
        base = os.path.join(self.manifests_dir, self.language_mode, self.task)
        return {
            "train": os.path.join(base, "train_manifest.json"),
            "validation": os.path.join(base, "val_manifest.json"),
            "test": os.path.join(base, "test_manifest.json"),
        }

    def _setup_dataloader(self, config: dict, split: str):
        rank = self.trainer.global_rank if self.trainer else 0
        world_size = self.trainer.world_size if self.trainer else 1
        return get_lhotse_dataloader_from_config(
            OmegaConf.create(config),
            global_rank=rank,
            world_size=world_size,
            dataset=MyCanaryPromptedAudioToTextLhotseDataset(
                self.tokenizer,
                self.prompt_formatter,
                fault_tolerant=self.fault_tolerant,
                print_batches=self.print_batches if split == "train" else 0,
                prompt_lang=self.prompt_lang,
                prompt_only_langs=self.prompt_only_langs,
            ),
        )

    def train_dataloader(self):
        cfg = {
            **_LHOTSE_BASE,
            "manifest_filepath": self.manifests["train"],
            # Duration-budget batching (matches the Canary AED recipe): bounds
            # activation memory per bucket instead of capping cut count.
            "batch_size": None,
            "batch_duration": self.batch_duration,
            "quadratic_duration": 15,
            "max_duration": 40.0,
            "min_duration": 0.1,
            "num_workers": self.num_workers,
            "shuffle": True,
            "pin_memory": True,
        }
        return self._setup_dataloader(cfg, "train")

    def val_dataloader(self):
        cfg = {
            **_LHOTSE_BASE,
            "manifest_filepath": self.manifests["validation"],
            "batch_size": self.batch_size,
            # Static batches for val (NeMo recipe convention). bucket_duration_bins
            # must be nulled or the dataloader auto-re-enables bucketing.
            "use_bucketing": False,
            "bucket_duration_bins": None,
            # Match train so long utterances are not silently dropped from val_wer.
            "max_duration": 40.0,
            "min_duration": 0.1,
            "num_workers": self.num_workers,
            "shuffle": False,
            "pin_memory": False,
        }
        return self._setup_dataloader(cfg, "validation")

    def test_dataloader(self):
        cfg = {
            **_LHOTSE_BASE,
            "manifest_filepath": self.manifests["test"],
            "batch_size": self.batch_size,
            "use_bucketing": False,
            "bucket_duration_bins": None,
            "max_duration": 40.0,
            "min_duration": 0.1,
            "num_workers": 1,
            "shuffle": False,
            "pin_memory": False,
        }
        return self._setup_dataloader(cfg, "test")

    def setup(self, stage=None):
        manifests = self.manifests
        for split in ("train", "validation", "test"):
            if not os.path.exists(manifests[split]):
                logger.error(
                    "Manifest not found: %s. Run build_datasets.py first.",
                    manifests[split],
                )
                sys.exit(1)
