import copy
import glob
import os
import random
import re
import string
import subprocess
import tarfile
import unicodedata
import xml.etree.ElementTree as ET
from abc import ABC, abstractmethod
from collections import defaultdict
from pathlib import Path
from typing import Any

import librosa
import soundfile as sf
import tqdm
import wget
import yaml
from transformers import T5ForConditionalGeneration, T5Tokenizer

from datasets import load_dataset, load_dataset_builder
from utils.configs import (
    AST_SOURCE_LANG,
    AST_TARGET_LANG,
    FLEURS_PATH,
    MAPUCHE_DATASET_PATH,
    NAHUATL_AUDIOS_PATH,
    NAHUATL_TRANSCRIPTIONS_PATH,
    NAHUATL_TRANSLATIONS_PATH,
    SPLITS_RATIOS,
)
from utils.logging_utils import get_logger

logger = get_logger(__name__)

# NeMo standardizes ASR/AST training audio at 16 kHz mono: the ASR tutorials all
# set sample_rate=16000, the telephony tutorial recommends resampling offline
# ("online upsampling during training is very time consuming"), and
# docs/source/asr/inference.rst requires 16 kHz mono. Our training configs
# (configs/nemo/*.yaml) already declare model.sample_rate=16000, so processors
# must write audio at this rate instead of the dataset-native rates (48 kHz
# Nahuatl, 22 kHz AN4, ...).
TARGET_SAMPLE_RATE = 16000


def resample_to_target(audio, sr: int):
    """Resample (mono) audio to TARGET_SAMPLE_RATE; no-op if it already matches."""
    if sr == TARGET_SAMPLE_RATE:
        return audio, sr
    resampled = librosa.resample(audio, orig_sr=sr, target_sr=TARGET_SAMPLE_RATE)
    return resampled, TARGET_SAMPLE_RATE


def at_target_rate(path: Path) -> bool:
    """True if an audio file already exists at TARGET_SAMPLE_RATE in mono."""
    try:
        info = sf.info(path)
    except RuntimeError:  # LibsndfileError: missing or unreadable file
        return False
    return info.samplerate == TARGET_SAMPLE_RATE and info.channels == 1


def normalize_text(text: str) -> str:
    """Normalize text

    Unicode NFC, then lowercase, remove punctuation, replace whitespace with a single whitespace
    """
    text = unicodedata.normalize("NFC", text or "")
    text = text.lower()
    text = text.translate(str.maketrans("", "", string.punctuation + "¿¡"))
    return re.sub(r"\s+", " ", text).strip()


def normalize_entry(entry: dict, lang: str, task: str) -> dict:
    """Fill the task/language fields every manifest entry must carry.

    The prompt formatter and the multitask metrics read source_lang/target_lang.
    ASR rows say source==target==<lang>. AST rows say en->es, the direction
    Canary knows: |en| and |es| are default Canary tokens (no <|azz|> exists and
    none are added), same as the que/fleurs AST builders. The real spoken
    language is preserved in entry["lang"].
    shortcut: --task is the authority for entries that carry no per-entry "task"
    field (map/que); upgrade when every processor emits it.
    """
    t = entry.get("task", task)
    entry["task"] = t
    if t == "asr":
        entry["source_lang"] = lang
        entry["target_lang"] = lang
    else:
        entry["source_lang"] = AST_SOURCE_LANG
        entry["target_lang"] = AST_TARGET_LANG
    entry.setdefault("lang", lang)  # the real language, not the prompt token
    entry.setdefault("pnc", "no")
    return entry


class LanguageProcessor(ABC):
    def __init__(self, name: str, out_dir: str, max_examples: int | None = None):
        self.name = name
        self.out_dir = out_dir
        self.max_examples = max_examples

    @abstractmethod
    def process(self) -> dict:
        pass

    @abstractmethod
    def make_splits(self, segments) -> dict:
        pass


class MapugungunProcessor(LanguageProcessor):
    def __init__(
        self,
        name: str,
        out_dir: str,
        dataset_id: str,
        streaming: bool,
        max_examples: int | None = None,
    ):
        super().__init__(name, out_dir, max_examples)
        self.dataset_id = dataset_id
        self.streaming = streaming
        self.seed = 42

    def make_splits(self, segments):
        return segments

    def process(self, task="ast"):
        logger.info(f"Processing {self.name} from HF")

        try:
            builder = load_dataset_builder(self.dataset_id)
        except Exception as e:
            raise RuntimeError(
                f"Could not load '{self.dataset_id}'. If it is a gated dataset, "
                "authenticate first ('hf auth login' or set the HF_TOKEN env var). "
                f"Original error: {e}"
            ) from e

        features = builder.info.features
        split_infos = builder.info.splits
        if features is None or split_infos is None:
            raise RuntimeError(f"No metadata (features/splits) for '{self.dataset_id}'")
        for col in ("audio", "arn", "arn_clean", "spa"):
            if col not in features:
                raise ValueError(
                    f"Expected column '{col}' not found in {self.dataset_id}. "
                    f"Available columns: {list(features)}"
                )

        # The HF 'test' split is audio-only, so it is ignored. The output
        # 'test' split is carved disjointly from validation when max_examples
        # is set (~1200 rows cover any prototype budget), else from train.
        n_train = split_infos["train"].num_examples
        n_val = split_infos["validation"].num_examples
        if self.max_examples:
            total = self.max_examples
            test_take = int(total * SPLITS_RATIOS["test"])
            val_take = int(total * SPLITS_RATIOS["validation"])
            train_take = total - test_take - val_take
            val_from_val = min(n_val, val_take)
            val_from_train = val_take - val_from_val
            split_plan = {
                "train": [
                    s
                    for s in [
                        ("train", train_take),
                        ("test", test_take),
                        ("validation", val_from_train),
                    ]
                    if s[1] > 0
                ],
                "validation": [s for s in [("validation", val_from_val)] if s[1] > 0],
            }
        else:
            total = n_train + n_val
            test_take = int(total * SPLITS_RATIOS["test"])
            val_take = int(total * SPLITS_RATIOS["validation"])
            val_from_val = min(n_val, val_take)
            val_from_train = val_take - val_from_val
            split_plan = {
                "train": [
                    s
                    for s in [
                        ("train", n_train - test_take - val_from_train),
                        ("test", test_take),
                        ("validation", val_from_train),
                    ]
                    if s[1] > 0
                ],
                "validation": [s for s in [("validation", val_from_val)] if s[1] > 0],
            }
        logger.info(f"Split plan={split_plan}")
        entries = {"train": [], "validation": [], "test": []}
        rng = random.Random(self.seed)

        for src_split, segments in split_plan.items():
            segments = [(out, n) for out, n in segments if n > 0]
            total_take = sum(n for _, n in segments)
            logger.info(
                f"Split = {src_split} -> "
                + ", ".join(f"{out}: {n}" for out, n in segments)
            )

            if self.streaming:
                # shortcut: streaming carve is sequential (shuffling needs
                # buffered indices); upgrade if eval-order bias shows up
                dataset = load_dataset(
                    self.dataset_id, split=src_split, streaming=True
                ).take(total_take)
            else:
                ds = load_dataset(self.dataset_id, split=src_split, streaming=False)
                indices = list(range(min(len(ds), total_take)))
                rng.shuffle(indices)
                dataset = ds.select(indices)

            segment_iter = iter(segments)
            out_split, remaining = next(segment_iter)
            for idx, item in enumerate(
                tqdm.tqdm(dataset, total=total_take, desc=f"{self.name} {src_split}")
            ):
                if remaining == 0:
                    nxt = next(segment_iter, None)
                    if nxt is None:
                        break
                    out_split, remaining = nxt
                remaining -= 1

                audio_info = item.get("audio")
                if not audio_info:
                    continue

                wav_chunks_dir = MAPUCHE_DATASET_PATH / out_split
                wav_chunks_dir.mkdir(parents=True, exist_ok=True)
                filepath = wav_chunks_dir / f"map_{out_split}_{src_split}_{idx}.wav"
                if not at_target_rate(filepath):
                    array = audio_info["array"]
                    if array.ndim > 1:
                        array = array.mean(axis=1)
                    array, sr = resample_to_target(array, audio_info["sampling_rate"])
                    sf.write(filepath, array, sr)

                duration = sf.info(filepath).duration
                spanish_text = item.get("spa", "")
                arn_text = item.get("arn", "")
                arn_clean_text = item.get("arn_clean", "")
                text = (
                    arn_clean_text or arn_text
                    if task == "asr"
                    else normalize_text(spanish_text)
                )
                if text:
                    entries[out_split].append(
                        {
                            "arn": arn_text,
                            "arn_clean": arn_clean_text,
                            "spa": spanish_text,
                            "text": text,
                            "duration": duration,
                            "pnc": "no",
                            "source_lang": "es" if task == "asr" else "en",
                            "target_lang": "es",
                            "audio_filepath": os.path.abspath(filepath),
                        }
                    )
        return entries


def budget_take(durations, budget: float | None = None, seed: int = 42) -> list[int]:
    """Shuffled indices that fill a duration budget (seconds).

    Walks a seeded shuffle and takes until the cumulative duration reaches the
    budget; with no budget (or a dataset smaller than it) returns all indices.
    """
    order = list(range(len(durations)))
    random.Random(seed).shuffle(order)
    if budget is None:
        return order
    taken, acc = [], 0.0
    for i in order:
        taken.append(i)
        acc += durations[i]
        if acc >= budget:
            break
    return taken


class QuechuaProcessor(LanguageProcessor):
    def __init__(
        self,
        name: str,
        out_dir: str,
        data_dir: str,
        split_mapping: dict[str, list[str]],
        max_examples: int | None = None,
    ):
        super().__init__(name, out_dir, max_examples)
        self.data_dir = data_dir
        self.split_mapping = split_mapping

    def process(self):
        logger.info(f"Processing {self.name} split: {split} from local files...")
        subdirs = self.split_mapping.get(split, [])
        entries = []
        for subdir in subdirs:
            split_dir = os.path.join(self.data_dir, subdir)
            if not os.path.exists(split_dir):
                continue
            local_split = os.path.basename(subdir)
            yaml_path = os.path.join(split_dir, "txt", f"{local_split}.yaml")
            text_path = os.path.join(split_dir, "txt", f"{local_split}.spa")
            wav_dir = os.path.join(split_dir, "wav")
            if not (os.path.exists(yaml_path) and os.path.exists(text_path)):
                continue
            with open(yaml_path, "r", encoding="utf-8") as f:
                metadata = yaml.safe_load(f)
            with open(text_path, "r", encoding="utf-8") as f:
                texts = [line.strip() for line in f.readlines()]
            for i, meta in tqdm.tqdm(enumerate(metadata), desc=f"{self.name} {subdir}"):
                if self.max_examples and len(entries) >= self.max_examples:
                    break
                audio_path = os.path.abspath(os.path.join(wav_dir, meta["wav"]))
                if os.path.exists(audio_path):
                    entries.append(
                        {
                            "audio_filepath": audio_path,
                            "duration": meta["duration"],
                            "text": texts[i],
                            "pnc": "no",
                            "source_lang": "en",
                            "target_lang": self.name,
                        }
                    )
        return entries


class FleursProcessor(LanguageProcessor):
    """FLEURS Spanish (es_419), read speech, to smoke-test the training code.

    FLEURS is served at 16 kHz and stores `num_samples`, so an optional hours
    cap is checked against the `train` split (~10 h per language) without
    decoding audio; without a cap the whole split is used. Validation and test
    are HF's own splits (speaker-disjoint from train) and are used as-is.
    """

    def __init__(
        self,
        name: str,
        out_dir: str,
        dataset_id: str,
        config_name: str,
        target_hours: float | None = None,
        max_examples: int | None = None,
    ):
        super().__init__(name, out_dir, max_examples)
        self.dataset_id = dataset_id
        self.config_name = config_name
        self.target_hours = target_hours
        self.seed = 42

    def make_splits(self, segments):
        return segments

    def process(self, task="asr"):
        logger.info(
            f"Processing {self.name} ({self.dataset_id}/{self.config_name}) from HF"
        )
        ds = load_dataset(self.dataset_id, self.config_name, split="train")

        # `num_samples` is at 16 kHz, so durations need no audio decoding.
        durations = [n / 16000.0 for n in ds["num_samples"]]
        budget = self.target_hours * 3600.0 if self.target_hours else None
        taken = budget_take(durations, budget, self.seed)
        if budget is not None and sum(durations[i] for i in taken) < budget:
            logger.warning(
                f"{self.dataset_id}/{self.config_name} train split has less than "
                f"{self.target_hours} h; using all of it"
            )

        # train is budget-capped and shuffled (fixed seed); validation/test are
        # HF's own splits (speaker-disjoint from train), used as-is.
        splits = {
            "train": (ds, taken),
            "validation": (
                load_dataset(self.dataset_id, self.config_name, split="validation"),
                None,
            ),
            "test": (
                load_dataset(self.dataset_id, self.config_name, split="test"),
                None,
            ),
        }

        entries = {"train": [], "validation": [], "test": []}
        for out_split, (split_ds, idxs) in splits.items():
            if idxs is None:
                idxs = range(len(split_ds))
            wav_dir = FLEURS_PATH / out_split
            wav_dir.mkdir(parents=True, exist_ok=True)
            for i, idx in enumerate(tqdm.tqdm(idxs, desc=f"{self.name} {out_split}")):
                item = split_ds[idx]
                filepath = wav_dir / f"fleurs_{out_split}_{i}.wav"
                # Rewrite stale files from a run with a different row mapping:
                # an existing 16 kHz mono file is only reusable when its length
                # matches this row (num_samples is at 16 kHz).
                if (
                    not at_target_rate(filepath)
                    or sf.info(filepath).frames != item["num_samples"]
                ):
                    array = item["audio"]["array"]
                    if array.ndim > 1:
                        array = array.mean(axis=1)
                    array, sr = resample_to_target(
                        array, item["audio"]["sampling_rate"]
                    )
                    sf.write(filepath, array, sr)
                entries[out_split].append(
                    {
                        # es_419 has no parallel target column, so AST reuses
                        # the Spanish transcription.
                        "text": item["transcription"],
                        "duration": durations[idx],
                        "pnc": "no",
                        "audio_filepath": os.path.abspath(filepath),
                    }
                )
        return entries


class NahuatlProcessor(LanguageProcessor):
    def __init__(
        self, name: str, out_dir: str, data_dir: str, max_examples: int | None = None
    ):
        super().__init__(name, out_dir, max_examples)
        self.data_dir = Path(data_dir)
        self.translations_path = NAHUATL_TRANSLATIONS_PATH
        self.transcription_path = NAHUATL_TRANSCRIPTIONS_PATH
        self.nahuatl_audios = NAHUATL_AUDIOS_PATH
        self.seed = 42
        self.entries = []

    def _load_segments(self, task: str = "multitask") -> list[dict[str, Any]]:
        """Parse EAF files based on the requested task.

        Args:
            task: One of 'ast', 'asr', or 'both'.
                - 'ast': Only files with translations (ELAN-files-Final-proofed...)
                - 'asr': Only transcription-only files (ELAN-files-First-draft-only)
                - 'multi': All available files
        """
        segments = []

        if task in ["ast", "multitask"]:
            # Load from translations folder (299 files with Spanish)
            eaf_files = sorted(self.translations_path.rglob("*.eaf"))
            logger.info(f"Found {len(eaf_files)} EAF files with translations")

            for eaf_path in tqdm.tqdm(
                eaf_files, desc=f"{self.name} parsing translated EAFs"
            ):
                try:
                    parsed = EAFParser(eaf_path).get_segments_with_tag(
                        has_translation=True
                    )
                    segments.extend(parsed)
                except Exception as e:
                    logger.error(f"Error processing {eaf_path}: {e}")

        if task in ["asr", "multitask"]:
            # Load from transcriptions folder (439 files, no translation)
            eaf_files = sorted(self.transcription_path.rglob("*.eaf"))
            logger.info(f"Found {len(eaf_files)} EAF files with transcriptions only")

            for eaf_path in tqdm.tqdm(
                eaf_files, desc=f"{self.name} parsing transcription-only EAFs"
            ):
                try:
                    parsed = EAFParser(eaf_path).get_segments_with_tag(
                        has_translation=False
                    )
                    segments.extend(parsed)
                except Exception as e:
                    logger.error(f"Error processing {eaf_path}: {e}")

        logger.info(f"Collected {len(segments)} segments in total for task '{task}'")
        return segments

    def cut_audio_chunk(
        self, audio_path: Path, segment: dict, task: str
    ) -> Path | None:
        # Save chunks into task-specific subdirectories
        self.chunks_dir = self.data_dir / "audio_chunks" / task
        self.chunks_dir.mkdir(parents=True, exist_ok=True)

        segment_id = segment["start_ts"] + "_" + segment["end_ts"]
        chunk_filename = f"{Path(audio_path).stem}_{segment_id}.wav"
        chunk_path = self.chunks_dir / chunk_filename
        if at_target_rate(chunk_path):
            logger.debug(f"chunk path {chunk_path} already exists. Skipping")
            return chunk_path
        if chunk_path.exists():
            # Stale chunk from a build that kept the source rate (e.g. 48 kHz);
            # re-cut it at the target rate.
            logger.debug(
                f"Recutting stale chunk {chunk_path} to {TARGET_SAMPLE_RATE} Hz"
            )
            chunk_path.unlink()

        start_chunk = segment["start"]
        end_chunk = segment["end"]

        # Cut audio and save as chunk
        audio_info = sf.info(audio_path)
        samplerate = audio_info.samplerate
        start_sample = int(start_chunk * samplerate)
        end_sample = int(end_chunk * samplerate)
        num_frames = end_sample - start_sample

        if num_frames <= 0:
            logger.warning(
                f"Invalid chunk duration for {segment_id}: {num_frames} frames"
            )
            raise Exception(f"Invalid chunk duration {segment_id}: {num_frames} frames")

        # Read only the specific chunk from the file
        chunk_data = sf.read(audio_path, start=start_sample, frames=num_frames)[0]

        # sf.read returns fewer frames when the annotation runs past the end of the
        # audio; a large gap also means wrong time units or the wrong source file.
        actual = len(chunk_data) / samplerate
        if abs(actual - (end_chunk - start_chunk)) > 0.1:
            raise Exception(
                f"Chunk {segment_id} measured {actual:.2f}s but annotation says "
                f"{end_chunk - start_chunk:.2f}s (truncated, wrong units, or wrong audio)"
            )

        # Convert to mono if stereo/multi-channel by averaging channels
        if len(chunk_data.shape) > 1:
            chunk_data = chunk_data.mean(axis=1)

        # NeMo expects 16 kHz mono; resample offline so the dataloader doesn't
        # have to do it on every epoch.
        chunk_data, samplerate = resample_to_target(chunk_data, samplerate)

        logger.debug(f"Saving chunk {segment_id} for {audio_path.stem}")
        sf.write(chunk_path, chunk_data, samplerate)
        return chunk_path

    def _find_audio_file(self, filename: str) -> Path | None:
        """Search for an audio file by name under self.nahuatl_audios.

        The EAF media paths are stale Windows paths that don't match the
        actual directory layout on disk. We search recursively to find it.
        """
        if not filename:
            return None
        found = sorted(self.nahuatl_audios.rglob(filename))
        if len(found) == 1:
            return found[0]
        if len(found) > 1:
            # Picking one would attach the transcript to the wrong recording.
            raise ValueError(
                f"Ambiguous audio file '{filename}' found at:\n"
                + "\n".join(str(p) for p in found)
            )
        return None

    def make_splits(self, segments):
        if not segments:
            logger.warning("No segments to split; returning empty splits")
            return {"train": [], "validation": [], "test": []}

        by_audio = defaultdict(list)
        for seg in segments:
            by_audio[seg["audio_file"]].append(seg)

        audio_files = sorted(by_audio.keys())
        rng = random.Random(self.seed)
        rng.shuffle(audio_files)

        n = len(audio_files)
        cut_train_full = int(
            SPLITS_RATIOS["train"] * n
        )  # boundary between train_full and test
        cut_dev = int(
            (1 - SPLITS_RATIOS["validation"]) * cut_train_full
        )  # boundary between train and dev within train_full

        train_files = audio_files[:cut_dev]
        dev_files = audio_files[cut_dev:cut_train_full]
        test_files = audio_files[cut_train_full:]

        assert n == len(train_files) + len(dev_files) + len(test_files)

        splits = {
            "train": [seg for f in train_files for seg in by_audio[f]],
            "validation": [seg for f in dev_files for seg in by_audio[f]],
            "test": [seg for f in test_files for seg in by_audio[f]],
        }

        for name, segs in splits.items():
            files = {"train": train_files, "validation": dev_files, "test": test_files}[
                name
            ]
            hours = sum(s["duration"] for s in segs) / 3600.0
            logger.info(
                f"{self.name} {name}: {len(files)} files, "
                f"{len(segs)} segments, {hours:.2f} hrs "
                f"({len(files) / n:.1%} of files)"
            )
        all_files = set(train_files) | set(dev_files) | set(test_files)
        assert len(all_files) == n, "Audio file leakage across splits!"
        return splits

    def process(self, task: str = "multitask") -> dict:
        """Process Nahuatl dataset for the given task.

        Args:
            task: 'ast' (translation), 'asr' (transcription only), or 'multi'
        """
        logger.info(f"Processing {self.name} for task '{task}' from EAF files...")
        segments = self._load_segments(task=task)

        splits = self.make_splits(segments)

        entries = {name: [] for name in splits}

        for split, seg_list in splits.items():
            # Match build_datasets.py's proportional budget so we can stop before
            # chunking every audio file just to be trimmed afterwards.
            cap = (
                int(self.max_examples * SPLITS_RATIOS[split])
                if self.max_examples
                else None
            )
            missing = set()
            for seg in seg_list:
                if cap and len(entries[split]) >= cap:
                    logger.warning(
                        f"max_examples budget for {split} reached ({cap}); stopping early."
                    )
                    break
                # Which task this segment belongs to, decided by the translation tier
                segment_task = "ast" if seg.get("has_translation") else "asr"
                text = normalize_text(
                    seg["translation"]
                    if segment_task == "ast"
                    else seg["transcription"]
                )
                if not text:
                    logger.warning(
                        f"Empty text after normalization: {seg.get('eaf_path')} "
                        f"annotation {seg.get('annotation_id')} ({seg['audio_file']})"
                    )
                    continue

                audio_path = self._find_audio_file(seg["audio_file"])
                if audio_path is None:
                    if seg["audio_file"] not in missing:
                        logger.warning(f"AUDIO FILE NOT FOUND: {seg['audio_file']}")
                        missing.add(seg["audio_file"])
                    continue

                try:
                    chunk_path = self.cut_audio_chunk(audio_path, seg, segment_task)
                except Exception as e:
                    logger.error(f"Error chunking {seg['audio_file']}: {e}")
                    continue

                entries[split].append(
                    {
                        "audio_filepath": str(chunk_path.absolute()),
                        "duration": seg["duration"],
                        "text": text,
                        # Raw originals kept alongside the normalized target, so the
                        # normalization policy can change without cutting audio again.
                        "transcription": seg["transcription"],
                        "translation": seg["translation"],
                        "has_translation": seg.get("has_translation", False),
                        "source_lang": "azz",
                        "target_lang": "azz" if segment_task == "asr" else "es",
                        "task": segment_task,
                        "pnc": "no",
                        "eaf_path": seg.get("eaf_path"),
                        "annotation_id": seg.get("annotation_id"),
                    }
                )

        return entries


class EAFParser:
    def __init__(self, eaf_path):
        self.eaf_path = Path(eaf_path)
        self.tree = ET.parse(eaf_path)
        self.root = self.tree.getroot()

        self.time_slots = self._parse_time_slots()
        self.media_file: str | None = self._extract_media_file()

    def _parse_time_slots(self) -> dict:
        slots = {}
        time_order = self.root.find("TIME_ORDER")
        if time_order is not None:
            for slot in time_order.findall("TIME_SLOT"):
                slots[slot.get("TIME_SLOT_ID")] = int(slot.get("TIME_VALUE"))
        return slots

    def _extract_media_file(self) -> str | None:
        header = self.root.find("HEADER")
        if header is not None:
            descriptor = header.find("MEDIA_DESCRIPTOR")
            if descriptor is not None:
                media_url = descriptor.get("MEDIA_URL") or descriptor.get(
                    "RELATIVE_MEDIA_URL"
                )
                if media_url:
                    return os.path.basename(media_url)
        return None

    def get_segments_with_tag(self, has_translation: bool = True):
        """Extract segments from the EAF file.

        Args:
            has_translation: If True, only return segments that have a translation tier.
                           If False, only return segments without translation (for transcription-only datasets).
        """
        transcriptions = {}

        # First pass: extract transcription tiers
        for tier in self.root.findall("TIER"):
            ling_type_ref = tier.get("LINGUISTIC_TYPE_REF")
            if ling_type_ref in ["Transcripción", "UtteranceType"]:
                for ann in tier.findall(".//ALIGNABLE_ANNOTATION"):
                    ann_id = ann.get("ANNOTATION_ID")
                    start_ts = ann.get("TIME_SLOT_REF1")
                    end_ts = ann.get("TIME_SLOT_REF2")

                    start_time = self.time_slots.get(start_ts, 0) / 1000.0
                    end_time = self.time_slots.get(end_ts, 0) / 1000.0
                    if start_time < 0 or end_time <= start_time:
                        logger.warning(
                            f"{self.eaf_path.name}: annotation {ann_id} has bad "
                            f"time slots ({start_time}s..{end_time}s); skipping"
                        )
                        continue

                    text_val = (
                        ann.find("ANNOTATION_VALUE").text
                        if ann.find("ANNOTATION_VALUE") is not None
                        else ""
                    )

                    transcriptions[ann_id] = {
                        "start": start_time,
                        "end": end_time,
                        "start_ts": start_ts,
                        "end_ts": end_ts,
                        "text": text_val,
                        "translation": None,
                        "annotation_id": ann_id,
                        "eaf_path": str(self.eaf_path),
                    }

        # Second pass: extract translation tiers if they exist
        for tier in self.root.findall("TIER"):
            if tier.get("LINGUISTIC_TYPE_REF") == "Traducción":
                for ann in tier.findall(".//REF_ANNOTATION"):
                    ref_id = ann.get("ANNOTATION_REF")
                    if ref_id in transcriptions:
                        text_val = (
                            ann.find("ANNOTATION_VALUE").text
                            if ann.find("ANNOTATION_VALUE") is not None
                            else ""
                        )
                        transcriptions[ref_id]["translation"] = text_val

        # Filter based on has_translation flag
        results = [
            {
                "audio_file": self.media_file,
                "start": seg["start"],
                "end": seg["end"],
                "start_ts": seg["start_ts"],
                "end_ts": seg["end_ts"],
                "duration": seg["end"] - seg["start"],
                "transcription": seg["text"],
                "translation": seg["translation"],
                "has_translation": bool(
                    seg.get("translation") and seg["translation"].strip()
                ),
                "annotation_id": seg["annotation_id"],
                "eaf_path": seg["eaf_path"],
            }
            for seg in transcriptions.values()
        ]

        if has_translation:
            # Return only segments that actually have translations
            return [s for s in results if s["has_translation"]]
        else:
            # Return only segments without translations. The "or results" fallback
            # this used to have silently re-added translated segments (Spanish
            # targets) to the ASR manifests when a file had none.
            return [s for s in results if not s["has_translation"]]


class AN4Processor(LanguageProcessor):
    """
    Processor for the AN4 dataset that generates both ASR (English) and AST
    (English → German) manifest entries.

    Mirrors the tutorial in Multi_Task_Adapters.py: it reads transcription files,
    builds ASR manifests, uses T5-small to translate English text into German for
    AST manifests, and writes combined train/test manifest pairs.
    """

    def __init__(
        self,
        name: str,
        out_dir: str,
        data_dir: str,
        max_examples: int | None = None,
        do_ast: bool = True,
    ):
        super().__init__(name, out_dir, max_examples)
        os.makedirs(out_dir, exist_ok=True)
        self.data_dir = Path(data_dir)
        self.do_ast = do_ast

        # Paths inside the extracted AN4 archive
        self.train_transcripts = (
            self.data_dir / "an4" / "etc" / "an4_train.transcription"
        )
        self.test_transcripts = self.data_dir / "an4" / "etc" / "an4_test.transcription"
        self.wav_subdir = "wav"

        # Output manifests
        self.train_manifest = os.path.join(out_dir, "train_manifest.json")
        self.test_manifest = os.path.join(out_dir, "test_manifest.json")
        self.ast_train_manifest = os.path.join(out_dir, "ast_train_manifest.json")
        self.ast_test_manifest = os.path.join(out_dir, "ast_test_manifest.json")
        self.combined_train_manifest = os.path.join(
            out_dir, "combined_train_manifest.json"
        )
        self.combined_test_manifest = os.path.join(
            out_dir, "combined_test_manifest.json"
        )

        # Cached T5 model (lazy-loaded)
        self._t5_model = None
        self._t5_tokenizer = None

    # ── helpers ──────────────────────────────────────────────

    @property
    def t5_model(self):
        """Lazy-load the T5 model for translation."""
        if self._t5_model is None:
            import torch

            self._t5_tokenizer = T5Tokenizer.from_pretrained("google-t5/t5-small")
            self._t5_model = T5ForConditionalGeneration.from_pretrained(
                "google-t5/t5-small"
            )
            if torch.cuda.is_available():
                self._t5_model = self._t5_model.cuda()
        return self._t5_model

    @property
    def t5_tokenizer(self):
        if self._t5_tokenizer is None:
            _ = self.t5_model  # trigger lazy load
        return self._t5_tokenizer

    def translate_batch(self, texts: list[str]) -> list[str]:
        """Translate a batch of English texts into German via T5."""
        prefix = "translate English to German"
        prompts = [f"{prefix}: {t}" for t in texts]
        input_ids = self.t5_tokenizer(
            prompts, return_tensors="pt", padding=True, truncation=True
        ).input_ids.to(self.t5_model.device)
        outputs = self.t5_model.generate(input_ids, max_new_tokens=64)
        return [self.t5_tokenizer.decode(o, skip_special_tokens=True) for o in outputs]

    # ── public API ───────────────────────────────────────────

    def process(self, task: str = "multitask") -> dict:
        """
        Build ASR + AST manifests from AN4 transcription files and return a dict
        mapping split names → list of manifest entries, identical in structure to
        the other LanguageProcessor implementations:

            {"train": [...], "validation": [...], "test": [...]}
        """
        self.do_ast = task in ("ast", "multitask")
        self._prepare_data()

        # ── 1. read base ASR manifests ───────────────────────
        train_entries = self._read_transcription_file(
            self.train_transcripts, "an4/wav/an4_clstk"
        )
        test_entries = self._read_transcription_file(
            self.test_transcripts, "an4/wav/an4test_clstk"
        )

        # ── 2. generate AST manifests (EN→DE) ────────────────
        if self.do_ast:
            ast_train = copy.deepcopy(train_entries)
            ast_test = copy.deepcopy(test_entries)
            batch_size = 32

            for i in tqdm.tqdm(
                range(0, len(train_entries), batch_size), desc="AST train"
            ):
                batch_texts = [x["text"] for x in train_entries[i : i + batch_size]]
                translations = self.translate_batch(batch_texts)
                for j, t in enumerate(translations):
                    ast_train[i + j]["text"] = t
                    ast_train[i + j]["task"] = "ast"
                    ast_train[i + j]["target_lang"] = "de"

            for idx, entry in tqdm.tqdm(enumerate(ast_test), desc="AST test"):
                trans = self.translate_batch([entry["text"]])[0]
                ast_test[idx]["text"] = trans
                ast_test[idx]["task"] = "ast"
                ast_test[idx]["target_lang"] = "de"

            from nemo.collections.asr.parts.utils.manifest_utils import write_manifest

            write_manifest(self.ast_train_manifest, ast_train)
            write_manifest(self.ast_test_manifest, ast_test)

        # ── 3. combine ASR + AST → combined manifests ────────
        combined_train_all = list(train_entries) + (
            copy.deepcopy(ast_train) if self.do_ast else []
        )
        combined_test = list(test_entries) + (
            copy.deepcopy(ast_test) if self.do_ast else []
        )

        # Split a portion of train for validation
        random.seed(42)
        random.shuffle(combined_train_all)
        val_size = int(len(combined_train_all) * 0.1)
        combined_val = combined_train_all[:val_size]
        combined_train = combined_train_all[val_size:]

        from nemo.collections.asr.parts.utils.manifest_utils import write_manifest

        write_manifest(self.train_manifest, train_entries)
        write_manifest(self.test_manifest, test_entries)
        write_manifest(self.combined_train_manifest, combined_train)
        write_manifest(self.combined_test_manifest, combined_test)

        # Return dict in the same shape as other processors:
        # {"train": ..., "validation": ..., "test": ...}
        if task == "asr":
            shuffled = list(train_entries)
            random.shuffle(shuffled)
            n_val = int(len(shuffled) * 0.1)
            return {
                "train": shuffled[n_val:],
                "validation": shuffled[:n_val],
                "test": test_entries,
            }
        if task == "ast":
            shuffled = list(ast_train)
            random.shuffle(shuffled)
            n_val = int(len(shuffled) * 0.1)
            return {
                "train": shuffled[n_val:],
                "validation": shuffled[:n_val],
                "test": ast_test,
            }
        return {
            "train": combined_train,
            "validation": combined_val,
            "test": combined_test,
        }

    def _prepare_data(self):
        """Download, extract, and convert AN4 dataset if not present."""
        data_dir = self.data_dir
        os.makedirs(data_dir, exist_ok=True)

        tar_path = data_dir / "an4_sphere.tar.gz"

        if not tar_path.exists():
            logger.info("Downloading AN4 dataset...")
            an4_url = (
                "https://dldata-public.s3.us-east-2.amazonaws.com/an4_sphere.tar.gz"
            )
            wget.download(an4_url, str(data_dir))
        else:
            logger.info("Tarfile already exists.")

        if not (data_dir / "an4").exists():
            logger.info("Extracting AN4 dataset...")
            with tarfile.open(tar_path) as tar:
                tar.extractall(path=data_dir)

            logger.info("Converting .sph to .wav...")
            sph_list = glob.glob(str(data_dir / "an4/**/*.sph"), recursive=True)
            for sph_path in tqdm.tqdm(sph_list, desc="Converting SPH to WAV"):
                wav_path = sph_path[:-4] + ".wav"
                # AN4 .sph files are 22.05 kHz; sox resamples to 16 kHz
                subprocess.run(
                    ["sox", sph_path, "-r", str(TARGET_SAMPLE_RATE), wav_path]
                )
            logger.info("Finished conversion.")

    def make_splits(self, segments) -> dict:
        """AN4 uses pre-defined splits from the transcription files; this is a no-op."""
        return {
            "train": segments if isinstance(segments, list) else [],
            "validation": [],
            "test": [],
        }

    # ── internal: read transcription file → manifest entries ─

    def _read_transcription_file(
        self, transcripts_path: Path, wav_subdir_rel: str
    ) -> list[dict]:
        """
        Parse an AN4 .transcription file and return manifest-compatible entries.

        Each line looks like:
            <s> transcript text </s> (fileID)
        """
        if not transcripts_path.exists():
            raise FileNotFoundError(f"Transcription file not found: {transcripts_path}")

        entries = []
        with open(transcripts_path, "r") as fin:
            for line in fin:
                # Parse transcript and file ID
                paren_idx = line.find("(")
                if paren_idx == -1:
                    continue
                transcript = line[:paren_idx].lower().strip()
                transcript = transcript.replace("<s>", "").replace("</s>", "")

                file_id = line[paren_idx + 1 : -2]  # e.g. "cen4-fash-b"
                speaker_subdir = file_id[file_id.find("-") + 1 : file_id.rfind("-")]
                audio_filename = file_id + ".wav"
                audio_path = os.path.join(
                    self.data_dir, wav_subdir_rel, speaker_subdir, audio_filename
                )

                if not os.path.isfile(audio_path):
                    continue

                duration = librosa.core.get_duration(path=audio_path)
                entries.append(
                    {
                        "audio_filepath": os.path.abspath(audio_path),
                        "duration": float(duration),
                        "text": transcript,
                        "pnc": "no",
                        "source_lang": "en",
                        "target_lang": "en",
                        "task": "asr",
                    }
                )

        if self.max_examples is not None:
            entries = entries[: self.max_examples]

        return entries
