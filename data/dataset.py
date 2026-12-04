from typing import Protocol

import torch
from lhotse import CutSet
from lhotse.cut import Cut
from lhotse.dataset import AudioSamples
from lhotse.dataset.collation import collate_vectors
from nemo.collections.asr.data.audio_to_text_lhotse_prompted import (
    PromptedAudioToTextMiniBatch,
)
from nemo.collections.common.data.prompt_fn import get_prompt_format_fn
from nemo.collections.common.prompts import PromptFormatter
from torch.utils.data import Dataset

from utils.logging_utils import get_logger

logger = get_logger(__name__)


class TokenizerSpec(Protocol):
    pad_id: int


class MyCanaryPromptedAudioToTextLhotseDataset(Dataset):
    """Lhotse dataset with prompt formatting."""

    def __init__(
        self,
        tokenizer: TokenizerSpec,
        prompt: PromptFormatter,
        fault_tolerant: bool = True,
        print_batches: int = 0,
        prompt_lang: str | None = None,
    ):
        super().__init__()
        self.tokenizer = tokenizer
        # fault_tolerant=False turns a corrupt/unreadable recording into an error
        # instead of a silently dropped cut (debug runs only).
        self.load_audio = AudioSamples(fault_tolerant=fault_tolerant)
        self.padding_value = self.tokenizer.pad_id
        self.prompt = prompt
        self.prompt_format_fn = get_prompt_format_fn(Cut, self.prompt)
        self.print_batches = print_batches
        self.prompt_lang = prompt_lang
        tok_dict = getattr(self.tokenizer, "tokenizers_dict", None)
        self.supported_langs = (
            {k for k in tok_dict.keys() if k != "spl_tokens"}
            if isinstance(tok_dict, dict)
            else None
        )

    def _map_lang(self, lang: str | None) -> str | None:
        if not lang or self.supported_langs is None or lang in self.supported_langs:
            return lang
        if self.prompt_lang is not None:
            return self.prompt_lang
        raise ValueError(
            f"Language {lang!r} is not in tokenizer languages {sorted(self.supported_langs)}. "
            "Pass --prompt-lang (e.g. --prompt-lang es) when fine-tuning a pretrained Canary model."
        )

    def _format_cut(self, cut: Cut):
        if not self.prompt_lang and self.supported_langs is None:
            return self.prompt_format_fn(cut, self.prompt)

        custom = cut.custom or {}
        orig_src = custom.get("source_lang")
        orig_tgt = custom.get("target_lang")
        orig_sup_langs = [s.language for s in cut.supervisions]

        mapped_src = self._map_lang(orig_src)
        mapped_tgt = self._map_lang(orig_tgt)
        changed = (mapped_src != orig_src) or (mapped_tgt != orig_tgt)
        if not changed and all(self._map_lang(l) == l for l in orig_sup_langs):
            return self.prompt_format_fn(cut, self.prompt)

        try:
            if "source_lang" in custom:
                custom["source_lang"] = mapped_src
            if "target_lang" in custom:
                custom["target_lang"] = mapped_tgt
            for sup, orig_l in zip(cut.supervisions, orig_sup_langs):
                sup.language = self._map_lang(orig_l)
            return self.prompt_format_fn(cut, self.prompt)
        finally:
            # Preserve manifest source_lang/target_lang on the returned CutSet so
            # MultiTaskMetric constraints (.source_lang==.target_lang vs !=) stay accurate.
            if "source_lang" in custom:
                custom["source_lang"] = orig_src
            if "target_lang" in custom:
                custom["target_lang"] = orig_tgt
            for sup, orig_l in zip(cut.supervisions, orig_sup_langs):
                sup.language = orig_l

    def __getitem__(self, cuts: CutSet) -> PromptedAudioToTextMiniBatch:
        # TODO: Implement augmentations
        audio, audio_lens, cuts = self.load_audio(cuts)
        answers, prompts, prompts_with_answers = [], [], []
        for cut in cuts:
            fmt = self._format_cut(cut)
            # Empty answers/prompt-only sequences teach the decoder to emit control
            # tokens; catching it here points at the manifest instead of the model.
            if not len(fmt["context_ids"]) or not len(fmt["answer_ids"]):
                raise ValueError(
                    f"Cut {cut.id} formats to an empty prompt or answer: "
                    f"prompt={len(fmt['context_ids'])} answer={len(fmt['answer_ids'])}"
                )
            answers.append(fmt["answer_ids"])
            prompts.append(fmt["context_ids"])
            prompts_with_answers.append(fmt["input_ids"])

        if self.print_batches > 0:
            self.print_batches -= 1
            self._debug_print(cuts, prompts, answers, prompts_with_answers)

        transcript, transcript_lens = self._collate_tokens(answers)
        p_with_a, p_with_a_lens = self._collate_tokens(prompts_with_answers)
        prompts, prompt_lens = self._collate_tokens(prompts)

        return PromptedAudioToTextMiniBatch(
            audio=audio,
            audio_lens=audio_lens,
            transcript=transcript,
            transcript_lens=transcript_lens,
            prompt=prompts,
            prompt_lens=prompt_lens,
            prompted_transcript=p_with_a,
            prompted_transcript_lens=p_with_a_lens,
            cuts=cuts.drop_in_memory_data(),
        )

    def _debug_print(
        self,
        cuts: CutSet,
        prompts: list,
        answers: list,
        prompts_with_answers: list,
    ) -> None:
        """Dump the exact sequences the decoder is trained on (diagnostics only)."""
        detok = self.tokenizer.ids_to_text
        for cut, p, a, pa in zip(cuts, prompts, answers, prompts_with_answers):
            p, a, pa = (torch.as_tensor(x).tolist() for x in (p, a, pa))
            logger.info(
                f"cut={cut.id} target_lang={cut.custom.get('target_lang')}\n"
                f"  prompt {len(p)} ids {p} -> {detok(p)!r}\n"
                f"  answer {len(a)} ids {a} -> {detok(a)!r}\n"
                f"  full   {len(pa)} ids -> {detok(pa)!r}"
            )

    def _collate_tokens(
        self, tokens: list[list[int] | torch.Tensor]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        tensors = [torch.as_tensor(t) for t in tokens]
        lens = torch.tensor([t.size(0) for t in tensors], dtype=torch.long)
        padded = collate_vectors(tensors, padding_value=self.padding_value)
        return padded, lens
