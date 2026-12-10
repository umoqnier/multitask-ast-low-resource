from typing import Protocol

import torch
from lhotse import CutSet
from lhotse.cut import Cut, PaddingCut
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
        prompt_only_langs: list[str] | None = None,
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
        # Languages a Canary model has no sub-tokenizer for: AST manifests
        # declare the Canary-native pair en->es, and from-scratch AST trains
        # only `es`, so |en| exists in spl_tokens without a BPE model.
        self.prompt_lang = prompt_lang
        self.prompt_only_langs = list(prompt_only_langs or [])
        # NeMo 3.x CanaryTokenizer exposes tokenizers_dict; NeMo 2.4.x exposes
        # .langs. Supported languages = tokenizer langs minus the control-token
        # vocab; None only for tokenizers with no language registry at all.
        tok_dict = getattr(self.tokenizer, "tokenizers_dict", None)
        if isinstance(tok_dict, dict):
            self.supported_langs = {k for k in tok_dict if k != "spl_tokens"}
        else:
            langs = getattr(self.tokenizer, "langs", None)
            self.supported_langs = (
                {l for l in langs if l != "spl_tokens"} if langs else None
            )
        if self.supported_langs is not None and prompt_only_langs:
            self.supported_langs = self.supported_langs | set(prompt_only_langs)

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
        if (
            not self.prompt_lang
            and not self.prompt_only_langs
            and self.supported_langs is None
        ):
            return self.prompt_format_fn(cut, self.prompt)

        # Bucket padding wraps cuts in a MixedCut, and the image's lhotse
        # (1.30.3) raises on MixedCut.custom; lhotse >= 1.31 resolves it to the
        # single inner cut. Reach the inner non-padding cuts explicitly so the
        # prompt-lang mapping works on both versions.
        inner_cuts = (
            [t.cut for t in cut.tracks if not isinstance(t.cut, PaddingCut)]
            if hasattr(cut, "tracks")
            else [cut]
        )
        # Per-cut snapshots of the fields we temporarily overwrite; the restore
        # keeps manifest source_lang/target_lang on the returned CutSet, so
        # MultiTaskMetric constraints (.source_lang==.target_lang vs !=) stay
        # accurate.
        snapshot = [
            (
                c,
                {
                    k: c.custom[k]
                    for k in ("source_lang", "target_lang")
                    if c.custom and k in c.custom
                },
                [s.language for s in c.supervisions],
            )
            for c in inner_cuts
        ]

        try:
            for c, orig_custom, orig_sup_langs in snapshot:
                if c.custom:
                    for key, orig in orig_custom.items():
                        c.custom[key] = self._map_lang(orig)
                for sup, orig_l in zip(c.supervisions, orig_sup_langs):
                    sup.language = self._map_lang(orig_l)
            return self.prompt_format_fn(cut, self.prompt)
        finally:
            for c, orig_custom, orig_sup_langs in snapshot:
                if c.custom:
                    c.custom.update(orig_custom)
                for sup, orig_l in zip(c.supervisions, orig_sup_langs):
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
