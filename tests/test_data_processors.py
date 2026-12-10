"""Self-checks for data/processors.py (EAF parsing, manifest entry contract).

Run: .venv/bin/python tests/test_data_processors.py
"""

import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data.processors import (
    EAFParser,
    NahuatlProcessor,
    budget_take,
    normalize_entry,
)
from utils.configs import SPLITS_RATIOS

EAF = """<?xml version="1.0" encoding="UTF-8"?>
<ANNOTATION_DOCUMENT FORMAT="3.0" VERSION="3.0">
 <HEADER MEDIA_FILE="" TIME_UNITS="milliseconds">
  <MEDIA_DESCRIPTOR MEDIA_URL="file:///F:/rec/{media}.wav" MIME_TYPE="audio/x-wav"/>
 </HEADER>
 <TIME_ORDER>
  <TIME_SLOT TIME_SLOT_ID="ts1" TIME_VALUE="0"/>
  <TIME_SLOT TIME_SLOT_ID="ts2" TIME_VALUE="3000"/>
  <TIME_SLOT TIME_SLOT_ID="ts3" TIME_VALUE="6000"/>
 </TIME_ORDER>
 <LINGUISTIC_TYPE LINGUISTIC_TYPE_ID="Transcripción" TIME_ALIGNABLE="true"/>
 <LINGUISTIC_TYPE LINGUISTIC_TYPE_ID="Traducción" TIME_ALIGNABLE="false"/>
 <TIER LINGUISTIC_TYPE_REF="Transcripción" TIER_ID="T">
  <ALIGNABLE_ANNOTATION ANNOTATION_ID="a1" TIME_SLOT_REF1="ts1" TIME_SLOT_REF2="ts2">
   <ANNOTATION_VALUE>se kwalo.</ANNOTATION_VALUE>
  </ALIGNABLE_ANNOTATION>
  <ALIGNABLE_ANNOTATION ANNOTATION_ID="a2" TIME_SLOT_REF1="ts2" TIME_SLOT_REF2="ts3">
   <ANNOTATION_VALUE>ni:kitsi:n.</ANNOTATION_VALUE>
  </ALIGNABLE_ANNOTATION>
  <ALIGNABLE_ANNOTATION ANNOTATION_ID="a3" TIME_SLOT_REF1="ts2" TIME_SLOT_REF2="ts2">
   <ANNOTATION_VALUE>zero duration</ANNOTATION_VALUE>
  </ALIGNABLE_ANNOTATION>
 </TIER>
 <TIER LINGUISTIC_TYPE_REF="Traducción" TIER_ID="Tr">
  <REF_ANNOTATION ANNOTATION_ID="r1" ANNOTATION_REF="a2">
   <ANNOTATION_VALUE>aqui esta mi flor</ANNOTATION_VALUE>
  </REF_ANNOTATION>{extra}
 </TIER>
</ANNOTATION_DOCUMENT>
"""

EXTRA_REF = """
  <REF_ANNOTATION ANNOTATION_ID="r2" ANNOTATION_REF="a1">
   <ANNOTATION_VALUE>hola</ANNOTATION_VALUE>
  </REF_ANNOTATION>"""

with tempfile.TemporaryDirectory() as tmp:
    mixed = Path(tmp) / "mixed.eaf"
    mixed.write_text(EAF.format(media="mixed", extra=""), encoding="utf-8")
    parsed = EAFParser(mixed)

    # Zero-duration annotation is dropped here, not cut into a 0-frame chunk later.
    asr = parsed.get_segments_with_tag(has_translation=False)
    assert [s["transcription"] for s in asr] == ["se kwalo."], asr
    assert asr[0]["audio_file"] == "mixed.wav"
    assert asr[0]["annotation_id"] == "a1" and asr[0]["eaf_path"] == str(mixed)
    assert abs(asr[0]["duration"] - 3.0) < 1e-9

    ast = parsed.get_segments_with_tag(has_translation=True)
    assert [s["translation"] for s in ast] == ["aqui esta mi flor"], ast

    # A file where every segment has a translation must yield nothing for ASR:
    # the "or results" fallback used to return the Spanish targets instead.
    all_translated = Path(tmp) / "all-tr.eaf"
    all_translated.write_text(
        EAF.format(media="all-tr", extra=EXTRA_REF), encoding="utf-8"
    )
    assert EAFParser(all_translated).get_segments_with_tag(has_translation=False) == []

    # build_datasets.py writes the language IDs the prompts/metrics need, per task.
    # AST uses Canary's own en->X pair (no <|azz|> token exists), keeping the
    # spoken language in `lang` (cli_speech_runpod's canary_entry convention).
    asr_entry = normalize_entry({"task": "asr"}, "azz", "multitask")
    ast_entry = normalize_entry({"task": "ast"}, "azz", "multitask")
    assert (asr_entry["source_lang"], asr_entry["target_lang"]) == ("azz", "azz")
    assert (ast_entry["source_lang"], ast_entry["target_lang"]) == ("en", "es")
    assert ast_entry["lang"] == "azz"
    assert ast_entry["pnc"] == "no"

    # --max-examples must stop each split at its proportional budget BEFORE
    # cutting the rest of the audio (expensive EAF/audio parts are stubbed out).
    cuts = []

    class FakeNahuatl(NahuatlProcessor):
        def _load_segments(self, task="multitask"):
            return [
                {
                    "audio_file": f"rec{i}.wav",
                    "start": 0.0,
                    "end": 3.0,
                    "start_ts": "0",
                    "end_ts": "3000",
                    "duration": 3.0,
                    "transcription": "se kwalo.",
                    "translation": "",
                    "has_translation": False,
                }
                for i in range(40)
            ]

        def _find_audio_file(self, filename):
            return Path(tmp) / filename

        def cut_audio_chunk(self, audio_path, segment, task):
            cuts.append(audio_path)
            return audio_path

    entries = FakeNahuatl("Nahuatl", tmp, tmp, max_examples=10).process(task="asr")
    caps = {s: int(10 * SPLITS_RATIOS[s]) for s in SPLITS_RATIOS}
    assert {k: len(v) for k, v in entries.items()} == caps, entries
    assert len(cuts) == sum(caps.values()), (
        f"cut {len(cuts)} chunks, expected early stop"
    )

# NeMo tutorials (and configs/nemo/*.yaml) assume 16 kHz mono audio, so chunks
# cut from 48 kHz stereo sources must be resampled down, not passed through.
with tempfile.TemporaryDirectory() as tmp:
    import numpy as np
    import soundfile as sf

    from data.processors import TARGET_SAMPLE_RATE

    data_dir = Path(tmp) / "nah"
    src = data_dir / "rec.wav"
    src.parent.mkdir(parents=True)
    sr = 48000
    t = np.linspace(0.0, 1.0, sr, dtype="float32")
    stereo = np.stack(
        [np.sin(2 * np.pi * 440 * t), np.sin(2 * np.pi * 330 * t)], axis=1
    )
    sf.write(src, stereo, sr)

    proc = NahuatlProcessor("Nahuatl", f"{tmp}/out", str(data_dir))
    seg = {"start": 0.0, "end": 1.0, "start_ts": "0", "end_ts": "1000"}
    chunk = proc.cut_audio_chunk(src, seg, "asr")
    info = sf.info(chunk)
    assert TARGET_SAMPLE_RATE == 16000
    assert (info.samplerate, info.channels) == (16000, 1), info
    assert abs(info.duration - 1.0) < 0.05, info

    # A leftover chunk from a pre-16kHz build (source rate) is re-cut, not reused.
    sf.write(chunk, stereo, sr)
    chunk = proc.cut_audio_chunk(src, seg, "asr")
    info = sf.info(chunk)
    assert (info.samplerate, info.channels) == (16000, 1), info

# FLEURS budget fill: seeded shuffle, stops at the first index that crosses
# the budget, and yields everything (shuffled) when the budget is None or
# larger than the dataset.
durs = [10.0] * 100
assert len(budget_take(durs, 500.0)) == 50
assert budget_take(durs, 10_000.0) == budget_take(durs, 10_000.0)
assert sorted(budget_take(durs, 1_000_000.0)) == list(range(100))
assert sorted(budget_take(durs, None)) == list(range(100))
short = budget_take(durs, 35.0)
assert sum(durs[i] for i in short[:-1]) < 35.0 <= sum(durs[i] for i in short)

print("OK")
