"""Self-check for mixed-task prediction ordering in scripts/evaluate_nemo.py."""

import sys
import types
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.evaluate_nemo import preprocess_text, run_predictions


class FakeModel:
    def __init__(self):
        self.calls = []

    def cuda(self):
        return self

    def to(self, dtype):
        return self

    def transcribe(self, paths, batch_size, **kwargs):
        self.calls.append((paths, batch_size, kwargs))
        return [types.SimpleNamespace(text=f"Prediction {path}!") for path in paths]


model = FakeModel()
predictions = run_predictions(
    model,
    ["first.wav", "second.wav", "third.wav"],
    ["ast", "asr", "ast"],
    batch_size=4,
    source_lang="en",
    target_lang="es",
)

assert predictions == [
    "prediction firstwav",
    "prediction secondwav",
    "prediction thirdwav",
]
assert [call[2]["task"] for call in model.calls] == ["asr", "ast"]
assert model.calls[0][2] == {"pnc": "no", "task": "asr", "source_lang": "en"}
assert model.calls[1][2] == {
    "pnc": "no",
    "task": "ast",
    "source_lang": "en",
    "target_lang": "es",
}
assert preprocess_text("¡Hola, Mundo!") == "hola mundo"

print("OK")
