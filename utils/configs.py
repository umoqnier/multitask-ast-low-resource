from pathlib import Path

DATASETS_PATH = Path("datasets")
CANARY_MODEL_ID = "nvidia/canary-1b-v2"
CANARY_FLASH_MODEL_ID = "nvidia/canary-1b-flash"
MODELS_PATH = Path("models")
MANIFESTS_PATH = Path("manifests")
QUECHUA_PATH = DATASETS_PATH / Path("quechua")
# Hugginface ID
MAPUCHE_ID = "mengct00/Mapudungun_iwslt26"
MAPUCHE_DATASET_PATH = DATASETS_PATH / Path("mapuche")
NAHUATL_PATH = DATASETS_PATH / Path("nahuatl")
AN4_PATH = DATASETS_PATH / Path("an4")
# FLEURS Spanish (read speech, HF): smoke-test set for the training pipeline
FLEURS_DATASET_ID = "google/fleurs"
FLEURS_ES_CODE = "es_419"
FLEURS_PATH = DATASETS_PATH / Path("fleurs")
# Audios with translation are Botanica only
NAHUATL_AUDIOS_PATH = NAHUATL_PATH / Path("Sound-files-Puebla-Nahuatl")
NAHUATL_TRANSLATIONS_PATH = (
    NAHUATL_PATH
    / Path("Pueble-Nahuatl-Manifest")
    / Path("ELAN-files-Final-proofed-and-most-translated")
)
NAHUATL_TRANSCRIPTIONS_PATH = (
    NAHUATL_PATH / Path("Pueble-Nahuatl-Manifest") / Path("ELAN-files-First-draft-only")
)
SPLITS_RATIOS = {"train": 0.8, "test": 0.1, "validation": 0.1}

# Manifest directory names (--language-mode) mapped to the language IDs used in
# Canary prompts and sub-tokenizer names, plus the shared AST target language.
LANG_CODES = {"azz": "azz", "map": "map", "que": "que", "an4": "en", "fleurs": "es"}
# AST entries are prompted the way Canary was trained (en->X): source_lang is
# the *prompt token* |en|, a Canary default (no <|azz|> exists and none are
# added), so it must never be read as "the audio is English". The real spoken
# language lives in the manifest's `lang` field (cli_speech_runpod's own
# convention: canary_entry() in src/asr/data.py).
AST_SOURCE_LANG = "en"
AST_TARGET_LANG = "es"

# Registry mapping language codes to their download resources
DATASET_DOWNLOAD_REGISTRY = {
    "azz": {
        "urls": [
            "https://openslr.trmal.net/resources/92/Puebla-Nahuatl-Manifest.tgz",
            "https://openslr.trmal.net/resources/92/SpeechTranslation_Nahuatl_Manifest.tgz",
        ],
        "patterned_urls": [
            (
                "https://openslr.trmal.net/resources/92/Sound-Files-Puebla-Nahuatl.tgz.part{:02d}",
                range(10),
            ),
        ],
        "dest_dir": NAHUATL_PATH,
    },
}
