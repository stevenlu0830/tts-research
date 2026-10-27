"""Shared helpers for the Phase 1 data pipeline scripts.

All paths in the config and in the output files are relative to the repository root, so the same
filelists work on the Mac and on the GPU machine.
"""

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from unidecode import unidecode

REPO_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = REPO_ROOT / "configs" / "data_pipeline.yaml"

# Letters and ordinary punctuation only: no digits, symbols or brackets that the phonemizer or the
# ASR check would have to guess how to read.
_ALLOWED_TEXT = re.compile(r"^[A-Za-z ,.;:!?'\"()\-]+$")
# Titles Matcha's abbreviation list misses when they appear without a full stop ("Mr Smith").
_TITLES = [(re.compile(rf"\b{abbr}\b\.?"), word) for abbr, word in (("mrs", "missus"), ("mr", "mister"), ("dr", "doctor"))]


def load_config():
    with open(CONFIG_PATH, encoding="utf-8") as f:
        return yaml.safe_load(f)


def repo_path(rel):
    return REPO_ROOT / rel


def speakers(cfg):
    """Every speaker in the study with its label, role and the speaker ID used by G3 and G+."""
    out = []
    for i, (label, s) in enumerate(cfg["targets"].items()):
        out.append({**s, "label": label, "role": "target", "spk_id": i})
    for j, s in enumerate(cfg["pool"]):
        out.append({**s, "label": f"P{j + 1}", "role": "pool", "spk_id": len(cfg["targets"]) + j})
    return out


def reader_rng(cfg, reader, stream):
    """Independent, reproducible random stream per reader and purpose."""
    return np.random.default_rng([cfg["seed"], int(reader), stream])


def load_manifests(cfg, reader, quality):
    """All clips of one reader/quality across the official train/dev/test manifests.

    Some reader/quality pairs (e.g. 6097 "other") only have a train manifest.
    """
    raw = repo_path(cfg["paths"]["raw_dir"])
    rows = []
    for split in ("train", "dev", "test"):
        path = raw / f"{reader}_manifest_{quality}_{split}.json"
        if not path.exists():
            continue
        with open(path, encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                r["official_split"] = split
                rows.append(r)
    return rows


def all_manifest_texts(cfg):
    """Normalized text of every clip of every reader in the dataset (both quality sets)."""
    raw = repo_path(cfg["paths"]["raw_dir"])
    texts = []
    for path in sorted(raw.glob("*_manifest_*_*.json")):
        with open(path, encoding="utf-8") as f:
            texts.extend(normalize_for_match(json.loads(line)["text_normalized"]) for line in f)
    return texts


def clip_id(audio_filepath):
    """audio/92_clean/10425/x_0001.flac -> 92_clean/10425/x_0001"""
    return str(Path(audio_filepath).relative_to("audio").with_suffix(""))


def wav_rel_path(cfg, cid):
    return f"{cfg['paths']['wav_dir']}/{cid}.wav"


def text_is_allowed(text):
    return bool(_ALLOWED_TEXT.match(unidecode(text)))


_matcha_text = None


def _matcha():
    """Matcha's text modules, imported on first use (loading espeak-ng takes a moment)."""
    global _matcha_text
    if _matcha_text is None:
        from matcha.text import cleaners, numbers
        from matcha.text.symbols import symbols

        _matcha_text = (cleaners, numbers, set(symbols))
    return _matcha_text


def phonemize(text):
    """Text -> IPA string, as Matcha's english_cleaners2 would produce at training time.

    Stripped, because Matcha strips every filelist line when it reads it, and espeak-ng leaves a
    trailing space when the text ends in a quote or bracket.
    """
    cleaners, _, _ = _matcha()
    return cleaners.english_cleaners2(text).strip()


def phonemes_are_valid(phonemes):
    _, _, symbol_set = _matcha()
    return len(phonemes.strip()) > 0 and all(ch in symbol_set for ch in phonemes)


def normalize_for_match(text):
    """Lowercase words only, used to compare ASR output with the reference and to find repeats."""
    cleaners, numbers, _ = _matcha()
    text = unidecode(text).lower()
    # Whisper writes "Mr." where the book text says "mister" (and the other way round), so both
    # sides are spelled out before comparing.
    for pattern, word in _TITLES:
        text = pattern.sub(word, text)
    text = cleaners.expand_abbreviations(text)
    text = numbers.normalize_numbers(text)
    text = text.replace("-", " ")
    text = re.sub(r"[^a-z' ]", " ", text)
    text = text.replace("'", "")
    return re.sub(r"\s+", " ", text).strip()


def read_tsv(path):
    return pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False)


def write_tsv(df, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, sep="\t", index=False)


def markdown_table(df):
    """A pandas DataFrame as a GitHub markdown table (avoids the optional tabulate dependency)."""
    lines = ["| " + " | ".join(map(str, df.columns)) + " |", "|" + "---|" * len(df.columns)]
    lines += ["| " + " | ".join(map(str, row)) + " |" for row in df.itertuples(index=False)]
    return "\n".join(lines)
