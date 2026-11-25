"""Phase 8 and 9: the demo app, a local web page that says any text with any model of the study.

Type text (or pick one of the target's test sentences), choose speaker A, B or C and a model
(Independent, G3 or G+, untrained or trained on 10, 30, 60 or 120 minutes of the target's audio, or
Matcha's pretrained VCTK model) and press Generate. An "Advanced" switch adds the training seed, the
second 10-minute subset, the pilot runs and every 10k-step checkpoint where they exist. Which
checkpoint plays for each choice comes from demo_models.py.

The page plays what the study evaluated:
  - the same text conversion: data_utils.phonemize (espeak-ng through Matcha's english_cleaners2),
    then the checkpoint's own cleaners;
  - the same synthesis: synthesize.synthesize_waveform with the fixed settings (10 ODE steps,
    temperature 0.667, speaking rate 1.0, HiFi-GAN with the denoiser), on the CPU as synthesize.py;
  - the same noise seed: a test sentence uses its clip ID's seed and its phonemes from the split
    file, as synthesize.py does; any other text uses a seed from its own text, so the same sentence
    starts from the same noise in every model and generating twice gives the same audio.
A test sentence comes out exactly as synthesize.py makes it on this Mac (demo_check.py checks it).
It is not the trained models' own study clip, though: those were made on the GPU machine, whose
random numbers for the same seed differ from the CPU's, so the page plays a new sample of the same
model (the same length, different noise). For a test sentence of the chosen speaker, the page also
plays the real recording and its vocoder-only copy (Phase 2), what a perfect model would give.

Under each clip (Phase 9, demo_scores.py): the model's scores on the speaker's 100 test sentences
(WER, SIM, UTMOS) next to the real recordings, their vocoder copies and the untrained model, and
Phase 7's "did not converge" label, so a model that babbles is visibly a result, not a broken page.

Long text is split into sentences (and sentences over 200 characters at a comma), synthesized one
at a time and joined with a 0.25 s pause: Matcha was trained on 1-15 s clips. The 20 most recently
used models stay in memory (about 1.5 GB); the vocoder is loaded once.

Usage:
  .venv/bin/python scripts/demo_app.py               # opens http://localhost:7860 in Google Chrome
  .venv/bin/python scripts/demo_app.py --no-browser  # start the page without opening a browser
  .venv/bin/python scripts/demo_app.py --stand-ins   # ignore checkpoints/demo/, as before Phase 6
Without Chrome installed, the page opens in the default browser. Ctrl+C stops it.
Local only: no public share link, because the models imitate real people's voices.
demo_check.py tests everything here without a browser.
"""

import argparse
import html
import os
import re
import subprocess
import sys
import tempfile
import threading
import time
import webbrowser
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

import data_utils as du
import demo_help
import demo_models as dm
import demo_scores as ds
import eval_references as er
import synthesize as syn

MAX_CHARS = 500  # longest text the page accepts
MAX_SENTENCE_CHARS = 200  # about 12-15 s of speech, the longest training clips
PAUSE_SEC = 0.25  # silence between sentences of a long text
CACHE_SIZE = 20  # models kept in memory, about 73 MB each
PORT = 7860
CHROME = "Google Chrome"  # the browser the page opens in (macOS app name)
# Words whose full stop does not end a sentence (Matcha's abbreviation list plus a few common ones).
ABBREVIATIONS = {
    "mr", "mrs", "ms", "dr", "drs", "st", "co", "jr", "sr", "maj", "gen", "rev", "lt", "hon", "sgt",
    "capt", "esq", "ltd", "col", "ft", "prof", "vs", "etc", "mt",
}  # fmt: skip
EXAMPLES = [
    "The quick brown fox jumps over the lazy dog.",
    "Would you like a cup of tea before we start the next chapter?",
    "She sells sea shells by the sea shore, and the shells she sells are surely sea shells.",
    "The train left the station at seven. Nobody on the platform noticed the small brown suitcase "
    "left behind on the bench. By noon, it was the most talked-about object in the whole town.",
]


class InputError(Exception):
    """A problem with the text, shown on the page instead of a clip."""


# --- Text --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class TestSentence:
    target: str
    clip_id: str
    text: str
    phonemes: str
    wav: str  # the real recording, relative to the repository

    @property
    def real(self):
        return du.repo_path(self.wav)

    @property
    def vocoded(self):
        return du.repo_path(er.VOCODER_DIR) / f"{self.clip_id}.wav"


def load_test_sentences():
    """Each target's 100 test sentences, as synthesize.py reads them."""
    cfg = du.load_config()
    out = {}
    for spk in du.speakers(cfg):
        if spk["role"] == "target":
            df = du.read_tsv(er.split_path(cfg, spk, "test"))
            out[spk["label"]] = [TestSentence(spk["label"], r.clip_id, r.text, r.phonemes, r.wav) for r in df.itertuples()]
    return out


def _squash(text):
    return " ".join(text.split())


def split_sentences(text):
    """Free text -> sentences, split after . ! ? or … when the next word starts a new sentence (not
    after an abbreviation or an initial), and sentences over MAX_SENTENCE_CHARS split again at the
    last comma, semicolon, colon or dash before the limit (or the last space)."""
    pieces, start = [], 0
    for m in re.finditer(r"[.!?…]+[\"”’')\]]*\s+", text):
        words = text[start : m.start()].split()
        last = words[-1].strip("\"“‘'(").lower() if words else ""
        following = text[m.end() : m.end() + 1]
        if last in ABBREVIATIONS or len(last) == 1 or following.islower():
            continue
        pieces.append(text[start : m.end()])
        start = m.end()
    pieces.append(text[start:])

    out = []
    for piece in pieces:
        piece = _squash(piece)
        while len(piece) > MAX_SENTENCE_CHARS:
            head = piece[:MAX_SENTENCE_CHARS]
            cut = max(head.rfind(c) for c in ",;:—")
            if cut < MAX_SENTENCE_CHARS // 3:
                cut = head.rfind(" ")
            if cut <= 0:
                cut = MAX_SENTENCE_CHARS - 1
            out.append(piece[: cut + 1].strip())
            piece = piece[cut + 1 :].strip()
        out.append(piece)
    return [p for p in out if p]


def check_phonemes(phonemes):
    """Raise InputError when espeak-ng produced symbols the models have no ID for."""
    from matcha.text.symbols import symbols

    if phonemes.strip() and not du.phonemes_are_valid(phonemes):
        unknown = " ".join(sorted({ch for ch in phonemes if ch not in set(symbols)}))
        raise InputError(
            f"espeak-ng turned the text into symbols the models don't know ({unknown}). "
            "Remove or rewrite the words that contain them."
        )


def to_phonemes(sentence):
    """One sentence -> IPA, as data_utils.phonemize made the training filelists; "" when there is
    nothing to say (no letters espeak-ng can read, such as emoji or punctuation alone)."""
    try:
        phonemes = du.phonemize(sentence)
    except IndexError:  # english_cleaners2 turned the text into nothing before espeak-ng saw it
        return ""
    check_phonemes(phonemes)
    return phonemes if any(ch.isalpha() for ch in phonemes) else ""


# --- Synthesis ---------------------------------------------------------------------------------


def forget_positions(model):
    """Clear the cos/sin tables of the text encoder's rotary position embeddings. Matcha builds them
    for the longest input a model has seen and lets shorter inputs reuse the first rows, which changes
    a clip by about 1e-7 (a few steps of 24-bit audio) depending on what the model said before; found
    by demo_check.py. Cleared, every clip is the one a freshly loaded model makes, whatever came before."""
    for module in model.modules():
        if hasattr(module, "cos_cached"):
            module.cos_cached = module.sin_cached = None


class Synthesizer:
    """Models loaded on first use (the CACHE_SIZE most recently used are kept) and one vocoder."""

    def __init__(self, device=None, cache_size=CACHE_SIZE):
        self.device = torch.device(device or syn.pick_device())  # the CPU on the Mac, as synthesize.py
        self.cache_size = cache_size
        self.models = OrderedDict()  # ckpt -> (model, data_hparams, global_step)
        self._vocoder = None

    @property
    def vocoder(self):
        if self._vocoder is None:
            self._vocoder = syn.load_vocoder(self.device)
        return self._vocoder

    def model(self, ckpt):
        if ckpt in self.models:
            self.models.move_to_end(ckpt)
        else:
            path = du.repo_path(ckpt)
            model, data_hparams = syn.load_model(str(path), self.device)
            step = torch.load(path, map_location="cpu", weights_only=False, mmap=True)["global_step"]
            self.models[ckpt] = (model, data_hparams, int(step))
            while len(self.models) > self.cache_size:
                self.models.popitem(last=False)
        return self.models[ckpt]

    def speak(self, ckpt, sentences, spk_id):
        """sentences: (seed, phonemes) pairs -> one waveform with PAUSE_SEC between them."""
        model, data_hparams, step = self.model(ckpt)
        vocoder, denoiser = self.vocoder
        sr = data_hparams["sample_rate"]
        pause = np.zeros(round(PAUSE_SEC * sr), dtype=np.float32)
        parts = []
        for i, (seed, phonemes) in enumerate(sentences):
            forget_positions(model)
            wav = syn.synthesize_waveform(model, data_hparams, vocoder, denoiser, phonemes, spk_id, seed, self.device)
            parts += ([pause] if i else []) + [wav.numpy().astype(np.float32)]
        return np.concatenate(parts), sr, step


# --- The Generate button -----------------------------------------------------------------------


@dataclass
class Result:
    error: str | None = None  # the message shown instead of a clip
    wav: np.ndarray | None = None
    sample_rate: int = 22050
    path: str | None = None  # the clip as a 24-bit WAV, as synthesize.py writes it
    entry: dm.Entry | None = None
    spk_id: int | None = None
    step: int | None = None  # the checkpoint's training step
    sentences: int = 0
    test: TestSentence | None = None
    real: str | None = None  # real recording and vocoder-only copy, for a test sentence of the target
    vocoded: str | None = None
    seconds: float = 0.0  # time taken to synthesize
    notes: list = field(default_factory=list)
    scores: ds.Card | None = None  # the model's test scores (Phase 9)

    def summary(self):
        """What produced the clip, as plain-text parts (the page adds a coloured arm label)."""
        e = self.entry
        if self.error or e is None:
            return [self.error or ""]
        if e.arm == dm.VCTK:
            parts = [f"Matcha's pretrained VCTK model, step {self.step:,}", f"VCTK speaker {self.spk_id}", "pretrained"]
        else:
            speaker = f"speaker {e.target}" + (f" (ID {self.spk_id})" if e.arm != "S" else "")
            if e.status == "trained":
                which = f"step {self.step:,}" + (" (selected by dev WER)" if e.step is None else " (10k-step checkpoint)")
                parts = [e.run, which, speaker, "trained"]
            elif e.status == "stand-in":
                parts = [e.run, speaker, f"stand-in: not trained yet, so the untrained {e.arm} model (random weights) plays"]
            else:
                parts = [e.run, "step 0", speaker, "untrained: random weights, the 'learned nothing' floor"]
        duration = len(self.wav) / self.sample_rate
        parts.append(f"{duration:.1f} s of audio in {self.seconds:.1f} s")
        return parts + self.notes


class DemoApp:
    """Everything behind the page; demo_check.py drives it without a browser."""

    def __init__(self, demo_dir=dm.DEMO_DIR, stand_ins=False, device=None, out_dir=None):
        self.table = dm.load(demo_dir, stand_ins)
        self.scores = ds.Scores(self.table)
        self.synth = Synthesizer(device)
        self.test_sentences = load_test_sentences()
        self.by_text = {}
        for target, sents in self.test_sentences.items():
            for s in sents:
                self.by_text.setdefault(_squash(s.text), []).append(s)
        self.out_dir = Path(out_dir or tempfile.mkdtemp(prefix="tts_demo_"))
        self.lock = threading.Lock()  # one synthesis at a time: the noise seed is global to torch

    def warm_up(self):
        """Load espeak-ng, the vocoder and the default model, so the first click is quick."""
        du.phonemize("hello")
        _ = self.synth.vocoder
        default = self.table.get("S", "A", 120)
        if default and default.available:
            self.synth.model(default.ckpt)

    def find_test_sentence(self, text, target=None):
        """The test sentence whose text this is (the chosen target's first, if two share it)."""
        matches = self.by_text.get(_squash(text), [])
        return next((s for s in matches if s.target == target), matches[0] if matches else None)

    def generate(self, text, arm, target, level, vctk_speaker=0, seed=1, subset="a", step=None):
        """The Generate button: text and choices in, a Result (a clip, or a message) out."""
        text = (text or "").strip()
        if not text:
            return Result(error="Type some text first, or pick a test sentence.")
        if len(text) > MAX_CHARS:
            return Result(error=f"The text has {len(text)} characters; the limit is {MAX_CHARS}. Shorten it and try again.")
        entry = self.table.get(arm, target, int(level), int(seed), subset, step)
        if entry is None:
            return Result(error="The study has no model for this choice.")
        if not entry.available:
            return Result(error=f"Not available yet: {entry.run} has no exported checkpoint ({entry.ckpt}).")
        if arm == dm.VCTK:
            lo, hi = dm.VCTK_SPEAKERS
            if not lo <= int(vctk_speaker) <= hi:
                return Result(error=f"VCTK speaker numbers run from {lo} to {hi}.")
            spk_id = int(vctk_speaker)
        else:
            spk_id = entry.spk_id

        test = self.find_test_sentence(text, target)
        notes = []
        if test:  # a test sentence: its clip ID's seed and the phonemes the study synthesized it from
            sentences = [(syn.sentence_seed(test.clip_id), test.phonemes)]
            if arm != dm.VCTK:  # the VCTK model was not part of the study
                notes.append(
                    f"test sentence {test.clip_id}, with the study's phonemes and noise seed"
                    + (" (a new sample: the study made its clips on a GPU, whose noise differs)" if entry.status == "trained" else "")
                )
        else:
            try:
                sentences = [(syn.sentence_seed(s), p) for s in split_sentences(text) if (p := to_phonemes(s))]
            except InputError as e:
                return Result(error=str(e))
            if not sentences:
                return Result(error="espeak-ng found nothing to say in this text (no words it can read). Type some words.")
            if len(sentences) > 1:
                notes.append(f"{len(sentences)} sentences, joined with {PAUSE_SEC} s pauses")

        with self.lock:
            start = time.perf_counter()
            wav, sr, ckpt_step = self.synth.speak(entry.ckpt, sentences, spk_id)
            seconds = time.perf_counter() - start
        speaker = f"vctk{spk_id}" if arm == dm.VCTK else target
        path = self.out_dir / f"{entry.run}_{speaker}_step{ckpt_step}_{syn.sentence_seed(text):08x}.wav"
        sf.write(path, wav, sr, "PCM_24")  # as synthesize.py

        refs = test is not None and test.target == target and arm != dm.VCTK
        return Result(
            wav=wav, sample_rate=sr, path=str(path), entry=entry, spk_id=spk_id, step=ckpt_step,
            sentences=len(sentences), test=test, seconds=seconds, notes=notes, scores=self.scores.card(entry),
            real=str(test.real) if refs else None, vocoded=str(test.vocoded) if refs else None,
        )  # fmt: skip


# --- The page ----------------------------------------------------------------------------------

DEFAULTS = {"seed": "1", "subset": "a", "step": "selected"}
INTRO = f"""\
# Generic vs independent TTS: listen to the models
- Type a sentence (or pick a test sentence), choose a speaker and a model, and press **Generate**.
- *Independent* models (S) learned one target speaker alone.
- **G3** learned the three targets together.
- **G+** learned the three targets plus seven other speakers.
- The minutes are how much of the target speaker's audio the model saw.
- Under each clip: the model's scores from the study, next to the real recordings and an untrained model.
- Synthesis uses exactly the study's settings, on this Mac's CPU.
- New here? See [how the demo works]({demo_help.PATH}): the three kinds of model and what is inside one.
"""
VCTK_NOTE = (
    "Matcha's own model, fully trained by Matcha's authors on the VCTK corpus. It shows what good Matcha "
    "output sounds like, but it speaks with VCTK's speakers, not A, B or C, so it cannot be compared "
    "with the targets on speaker likeness."
)


def badge(arm):
    colour = dm.ARM_COLOURS.get(arm, "#7d7d7d")
    name = html.escape(dm.ARM_NAMES.get(arm, arm))
    return (
        f'<span style="background:{colour};color:#1a1a1a;border-radius:4px;padding:1px 7px;'
        f'font-weight:600;margin-right:6px">{name}</span>'
    )


# The scores table (Phase 9). Neutral greys, so it reads in light and dark mode and does not
# compete with the arm colours; the "did not converge" label is dark grey for the same reason.
CELL = "padding:3px 10px;border-bottom:1px solid rgba(128,128,128,.3);text-align:left"
NUM = "padding:3px 10px;border-bottom:1px solid rgba(128,128,128,.3);text-align:right;font-variant-numeric:tabular-nums"
HEADERS = [("WER", "lower is better"), ("SIM", "higher is better"), ("UTMOS", "higher is better")]


def not_converged_html(card):
    if card is None or not card.non_converged:
        return ""
    return (
        '<p style="margin:8px 0"><span style="background:#3b3b3b;color:#fff;border-radius:4px;padding:1px 7px;'
        'font-weight:600;margin-right:6px">⚠ did not converge</span>'
        f"Phase 7 marks this run as not converged: {html.escape(card.reason)}. What you hear is what the "
        "model learned: a result of the study, not a fault of the page.</p>"
    )


def scores_html(card):
    """The model's test scores next to the reference rows, with a plain-words legend."""
    if card is None:
        return ""
    if not card.rows:
        return f'<p style="margin-top:8px;opacity:.75">{html.escape(card.note)}</p>'

    def value(i, x):
        if x is None:
            return "–"
        return ds.pct(x) if i == 0 else f"{x:.3f}" if i == 1 else f"{x:.2f}"

    head = f'<th style="{CELL}"></th>' + "".join(
        f'<th style="{NUM}">{name} <span style="font-weight:400;opacity:.65">({hint})</span></th>' for name, hint in HEADERS
    )
    body = ""
    for row in card.rows:
        weight = "font-weight:700" if row.this else "opacity:.8"
        cells = "".join(f'<td style="{NUM}">{value(i, x)}</td>' for i, x in enumerate(row.values()))
        body += f'<tr style="{weight}"><td style="{CELL}">{html.escape(row.label)}</td>{cells}</tr>'
    sim = "how close the voice is to the speaker's real recordings (WavLM)"
    if card.sim_real is not None and card.sim_floor is not None:
        sim += f": the speaker's own recordings score {card.sim_real:.2f}, other people's voices {card.sim_floor:.2f}"
    legend = "".join(
        f"<li><b>{name}</b>: {html.escape(text)}.</li>"
        for name, text in (
            ("WER", "share of words a speech recognizer (HuBERT) gets wrong"),
            ("SIM", sim),
            ("UTMOS", "predicted naturalness, from 1 (bad) to 5 (excellent)"),
        )
    )
    small = "font-size:.9em;opacity:.8"
    return (
        f'<div style="margin-top:12px"><b>{html.escape(card.title)}</b>'
        f'<table style="border-collapse:collapse;margin:6px 0;width:auto"><thead><tr>{head}</tr></thead>'
        f"<tbody>{body}</tbody></table>"
        f'<p style="{small};margin:4px 0">{html.escape(card.note)}</p>'
        f'<ul style="{small};margin:4px 0">{legend}</ul></div>'
    )


def patch_gradio_client():
    """gradio_client 1.7 (with Gradio 5.14, the newest that huggingface_hub<0.26 allows) cannot read a
    JSON schema that is just `true`, which pydantic >= 2.11 writes, and every page load then fails with
    "argument of type 'bool' is not iterable". Later gradio_client releases read it as "Any"; so does this.
    It only affects the description of the page's API, not what the page does."""
    import gradio_client.utils as client_utils

    original = client_utils._json_schema_to_python_type
    if getattr(original, "patched", False):
        return

    def read_schema(schema, defs=None):
        return "Any" if isinstance(schema, bool) else original(schema, defs)

    read_schema.patched = True
    client_utils._json_schema_to_python_type = read_schema  # also used for its own recursive calls


def build_page(app):
    import gradio as gr

    patch_gradio_client()
    table = app.table
    cfg = du.load_config()
    speakers = [(f"{label} ({'female' if t['gender'] == 'F' else 'male'})", label) for label, t in cfg["targets"].items()]
    arms = [(dm.ARM_NAMES.get(a, a), a) for a in table.arms()]
    main_levels = sorted({lv for a in table.arms() if a != dm.VCTK for lv in table.levels(a)})
    levels = [("Untrained" if lv == dm.UNTRAINED else f"{lv} min", str(lv)) for lv in main_levels]

    def sentence_choices(target):
        return [(s.text, s.clip_id) for s in app.test_sentences[target]]

    def seed_label(s):
        return {1: "1 (default)", 0: "0: pilot, trained 200k steps"}.get(s, str(s))

    def step_label(s):
        return "selected checkpoint (default)" if s is None else f"step {s // 1000}k"

    def options(arm, level, target, seed, subset, advanced_on):
        """Show what fits the chosen model; the advanced menus list only checkpoints that exist (none
        for the VCTK model, which hides them)."""
        vctk = arm == dm.VCTK
        level = int(level)
        seeds = [] if vctk else table.seeds(arm, target, level)
        seed = int(seed) if seed and int(seed) in seeds else (seeds[0] if seeds else 1)
        subsets = [] if vctk else table.subsets(arm, target, level, seed)
        subset = subset if subset in subsets else (subsets[0] if subsets else "a")
        steps = [] if vctk else table.steps(arm, target, level, seed, subset)
        return (
            gr.update(visible=not vctk),
            gr.update(visible=not vctk),
            gr.update(visible=vctk),
            gr.update(visible=vctk),
            gr.update(visible=not vctk),
            gr.update(visible=not vctk and advanced_on),
            gr.update(choices=[(seed_label(s), str(s)) for s in seeds] or [("none", "1")], value=str(seed), interactive=len(seeds) > 1),
            gr.update(
                choices=[({"a": "first (default)", "b": "second"}[s], s) for s in subsets] or [("none", "a")],
                value=subset,
                interactive=len(subsets) > 1,
            ),
            gr.update(
                choices=[(step_label(s), "selected" if s is None else str(s)) for s in steps] or [("none", "selected")],
                value="selected",
                interactive=len(steps) > 1,
            ),
        )

    def pick_sentence(clip_id, target):
        s = next((s for s in app.test_sentences[target] if s.clip_id == clip_id), None)
        return s.text if s else gr.update()

    def on_generate(text, arm, level, target, vctk_speaker, advanced, seed, subset, step):
        choice = (seed, subset, step) if advanced else (DEFAULTS["seed"], DEFAULTS["subset"], DEFAULTS["step"])
        seed, subset, step = choice
        result = app.generate(
            text, arm, target, int(level) if arm != dm.VCTK else 0, int(vctk_speaker or 0),
            int(seed), subset, None if step == "selected" else int(step),
        )  # fmt: skip
        if result.error:
            message = f'<p style="color:#c0392b"><b>⚠ {html.escape(result.error)}</b></p>'
            return None, message, gr.update(visible=False), None, None
        items = "".join(f"<li>{html.escape(p)}</li>" for p in result.summary())
        status = (
            f'<div>{badge(result.entry.arm)}</div>{not_converged_html(result.scores)}'
            f'<ul style="margin-top:6px">{items}</ul>{scores_html(result.scores)}'
        )
        refs = result.real is not None
        return result.path, status, gr.update(visible=refs), result.real, result.vocoded

    with gr.Blocks(title="TTS demo", analytics_enabled=False) as page:
        gr.Markdown(INTRO)
        with gr.Row():
            with gr.Column(scale=3):
                text = gr.Textbox(label=f"Text (up to {MAX_CHARS} characters)", lines=4, placeholder="Type something to say")
                sentence = gr.Dropdown(
                    label="…or pick a test sentence of this speaker (plays the real recording too)",
                    choices=sentence_choices("A"),
                    value=None,
                    filterable=True,
                )
                gr.Examples(EXAMPLES, inputs=text, label="Example sentences")
            with gr.Column(scale=2):
                arm = gr.Radio(arms, value="S", label="Model")
                level = gr.Radio(levels, value="120", label="Target speaker's training audio")
                speaker = gr.Radio(speakers, value="A", label="Speaker")
                vctk_speaker = gr.Slider(*dm.VCTK_SPEAKERS, value=0, step=1, label="VCTK speaker number", visible=False)
                vctk_note = gr.Markdown(VCTK_NOTE, visible=False)
                advanced = gr.Checkbox(label="Advanced options", value=False)
                with gr.Group(visible=False) as advanced_box:
                    seed = gr.Dropdown(label="Training seed", choices=[("1 (default)", "1")], value="1")
                    subset = gr.Dropdown(label="10-minute subset", choices=[("first (default)", "a")], value="a")
                    step = gr.Dropdown(label="Checkpoint", choices=[("selected checkpoint (default)", "selected")], value="selected")
                button = gr.Button("Generate", variant="primary")
        clip = gr.Audio(label="Model output", type="filepath", interactive=False, show_download_button=True)
        status = gr.HTML()
        with gr.Row(visible=False) as refs_row:
            real = gr.Audio(label="Real recording of this sentence", type="filepath", interactive=False)
            vocoded = gr.Audio(label="Real recording through the vocoder (what a perfect model would give)", type="filepath", interactive=False)

        option_outputs = [level, speaker, vctk_speaker, vctk_note, advanced, advanced_box, seed, subset, step]
        option_inputs = [arm, level, speaker, seed, subset, advanced]
        gr.on([arm.input, level.input, speaker.input, seed.input, subset.input], options, option_inputs, option_outputs)
        page.load(options, option_inputs, option_outputs)
        speaker.input(lambda t: gr.update(choices=sentence_choices(t), value=None), speaker, sentence)
        sentence.input(pick_sentence, [sentence, speaker], text)
        advanced.change(lambda on: gr.update(visible=on), advanced, advanced_box)
        button.click(
            on_generate,
            [text, arm, level, speaker, vctk_speaker, advanced, seed, subset, step],
            [clip, status, refs_row, real, vocoded],
        )
    return page


def open_in_chrome(url):
    """Open the page in Google Chrome, or in the default browser when Chrome is not installed."""
    if sys.platform == "darwin":
        # `open -a` asks macOS to open the URL with that app (no extra permission needed).
        if subprocess.run(["open", "-a", CHROME, url], check=False, capture_output=True).returncode == 0:
            print(f"Opened {url} in {CHROME}.")
            return
    else:
        for name in ("google-chrome", "chrome", "chromium"):  # names Python's webbrowser knows Chrome by
            try:
                if webbrowser.get(name).open(url):
                    print(f"Opened {url} in {CHROME}.")
                    return
            except webbrowser.Error:
                pass
    print(f"{CHROME} not found; opening {url} in the default browser.")
    webbrowser.open(url)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--stand-ins", action="store_true", help="ignore checkpoints/demo/ (random-weight stand-ins)")
    parser.add_argument("--port", type=int, default=PORT)
    parser.add_argument("--no-browser", action="store_true", help=f"start the page without opening {CHROME}")
    args = parser.parse_args()
    os.chdir(du.REPO_ROOT)

    app = DemoApp(stand_ins=args.stand_ins)
    counts = app.table.counts()
    print("Model table: " + ", ".join(f"{n} {status}" for status, n in sorted(counts.items())))
    print("Loading espeak-ng, the vocoder and the default model ...")
    app.warm_up()
    page = build_page(app)
    _, local_url, _ = page.queue(default_concurrency_limit=1).launch(
        server_name="127.0.0.1",  # this Mac only
        server_port=args.port,
        share=False,  # never a public link: the models imitate real people's voices
        show_api=False,
        allowed_paths=[str(du.repo_path("data/wavs")), str(du.repo_path(er.VOCODER_DIR)), str(app.out_dir)],
        prevent_thread_lock=True,  # return once the server is up, so the browser opens on a working page
    )
    # Gradio 5.14 has no multi-page support, so the help page is one more route on its web server.
    demo_help.add_route(page.app)
    print(f"Help page: {local_url.rstrip('/')}{demo_help.PATH}")
    if not args.no_browser:
        open_in_chrome(local_url)
    page.block_thread()  # keep serving until Ctrl+C, as launch() does by default


if __name__ == "__main__":
    main()
