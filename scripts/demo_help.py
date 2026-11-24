"""The demo app's help page (/help): the study and the model's architecture, at a high level.

demo_app.py serves it at http://localhost:7860/help and links to it from the top of the page. Every
number on it is read from the configs (speakers, minutes, steps, sentences), so it cannot drift from
the study; demo_check.py check 9 compares them.

Usage: .venv/bin/python scripts/demo_help.py   # writes outputs/demo_help.html, to view without the app
"""

import html
import os
from dataclasses import dataclass

import pandas as pd
import torch
import yaml

import data_utils as du
import demo_models as dm

PATH = "/help"


@dataclass(frozen=True)
class Facts:
    """The numbers the page states, from configs/."""

    targets: dict  # label -> "female"/"male"
    voices: dict  # arm -> speakers in one model (runs.csv n_spks)
    pool_speakers: int
    pool_min: int
    levels: list  # minutes of target audio
    max_steps: int
    checkpoint_every: int
    batch_size: int
    dev: int
    test: int
    vctk_rows: int  # rows in the VCTK checkpoint's speaker table
    vctk_offered: tuple  # first and last VCTK speaker number the demo offers


def load_facts():
    cfg = du.load_config()
    with open(du.repo_path("configs/training.yaml"), encoding="utf-8") as f:
        training = yaml.safe_load(f)
    runs = pd.read_csv(du.repo_path(cfg["paths"]["runs_table"]))
    main = runs[runs["purpose"] == "main"]
    vctk = torch.load(du.repo_path(dm.VCTK_CKPT), map_location="cpu", weights_only=False, mmap=True)
    return Facts(
        targets={label: "female" if t["gender"] == "F" else "male" for label, t in cfg["targets"].items()},
        voices={arm: int(n) for arm, n in main.groupby("arm")["n_spks"].max().items()},
        pool_speakers=len(cfg["pool"]),
        pool_min=int(cfg["subsets"]["pool_min"]),
        levels=[int(m) for m in cfg["subsets"]["target_levels_min"]],
        max_steps=int(training["max_steps"]),
        checkpoint_every=int(training["checkpoint_every_steps"]),
        batch_size=int(training["batch_size"]),
        dev=int(cfg["heldout"]["dev"]),
        test=int(cfg["heldout"]["test"]),
        vctk_rows=int(vctk["hyper_parameters"]["n_spks"]),
        vctk_offered=tuple(dm.VCTK_SPEAKERS),
    )


CSS = """
:root { --bg:#ffffff; --text:#1f1f1f; --muted:#5f5e5a; --line:#d3d1c7; --card:#f6f5f1;
  --trained-fill:#eeedfe; --trained-line:#534ab7; --trained-text:#3c3489;
  --spk-fill:#e1f5ee; --spk-line:#0f6e56; --spk-text:#085041;
  --fixed-fill:#f1efe8; --fixed-line:#888780; --fixed-text:#444441; --link:#185fa5; }
@media (prefers-color-scheme: dark) { :root { --bg:#1b1b1a; --text:#ecebe6; --muted:#b4b2a9;
  --line:#444441; --card:#262624;
  --trained-fill:#3c3489; --trained-line:#afa9ec; --trained-text:#eeedfe;
  --spk-fill:#085041; --spk-line:#5dcaa5; --spk-text:#e1f5ee;
  --fixed-fill:#2c2c2a; --fixed-line:#888780; --fixed-text:#f1efe8; --link:#85b7eb; } }
* { box-sizing:border-box; }
body { margin:0; background:var(--bg); color:var(--text); font:16px/1.6 -apple-system, "Segoe UI", Helvetica, Arial, sans-serif; }
main { max-width:860px; margin:0 auto; padding:24px 16px 48px; }
a { color:var(--link); }
h1 { font-size:28px; margin:8px 0 4px; } h2 { font-size:20px; margin:36px 0 8px; }
.lead { color:var(--muted); margin:0 0 8px; }
.arms { display:grid; grid-template-columns:repeat(auto-fit, minmax(240px, 1fr)); gap:14px; margin:12px 0; }
.arm { background:var(--card); border:1px solid var(--line); border-top:6px solid var(--c); border-radius:10px; padding:12px 14px; }
.arm h3 { margin:0 0 6px; font-size:17px; } .arm p { margin:6px 0; font-size:15px; }
.chips { display:flex; flex-wrap:wrap; gap:6px; margin:8px 0; }
.chip { border:1px solid var(--line); border-radius:6px; padding:1px 8px; font-size:13px; background:var(--bg); }
.chip.pool { border-style:dashed; }
.model { font-weight:600; font-size:15px; }
svg { width:100%; height:auto; display:block; margin:8px 0; }
svg text { fill:var(--text); font:14px -apple-system, "Segoe UI", Helvetica, Arial, sans-serif; }
svg .title { font-weight:600; } svg .sub { font-size:12px; }
svg .trained rect { fill:var(--trained-fill); stroke:var(--trained-line); } svg .trained text { fill:var(--trained-text); }
svg .spk rect { fill:var(--spk-fill); stroke:var(--spk-line); } svg .spk text { fill:var(--spk-text); }
svg .fixed rect { fill:var(--fixed-fill); stroke:var(--fixed-line); } svg .fixed text { fill:var(--fixed-text); }
svg .inner rect { fill:var(--bg); stroke:var(--trained-line); } svg .inner text { fill:var(--text); }
svg .arr { stroke:var(--muted); stroke-width:1.5; fill:none; } svg .spk-arr { stroke:var(--spk-line); stroke-width:1.5; fill:none; }
.legend { display:flex; flex-wrap:wrap; gap:16px; font-size:13px; color:var(--muted); }
.legend span::before { content:""; display:inline-block; width:12px; height:12px; border-radius:3px; margin-right:6px; vertical-align:-1px; border:1px solid; }
.legend .l-trained::before { background:var(--trained-fill); border-color:var(--trained-line); }
.legend .l-spk::before { background:var(--spk-fill); border-color:var(--spk-line); }
.legend .l-fixed::before { background:var(--fixed-fill); border-color:var(--fixed-line); }
table { border-collapse:collapse; margin:8px 0; font-size:15px; }
th, td { text-align:left; padding:4px 12px 4px 0; border-bottom:1px solid var(--line); vertical-align:top; }
ol li, ul li { margin:4px 0; } code { font-size:14px; }
.back { font-size:15px; }
"""


def box(cls, x, y, w, h, title, sub=None):
    """A rounded box with a title and an optional subtitle, centred."""
    cx = x + w / 2
    if sub is None:
        texts = f'<text class="title" x="{cx}" y="{y + h / 2}" text-anchor="middle" dominant-baseline="central">{title}</text>'
    else:
        texts = (
            f'<text class="title" x="{cx}" y="{y + h / 2 - 10}" text-anchor="middle" dominant-baseline="central">{title}</text>'
            f'<text class="sub" x="{cx}" y="{y + h / 2 + 10}" text-anchor="middle" dominant-baseline="central">{sub}</text>'
        )
    return f'<g class="{cls}"><rect x="{x}" y="{y}" width="{w}" height="{h}" rx="8" stroke-width="1"/>{texts}</g>'


def arrow(x1, y1, x2, y2, cls="arr"):
    return f'<line class="{cls}" x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" marker-end="url(#{cls})"/>'


def architecture_svg(f):
    """The Matcha-TTS pipeline: text and speaker number in, audio out."""
    targets = ", ".join(f"{label} = {i}" for i, label in enumerate(f.targets))
    parts = [
        '<svg viewBox="0 0 680 740" role="img" aria-labelledby="arch-title">',
        '<title id="arch-title">Matcha-TTS: from text and a speaker number to audio</title>',
        "<defs>"
        + "".join(
            f'<marker id="{cls}" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">'
            f'<path d="M2 1L8 5L2 9" fill="none" class="{cls}"/></marker>'
            for cls in ("arr", "spk-arr")
        )
        + "</defs>",
        box("fixed", 60, 20, 260, 56, "Text", "e.g. “Good morning”"),
        box("fixed", 380, 20, 240, 56, "Speaker number", html.escape(targets)),
        arrow(190, 76, 190, 114),
        arrow(500, 76, 500, 114, "spk-arr"),
        box("fixed", 60, 116, 260, 56, "Phonemizer (espeak-ng)", "Letters to sound symbols"),
        box("spk", 380, 116, 240, 56, "Speaker table", "One row of 64 numbers each"),
        arrow(190, 172, 190, 210),
        arrow(500, 172, 500, 210, "spk-arr"),
        '<path class="spk-arr" d="M620 144 L650 144 L650 520 L624 520" marker-end="url(#spk-arr)"/>',
        '<g class="trained"><rect x="60" y="212" width="560" height="144" rx="14" stroke-width="1"/>'
        '<text class="title" x="340" y="234" text-anchor="middle" dominant-baseline="central">Text encoder</text>'
        '<text class="sub" x="340" y="254" text-anchor="middle" dominant-baseline="central">Convolutions, then 6 transformer layers</text></g>',
        box("inner", 84, 280, 250, 56, "Sound outline", "80 numbers per phoneme"),
        box("inner", 346, 280, 250, 56, "Duration predictor", "Frames per phoneme"),
        arrow(209, 336, 209, 394),
        arrow(471, 336, 471, 394),
        box("fixed", 60, 396, 560, 56, "Stretch to time", "Repeat each phoneme’s outline for its frames"),
        arrow(340, 452, 340, 490),
        box("trained", 60, 492, 560, 56, "Decoder (flow matching, U-Net)", "Random noise to spectrogram in 10 steps"),
        arrow(340, 548, 340, 586),
        box("fixed", 60, 588, 560, 56, "HiFi-GAN vocoder (pretrained, frozen)", "Spectrogram to sound wave, 22,050 samples a second"),
        arrow(340, 644, 340, 682),
        box("fixed", 260, 684, 160, 44, "Audio"),
        "</svg>",
    ]
    return "\n".join(parts)


def arm_card(arm, name, body, chips, model):
    colour = dm.ARM_COLOURS[arm]
    chip_html = "".join(f'<span class="chip{" pool" if pool else ""}">{html.escape(c)}</span>' for c, pool in chips)
    return (
        f'<div class="arm" style="--c:{colour}"><h3>{html.escape(name)}</h3><p>{body}</p>'
        f'<div class="chips">{chip_html}</div><p class="model">{model}</p></div>'
    )


def page_html(f=None):
    f = f or load_facts()
    labels = list(f.targets)
    who = ", ".join(labels[:-1]) + f" and {labels[-1]}"
    levels = ", ".join(str(m) for m in f.levels[:-1]) + f" or {f.levels[-1]}"
    target_chips = [(f"{label}: {f.levels[0]}–{f.levels[-1]} min", False) for label in labels]
    pool_hours = f.pool_speakers * f.pool_min / 60
    arms = "".join(
        [
            arm_card(
                "S",
                "Independent (S)",
                "One model per speaker. Each learns its speaker’s voice alone, from that speaker’s audio only.",
                target_chips,
                f"{len(labels)} separate models, {f.voices['S']} voice each",
            ),
            arm_card(
                "G3",
                "G3",
                "One shared model for the three target speakers, trained on all their audio together.",
                target_chips,
                f"1 model, {f.voices['G3']} voices",
            ),
            arm_card(
                "G+",
                "G+",
                f"One shared model for the targets plus {f.pool_speakers} other speakers, "
                f"{f.pool_min} min each ({pool_hours:g} h), that are never tested.",
                target_chips + [(f"+{f.pool_speakers} pool speakers × {f.pool_min} min", True)],
                f"1 model, {f.voices['G+']} voices",
            ),
        ]
    )
    steps = f"{f.max_steps:,}"
    every = f"{f.checkpoint_every // 1000}k"
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>How the demo works</title><style>{CSS}</style></head>
<body><main>
<p class="back"><a href="/">← Back to the demo</a></p>
<h1>How the demo works</h1>
<p class="lead">The study asks when one shared (generic) text-to-speech model beats a separate model per
speaker, as the amount of each speaker’s audio shrinks. This page shows the models and what happens
when you press Generate.</p>

<h2>1. The three kinds of model</h2>
<p>Every model is the same neural network, Matcha-TTS, trained the same way. Only the training audio and
the number of voices differ. The target speakers are {who}; each model saw {levels} minutes of each
target’s audio (or none: the <i>untrained</i> level, random weights).</p>
<div class="arms">{arms}</div>
<p><b>Matcha VCTK</b> is not part of the study: it is Matcha’s own model, trained by its authors on
the VCTK corpus of many English speakers, to show what fully trained Matcha output sounds like. It speaks
with VCTK’s voices, not A, B or C.</p>

<h2>2. Inside one model</h2>
<p>Text and a speaker number go in, audio comes out. The coloured parts are what training learned; they
are the weights in each <code>.ckpt</code> file.</p>
{architecture_svg(f)}
<div class="legend"><span class="l-trained">Trained, in the .ckpt</span><span class="l-spk">Trained, G3 and G+ only</span>
<span class="l-fixed">Fixed, not trained</span></div>
<table>
<tr><th>Part</th><th>What it does</th></tr>
<tr><td>Phonemizer</td><td>Turns spelling into sound symbols, because English spelling doesn’t say how a word is pronounced.</td></tr>
<tr><td>Speaker table</td><td>One row of 64 learned numbers per voice. The speaker number picks a row, which is fed to the encoder
(rhythm, timing) and to the decoder (pitch, timbre). Independent models have no table: they have only one voice.</td></tr>
<tr><td>Text encoder</td><td>Reads the whole sentence and gives each phoneme a rough sound outline and a length in frames
(one frame is about 12 ms).</td></tr>
<tr><td>Stretch to time</td><td>Repeats each phoneme’s outline for its frames, so the outline is as long as the speech.</td></tr>
<tr><td>Decoder</td><td>Starts from random noise and refines it in 10 steps into a detailed spectrogram, guided by the outline and the voice.</td></tr>
<tr><td>Vocoder</td><td>HiFi-GAN turns the spectrogram (a picture of the sound) into a sound wave. It is pretrained and shared by every
model, so it is not in the <code>.ckpt</code> files.</td></tr>
</table>

<h2>3. One shared model, several voices</h2>
<p>In G3 and G+ almost all weights are shared: they learn how English sounds in general, from every speaker’s
audio. Only the speaker’s row of 64 numbers is that person’s own. With little audio of a target, the shared
model can lean on what it learned from the others; an Independent model has to learn everything from that
one speaker’s audio.</p>
<table>
<tr><th>Model</th><th>Speaker table</th></tr>
<tr><td>Independent (S)</td><td>none ({f.voices['S']} voice per model)</td></tr>
<tr><td>G3</td><td>{f.voices['G3']} rows: {html.escape(", ".join(f"{label} = {i}" for i, label in enumerate(labels)))}</td></tr>
<tr><td>G+</td><td>{f.voices['G+']} rows: the {len(labels)} targets, then the {f.pool_speakers} pool speakers</td></tr>
<tr><td>Matcha VCTK</td><td>{f.vctk_rows} rows (the demo offers {f.vctk_offered[0]}–{f.vctk_offered[1]}, as Matcha’s own command line does)</td></tr>
</table>

<h2>4. How the models were trained and chosen</h2>
<ul>
<li>Every run trained for {steps} steps, {f.batch_size} clips at a time, and kept a checkpoint every {every} steps.</li>
<li>During training, an alignment search matches each clip’s phonemes to its frames; those matches teach the duration predictor.</li>
<li>The checkpoint that plays by default is the one with the fewest word errors on {f.dev} held-out dev sentences.
<i>Advanced options</i> also offer every {every}-step checkpoint for some runs, so you can hear a model learn.</li>
<li>The scores under each clip come from {f.test} test sentences per speaker that no model trained on:
<b>WER</b> (words a speech recognizer gets wrong), <b>SIM</b> (how close the voice is to the speaker’s real
recordings) and <b>UTMOS</b> (predicted naturalness, 1 to 5).</li>
</ul>

<h2>5. What happens when you press Generate</h2>
<ol>
<li>The text is split into sentences, and each sentence into sound symbols (espeak-ng), as the training data was.</li>
<li>Your menu choices pick one checkpoint (<code>scripts/demo_models.py</code>).</li>
<li>That model and the vocoder make the audio on this Mac’s CPU, with the study’s settings (10 decoder steps,
temperature 0.667, normal speed) and a noise seed taken from the text, so the same text always gives the same clip.</li>
<li>The page shows the model’s test scores (<code>scripts/demo_scores.py</code>). For a test sentence of the chosen speaker
it also plays the real recording and its vocoder copy: what a perfect model would give.</li>
</ol>
<p class="back"><a href="/">← Back to the demo</a></p>
</main></body></html>
"""


def add_route(fastapi_app):
    """Serve the help page at PATH on the demo app's server."""
    from fastapi.responses import HTMLResponse

    body = page_html()  # built once: the configs do not change while the app runs
    fastapi_app.add_api_route(PATH, lambda: HTMLResponse(body), methods=["GET"], include_in_schema=False)


def main():
    os.chdir(du.REPO_ROOT)
    out = du.repo_path("outputs/demo_help.html")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(page_html(), encoding="utf-8")
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
