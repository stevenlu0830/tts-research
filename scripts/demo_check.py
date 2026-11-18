"""Phase 8 done check: the demo app without a browser.

Calls DemoApp.generate, the function behind the page's Generate button, and checks that:
  1. every entry of the model table that is not missing returns audio, including the untrained
     level and the VCTK model (its first and last speaker number);
  2. each of the 3 targets' 100 test sentences finds its real recording and vocoder-only copy;
  3. each bad input gives its message instead of a clip: empty text, text over the limit, text with
     nothing espeak-ng can say, phonemes the models have no symbol for, and a model that is missing
     or does not exist;
  4. long text is split into sentences: the clip equals its sentences said one by one and joined
     with the pause, and generating twice gives the same audio, also after a longer text;
  5. for 3 test sentences (one per target and arm), the app and synthesize.py give the same
     waveform on the same device, so the page plays exactly what the study evaluated.

--stand-ins ignores checkpoints/demo/, so every main-menu model is a Phase 4 random-weight stand-in
and the advanced options are missing: the state Phase 8 was built for, before Phase 6's models.
Without it the trained models are used where they exist (about 380 entries, 6-8 minutes).

Usage: .venv/bin/python scripts/demo_check.py [--stand-ins]
Exit code 0 = all checks passed.
"""

import argparse
import os
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import soundfile as sf
from tqdm import tqdm

import data_utils as du
import demo_app as da
import demo_models as dm
import synthesize as syn

SWEEP_TEXT = "Hello, this is a quick check of the demo."
MIN_SEC = 0.2  # shortest clip that counts as audio
LONG_TEXT = da.EXAMPLES[-1]  # three sentences
SAME_AS_STUDY = [("A", "S", 120), ("B", "G3", 30), ("C", "G+", 10)]  # target, arm, level


def is_audio(result):
    """A clip, not a message: finite samples, longer than MIN_SEC, not silent."""
    if result.error or result.wav is None:
        return False, result.error or "no audio"
    wav = result.wav
    sec = len(wav) / result.sample_rate
    ok = bool(np.isfinite(wav).all()) and sec >= MIN_SEC and float(np.abs(wav).max()) > 1e-4
    return ok, f"{sec:.1f} s, peak {np.abs(wav).max():.3f}"


def check_models(app):
    """1. Every available entry returns audio."""
    entries = sorted((e for e in app.table.entries if e.available), key=lambda e: e.ckpt)  # each model loads once
    failures, by_status = [], {}
    for e in tqdm(entries, desc="Every model", leave=False):
        speakers = list(dm.VCTK_SPEAKERS) if e.arm == dm.VCTK else [None]
        for vctk in speakers:
            r = app.generate(SWEEP_TEXT, e.arm, e.target, e.level, vctk or 0, e.seed, e.subset, e.step)
            ok, detail = is_audio(r)
            if not ok or r.entry != e:
                failures.append(f"{e.run} {e.target} step {e.step}: {detail}")
            by_status[e.status] = by_status.get(e.status, 0) + 1
    detail = ", ".join(f"{n} {s}" for s, n in sorted(by_status.items()))
    missing = sum(not e.available for e in app.table.entries)
    detail += f"; {missing} missing entries skipped"
    if failures:
        detail += "; failed: " + "; ".join(failures[:5]) + (" ..." if len(failures) > 5 else "")
    return [("every available model returns audio", not failures, detail)]


def check_references(app):
    """2. Each test sentence finds its real recording and vocoder-only copy."""
    results = []
    for target, sents in app.test_sentences.items():
        bad = []
        for s in sents:
            found = app.find_test_sentence(s.text, target)
            if found is None or found.clip_id != s.clip_id or not found.real.exists() or not found.vocoded.exists():
                bad.append(s.clip_id)
        detail = f"{len(sents) - len(bad)}/{len(sents)} found" + (f"; missing: {', '.join(bad[:3])}" if bad else "")
        results.append((f"speaker {target}: test sentences find their real recording and vocoder-only copy", not bad, detail))
    return results


def check_bad_inputs(app):
    """3. Bad inputs give a message, not a crash or a clip."""
    default = ("S", "A", 120)
    cases = [
        ("empty text", "", default, "Type some text"),
        ("only spaces", "   \n ", default, "Type some text"),
        (f"over {da.MAX_CHARS} characters", "word " * 120, default, "the limit is"),
        ("emoji only (nothing to say)", "😀😀", default, "nothing to say"),
        ("a dash only (nothing to say)", "-", default, "nothing to say"),
        ("a missing model", SWEEP_TEXT, ("S", "A", 999), "no model"),
    ]
    results = []
    for name, text, (arm, target, level), expect in cases:
        r = app.generate(text, arm, target, level)
        ok = r.error is not None and expect.lower() in r.error.lower() and r.wav is None
        results.append((f"bad input, {name}: message", ok, r.error or "no message"))

    # A model that exists in runs.csv but has no checkpoint: an advanced option in --stand-ins mode,
    # otherwise any entry marked missing; skipped when nothing is missing.
    missing = next((e for e in app.table.entries if not e.available), None)
    if missing:
        r = app.generate(SWEEP_TEXT, missing.arm, missing.target, missing.level, 0, missing.seed, missing.subset, missing.step)
        ok = r.error is not None and "not available" in r.error.lower()
        results.append((f"bad input, a run with no exported checkpoint ({missing.run}): message", ok, r.error or "no message"))

    # espeak-ng gave no unknown symbol for any printable character in Phase 8's scan (english_cleaners2
    # turns all text into ASCII first), so the message is checked on phonemes with a Cyrillic letter.
    try:
        da.check_phonemes("həlˈoʊ ж wˈɜːld")
        ok, detail = False, "no message"
    except da.InputError as e:
        ok, detail = "ж" in str(e), str(e)
    results.append(("bad input, phonemes with an unknown symbol: message", ok, detail))
    return results


def check_long_text(app):
    """4. Long text: sentences said one by one and joined with the pause; the same audio twice."""
    sentences = da.split_sentences(LONG_TEXT)
    short_before = app.generate(SWEEP_TEXT, "G+", "B", 120)  # before the model has seen a longer input
    r1 = app.generate(LONG_TEXT, "G+", "B", 120)
    r2 = app.generate(LONG_TEXT, "G+", "B", 120)
    short_after = app.generate(SWEEP_TEXT, "G+", "B", 120)
    parts = [app.generate(s, "G+", "B", 120).wav for s in sentences]
    pause = np.zeros(round(da.PAUSE_SEC * r1.sample_rate), dtype=np.float32)
    joined = np.concatenate([x for p in parts for x in (pause, p)][1:])
    same_join = r1.wav is not None and r1.sentences == len(sentences) == 3 and np.array_equal(r1.wav, joined)
    same_twice = r2.wav is not None and np.array_equal(r1.wav, r2.wav) and np.array_equal(short_before.wav, short_after.wav)
    return [
        ("long text is split into sentences and joined with pauses", same_join, f"{r1.sentences} sentences: " + " | ".join(sentences)),
        ("generating twice gives the same audio, also after a longer text", same_twice, f"{len(r1.wav)} and {len(short_after.wav)} samples"),
    ]


def check_same_as_study(app):
    """5. The app and synthesize.py give the same waveform for 3 test sentences on the same device."""
    results = []
    with tempfile.TemporaryDirectory() as tmp:
        for target, arm, level in SAME_AS_STUDY:
            s = app.test_sentences[target][0]
            r = app.generate(s.text, arm, target, level)
            if r.error:
                results.append((f"{arm} {level} min, speaker {target}: same waveform as synthesize.py", False, r.error))
                continue
            sents = syn.sentences(r.entry.run, "test")
            sents = sents[sents["clip_id"] == s.clip_id]
            syn.synthesize(str(du.repo_path(r.entry.ckpt)), sents, tmp, device=str(app.synth.device))
            study, _ = sf.read(Path(tmp) / f"{s.clip_id}.wav")
            page, _ = sf.read(r.path)
            same = study.shape == page.shape and np.array_equal(study, page)
            refs = r.real is not None and r.vocoded is not None
            detail = f"{r.entry.run} ({r.entry.status}), {s.clip_id}: {len(page)} samples, " + (
                "identical" if same else f"max difference {np.abs(study - page).max() if study.shape == page.shape else 'length'}"
            )
            results.append((f"{arm} {level} min, speaker {target}: same waveform as synthesize.py", same, detail))
            results.append((f"{arm} {level} min, speaker {target}: real recording and vocoder copy shown", refs, f"{r.real}"))
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--stand-ins", action="store_true", help="ignore checkpoints/demo/ (as before Phase 6)")
    args = parser.parse_args()
    os.chdir(du.REPO_ROOT)

    start = time.time()
    with tempfile.TemporaryDirectory() as out_dir:
        app = da.DemoApp(stand_ins=args.stand_ins, out_dir=out_dir)
        print("Model table: " + ", ".join(f"{n} {s}" for s, n in sorted(app.table.counts().items())))
        results = []
        for check in (check_references, check_bad_inputs, check_long_text, check_same_as_study, check_models):
            results += check(app)

    print()
    for name, ok, detail in results:
        print(f"{'PASS' if ok else 'FAIL'}  {name}: {detail}")
    failed = sum(not ok for _, ok, _ in results)
    print(f"\n{len(results) - failed}/{len(results)} checks passed in {(time.time() - start) / 60:.1f} min.")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
