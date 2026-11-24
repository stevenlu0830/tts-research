"""Phase 8 and 9 done check: the demo app without a browser.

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
     waveform on the same device, so the page plays what the study's synthesis makes;
Phase 9, with the trained models:
  6. every main-menu choice plays a trained model (none missing, no stand-in), and so does every
     option of a run that finished in Phase 6 (results/<run>/DONE);
  7. every clip comes with its scores: trained and untrained models show their own WER, SIM and
     UTMOS (demo_scores.py), the VCTK model and stand-ins none, and the "did not converge" label is on
     exactly the runs Phase 7 marks;
  8. at 120 min, each arm's clip of the same two sentences, for each speaker, sounds like the chosen
     speaker: its WavLM SIM is highest with that speaker's dev recordings among A, B and C (so the
     speaker ID reaches G3 and G+), and HuBERT hears the words (WER at most 25%). The 9 clips and
     one real recording per speaker are kept in outputs/demo_check/ for listening.
The help page (demo_help.py):
  9. it is served at /help and linked from the top of the page, and the number of voices it states
     for each arm (1, 3, 10) and the VCTK model's table size match the checkpoints, and the VCTK
     speakers the page offers fit in its table.

--stand-ins ignores checkpoints/demo/, so every main-menu model is a Phase 4 random-weight stand-in
and the advanced options are missing: the state Phase 8 was built for, before Phase 6's models.
Checks 6 and 8 then do not apply (random weights have no voice). Without it the trained models are
used where they exist (383 entries, about 4 minutes on the M4 Pro).

Usage: .venv/bin/python scripts/demo_check.py [--stand-ins]
Exit code 0 = all checks passed.
"""

import argparse
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import soundfile as sf
from tqdm import tqdm

import data_utils as du
import demo_app as da
import demo_help
import demo_models as dm
import demo_scores as ds
import synthesize as syn

SWEEP_TEXT = "Hello, this is a quick check of the demo."
MIN_SEC = 0.2  # shortest clip that counts as audio
LONG_TEXT = da.EXAMPLES[-1]  # three sentences
SAME_AS_STUDY = [("A", "S", 120), ("B", "G3", 30), ("C", "G+", 10)]  # target, arm, level
SPEAKER_TEXT = f"{da.EXAMPLES[1]} {da.EXAMPLES[0]}"  # two sentences, none of them in the data
SPEAKER_LEVEL = 120
MAX_SPEAKER_WER = 0.25  # "HuBERT hears the words": a few words wrong out of 21 at most
LISTEN_DIR = "outputs/demo_check"  # the speaker check's clips, for listening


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
            if not ok or r.entry != e or r.scores is None:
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


def check_table(app, stand_ins):
    """6. The main menu plays trained models, and so does every option of a finished run."""
    main_menu = [e for e in app.table.entries if e.is_default and e.level != dm.UNTRAINED and e.arm != dm.VCTK]
    by_status = {}
    for e in main_menu:
        by_status[e.status] = by_status.get(e.status, 0) + 1
    detail = ", ".join(f"{n} {s}" for s, n in sorted(by_status.items()))
    if stand_ins:
        return [("main menu: every choice has a model (stand-ins)", "missing" not in by_status, detail)]
    finished = {e.run for e in app.table.entries if du.repo_path(f"results/{e.run}/DONE").exists()}
    of_finished = [e for e in app.table.entries if e.run in finished and e.level != dm.UNTRAINED]
    not_trained = sorted({f"{e.run} step {e.step}" for e in of_finished if e.status != "trained"})
    return [
        ("main menu: every choice plays a trained model", by_status == {"trained": len(main_menu)}, f"{detail} of {len(main_menu)}"),
        (
            "every option of a finished run plays a trained model",
            bool(finished) and not not_trained,
            f"{len(of_finished) - len(not_trained)}/{len(of_finished)} options of {len(finished)} finished runs"
            + (f"; not trained: {', '.join(not_trained[:3])}" if not_trained else ""),
        ),
    ]


def check_scores(app, stand_ins):
    """7. Every model's clip comes with its scores and Phase 7's label."""
    bad, labelled, counts = [], set(), {"with scores": 0, "without": 0}
    for e in (e for e in app.table.entries if e.available):
        card = app.scores.card(e)
        should = e.status in ("trained", "untrained")
        has = card.this is not None and card.this.complete()
        counts["with scores" if has else "without"] += 1
        if has != should or (should and len(card.rows) < 3) or (not has and not card.note):
            bad.append(f"{e.run} {e.target} step {e.step}")
        if card.non_converged and e.step is None:
            labelled.add((e.run, e.target))
    results = [(
        "every model shows its scores (trained, untrained) or says why not (VCTK, stand-in)",
        not bad,
        f"{counts['with scores']} with scores, {counts['without']} without" + (f"; wrong: {', '.join(bad[:3])}" if bad else ""),
    )]
    if not stand_ins:
        runs = ds._read(ds.ANALYSIS)
        phase7 = set() if runs is None else {(r.run, r.target) for r in runs.itertuples() if r.non_converged and r.target != "all"}
        detail = ", ".join(f"{r} ({t})" for r, t in sorted(labelled)) or "none"
        results.append(('"did not converge" is on exactly the runs Phase 7 marks', runs is not None and labelled == phase7, detail))
    return results


def check_speakers(app):
    """8. At 120 min every arm sounds like the chosen speaker and says the words."""
    import evaluate as ev

    cfg = du.load_config()
    targets = {label: str(t["reader"]) for label, t in cfg["targets"].items()}
    listen = du.repo_path(LISTEN_DIR)
    shutil.rmtree(listen, ignore_errors=True)
    listen.mkdir(parents=True)
    clips = []  # (target, arm, wav path)
    for target in targets:
        for arm in ("S", "G3", "G+"):
            r = app.generate(SPEAKER_TEXT, arm, target, SPEAKER_LEVEL)
            if r.error:
                return [(f"{arm} {SPEAKER_LEVEL} min sounds like speaker {target}", False, r.error)]
            path = listen / f"{SPEAKER_LEVEL}min_{target}_{dm.ARM_NAMES[arm].replace('+', 'plus')}.wav"
            shutil.copy(r.path, path)
            clips.append((target, arm, path))
        shutil.copy(app.test_sentences[target][0].real, listen / f"real_{target}.wav")

    device = ev.pick_device()
    audio = [ev.load_16k(p) for _, _, p in clips]
    readers = list(targets.values())
    sims = ev.run_isolated(ev.similarity_matrix, "wavlm", audio, [p.stem for _, _, p in clips], readers, device)
    hyps = ev.run_isolated(ev.transcribe_hubert, audio, device)
    wers = [w for w, _ in ev.error_rates([ev.normalize_text(SPEAKER_TEXT)] * len(clips), hyps)]

    results = []
    labels = list(targets)
    for (target, arm, _), sim, wer in zip(clips, sims, wers):
        closest = labels[int(np.argmax(sim))]
        others = ", ".join(f"{t} {sim[i]:.3f}" for i, t in enumerate(labels) if t != target)
        ok = closest == target and wer <= MAX_SPEAKER_WER
        detail = f"SIM {sim[labels.index(target)]:.3f} with {target} (others: {others}), WER {100 * wer:.0f}%"
        results.append((f"{dm.ARM_NAMES[arm]} {SPEAKER_LEVEL} min sounds like speaker {target} and says the words", ok, detail))
    return results


def check_help(app):
    """9. The help page is served at /help, linked from the page, and its numbers match the study."""
    import torch
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    server = FastAPI()
    demo_help.add_route(server)
    response = TestClient(server).get(demo_help.PATH)
    linked = f"]({demo_help.PATH})" in da.INTRO
    results = [(
        "help page served and linked from the demo page",
        response.status_code == 200 and linked,
        f"GET {demo_help.PATH}: HTTP {response.status_code}, {len(response.text):,} characters; link in the intro: {linked}",
    )]  # fmt: skip

    # The voices it states per arm are the speaker tables of the checkpoints the page plays.
    facts = demo_help.load_facts()
    found = {}
    for arm in facts.voices:
        entry = app.table.get(arm, "A", SPEAKER_LEVEL)
        ckpt = torch.load(du.repo_path(entry.ckpt), map_location="cpu", weights_only=False, mmap=True)
        found[arm] = int(ckpt["hyper_parameters"]["n_spks"])
    lo, hi = facts.vctk_offered
    vctk = int(torch.load(du.repo_path(dm.VCTK_CKPT), map_location="cpu", weights_only=False, mmap=True)["hyper_parameters"]["n_spks"])
    ok = found == facts.voices and vctk == facts.vctk_rows and 0 <= lo <= hi < vctk
    stated = ", ".join(f"{dm.ARM_NAMES[a]} {n}" for a, n in facts.voices.items())
    results.append((
        "help page's voice counts match the checkpoints",
        ok,
        f"page: {stated}, VCTK {facts.vctk_rows} rows ({lo}-{hi} offered); checkpoints: "
        + ", ".join(f"{dm.ARM_NAMES[a]} {n}" for a, n in found.items()) + f", VCTK {vctk}",
    ))  # fmt: skip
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
        results += check_table(app, args.stand_ins) + check_scores(app, args.stand_ins) + check_help(app)
        if not args.stand_ins:
            results += check_speakers(app)

    print()
    for name, ok, detail in results:
        print(f"{'PASS' if ok else 'FAIL'}  {name}: {detail}")
    failed = sum(not ok for _, ok, _ in results)
    print(f"\n{len(results) - failed}/{len(results)} checks passed in {(time.time() - start) / 60:.1f} min.")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
