"""Step 2 of Phase 1: choose candidate clips, process their audio and filter them.

For every speaker in configs/data_pipeline.yaml:
  1. select   - shuffle the speaker's usable clips (1-15 s, plain text) with a fixed seed and take
                enough candidates: held-out candidates (targets only: 3-10 s, a sentence that occurs
                once in the whole dataset) and training candidates (1.25x the audio needed).
  2. audio    - mono, resample to 22.05 kHz, trim leading/trailing silence, normalize loudness,
                write 16-bit WAV to data/wavs/ (skipped if the file already exists).
  3. phonemes - convert the text to IPA with Matcha's english_cleaners2 (espeak-ng) and check
                every symbol is in Matcha's symbol table.
  4. asr      - transcribe the processed audio with Whisper (mlx-whisper, Apple Silicon) and compute
                the character error rate (CER) against the text. A fast model (small.en) checks every
                clip; clips it rejects are re-checked with a stronger one (large-v3-turbo), so a
                Whisper mistake alone does not discard a good clip. Transcripts are cached in
                data/cache/asr/, so the step can resume and later runs reuse them.
  5. decide   - write splits/candidates/<reader>.tsv: one row per candidate with its durations,
                text, phonemes, transcript, CER and whether it is kept (and why not), plus a
                per-speaker summary in reports/1_prepare_data.md.

Usage:
  .venv/bin/python scripts/prepare_data.py                 # all speakers, all steps
  .venv/bin/python scripts/prepare_data.py --skip-asr      # steps 1-3 only (no Whisper)
  .venv/bin/python scripts/prepare_data.py --readers 92    # one speaker
"""

import argparse
import collections
import csv
import os
import warnings
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor

import jiwer
import librosa
import numpy as np
import pandas as pd
import pyloudnorm as pyln
import soundfile as sf
from tqdm import tqdm

import data_utils as du

ASR_SAMPLE_RATE = 16000  # Whisper's input rate
REJECT_REASONS = ("too_short_after_trim", "unknown_phoneme_symbol", "asr_mismatch")


def select_candidates(cfg, spk, text_counts):
    c, h, s = cfg["clips"], cfg["heldout"], cfg["subsets"]
    clips = du.load_manifests(cfg, spk["reader"], spk["quality"])
    usable = [
        r for r in clips
        if c["min_sec"] <= r["duration"] <= c["max_sec"] and du.text_is_allowed(r["text_normalized"])
    ]

    # Held-out candidates come first, from their own random stream, so they are fixed before any
    # training clip is chosen. A sentence that occurs only once in the whole dataset cannot leak
    # into any training set, whichever speaker it belongs to.
    heldout = []
    if spk["role"] == "target":
        n_heldout = int(round((h["dev"] + h["test"]) * h["candidate_factor"]))
        for i in du.reader_rng(cfg, spk["reader"], stream=1).permutation(len(usable)):
            if len(heldout) == n_heldout:
                break
            r = usable[i]
            if h["min_sec"] <= r["duration"] <= h["max_sec"] and text_counts[du.normalize_for_match(r["text_normalized"])] == 1:
                heldout.append(r)
    heldout_paths = {r["audio_filepath"] for r in heldout}
    remaining = [r for r in usable if r["audio_filepath"] not in heldout_paths]
    rest = [remaining[i] for i in du.reader_rng(cfg, spk["reader"], stream=2).permutation(len(remaining))]

    # Training candidates: the shuffled clips, in order, until there is enough raw audio for the
    # largest subset (plus the second 10-minute subset for targets) with a margin for rejections.
    if spk["role"] == "target":
        needed_min = max(s["target_levels_min"]) + s["second_subset_min"]
    else:
        needed_min = s["pool_min"]
    budget_sec = needed_min * 60 * s["candidate_factor"]
    train, total = [], 0.0
    for r in rest:
        if total >= budget_sec:
            break
        train.append(r)
        total += r["duration"]

    rows = []
    for pool_name, items in (("heldout", heldout), ("train", train)):
        for r in items:
            cid = du.clip_id(r["audio_filepath"])
            rows.append({
                "order": len(rows),
                "clip_id": cid,
                "pool": pool_name,
                "official_split": r["official_split"],
                "raw_path": f"{cfg['paths']['raw_dir']}/{r['audio_filepath']}",
                "wav": du.wav_rel_path(cfg, cid),
                "raw_sec": r["duration"],
                "text": r["text_normalized"],
            })
    return pd.DataFrame(rows)


def process_clip(job):
    """Raw FLAC -> trimmed, loudness-normalized 22.05 kHz mono 16-bit WAV. Returns duration in s."""
    src, dst, a = job
    if os.path.exists(dst):
        return sf.info(dst).duration
    y, sr = sf.read(src, dtype="float32", always_2d=True)
    y = y.mean(axis=1)
    y = librosa.resample(y, orig_sr=sr, target_sr=a["sample_rate"], res_type="soxr_hq")
    sr = a["sample_rate"]

    _, (start, end) = librosa.effects.trim(y, top_db=a["trim_top_db"], frame_length=1024, hop_length=256)
    margin = int(a["trim_margin_sec"] * sr)
    y = y[max(0, start - margin):min(len(y), end + margin)]

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # pyloudnorm warns about clipping; the peak limit below handles it
        loudness = pyln.Meter(sr).integrated_loudness(y)
        if np.isfinite(loudness):
            y = pyln.normalize.loudness(y, loudness, a["loudness_lufs"])
    peak = np.abs(y).max()
    if peak > a["peak_limit"]:
        y = y * (a["peak_limit"] / peak)

    os.makedirs(os.path.dirname(dst), exist_ok=True)
    tmp = dst + ".tmp.wav"  # write then rename, so an interrupted run never leaves a half-written WAV
    sf.write(tmp, y, sr, subtype="PCM_16")
    os.replace(tmp, dst)
    return len(y) / sr


def process_audio(cfg, df, workers):
    jobs = [(du.repo_path(r.raw_path).as_posix(), du.repo_path(r.wav).as_posix(), cfg["audio"]) for r in df.itertuples()]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        durations = list(tqdm(ex.map(process_clip, jobs, chunksize=32), total=len(jobs), desc="  audio", leave=False))
    df["sec"] = np.round(durations, 3)
    return df


def add_phonemes(df):
    df["phonemes"] = [du.phonemize(t) for t in tqdm(df["text"], desc="  phonemes", leave=False)]
    df["phonemes_ok"] = [du.phonemes_are_valid(p) for p in df["phonemes"]]
    return df


def cer(reference, hypothesis):
    ref = du.normalize_for_match(reference)
    hyp = du.normalize_for_match(hypothesis)
    if not hyp:
        return 1.0
    return min(1.0, jiwer.cer(ref, hyp))


def load_asr_cache(path):
    if not path.exists():
        return {}
    # The cache is written line by line without quoting, so a transcript that starts with a quote
    # mark must be read literally, not as the start of a quoted field.
    cache = pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False, quoting=csv.QUOTE_NONE)
    return {(r.clip_id, r.model): r.hyp for r in cache.itertuples()}


def load_asr_audio(wav):
    y, sr = sf.read(du.repo_path(wav), dtype="float32")
    return librosa.resample(y, orig_sr=sr, target_sr=ASR_SAMPLE_RATE, res_type="soxr_hq")


def transcribe(clip_ids, wavs, model, cache, cache_path, desc):
    """Transcribe clips not yet in the cache, appending each result to the cache file."""
    import mlx_whisper

    todo = [(cid, w) for cid, w in zip(clip_ids, wavs) if (cid, model) not in cache]
    if not todo:
        return
    options = dict(language="en", temperature=0.0, condition_on_previous_text=False, without_timestamps=True)
    chunk = 64
    new_file = not cache_path.exists()
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with open(cache_path, "a", encoding="utf-8") as f, ThreadPoolExecutor(max_workers=8) as pool:
        if new_file:
            f.write("clip_id\tmodel\thyp\n")
        with tqdm(total=len(todo), desc=desc, leave=False) as bar:
            for start in range(0, len(todo), chunk):
                part = todo[start:start + chunk]
                # Load the next audio files on CPU threads while Whisper runs on the GPU.
                for (cid, _), y in zip(part, pool.map(load_asr_audio, [w for _, w in part])):
                    text = mlx_whisper.transcribe(y, path_or_hf_repo=model, verbose=None, **options)["text"]
                    hyp = " ".join(text.split())  # tabs or newlines would break the TSV
                    cache[(cid, model)] = hyp
                    f.write(f"{cid}\t{model}\t{hyp}\n")
                f.flush()
                bar.update(len(part))


def run_asr(cfg, reader, df):
    """Two-pass Whisper check. Adds the deciding model, transcript and CER to each eligible clip."""
    a, limit = cfg["asr"], cfg["clips"]["max_cer"]
    eligible = df[(df.sec >= cfg["clips"]["min_sec"]) & df.phonemes_ok]
    cache_path = du.repo_path(cfg["paths"]["cache_dir"]) / "asr" / f"{reader}.tsv"
    cache = load_asr_cache(cache_path)

    transcribe(eligible.clip_id, eligible.wav, a["fast_model"], cache, cache_path, "  asr pass 1")
    fast_cer = {cid: cer(t, cache[(cid, a["fast_model"])]) for cid, t in zip(eligible.clip_id, eligible.text)}
    recheck = eligible[[fast_cer[c] > limit for c in eligible.clip_id]]
    transcribe(recheck.clip_id, recheck.wav, a["accurate_model"], cache, cache_path, "  asr pass 2")

    def final(r):
        """(model, transcript, CER) that decides this clip: pass 1 if it passed, else pass 2."""
        if r.clip_id not in fast_cer:
            return "", "", np.nan
        if fast_cer[r.clip_id] <= limit:
            return a["fast_model"], cache[(r.clip_id, a["fast_model"])], fast_cer[r.clip_id]
        hyp = cache[(r.clip_id, a["accurate_model"])]
        return a["accurate_model"], hyp, cer(r.text, hyp)

    models, hyps, cers = zip(*(final(r) for r in df.itertuples()))
    df["asr_model"], df["asr_text"], df["cer"] = models, hyps, np.round(cers, 4)
    return df


def decide(cfg, df, asr_done):
    reasons = []
    for r in df.itertuples():
        if r.sec < cfg["clips"]["min_sec"]:
            reasons.append("too_short_after_trim")
        elif not r.phonemes_ok:
            reasons.append("unknown_phoneme_symbol")
        elif not asr_done:
            reasons.append("asr_pending")
        elif r.cer > cfg["clips"]["max_cer"]:
            reasons.append("asr_mismatch")
        else:
            reasons.append("")
    df["reject_reason"] = reasons
    df["keep"] = df["reject_reason"] == ""
    return df


def summarize(spk, df):
    kept = df[df.keep]
    msg = [f"  {spk['label']} ({spk['reader']}): {len(df)} candidates, kept {len(kept)}"]
    for pool_name in ("heldout", "train"):
        part = kept[kept["pool"] == pool_name]
        if len(part):
            msg.append(f"{pool_name} {len(part)} clips / {part.sec.astype(float).sum() / 60:.1f} min")
    rejected = collections.Counter(df.loc[~df.keep, "reject_reason"])
    if rejected:
        msg.append("rejected: " + ", ".join(f"{k} {v}" for k, v in rejected.most_common()))
    print("; ".join(msg))


def write_report(cfg):
    """reports/1_prepare_data.md: candidates, kept audio and rejections per speaker."""
    rows = []
    for spk in du.speakers(cfg):
        path = du.repo_path(cfg["paths"]["candidates_dir"]) / f"{spk['reader']}.tsv"
        if not path.exists():
            continue
        df = du.read_tsv(path)
        df["sec"] = df.sec.astype(float)
        kept = df[df.keep == "True"]
        checked = df[df.cer != ""]
        row = {
            "speaker": f"{spk['label']} ({spk['reader']})",
            "candidates": len(df),
            "kept": len(kept),
            "kept_heldout_min": round(kept[kept["pool"] == "heldout"].sec.sum() / 60, 1),
            "kept_train_min": round(kept[kept["pool"] == "train"].sec.sum() / 60, 1),
            "trim_removed": f"{1 - df.sec.sum() / df.raw_sec.astype(float).sum():.1%}",
            "rechecked_by_pass_2": (checked.asr_model == cfg["asr"]["accurate_model"]).sum(),
            "median_cer": f"{checked.cer.astype(float).median():.3f}" if len(checked) else "",
        }
        for reason in REJECT_REASONS + ("asr_pending",):
            row[reason] = (df.reject_reason == reason).sum()
        rows.append(row)
    table = pd.DataFrame(rows)
    out = du.repo_path(cfg["paths"]["reports_dir"]) / "1_prepare_data.md"
    with open(out, "w", encoding="utf-8") as f:
        f.write("# Data preparation summary\n\n")
        f.write(
            "Generated by `scripts/prepare_data.py`. Durations are after trimming. A clip is rejected "
            f"if it is shorter than {cfg['clips']['min_sec']:g} s after trimming, its phonemes contain a "
            f"symbol Matcha does not know, or Whisper's transcript differs from the text by more than "
            f"{cfg['clips']['max_cer']:.0%} CER (checked by `{cfg['asr']['fast_model']}`, then "
            f"re-checked by `{cfg['asr']['accurate_model']}`).\n\n"
        )
        f.write(du.markdown_table(table))
        f.write("\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--readers", nargs="*", help="only these reader IDs (default: all)")
    parser.add_argument("--skip-asr", action="store_true", help="stop after audio and phonemes")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    args = parser.parse_args()

    cfg = du.load_config()
    spks = [s for s in du.speakers(cfg) if not args.readers or s["reader"] in args.readers]
    print("Counting how often each sentence occurs across the whole dataset...")
    text_counts = collections.Counter(du.all_manifest_texts(cfg))
    out_dir = du.repo_path(cfg["paths"]["candidates_dir"])

    for spk in spks:
        print(f"[{spk['label']} / reader {spk['reader']}]", flush=True)
        df = select_candidates(cfg, spk, text_counts)
        df = process_audio(cfg, df, args.workers)
        df = add_phonemes(df)
        if args.skip_asr:
            df["asr_model"], df["asr_text"], df["cer"] = "", "", np.nan
        else:
            df = run_asr(cfg, spk["reader"], df)
        df = decide(cfg, df, asr_done=not args.skip_asr)
        df = df.drop(columns=["raw_path", "phonemes_ok"])
        du.write_tsv(df, out_dir / f"{spk['reader']}.tsv")
        summarize(spk, df)
    write_report(cfg)


if __name__ == "__main__":
    main()
