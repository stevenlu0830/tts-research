"""Phase 2, steps 2 and 3: the reference scores every model result is read against.

  real     the real test recordings of targets A, B and C (100 each), scored with every metric of
           evaluate.py. Their WER is the floor any model's WER is compared with. MCD and log-F0
           are 0 by definition and left empty.
  vocoder  the same recordings turned into mel spectrograms exactly as Matcha's data loader does,
           and back into audio with the frozen HiFi-GAN vocoder and denoiser exactly as Matcha's
           synthesis does. No acoustic model is involved, so this is the best result any model in
           this setup can reach.
  SIM      ceiling and floor for each target, against the same reference set evaluate.py uses (the
           target's 50 dev recordings):
             ceiling - the target's own test recordings (same speaker, other sentences);
             floor   - real recordings of the 9 other speakers in the study: the other two targets'
                       test recordings and 50 clips of 3-10 s from each pool speaker.

It then checks Phase 2's done criteria, fixed before the first run:
  1. real-recording WER (HuBERT) is at most 5% for every target;
  2. for every target and both SIM models, the ceiling is at least 0.2 above the floor and above
     every single other speaker;
  3. the vocoder-only result sits just below the real recordings: WER at most 3 points higher,
     SIM at most 0.10 lower and UTMOS at most 0.5 lower, and none of them better than the real
     recordings by more than noise (1 point, 0.02, 0.1).
If any check fails, the metric setup is wrong, not the models.

Outputs:
  outputs/eval_references/vocoder/<clip_id>.wav   vocoded test recordings (git-ignored)
  reports/eval_references/real_test.csv           per clip, real recordings
  reports/eval_references/vocoder_test.csv        per clip, vocoder-only
  reports/eval_references/sim_pairs.csv           per clip and target: SIM against the target's references
  reports/eval_references/summary.csv             per target and condition: the reference numbers
  reports/2_eval_references.md                    the same as tables, plus the checks

Usage: .venv/bin/python scripts/eval_references.py   (about 25 minutes on an M4 Pro)
Exit code 0 = all checks passed, 1 = at least one failed.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
import torch
import yaml
from tqdm import tqdm

import data_utils as du
import evaluate as ev

VOCODER = "hifigan_univ_v1"
VOCODER_CKPT = "checkpoints/pretrained/matcha_tts/hifigan_univ_v1"
DENOISER_STRENGTH = 0.00025  # Matcha's synthesis default
MEL_CONFIG = "configs/data/gp_120.yaml"  # every data configuration shares these mel settings
VOCODER_DIR = "outputs/eval_references/vocoder"
REPORT_DIR = "reports/eval_references"
REPORT = "reports/2_eval_references.md"
POOL_CLIPS = 50  # floor clips per pool speaker
POOL_STREAM = 10  # random stream for choosing them (Phase 1 uses streams 1 and 2)

# Done criteria (see the module docstring). Rates are fractions.
MAX_REAL_WER = 0.05
MIN_SIM_MARGIN = 0.2
VOCODER_TOLERANCE = {  # metric: (largest allowed loss vs real, largest allowed gain vs real)
    "wer_hubert": (0.03, 0.01),
    "sim_wavlm": (0.10, 0.02),
    "sim_ecapa": (0.10, 0.02),
    "utmos": (0.5, 0.1),
}
LOWER_IS_BETTER = {"wer_hubert", "cer_hubert", "wer_whisper", "cer_whisper", "mcd", "log_f0_rmse"}


def split_path(cfg, spk, name):
    return du.repo_path(cfg["paths"]["splits_dir"]) / f"{spk['label']}_{spk['reader']}" / f"{name}.tsv"


# --- Vocoder-only reference ---------------------------------------------------------------------


def vocode(clips, out_dir, device):
    """Recording -> mel (Matcha's data loader settings) -> HiFi-GAN + denoiser -> <out_dir>/<clip_id>.wav."""
    from matcha.cli import load_vocoder, to_waveform
    from matcha.utils.audio import mel_spectrogram

    with open(du.repo_path(MEL_CONFIG), encoding="utf-8") as f:
        mel_cfg = yaml.safe_load(f)
    vocoder, denoiser = load_vocoder(VOCODER, du.repo_path(VOCODER_CKPT), device)
    for row in tqdm(clips.itertuples(), total=len(clips), desc="Vocoding", leave=False):
        x, sr = sf.read(row.recording, dtype="float32")
        assert sr == mel_cfg["sample_rate"]
        mel = mel_spectrogram(
            torch.from_numpy(x).unsqueeze(0),
            mel_cfg["n_fft"],
            mel_cfg["n_feats"],
            mel_cfg["sample_rate"],
            mel_cfg["hop_length"],
            mel_cfg["win_length"],
            mel_cfg["f_min"],
            mel_cfg["f_max"],
            center=False,
        )
        with torch.no_grad():
            wav = to_waveform(mel.to(device), vocoder, denoiser, DENOISER_STRENGTH)
        path = Path(out_dir) / f"{row.clip_id}.wav"
        path.parent.mkdir(parents=True, exist_ok=True)
        sf.write(path, wav.numpy(), mel_cfg["sample_rate"], "PCM_24")  # as Matcha's save_to_folder


# --- SIM ceiling and floor ----------------------------------------------------------------------


def sim_clips(cfg):
    """Real recordings of all 10 speakers to compare with each target's references."""
    rows = []
    for spk in du.speakers(cfg):
        if spk["role"] == "target":
            df = du.read_tsv(split_path(cfg, spk, "test"))
        else:
            # 3-10 s clips, the same length range as the dev and test sentences.
            df = du.read_tsv(split_path(cfg, spk, f"train_{cfg['subsets']['pool_min']:03d}min"))
            sec = df["sec"].astype(float)
            df = df[(sec >= cfg["heldout"]["min_sec"]) & (sec <= cfg["heldout"]["max_sec"])]
            pick = du.reader_rng(cfg, spk["reader"], stream=POOL_STREAM).choice(len(df), POOL_CLIPS, replace=False)
            df = df.iloc[np.sort(pick)]
        rows += [
            {"clip_id": r.clip_id, "speaker": spk["label"], "gender": spk["gender"], "wav": str(du.repo_path(r.wav))}
            for r in df.itertuples()
        ]
    return pd.DataFrame(rows)


def sim_pairs(cfg, device):
    """SIM of every real clip in sim_clips() against every target's reference set."""
    clips = sim_clips(cfg)
    audio = [ev.load_16k(p) for p in tqdm(clips["wav"], desc="Loading SIM clips", leave=False)]
    targets = [s for s in du.speakers(cfg) if s["role"] == "target"]
    out = pd.concat([clips[["clip_id", "speaker", "gender"]].assign(target=t["label"]) for t in targets], ignore_index=True)
    for name in ev.SIM_MODELS:
        sims = ev.run_isolated(ev.similarity_matrix, name, audio, list(clips["clip_id"]), [t["reader"] for t in targets], device)
        out[f"sim_{name}"] = sims.T.reshape(-1)  # one block of clips per target, as `out` is built
    return out


def sim_matrix(pairs, model):
    """Mean SIM: rows = whose recordings, columns = whose references."""
    order = list(dict.fromkeys(pairs["speaker"]))
    m = pairs.pivot_table(index="speaker", columns="target", values=f"sim_{model}", aggfunc="mean")
    return m.reindex(order)


# --- Summary, checks and report -----------------------------------------------------------------


def summary_table(cfg, real, vocoded, pairs):
    """Long table: one row per (speaker, condition), the numbers Phase 6 reads."""
    rows = []
    for condition, df in (("real", real), ("vocoder", vocoded)):
        s = ev.summarize(df)
        rows += [{"condition": condition, **r} for r in s.to_dict("records")]
    gender = {s["label"]: s["gender"] for s in du.speakers(cfg)}
    for kind in ("sim_floor", "sim_floor_same_gender"):
        floor_rows = []
        for t, g in pairs.groupby("target"):
            others = g[g["speaker"] != t]
            if kind == "sim_floor_same_gender":
                others = others[others["gender"] == gender[t]]
            # Each other speaker counts once, whatever their number of clips.
            per_speaker = others.groupby("speaker")[["sim_wavlm", "sim_ecapa"]].mean()
            floor_rows.append({"condition": kind, "speaker": t, "clips": len(others), **per_speaker.mean().to_dict()})
        all_row = pd.DataFrame(floor_rows)[["sim_wavlm", "sim_ecapa"]].mean().to_dict()
        rows += floor_rows + [{"condition": kind, "speaker": "all", "clips": sum(r["clips"] for r in floor_rows), **all_row}]
    cols = ["condition", "speaker", "clips"] + list(ev.POOLED) + ev.MEANS
    return pd.DataFrame(rows)[cols]


def get(summary, condition, speaker, metric):
    row = summary[(summary["condition"] == condition) & (summary["speaker"] == speaker)]
    return float(row[metric].iloc[0])


def run_checks(cfg, summary, pairs):
    checks = []  # (description, passed, detail)
    targets = [s["label"] for s in du.speakers(cfg) if s["role"] == "target"]
    for t in targets:
        wer = get(summary, "real", t, "wer_hubert")
        checks.append((f"{t}: real-recording WER (HuBERT) <= {MAX_REAL_WER:.0%}", wer <= MAX_REAL_WER, f"{wer:.2%}"))
    for model in ev.SIM_MODELS:
        m = sim_matrix(pairs, model)
        for t in targets:
            ceiling = get(summary, "real", t, f"sim_{model}")
            floor = get(summary, "sim_floor", t, f"sim_{model}")
            closest = m[t].drop(t)
            ok = ceiling - floor >= MIN_SIM_MARGIN and ceiling > closest.max()
            detail = f"ceiling {ceiling:.3f}, floor {floor:.3f}, closest other speaker {closest.idxmax()} {closest.max():.3f}"
            checks.append((f"{t}: same-speaker SIM ({model}) >= floor + {MIN_SIM_MARGIN} and above every other speaker", ok, detail))
    for metric, (max_loss, max_gain) in VOCODER_TOLERANCE.items():
        for t in targets:
            real, voc = get(summary, "real", t, metric), get(summary, "vocoder", t, metric)
            loss = (voc - real) if metric in LOWER_IS_BETTER else (real - voc)
            ok = -max_gain <= loss <= max_loss
            fmt = "{:.2%}" if metric in LOWER_IS_BETTER else "{:.3f}"
            detail = f"real {fmt.format(real)}, vocoder {fmt.format(voc)}"
            checks.append((f"{t}: vocoder-only {metric} just below real (loss in [-{max_gain}, {max_loss}])", ok, detail))
    return checks


def fmt_summary(summary):
    """Summary table with percentages and rounded scores, for the report."""
    df = summary.copy()
    for col in ev.POOLED:
        df[col] = df[col].map(lambda v: "" if pd.isna(v) else f"{v:.2%}")
    for col, digits in (("sim_wavlm", 3), ("sim_ecapa", 3), ("utmos", 2), ("mcd", 2), ("log_f0_rmse", 3)):
        df[col] = df[col].map(lambda v: "" if pd.isna(v) else f"{v:.{digits}f}")
    return df


def write_report(summary, pairs, checks):
    lines = [
        "# Evaluation reference scores",
        "",
        "Generated by `scripts/eval_references.py` (Phase 2). Every model result is read against these",
        "numbers. Per-clip scores are in `reports/eval_references/`.",
        "",
        "- **real**: the 100 real test recordings per target.",
        "- **vocoder**: the same recordings converted to mel spectrograms and back through the frozen",
        "  HiFi-GAN vocoder; the best result any model in this setup can reach.",
        "- **sim_floor**: SIM of the 9 other speakers' real recordings against the target's references,",
        "  each speaker weighted equally; **sim_floor_same_gender** keeps only speakers of the target's gender.",
        "",
        "WER and CER are pooled over each speaker's sentences (total errors / total words). SIM is the",
        "mean cosine similarity between a clip and the target's 50 real dev recordings.",
        "",
        du.markdown_table(fmt_summary(summary)),
        "",
        "## Speaker similarity between real recordings",
        "",
        "Rows: whose recordings (test sentences for targets, 50 training clips for pool speakers).",
        "Columns: whose dev recordings they are compared with. The diagonal is each target's ceiling.",
        "",
    ]
    for model in ev.SIM_MODELS:
        m = sim_matrix(pairs, model).round(3).reset_index()
        lines += [f"**{model}**", "", du.markdown_table(m), ""]
    n_pass = sum(ok for _, ok, _ in checks)
    lines += [
        "## Checks",
        "",
        f"{n_pass} of {len(checks)} passed. If any fails, the metric setup is wrong, not the models.",
        "",
        du.markdown_table(pd.DataFrame(
            [("PASS" if ok else "FAIL", name, detail) for name, ok, detail in checks],
            columns=["result", "check", "values"],
        )),
        "",
        "## Notes",
        "",
        "- Whisper WER on the real recordings is biased low: Phase 1 kept only clips whose Whisper",
        "  transcript matched the text. HuBERT played no part in that filter, which is one reason it is",
        "  the primary WER model.",
        "- MCD and log-F0 RMSE compare a clip with the recording of the same sentence, so they are 0 for",
        "  the real recordings; the vocoder row shows how far vocoding alone moves them.",
        "- The vocoder's log-F0 RMSE (about 0.17) does not mean its pitch is 17% off: on a typical frame",
        "  the two pitch tracks differ by about 1%. The RMSE comes from WORLD's pitch tracker jumping an",
        "  octave on 1-3% of frames, mostly where voicing starts or stops; the squared errors of those few",
        "  frames dominate the mean. ESPnet's metric is kept as published, so read model values against",
        "  this one, not against 0.",
        "- Vocoding alone costs 0.3-0.4 UTMOS, more than it costs in WER or SIM: UTMOS is sensitive to",
        "  vocoder artifacts. The vocoder row, not the real recordings, is the realistic ceiling for a",
        "  model's UTMOS.",
        "",
    ]
    with open(du.repo_path(REPORT), "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def main():
    cfg = du.load_config()
    device = ev.pick_device()
    targets = [s for s in du.speakers(cfg) if s["role"] == "target"]
    test_tsvs = [split_path(cfg, s, "test") for s in targets]
    report_dir = du.repo_path(REPORT_DIR)
    report_dir.mkdir(parents=True, exist_ok=True)

    print(f"1/3 Real test recordings ({device})")
    real = ev.score(ev.load_clips(du.repo_path(cfg["paths"]["wav_dir"]), test_tsvs), device=device)
    real.to_csv(report_dir / "real_test.csv", index=False, float_format="%.6g")

    print("2/3 Vocoder-only reference")
    vocoder_dir = du.repo_path(VOCODER_DIR)
    ev.run_isolated(vocode, ev.load_clips(du.repo_path(cfg["paths"]["wav_dir"]), test_tsvs), vocoder_dir, device)
    vocoded = ev.score(ev.load_clips(vocoder_dir, test_tsvs), device=device)
    vocoded.to_csv(report_dir / "vocoder_test.csv", index=False, float_format="%.6g")

    print("3/3 SIM ceiling and floor")
    pairs = sim_pairs(cfg, device)
    pairs.to_csv(report_dir / "sim_pairs.csv", index=False, float_format="%.6g")

    summary = summary_table(cfg, real, vocoded, pairs)
    summary.to_csv(report_dir / "summary.csv", index=False, float_format="%.6g")
    checks = run_checks(cfg, summary, pairs)
    write_report(summary, pairs, checks)

    print()
    print(fmt_summary(summary).to_string(index=False))
    print()
    for name, ok, detail in checks:
        print(f"{'PASS' if ok else 'FAIL'}  {name}: {detail}")
    failed = sum(not ok for _, ok, _ in checks)
    print(f"\n{len(checks) - failed}/{len(checks)} checks passed. Report: {REPORT}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
