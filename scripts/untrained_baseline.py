"""Phase 4: score Matcha models that had no training at all, as a floor for every metric.

Each of the 10 main 10-minute runs (S-A, S-B, S-C, G3 and G+, seeds 1 and 2) is built exactly as
matcha/train.py builds it before its first step: the run config is composed with Hydra, the seed is
set, and the data module and model are instantiated. The random weights are saved as a step-0
checkpoint, so each untrained model is the starting point of the real run with the same name: the
same shape (n_spks 1, 3 or 10), the same random weights and the same mel statistics. The 10-minute
configs are used because the mel statistics barely differ between levels.

Each model then goes through the same chain as every trained run:
  synthesize.py  the run's test sentences (100 per target) with the fixed settings;
  evaluate.py    every metric, one row per clip.

Finally it writes the report and checks Phase 4's done criteria, fixed before running:
  1. all 10 models have test metrics for every sentence;
  2. every metric gives a number for every clip, or each empty value has a known cause
     (a clip too short to score, or no frame voiced in both clips for log-F0);
  3. HuBERT WER is near or above 100% (at least 90%) for every model and target;
  4. UTMOS is near the bottom of its 1-5 scale (at most 1.6) for every model and target.

Outputs:
  outputs/untrained/<run>/step_0000000.ckpt        the random-weight checkpoint (git-ignored)
  outputs/untrained/<run>/test/<clip_id>.wav       its test clips (git-ignored)
  reports/untrained_baseline/<run>.csv             per clip, every metric
  reports/untrained_baseline/summary.csv           per model and target: evaluate.py's means
  reports/untrained_baseline/floor.csv             per target: the untrained bound of each metric
  reports/4_untrained_baseline.md                  tables, clip lengths, findings and checks

Every step is skipped when its output exists, so an interrupted run continues where it stopped.

Usage: .venv/bin/python scripts/untrained_baseline.py   (about 1 hour on an M4 Pro)
Exit code 0 = all checks passed, 1 = at least one failed.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import data_utils as du
import eval_references as er
import evaluate as ev
import synthesize as syn

OUT_ROOT = "outputs/untrained"
REPORT_DIR = "reports/untrained_baseline"
REPORT = "reports/4_untrained_baseline.md"
CKPT_NAME = "step_0000000.ckpt"
LEVEL = 10  # minutes; the mel statistics of the other levels differ by about 0.01

# Done criteria (see the module docstring). Rates are fractions.
MIN_WER = 0.9
MAX_UTMOS = 1.6
# Untrained SIM this far above the different-speaker floor counts as "clearly above" it.
SIM_MARGIN = 0.05

METRIC_COLS = ["wer_hubert", "cer_hubert", "wer_whisper", "cer_whisper", "sim_wavlm", "sim_ecapa", "utmos", "mcd", "log_f0_rmse"]
LOWER_IS_BETTER = er.LOWER_IS_BETTER
ARM_ORDER = {"S": 0, "G3": 1, "G+": 2}


def untrained_runs():
    """The main 10-minute runs of configs/runs.csv: one per arm, target and seed."""
    cfg = du.load_config()
    runs = pd.read_csv(du.repo_path(cfg["paths"]["runs_table"]))
    runs = runs[(runs["purpose"] == "main") & (runs["level_min"] == LEVEL) & (runs["subset"] == "a")]
    return runs.reset_index(drop=True)


# --- Step 1: random-weight checkpoints ----------------------------------------------------------


def compose_run_config(run_name):
    """The run's Hydra config, composed as run_queue.sh composes it for matcha/train.py."""
    from hydra import compose, initialize_config_dir

    matcha_configs = du.repo_path("third_party/Matcha-TTS/configs")
    with initialize_config_dir(config_dir=str(matcha_configs), version_base="1.3"):
        return compose(
            "train.yaml",
            overrides=[f"hydra.searchpath=[file://{du.repo_path('configs')}]", f"experiment={run_name}"],
        )


def build_checkpoint(run_name, path):
    """Save the run's model before any training step as a Lightning checkpoint at `path`.

    The order of seeding and instantiation is matcha/train.py's, so these are the weights the real
    run starts from. The file holds what synthesize.py reads: the model's weights and
    hyperparameters, and the data module's hyperparameters (cleaners, add_blank, sample rate).
    """
    import hydra
    import lightning as L

    cfg = compose_run_config(run_name)
    L.seed_everything(cfg.seed, workers=True)
    datamodule = hydra.utils.instantiate(cfg.data)
    model = hydra.utils.instantiate(cfg.model)
    ckpt = {
        "epoch": 0,
        "global_step": 0,
        "pytorch-lightning_version": L.__version__,
        "state_dict": model.state_dict(),
        "hparams_name": "kwargs",
        "hyper_parameters": dict(model.hparams),
        "datamodule_hparams_name": "kwargs",
        "datamodule_hyper_parameters": dict(datamodule.hparams),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".partial")
    torch.save(ckpt, tmp)
    tmp.replace(path)
    return cfg


# --- Steps 2 and 3: synthesis and scoring -------------------------------------------------------


def run_model(run_name):
    """Checkpoint -> test clips -> per-clip metrics CSV, each step skipped when already done."""
    run_dir = du.repo_path(OUT_ROOT) / run_name
    ckpt = run_dir / CKPT_NAME
    if not ckpt.exists():
        cfg = build_checkpoint(run_name, ckpt)
        print(f"{run_name}: built random weights (seed {cfg.seed}, n_spks {cfg.model.n_spks}, "
              f"mel mean {cfg.data.data_statistics.mel_mean:.3f}, std {cfg.data.data_statistics.mel_std:.3f})")

    sents = syn.sentences(run_name, "test")
    syn.synthesize(str(ckpt), sents, run_dir / "test")

    out = du.repo_path(REPORT_DIR) / f"{run_name}.csv"
    if out.exists() and len(pd.read_csv(out)) == len(sents):
        return pd.read_csv(out)
    print(f"{run_name}: scoring {len(sents)} clips")
    df = ev.score(ev.load_clips(run_dir / "test", [run_dir / "test" / "sentences.tsv"]))
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False, float_format="%.6g")
    return df


# --- Report -------------------------------------------------------------------------------------


def model_summary(runs, per_clip):
    """One row per model and target (evaluate.summarize's means) with clip lengths added."""
    rows = []
    for run in runs.itertuples():
        df = per_clip[run.run_name]
        summ = ev.summarize(df)
        summ = summ[summ["speaker"] != "all"]
        sec = df.groupby("speaker")["sec"].agg(sec_mean="mean", sec_min="min", sec_max="max")
        summ = summ.merge(sec, left_on="speaker", right_index=True)
        summ.insert(0, "run_name", run.run_name)
        summ.insert(1, "arm", run.arm)
        summ.insert(2, "seed", run.seed)
        rows.append(summ)
    out = pd.concat(rows, ignore_index=True).rename(columns={"speaker": "target"})
    return out.sort_values(["target", "arm", "seed"], key=lambda c: c.map(ARM_ORDER) if c.name == "arm" else c)


def floor_table(summary):
    """Per target: the best value any untrained model reached on each metric (the bound a trained
    run has to beat), plus the worst, from the per-model means."""
    rows = []
    for target, g in summary.groupby("target"):
        for col in METRIC_COLS:
            best = g[col].min() if col in LOWER_IS_BETTER else g[col].max()
            worst = g[col].max() if col in LOWER_IS_BETTER else g[col].min()
            rows.append({"target": target, "metric": col, "untrained_best": best, "untrained_worst": worst})
    return pd.DataFrame(rows)


def fmt(col, v):
    if pd.isna(v):
        return ""
    if col.startswith(("wer", "cer")):
        return f"{v:.1%}" if abs(v) < 0.1 else f"{v:.0%}"
    if col.startswith("sim"):
        return f"{v:.3f}"
    return f"{v:.2f}"


def fmt_range(col, values):
    """'mean (low-high)' over the two seeds' model means."""
    values = list(values)
    lo, hi = min(values), max(values)
    return f"{fmt(col, np.mean(values))} ({fmt(col, lo)}–{fmt(col, hi)})"


def arm_target_table(summary, cols):
    lines = ["| arm | target | " + " | ".join(cols) + " |", "|---|---|" + "---|" * len(cols)]
    for (target, arm), g in summary.groupby(["target", "arm"], sort=False):
        lines.append(f"| {arm} | {target} | " + " | ".join(fmt_range(c, g[c]) for c in cols) + " |")
    return lines


def missing_values(runs, per_clip):
    """Every empty metric value, with its cause: (run, metric, clips, cause, explained)."""
    out = []
    for run in runs.itertuples():
        df = per_clip[run.run_name]
        short = df["sec"] < ev.MIN_SAMPLES / ev.SAMPLE_RATE
        for col in ["sim_wavlm", "sim_ecapa", "utmos", "mcd", "log_f0_rmse"]:
            empty = df[col].isna()
            if not empty.any():
                continue
            n_short = int((empty & short).sum())
            if n_short:
                out.append((run.run_name, col, n_short, "clip shorter than 0.1 s: evaluate.py does not score it", True))
            rest = empty & ~short
            if rest.any():
                if col == "log_f0_rmse" and df.loc[rest, "mcd"].notna().all():
                    cause, ok = "no frame voiced in both clips after alignment (espnet_mcd_f0 returns NaN)", True
                else:
                    cause, ok = "unexplained", False
                out.append((run.run_name, col, int(rest.sum()), cause, ok))
    return out


def run_checks(runs, per_clip, summary, missing):
    checks = []
    n_expected = {r.run_name: len(syn.sentences(r.run_name, "test")) for r in runs.itertuples()}
    complete = [r for r in n_expected if r in per_clip and len(per_clip[r]) == n_expected[r]]
    checks.append(("all 10 models have test metrics for every sentence", len(complete) == len(runs) == 10,
                   f"{len(complete)} of {len(runs)} models complete, {sum(n_expected.values())} clips in all"))

    n_missing = sum(m[2] for m in missing)
    unexplained = [m for m in missing if not m[4]]
    checks.append(("every empty metric value has a known cause", not unexplained,
                   f"{n_missing} empty values, {sum(m[2] for m in unexplained)} unexplained"))

    worst = summary.loc[summary["wer_hubert"].idxmin()]
    checks.append(("HuBERT WER near or above 100%", (summary["wer_hubert"] >= MIN_WER).all(),
                   f"lowest {worst['wer_hubert']:.0%} ({worst['run_name']}, target {worst['target']}); needs >= {MIN_WER:.0%}"))
    worst = summary.loc[summary["utmos"].idxmax()]
    checks.append(("UTMOS near the bottom of its scale", (summary["utmos"] <= MAX_UTMOS).all(),
                   f"highest {worst['utmos']:.2f} ({worst['run_name']}, target {worst['target']}); needs <= {MAX_UTMOS}"))
    return checks


def write_report(runs, per_clip, summary, floor, missing, checks):
    refs = pd.read_csv(du.repo_path(er.REPORT_DIR) / "summary.csv")
    ref = lambda cond, spk, col: refs.loc[(refs["condition"] == cond) & (refs["speaker"] == spk), col].iloc[0]
    all_clips = pd.concat(per_clip.values(), ignore_index=True)
    real = pd.read_csv(du.repo_path(er.REPORT_DIR) / "real_test.csv")

    lines = [
        "# Untrained baseline",
        "",
        "Generated by `scripts/untrained_baseline.py` (Phase 4). Ten Matcha models with random weights,",
        "never trained, sent through the same `synthesize.py` → `evaluate.py` chain as every trained run.",
        "Each is the step-0 state of the real run with the same name: the main 10-minute runs of S-A, S-B,",
        "S-C, G3 and G+, seeds 1 and 2, with their own `n_spks` and mel statistics. Per-clip scores are in",
        "`reports/untrained_baseline/`.",
        "",
        "Each cell is the mean of the two seeds' model means, with the lower and higher of the two in",
        "brackets. WER and CER are pooled over the target's 100 test sentences; the rest are means over clips.",
        "",
        "## Scores per arm and target",
        "",
    ]
    lines += arm_target_table(summary, ["wer_hubert", "wer_whisper", "sim_wavlm", "sim_ecapa", "utmos", "mcd", "log_f0_rmse"])
    lines += ["", "Character error rates:", ""]
    lines += arm_target_table(summary, ["cer_hubert", "cer_whisper"])

    lines += ["", "## Against the Phase 2 references", "",
              "Untrained: mean of all six untrained models that speak the target (S, G3 and G+, two seeds each).",
              "", "| target | metric | untrained | SIM floor (other speakers) | vocoder-only | real recordings |",
              "|---|---|---|---|---|---|"]
    for target, g in summary.groupby("target"):
        for col in ["wer_hubert", "sim_wavlm", "sim_ecapa", "utmos", "mcd", "log_f0_rmse"]:
            floor_v = ref("sim_floor", target, col) if col.startswith("sim") else np.nan
            lines.append(f"| {target} | {col} | {fmt(col, g[col].mean())} | {fmt(col, floor_v)} | "
                         f"{fmt(col, ref('vocoder', target, col))} | {fmt(col, ref('real', target, col))} |")

    lines += ["", "## Clip lengths", "",
              "Seconds per clip. Real recordings are the same 100 test sentences per target.", "",
              "| arm | target | mean | shortest | longest | real recordings: mean |", "|---|---|---|---|---|---|"]
    for (target, arm), g in summary.groupby(["target", "arm"], sort=False):
        clips = pd.concat([per_clip[r] for r in g["run_name"]])
        clips = clips[clips["speaker"] == target]
        lines.append(f"| {arm} | {target} | {clips['sec'].mean():.2f} | {clips['sec'].min():.2f} | "
                     f"{clips['sec'].max():.2f} | {real.loc[real['speaker'] == target, 'sec'].mean():.2f} |")
    lines += ["", f"All {len(all_clips)} untrained clips: {all_clips['sec'].min():.2f}–{all_clips['sec'].max():.2f} s, "
              f"mean {all_clips['sec'].mean():.2f} s; real recordings mean {real['sec'].mean():.2f} s."]

    lines += ["", "## Per model", "", "| run | target | clips | sec | " + " | ".join(METRIC_COLS) + " |",
              "|---|---|---|---|" + "---|" * len(METRIC_COLS)]
    for r in summary.itertuples():
        lines.append(f"| {r.run_name} | {r.target} | {r.clips} | {r.sec_mean:.2f} | "
                     + " | ".join(fmt(c, getattr(r, c)) for c in METRIC_COLS) + " |")

    lines += ["", "## Empty metric values", ""]
    if missing:
        lines += ["| run | metric | clips | cause |", "|---|---|---|---|"]
        lines += [f"| {r} | {c} | {n} | {cause} |" for r, c, n, cause, _ in missing]
    else:
        lines.append("None: every metric gave a number for every clip.")

    lines += ["", "## Findings", ""]
    lines += findings(summary, refs, floor, all_clips)

    lines += ["", "## Checks", ""]
    lines += [f"- {'PASS' if ok else 'FAIL'} {name}: {detail}" for name, ok, detail in checks]
    lines.append("")
    du.repo_path(REPORT).write_text("\n".join(lines), encoding="utf-8")


def findings(summary, refs, floor, all_clips):
    """Plain-language conclusions for Phase 7, computed from the numbers above."""
    out = []
    ref = lambda cond, spk, col: refs.loc[(refs["condition"] == cond) & (refs["speaker"] == spk), col].iloc[0]

    # What the ASR models hear in untrained audio.
    empty = all_clips["hyp_hubert"].fillna("").str.strip().eq("").mean()
    top = all_clips["hyp_whisper"].fillna("").str.strip().value_counts()
    out.append(
        f"- **Transcripts:** HuBERT returns an empty transcript for {empty:.0%} of clips, so its WER sits at "
        f"100% (all deletions). Whisper mostly invents a short phrase instead (\"{top.index[0]}\" for "
        f"{top.iloc[0] / len(all_clips):.0%} of clips), a known Whisper habit on non-speech; its WER is also about "
        "100%, but its CER is below 100% only because the invented letters happen to match some of the sentence's."
    )

    # SIM given for free by the mel statistics?
    for model in ("wavlm", "ecapa"):
        col = f"sim_{model}"
        parts, diffs = [], []
        for target, g in summary.groupby("target"):
            u, f = g[col].mean(), ref("sim_floor", target, col)
            parts.append(f"{target} {u:.3f} vs {f:.3f}")
            diffs.append(u - f)
        if all(d > SIM_MARGIN for d in diffs):
            verdict = ("clearly above the different-speaker floor for every target, so part of SIM comes from the mel "
                       "statistics rather than from learning: normalized SIM in Phase 7 should use the untrained score "
                       "as its floor.")
        elif any(d > SIM_MARGIN for d in diffs):
            verdict = ("clearly above the different-speaker floor for some targets only; Phase 7 should use the higher "
                       "of the two as the floor for those targets.")
        elif all(d < 0 for d in diffs):
            verdict = ("below the different-speaker floor for every target: the mel statistics give no SIM for free. "
                       "Normalized SIM in Phase 7 keeps the different-speaker floor; an untrained model lands below 0 "
                       "on that scale, and a run between the two has learned speech-like sound but not the voice.")
        else:
            verdict = (f"not clearly above the different-speaker floor (margin {SIM_MARGIN}) for any target, so the mel "
                       "statistics give no SIM for free: normalized SIM in Phase 7 keeps the different-speaker floor.")
        out.append(f"- **SIM ({model}):** untrained vs different-speaker floor: {', '.join(parts)}. Untrained SIM is {verdict}")

    for col, name, unit in (("utmos", "UTMOS", ""), ("mcd", "MCD", " dB"), ("log_f0_rmse", "log-F0 RMSE", "")):
        means = summary.groupby("target")[col].mean()
        untrained = ", ".join(f"{t} {v:.2f}{unit}" for t, v in means.items())
        vocoder = ", ".join(f"{t} {ref('vocoder', t, col):.2f}{unit}" for t in means.index)
        out.append(f"- **{name}:** untrained {untrained}, against vocoder-only {vocoder}.")

    bound = floor.pivot(index="target", columns="metric", values="untrained_best")
    out += [
        "- **Rule for \"did not converge\"** (fixed here, before any GPU result): a trained run is *at the "
        "untrained level* for a target when its test UTMOS and WavLM SIM are both no better than the best "
        "untrained model for that target (any arm, either seed). Such a run counts as non-converged and is "
        "plotted as \"learned nothing\". WER is left out of this rule: untrained HuBERT WER is pinned at 100%, so "
        "a noise-making run that happens to get one word right would otherwise pass. The README's rule (best dev "
        "WER above 50% = non-converged) still applies to every run; this one marks the failed runs that learned "
        "nothing at all. Bounds, from `floor.csv`:",
        "",
        "  | target | UTMOS at most | WavLM SIM at most | (HuBERT WER, for reference) |",
        "  |---|---|---|---|",
    ]
    out += [f"  | {t} | {b['utmos']:.2f} | {b['sim_wavlm']:.3f} | {b['wer_hubert']:.0%} |" for t, b in bound.iterrows()]
    return out


def main():
    runs = untrained_runs()
    per_clip = {}
    for run in runs.itertuples():
        per_clip[run.run_name] = run_model(run.run_name)

    summary = model_summary(runs, per_clip)
    floor = floor_table(summary)
    report_dir = du.repo_path(REPORT_DIR)
    summary.to_csv(report_dir / "summary.csv", index=False, float_format="%.6g")
    floor.to_csv(report_dir / "floor.csv", index=False, float_format="%.6g")

    missing = missing_values(runs, per_clip)
    checks = run_checks(runs, per_clip, summary, missing)
    write_report(runs, per_clip, summary, floor, missing, checks)

    print()
    for name, ok, detail in checks:
        print(f"{'PASS' if ok else 'FAIL'}  {name}: {detail}")
    failed = sum(not ok for _, ok, _ in checks)
    print(f"\n{len(checks) - failed}/{len(checks)} checks passed. Report: {REPORT}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
