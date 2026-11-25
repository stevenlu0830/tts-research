"""Phase 5: the pilot report: dev curves, loss curves, S-A against G+ on target A, and the decisions.

The pilot trained two runs for 200k steps: S-A (speaker A alone, 10 min) and G+ (A, B and C at
10 min each plus 7 pool speakers at 120 min), both seed 0. This script reads what they left and
answers the three questions Phase 5 has to settle before the main grid:

  1. Go or no-go: did both runs finish, and is G+ at 10 min intelligible on every target?
     "Intelligible" here means the test HuBERT WER is within 2 points of the vocoder-only reference,
     the best any model in this setup can reach (reports/2_eval_references.md).
  2. The step budget: where each run's dev curves stop improving. Each curve is first smoothed
     over 3 neighbouring checkpoints (a 50-sentence dev set moves by one word at a time). A curve
     has flattened at the earliest checkpoint whose smoothed value is within 0.5 points of WER
     (0.01 of SIM) of the curve's best smoothed value. WER is taken pooled over a run's targets,
     as checkpoint selection takes it; SIM per target, because it is a mean and barely noisy. The
     budget is the larger of 1.5x the latest WER plateau (the rule the plan fixed before the pilot)
     and the latest SIM plateau, so that no arm is stopped while its similarity is still rising.
     It is rounded up to whole 10k-step checkpoints.
  3. A first look at the study's question: S-A against G+ on target A's 100 test sentences, with 95%
     bootstrap intervals over sentences. One seed per arm, so this is a preview, not a result.

Inputs:
  results/<run>/selection.csv, metrics.csv, train_metrics.csv        copied back from the GPU machine
  outputs/runs/<run>/select/step_*/scores.csv                        per-clip dev scores (git-ignored)
  reports/eval_references/summary.csv                                vocoder and real-recording scores
Outputs, in reports/:
  5_pilot.md                     findings, tables and decisions
  pilot/dev_curves.png           dev WER and SIM per checkpoint, per target
  pilot/loss_curves.png          training and validation loss by step
  pilot/test_target_a.png        S-A against G+ on target A's test set
  pilot/dev_by_target.csv        the per-target dev scores behind the first figure
  pilot/test_target_a.csv        the numbers behind the third figure

Usage: .venv/bin/python scripts/pilot_report.py
"""

import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
OUT_ROOT = ROOT / "outputs" / "runs"
REPORT = ROOT / "reports" / "5_pilot.md"
FIG_DIR = ROOT / "reports" / "pilot"

RUNS = {"S-A": "pilot_s_a_010_seed0", "G+": "pilot_gp_010_seed0"}
TARGETS = ["A", "B", "C"]

WER_TOL = 0.005  # plateau: smoothed dev WER within 0.5 points of its best
SIM_TOL = 0.01  # plateau: smoothed dev SIM within 0.01 of its best
SMOOTH = 3  # checkpoints in the centred moving average
BUDGET_FACTOR = 1.5
CHECKPOINT_EVERY = 10_000
INTELLIGIBLE_EXCESS = 0.02  # G+ test WER may exceed the vocoder's by at most 2 points
BOOTSTRAP = 2000

# Test metrics on target A: (column, label, higher is better, shown as percent).
TEST_METRICS = [
    ("wer_hubert", "WER, HuBERT", False, True),
    ("wer_whisper", "WER, Whisper", False, True),
    ("sim_wavlm", "SIM, WavLM", True, False),
    ("utmos", "UTMOS", True, False),
    ("mcd", "MCD, dB", False, False),
    ("log_f0_rmse", "log-F0 RMSE", False, False),
]
POOLED = {"wer_hubert": "n_words", "wer_whisper": "n_words"}

# Chart style: the reference palette's light surface, and the arm colours of the Phase 7 figures
# (scripts/analyze.py): S red, G+ aqua (G3, amber there, has no pilot run), so an arm keeps its
# colour in every figure of the thesis.
SURFACE = "#fcfcfb"
TEXT = "#0b0b0b"
TEXT_2 = "#52514e"
GRID = "#e4e3de"
REF = "#8f8e88"
COLORS = {"S-A": "#e34948", "G+": "#1baf7a"}
plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": GRID, "axes.labelcolor": TEXT_2, "axes.titlecolor": TEXT, "text.color": TEXT,
    "xtick.color": TEXT_2, "ytick.color": TEXT_2, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
    "axes.titlesize": 10, "axes.labelsize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "legend.fontsize": 9, "legend.frameon": False, "font.size": 9,
})


def pooled_wer(df, col="wer_hubert"):
    return (df[col] * df["n_words"]).sum() / df["n_words"].sum()


def dev_by_target():
    """Dev WER (pooled over words) and mean SIM per run, target and checkpoint."""
    rows = []
    for arm, run in RUNS.items():
        files = sorted((OUT_ROOT / run / "select").glob("step_*/scores.csv"))
        if not files:
            raise SystemExit(f"no per-checkpoint dev scores in {OUT_ROOT / run / 'select'}: copy them back first")
        for f in files:
            df = pd.read_csv(f)
            step = int(f.parent.name.split("_")[1])
            for spk, g in df.groupby("speaker"):
                rows.append({"arm": arm, "target": spk, "step": step, "dev_wer": pooled_wer(g),
                             "dev_sim": g["sim_wavlm"].mean(), "words": int(g["n_words"].sum())})
    return pd.DataFrame(rows).sort_values(["arm", "target", "step"], ignore_index=True)


def smoothed(values):
    return pd.Series(values).rolling(SMOOTH, center=True, min_periods=1).mean().to_numpy()


def plateau(steps, values, best_is_low, tol):
    """Earliest step whose smoothed value is within tol of the curve's best smoothed value."""
    smooth = smoothed(values)
    best = smooth.min() if best_is_low else smooth.max()
    first = int(np.argmax(np.abs(smooth - best) <= tol + 1e-12))
    return int(steps[first]), float(best)


def plateaus(dev, selection):
    """One row per run and target, plus the run's pooled WER (target "all", as selection uses it)."""
    rows = []
    for (arm, target), g in dev.groupby(["arm", "target"]):
        steps = g["step"].to_numpy()
        wer_step, wer_best = plateau(steps, g["dev_wer"].to_numpy(), True, WER_TOL)
        sim_step, sim_best = plateau(steps, g["dev_sim"].to_numpy(), False, SIM_TOL)
        rows.append({"arm": arm, "target": target, "wer_plateau": wer_step, "wer_best_smoothed": wer_best,
                     "sim_plateau": sim_step, "sim_best_smoothed": sim_best})
    for arm, sel in selection.items():
        if dev.query("arm == @arm")["target"].nunique() > 1:
            wer_step, wer_best = plateau(sel["step"].to_numpy(), sel["dev_wer"].to_numpy(), True, WER_TOL)
            rows.append({"arm": arm, "target": "all", "wer_plateau": wer_step, "wer_best_smoothed": wer_best,
                         "sim_plateau": np.nan, "sim_best_smoothed": np.nan})
    return pd.DataFrame(rows)


def budget_from(plat):
    """max(1.5x the latest pooled-WER plateau, the latest per-target SIM plateau), whole checkpoints."""
    pooled = plat[(plat["target"] == "all") | ~plat["arm"].isin(plat.loc[plat["target"] == "all", "arm"])]
    wer_latest = int(pooled["wer_plateau"].max())
    sim_latest = int(plat["sim_plateau"].max())
    need = max(BUDGET_FACTOR * wer_latest, sim_latest)
    return math.ceil(need / CHECKPOINT_EVERY) * CHECKPOINT_EVERY, wer_latest, sim_latest


def bootstrap_test_a():
    """Target A test metrics per arm, and G+ minus S-A, with 95% intervals over sentences."""
    clips = {arm: pd.read_csv(RESULTS / run / "metrics.csv").query("speaker == 'A'").set_index("clip_id")
             for arm, run in RUNS.items()}
    common = clips["S-A"].index.intersection(clips["G+"].index)
    clips = {arm: df.loc[common] for arm, df in clips.items()}
    rng = np.random.default_rng(0)
    draws = rng.integers(0, len(common), size=(BOOTSTRAP, len(common)))

    def stat(df, col, idx=None):
        d = df if idx is None else df.iloc[idx]
        return pooled_wer(d, col) if col in POOLED else float(np.nanmean(d[col]))

    rows = []
    for col, label, _, _ in TEST_METRICS:
        row = {"metric": col, "label": label, "sentences": len(common)}
        boot = {}
        for arm, df in clips.items():
            boot[arm] = np.array([stat(df, col, idx) for idx in draws])
            row[arm] = stat(df, col)
            row[f"{arm}_lo"], row[f"{arm}_hi"] = np.percentile(boot[arm], [2.5, 97.5])
        diff = boot["G+"] - boot["S-A"]
        row["diff"] = row["G+"] - row["S-A"]
        row["diff_lo"], row["diff_hi"] = np.percentile(diff, [2.5, 97.5])
        rows.append(row)
    return pd.DataFrame(rows)


def references():
    ref = pd.read_csv(ROOT / "reports" / "eval_references" / "summary.csv")
    return {cond: g.set_index("speaker") for cond, g in ref.groupby("condition")}


def end_label(ax, x, y, text):
    ax.annotate(text, (x, y), xytext=(5, 0), textcoords="offset points", va="center", fontsize=8, color=TEXT)


def step_axis(ax, ylabel):
    """Every panel gets both axis labels and its own tick labels, with steps marked every 20k."""
    ax.set_xlim(0, 225)
    ax.set_xticks(range(0, 201, 20))
    ax.set_xlabel("training step (thousands)")
    ax.set_ylabel(ylabel)
    ax.tick_params(labelbottom=True, labelleft=True)


def plot_dev(dev, selected, ref):
    fig, axes = plt.subplots(2, 3, figsize=(10.5, 6.6), sharex=True, sharey="row")
    for j, target in enumerate(TARGETS):
        for i, (col, scale, label) in enumerate([("dev_wer", 100, "dev WER (%)"), ("dev_sim", 1, "dev SIM (WavLM)")]):
            ax = axes[i, j]
            ref_col = "wer_hubert" if col == "dev_wer" else "sim_wavlm"
            ax.axhline(ref["vocoder"].loc[target, ref_col] * scale, color=REF, lw=1, ls=(0, (4, 3)), zorder=1)
            for arm in RUNS:
                g = dev.query("arm == @arm and target == @target")
                if g.empty:
                    continue
                x, y = g["step"] / 1000, g[col] * scale
                ax.plot(x, y, color=COLORS[arm], lw=1.6, marker="o", ms=3.2, zorder=3, label=arm)
                sel = g[g["step"] == selected[arm]]
                ax.plot(sel["step"] / 1000, sel[col] * scale, "o", ms=9, mfc="none", mec=TEXT, mew=1.1, zorder=4)
                end_label(ax, x.iloc[-1], y.iloc[-1], arm)
            if i == 0:
                ax.set_title(f"Target {target}" + (" (S-A and G+)" if target == "A" else " (G+ only)"))
            step_axis(ax, label)
    handles = [plt.Line2D([], [], color=COLORS[a], lw=1.6, marker="o", ms=3.2, label=a) for a in RUNS]
    handles += [plt.Line2D([], [], color=REF, lw=1, ls=(0, (4, 3)), label="vocoder-only (test set)"),
                plt.Line2D([], [], ls="none", marker="o", ms=9, mfc="none", mec=TEXT, label="selected checkpoint")]
    fig.legend(handles=handles, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(FIG_DIR / "dev_curves.png", dpi=200)
    plt.close(fig)


def loss_tables():
    out = {}
    for arm, run in RUNS.items():
        df = pd.read_csv(RESULTS / run / "train_metrics.csv")
        train = df.dropna(subset=["loss/train_step"])
        bins = (train["step"] // 2000) * 2000 + 1000
        train = train.groupby(bins)["loss/train_step"].mean()
        val = df.dropna(subset=["loss/val_epoch"]).set_index("step")
        out[arm] = (train, val)
    return out


def plot_losses(losses):
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.6), sharey=True)
    for arm, (train, val) in losses.items():
        axes[0].plot(train.index / 1000, train.values, color=COLORS[arm], lw=1.6)
        end_label(axes[0], train.index[-1] / 1000, train.values[-1], arm)
        axes[1].plot(val.index / 1000, val["loss/val_epoch"], color=COLORS[arm], lw=1.6)
        end_label(axes[1], val.index[-1] / 1000, val["loss/val_epoch"].iloc[-1], arm)
    axes[0].set_title("Training loss (mean per 2k steps)")
    axes[1].set_title("Validation loss (dev sentences, every 2k steps)")
    for ax in axes:
        step_axis(ax, "loss (duration + prior + diffusion)")
    handles = [plt.Line2D([], [], color=COLORS[a], lw=1.6, label=a) for a in RUNS]
    fig.legend(handles=handles, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(FIG_DIR / "loss_curves.png", dpi=200)
    plt.close(fig)


def plot_test(test, ref):
    fig, axes = plt.subplots(2, 3, figsize=(10.5, 4.6))
    arms = list(RUNS)
    for ax, (_, row), (col, label, higher, pct) in zip(axes.flat, test.iterrows(), TEST_METRICS):
        scale = 100 if pct else 1
        digits = 3 if col in ("sim_wavlm", "log_f0_rmse") else 2
        for k, arm in enumerate(arms):
            y = len(arms) - 1 - k
            ax.errorbar(row[arm] * scale, y, xerr=[[(row[arm] - row[f"{arm}_lo"]) * scale],
                        [(row[f"{arm}_hi"] - row[arm]) * scale]], fmt="o", ms=6, color=COLORS[arm],
                        ecolor=COLORS[arm], elinewidth=1.6, capsize=0, zorder=3)
            ax.annotate(f"{row[arm] * scale:.{digits}f}", (row[arm] * scale, y), xytext=(0, 7), textcoords="offset points",
                        ha="center", fontsize=7.5, color=TEXT)
        for cond, ls in [("vocoder", (0, (4, 3))), ("real", (0, (1, 2)))]:
            value = ref[cond].loc["A"].get(col)
            if pd.notna(value):
                ax.axvline(value * scale, color=REF, lw=1, ls=ls, zorder=1)
        ax.set_yticks(range(len(arms)), arms[::-1])
        ax.set_ylim(-0.7, len(arms) - 0.3)
        ax.set_title(f"{label}{', %' if pct else ''} ({'higher' if higher else 'lower'} is better)")
        ax.grid(axis="y", visible=False)
    handles = [plt.Line2D([], [], color=REF, lw=1, ls=(0, (4, 3)), label="vocoder-only"),
               plt.Line2D([], [], color=REF, lw=1, ls=(0, (1, 2)), label="real recordings"),
               plt.Line2D([], [], color=TEXT_2, lw=1.6, label="95% interval over sentences")]
    fig.legend(handles=handles, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(FIG_DIR / "test_target_a.png", dpi=200)
    plt.close(fig)


def pct(x):
    return f"{100 * x:.2f}%"


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    ref = references()
    selection = {arm: pd.read_csv(RESULTS / run / "selection.csv") for arm, run in RUNS.items()}
    selected = {arm: int(df.loc[df["selected"], "step"].iloc[0]) for arm, df in selection.items()}
    summary = {arm: pd.read_csv(RESULTS / run / "summary.csv").set_index("speaker") for arm, run in RUNS.items()}

    dev = dev_by_target()
    dev.to_csv(FIG_DIR / "dev_by_target.csv", index=False, float_format="%.6g")
    plat = plateaus(dev, selection)
    budget, wer_latest, sim_latest = budget_from(plat)
    # How much SIM the budget leaves on the table: smoothed SIM at the budget against the run's end.
    shortfall = []
    for (arm, target), g in dev.groupby(["arm", "target"]):
        s = pd.Series(smoothed(g["dev_sim"].to_numpy()), index=g["step"].to_numpy())
        if budget in s.index and budget < s.index.max():
            shortfall.append((arm, target, s.iloc[-1] - s.loc[budget]))
    test = bootstrap_test_a()
    test.to_csv(FIG_DIR / "test_target_a.csv", index=False, float_format="%.6g")
    losses = loss_tables()

    plot_dev(dev, selected, ref)
    plot_losses(losses)
    plot_test(test, ref)

    # Go/no-go checks.
    checks = []
    for arm, run in RUNS.items():
        expected = 100 * (1 if arm == "S-A" else 3)
        rows = len(pd.read_csv(RESULTS / run / "metrics.csv"))
        ok = (RESULTS / run / "DONE").exists() and rows == expected
        checks.append((f"{arm} ran end to end on the cloud (train, select, test, evaluate)",
                       ok, f"DONE written, {rows} of {expected} test clips scored"))
    for arm in RUNS:
        conv = bool(selection[arm]["converged"].iloc[0])
        best = selection[arm].loc[selection[arm]["selected"], "dev_wer"].iloc[0]
        checks.append((f"{arm} converged (best dev WER at most 50%)", conv, f"best dev WER {pct(best)}"))
    for target in TARGETS:
        model = summary["G+"].loc[target, "wer_hubert"]
        voc = ref["vocoder"].loc[target, "wer_hubert"]
        checks.append((f"G+ intelligible on target {target} (test WER within 2 points of vocoder-only)",
                       model - voc <= INTELLIGIBLE_EXCESS, f"{pct(model)} against {pct(voc)}"))
    go = all(ok for _, ok, _ in checks)

    lines = [
        "# Pilot report",
        "",
        "Generated by `scripts/pilot_report.py` (Phase 5). Two runs trained for 200k steps on one vast.ai",
        "instance with two RTX 4090s, one run per GPU: **S-A** (speaker A alone, 10 min) and **G+**",
        "(A, B and C at 10 min each plus 7 pool speakers at 120 min each), both seed 0. Each went through the",
        "full pipeline: checkpoint selection by dev WER, test synthesis and every metric.",
        "",
        f"## Go/no-go: **{'GO' if go else 'NO-GO'}**",
        "",
        "| check | result | evidence |",
        "|---|---|---|",
        *[f"| {name} | {'pass' if ok else 'FAIL'} | {ev} |" for name, ok, ev in checks],
        "",
        "Alignment did not fail for either run, so the FastSpeech2 fallback is not needed. Both runs",
        "were intelligible after the first 10k steps already (S-A 4.3%, G+ 10.1% pooled dev WER).",
        "",
        "## Dev curves and the step budget",
        "",
        "![Dev WER and SIM per checkpoint](pilot/dev_curves.png)",
        "",
        "Dev WER is pooled over the 50 dev sentences of each target (about 630–710 words, so one wrong",
        "word moves it by about 0.15 points). The dashed line is the vocoder-only score on the *test*",
        "set, shown only as a guide to the ceiling. The ring marks the checkpoint the run selected",
        "(lowest dev WER pooled over its targets).",
        "",
        f"A curve has flattened at the earliest checkpoint whose {SMOOTH}-checkpoint moving average is",
        f"within {WER_TOL * 100:.1f} points of WER (or {SIM_TOL} of SIM) of the curve's best moving average.",
        "Target \"all\" is G+'s WER pooled over A, B and C, as checkpoint selection uses it.",
        "",
        "| run | target | WER flat from | best smoothed WER | SIM flat from | best smoothed SIM |",
        "|---|---|---|---|---|---|",
        *[f"| {r.arm} | {r.target} | {r.wer_plateau // 1000}k | {pct(r.wer_best_smoothed)} | "
          + ("| |" if pd.isna(r.sim_plateau) else f"{int(r.sim_plateau) // 1000}k | {r.sim_best_smoothed:.3f} |")
          for r in plat.itertuples()],
        "",
        f"**Step budget: {budget // 1000}k steps**, the larger of {BUDGET_FACTOR}× the latest pooled WER plateau",
        f"({BUDGET_FACTOR} × {wer_latest // 1000}k = {BUDGET_FACTOR * wer_latest / 1000:g}k) and the latest SIM plateau "
        f"({sim_latest // 1000}k), rounded up to a",
        "whole checkpoint. It is `max_steps` in `configs/training.yaml` for every main run.",
        "",
        "Findings:",
        "",
        "- S-A flattens early, at about 40–50k steps for both WER and SIM. Ten minutes is 220 clips, so",
        "  by then every clip has been seen about 6,000–7,000 times (40–50k steps × 32 clips per batch / 220).",
        "- G+ takes longer, as a model trained on 14 h should. Its pooled WER is flat from the plateau",
        "  above, but its SIM keeps rising on every target until about 130–150k. A budget set by WER",
        "  alone would stop the multi-speaker arms while their similarity is still improving, which",
        "  would bias the comparison against them; that is why the SIM plateau also bounds the budget.",
        "- Per-target WER is noisier than pooled WER: target A's 632 words move by 0.16 points per word,",
        "  so two words more or fewer at one checkpoint shift its plateau by tens of thousands of steps.",
        "- SIM still creeps up slightly after the budget: "
        + "; ".join(f"{arm} on {t} by {d:+.3f}" for arm, t, d in shortfall)
        + f" between {budget // 1000}k and 200k (smoothed). This is reported, not chased: it is below the",
        "  0.01 plateau tolerance, and stopping a little early can only understate G+, the arm the study",
        "  expects to win, so it does not favour the hypothesis.",
        f"- Neither run got worse late in training: the selected checkpoints are at "
        f"{selected['S-A'] // 1000}k (S-A) and {selected['G+'] // 1000}k (G+),",
        "  and the differences between checkpoints on the flat part are a few words, i.e. noise.",
        "",
        "## Loss curves",
        "",
        "![Training and validation loss](pilot/loss_curves.png)",
        "",
    ]
    sa_val, gp_val = losses["S-A"][1]["loss/val_epoch"], losses["G+"][1]["loss/val_epoch"]
    lines += [
        f"- S-A's validation loss is lowest at step {sa_val.idxmin() + 1:,} ({sa_val.min():.2f}) and then rises to "
        f"{sa_val.iloc[-1]:.2f}, almost all of it in the diffusion term: the decoder fits its 220 training clips "
        "ever more closely (training loss keeps falling). Its dev WER and SIM did not get worse, so this "
        "is overfitting in the loss only, and it is why checkpoints are selected by dev WER, not by "
        "validation loss.",
        f"- G+'s validation loss is lowest at step {gp_val.idxmin() + 1:,} ({gp_val.min():.2f}) and rises only "
        f"slightly, to {gp_val.iloc[-1]:.2f}.",
        "- The two runs' losses are not comparable with each other: they are measured on different dev sets",
        "  (A only, against A, B and C).",
        "",
        "## S-A against G+ on target A (test set)",
        "",
        "![S-A against G+ on target A](pilot/test_target_a.png)",
        "",
        f"Both runs' selected checkpoints on the same {int(test['sentences'].iloc[0])} test sentences of speaker A.",
        "Intervals are 95% bootstrap intervals over sentences; the last column resamples the same",
        "sentences for both runs, so it is the interval of the difference.",
        "",
        "| metric | S-A | G+ | G+ − S-A | vocoder-only | real |",
        "|---|---|---|---|---|---|",
    ]
    for (_, r), (col, label, higher, is_pct) in zip(test.iterrows(), TEST_METRICS):
        f = (lambda v: f"{100 * v:.2f}%") if is_pct else (lambda v: f"{v:.3f}")
        d = (lambda v: f"{100 * v:+.2f}") if is_pct else (lambda v: f"{v:+.3f}")
        refs = [ref[c].loc["A"].get(col) for c in ("vocoder", "real")]
        lines.append(
            f"| {label} ({'higher' if higher else 'lower'} is better) | {f(r['S-A'])} [{f(r['S-A_lo'])}, {f(r['S-A_hi'])}] "
            f"| {f(r['G+'])} [{f(r['G+_lo'])}, {f(r['G+_hi'])}] | {d(r['diff'])} [{d(r['diff_lo'])}, {d(r['diff_hi'])}] "
            f"| {'' if pd.isna(refs[0]) else f(refs[0])} | {'' if pd.isna(refs[1]) else f(refs[1])} |")
    better = [label for (_, r), (col, label, higher, _) in zip(test.iterrows(), TEST_METRICS)
              if (r["diff_lo"] > 0 if higher else r["diff_hi"] < 0)]
    worse = [label for (_, r), (col, label, higher, _) in zip(test.iterrows(), TEST_METRICS)
             if (r["diff_hi"] < 0 if higher else r["diff_lo"] > 0)]
    lines += [
        "",
        f"- G+ is better, with a difference interval that excludes zero, on: {'; '.join(better) or 'none'}.",
        f"- S-A is better, with a difference interval that excludes zero, on: {'; '.join(worse) or 'none'}.",
        "- At 10 minutes S-A is already intelligible (HuBERT WER under 3%), so both arms start near the",
        "  ceiling on WER; naturalness (UTMOS) and similarity separate them more than WER does.",
        "- One seed per arm and one 10-minute subset: the main grid's two seeds and second subset, and",
        "  Phase 7's mixed model, decide whether these differences hold.",
        "",
    ]
    REPORT.write_text("\n".join(lines), encoding="utf-8")
    print(f"{'GO' if go else 'NO-GO'}; step budget {budget}; wrote {REPORT.relative_to(ROOT)} and {FIG_DIR.relative_to(ROOT)}/")
    print(plat.to_string(index=False))


if __name__ == "__main__":
    main()
