"""Phase 7: the analysis. Every run's test scores become a verdict on H1, H2 and H3.

The 50 Phase 6 runs (40 main runs: 3 arms x 4 levels x 2 seeds, plus the second 10-minute subset
x 2 seeds) each scored the same 100 test sentences per target. This script:

  1. Merges their per-clip CSVs with the real recordings of the same sentences and derives
       excess WER       model WER minus real-recording WER (HuBERT, pooled over words);
       normalized SIM   (SIM - floor) / (ceiling - floor) per target, WavLM. The ceiling is the
                        target's real test recordings; the floor is the different-speaker floor,
                        or the untrained models' mean SIM if that is higher (Phase 4 rule);
       failure rate     the share of sentences whose WER is above 50%.
     A run is non-converged if its best dev WER is above 50% (README rule) or its test UTMOS and
     SIM on a target are both no better than the best untrained model's (Phase 4 rule). Such runs
     are marked, never dropped.
  2. Fits the loss per halving of data (the slope on log2 minutes) for every arm and target, and
     the mixed model  metric ~ arm * log2(minutes) + (1 | speaker) + (1 | sentence).  The
     arm x log2(minutes) interaction is the test of H1. Three extra fits check it: with a random
     shift per trained model and target (seed-to-seed variation), with the second subset added, and
     without the non-converged runs.
  3. Bootstraps 95% intervals over sentences (2,000 draws; the same draws for every run, so every
     difference is paired), and tabulates the spread across seeds and subsets.
  4. Computes the data-efficiency ratio (the minutes each arm needs to reach a fixed quality bar)
     and the breakdown points (the smallest level at which every run stays under 50% test WER).
  5. Draws the figures: metric against minutes, the gap plot, the slope plot, and the 10-minute
     spread, with the untrained floor and the real-recording ceiling as reference lines.

Every interval is computed by the same machinery: each statistic is evaluated once on the real
sentences and once on each bootstrap draw of them, and the interval is the 2.5th and 97.5th
percentile of the draws. Seeds are averaged, so these intervals cover sentence sampling only;
seed-to-seed variation is shown next to them and enters the mixed model's robustness fit.

Inputs:
  results/summary.csv, results/<run>/metrics.csv          Phase 6 (copied back from the GPU machine)
  reports/eval_references/summary.csv, real_test.csv      Phase 2: real recordings, SIM floor
  reports/untrained_baseline/summary.csv, floor.csv       Phase 4: untrained models
Outputs, in reports/:
  7_analysis.md                     verdicts, tables, figures and method
  analysis/clips.csv                every scored clip with its derived metrics (9,000 rows)
  analysis/runs.csv                 per run and target: every metric, flags, intervals
  analysis/conditions.csv           per arm, level, subset and target: seed mean, interval, each seed
  analysis/slopes.csv               loss per halving per arm and target, with each seed's slope
  analysis/mixed_models.csv         the fixed effects of every mixed-model fit
  analysis/gaps.csv                 generic minus specialized (and G+ minus G3) at every level
  analysis/efficiency.csv           minutes needed to reach each quality bar, and the ratios
  analysis/breakdown.csv            every run's test WER by arm, target and level
  analysis/selection.csv            dev SIM at the selected and at the best checkpoint of every run
  analysis/metric_vs_minutes.png, gap.png, slopes.png, spread_10min.png

Usage: .venv/bin/python scripts/analyze.py      (about a minute; exit code 0 = every check passed)
"""

import sys
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import statsmodels.formula.api as smf  # noqa: E402
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator  # noqa: E402
from scipy import stats  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
REF_DIR = ROOT / "reports" / "eval_references"
UNTRAINED_DIR = ROOT / "reports" / "untrained_baseline"
REPORT = ROOT / "reports" / "7_analysis.md"
FIG_DIR = ROOT / "reports" / "analysis"

ARMS = ["S", "G3", "G+"]
GENERIC = ["G3", "G+"]
TARGETS = ["A", "B", "C"]
ALL = "all"
LEVELS = [10, 30, 60, 120]
X = np.log2(LEVELS)
LEVELS_DOWN = LEVELS[::-1]  # tables with minutes as rows list them 120, 60, 30, 10, like the figures' axes
SEEDS = (1, 2)
BOOTSTRAP = 2000
RNG_SEED = 0
FAIL_WER = 0.5  # a sentence (or a run) with WER above this is unintelligible (README, H3)
EXPECTED_RUNS = 50

# key: (label, unit, display scale, higher is better). "pp" = percentage points.
METRICS = {
    "excess_wer": ("excess WER (HuBERT)", "pp", 100, False),
    "wer": ("WER (HuBERT)", "%", 100, False),
    "wer_whisper": ("WER (Whisper)", "%", 100, False),
    "fail_rate": ("failure rate", "%", 100, False),
    "sim_norm": ("normalized SIM", "", 1, True),
    "sim": ("SIM (WavLM)", "", 1, True),
    "sim_ecapa": ("SIM (ECAPA)", "", 1, True),
    "utmos": ("UTMOS", "", 1, True),
    "mcd": ("MCD", "dB", 1, False),
}
# How each metric pools over sentences: (numerator column, denominator column) in the clip table.
# WER is pooled over words (total errors / total words), as in every earlier report; the rest are means.
SOURCES = {
    "excess_wer": ("excess_errors", "n_words"),
    "wer": ("errors", "n_words"),
    "wer_whisper": ("errors_whisper", "n_words"),
    "fail_rate": ("fail", "one"),
    "sim_norm": ("sim_norm", "one"),
    "sim": ("sim_wavlm", "one"),
    "sim_ecapa": ("sim_ecapa", "one"),
    "utmos": ("utmos", "one"),
    "mcd": ("mcd", "one"),
}
PRIMARY = ["excess_wer", "sim_norm"]  # the hypotheses are about WER and SIM (README)
MODEL_METRICS = {"excess_wer": 100, "sim_norm": 100, "utmos": 1}  # metric: factor applied before fitting
DIGITS = {"sim_norm": 3, "sim": 3, "sim_ecapa": 3, "utmos": 2, "mcd": 2}
# Quality bars for the data-efficiency ratio; the middle one of each is the headline.
BARS = {"excess_wer": [0.005, 0.01, 0.02], "sim_norm": [0.85, 0.90, 0.95]}
HEADLINE_BAR = {"excess_wer": 0.01, "sim_norm": 0.90}

# Chart style: the reference palette's light surface; S red, G3 amber, G+ aqua (the same S and G+
# colours as reports/pilot/). All three pairs are well apart for normal colour vision; red and aqua sit
# close for deuteranopes, and amber is light on the surface (1.75:1), so each arm also has its own
# marker (circle, square, triangle) and the report gives every number in a table as well.
SURFACE = "#fcfcfb"
TEXT = "#0b0b0b"
TEXT_2 = "#52514e"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"
REF = "#8f8e88"
COLORS = {"S": "#e34948", "G3": "#ecbb0a", "G+": "#1baf7a"}
MARKERS = {"S": "o", "G3": "s", "G+": "^"}
DODGE = {"S": -0.07, "G3": 0.0, "G+": 0.07}  # horizontal offset in log2 minutes, so bars don't overlap
LS_REAL, LS_UNTRAINED, LS_OTHER = (0, (4, 3)), (0, (1, 2)), (0, (6, 2, 1, 2))
plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": AXIS, "axes.labelcolor": TEXT_2, "axes.titlecolor": TEXT, "text.color": TEXT,
    "xtick.color": TEXT_2, "ytick.color": TEXT_2, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
    "axes.titlesize": 10, "axes.labelsize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "legend.fontsize": 8.5, "legend.frameon": False, "font.size": 9, "lines.solid_capstyle": "round",
})


# ---------------------------------------------------------------------------------------------
# 1. Merge and derive
# ---------------------------------------------------------------------------------------------

def load_references():
    ref = pd.read_csv(REF_DIR / "summary.csv")
    real = ref[ref["condition"] == "real"].set_index("speaker")
    vocoder = ref[ref["condition"] == "vocoder"].set_index("speaker")
    other = ref[ref["condition"] == "sim_floor"].set_index("speaker")
    untrained = pd.read_csv(UNTRAINED_DIR / "summary.csv")
    untrained_mean = untrained.groupby("target")[["wer_hubert", "sim_wavlm", "utmos"]].mean()
    best = pd.read_csv(UNTRAINED_DIR / "floor.csv").pivot(index="target", columns="metric", values="untrained_best")
    rows = []
    for t in TARGETS:
        other_floor = other.loc[t, "sim_wavlm"]
        untrained_sim = untrained_mean.loc[t, "sim_wavlm"]
        rows.append({
            "target": t, "real_wer": real.loc[t, "wer_hubert"], "vocoder_wer": vocoder.loc[t, "wer_hubert"],
            "real_wer_whisper": real.loc[t, "wer_whisper"], "sim_ceiling": real.loc[t, "sim_wavlm"],
            "sim_other_speakers": other_floor, "sim_untrained_mean": untrained_sim,
            "sim_floor": max(other_floor, untrained_sim),
            "sim_floor_source": "untrained" if untrained_sim > other_floor else "other speakers",
            "real_utmos": real.loc[t, "utmos"], "vocoder_utmos": vocoder.loc[t, "utmos"],
            "real_sim_ecapa": real.loc[t, "sim_ecapa"], "vocoder_mcd": vocoder.loc[t, "mcd"],
            "untrained_wer": untrained_mean.loc[t, "wer_hubert"], "untrained_utmos": untrained_mean.loc[t, "utmos"],
            "untrained_best_utmos": best.loc[t, "utmos"], "untrained_best_sim": best.loc[t, "sim_wavlm"],
        })
    return pd.DataFrame(rows).set_index("target")


def load_runs():
    summary = pd.read_csv(RESULTS / "summary.csv")
    runs = summary[summary["purpose"].isin(["main", "second_subset"])]
    return runs.drop_duplicates("run_name").set_index("run_name")[
        ["purpose", "arm", "level_min", "subset", "seed", "selected_step", "dev_wer", "converged"]]


def merge_clips(runs, refs):
    real = pd.read_csv(REF_DIR / "real_test.csv").set_index("clip_id")
    frames = []
    for run, r in runs.iterrows():
        m = pd.read_csv(RESULTS / run / "metrics.csv")
        m.insert(0, "run", run)
        for col in ["purpose", "arm", "level_min", "subset", "seed"]:
            m[col] = r[col]
        frames.append(m)
    clips = pd.concat(frames, ignore_index=True).rename(columns={"speaker": "target", "level_min": "level"})
    clips["wer_real"] = real.loc[clips["clip_id"], "wer_hubert"].to_numpy()
    clips["wer_whisper_real"] = real.loc[clips["clip_id"], "wer_whisper"].to_numpy()
    clips["excess_wer"] = clips["wer_hubert"] - clips["wer_real"]
    clips["errors"] = clips["wer_hubert"] * clips["n_words"]
    clips["excess_errors"] = clips["excess_wer"] * clips["n_words"]
    clips["errors_whisper"] = clips["wer_whisper"] * clips["n_words"]
    clips["fail"] = (clips["wer_hubert"] > FAIL_WER).astype(float)
    floor = clips["target"].map(refs["sim_floor"])
    ceiling = clips["target"].map(refs["sim_ceiling"])
    clips["sim_norm"] = (clips["sim_wavlm"] - floor) / (ceiling - floor)
    clips["one"] = 1.0
    clips["unit"] = clips["run"] + ":" + clips["target"]
    return clips


# ---------------------------------------------------------------------------------------------
# 3. The bootstrap machinery (used by every later step)
# ---------------------------------------------------------------------------------------------

class Boot:
    """Every metric of every (run, target) cell, on the real sentences and on each bootstrap draw.

    Row 0 of every array uses each sentence once (the point estimate); rows 1..B use the same
    multinomial resample of each target's sentences for every run, so differences are paired.
    """

    def __init__(self, clips):
        rng = np.random.default_rng(RNG_SEED)
        self.order, weights = {}, {}
        for t in TARGETS:
            ids = np.sort(clips.loc[clips["target"] == t, "clip_id"].unique())
            n = len(ids)
            self.order[t] = ids
            weights[t] = np.vstack([np.ones(n), rng.multinomial(n, np.full(n, 1 / n), size=BOOTSTRAP)])
        cells = clips[["run", "arm", "level", "subset", "seed", "target"]].drop_duplicates(ignore_index=True)
        self.cells = cells
        self.index = {(r.arm, r.level, r.subset, r.seed, r.target): i for i, r in enumerate(cells.itertuples())}
        self.num = {m: np.zeros((len(cells), BOOTSTRAP + 1)) for m in METRICS}
        self.den = {m: np.zeros((len(cells), BOOTSTRAP + 1)) for m in METRICS}
        grouped = clips.groupby(["run", "target"])
        for i, r in enumerate(cells.itertuples()):
            g = grouped.get_group((r.run, r.target)).set_index("clip_id").loc[self.order[r.target]]
            w = weights[r.target]
            for m, (num_col, den_col) in SOURCES.items():
                self.num[m][i] = w @ g[num_col].to_numpy()
                self.den[m][i] = w @ g[den_col].to_numpy()

    def has(self, arm, level, subset, seed):
        return (arm, level, subset, seed, TARGETS[0] if arm != "S" else "A") in self.index

    def seed_value(self, metric, arm, level, subset, seed, target):
        """One seed's statistic for an arm: pooled over the three targets when target is 'all'."""
        idx = [self.index[(arm, level, subset, seed, t)] for t in (TARGETS if target == ALL else [target])]
        return self.num[metric][idx].sum(0) / self.den[metric][idx].sum(0)

    def value(self, metric, arm, level, subset="a", target=ALL, seeds=SEEDS):
        """The statistic averaged over seeds, shape (B + 1,)."""
        return np.mean([self.seed_value(metric, arm, level, subset, s, target) for s in seeds], axis=0)

    def curve(self, metric, arm, target=ALL, seeds=SEEDS, subset_10="a"):
        """(4, B + 1): the statistic at 10, 30, 60 and 120 min (10 min from subset_10)."""
        return np.vstack([self.value(metric, arm, lv, subset_10 if lv == 10 else "a", target, seeds) for lv in LEVELS])


def summarize(v):
    """Point estimate and 95% percentile interval of a replicate vector."""
    lo, hi = np.percentile(v[1:], [2.5, 97.5])
    return float(v[0]), float(lo), float(hi)


def sign(metric):
    """+1 if higher is better, -1 if lower is better: multiplying by it turns 'larger' into 'better'."""
    return 1 if METRICS[metric][3] else -1


def slope(curve):
    """Least-squares slope on log2 minutes (change per doubling), for every replicate."""
    xc = X - X.mean()
    return (xc[:, None] * curve).sum(0) / (xc ** 2).sum()


def loss_per_halving(metric, curve):
    """How much worse the metric gets each time the data is halved (positive = worse)."""
    return sign(metric) * slope(curve)


# ---------------------------------------------------------------------------------------------
# Tables built on the bootstrap
# ---------------------------------------------------------------------------------------------

def run_table(boot, runs, refs):
    rows = []
    for run, r in runs.iterrows():
        targets = ["A" if run.startswith("s_a") else "B" if run.startswith("s_b") else "C"] if r["arm"] == "S" else TARGETS + [ALL]
        for t in targets:
            row = {"run": run, "arm": r["arm"], "level": r["level_min"], "subset": r["subset"], "seed": r["seed"],
                   "target": t, "selected_step": r["selected_step"], "dev_wer": r["dev_wer"],
                   "converged_dev": bool(r["converged"])}
            for m in METRICS:
                est, lo, hi = summarize(boot.seed_value(m, r["arm"], r["level_min"], r["subset"], r["seed"], t))
                row[m], row[f"{m}_lo"], row[f"{m}_hi"] = est, lo, hi
            if t != ALL:
                row["learned_nothing"] = bool(row["utmos"] <= refs.loc[t, "untrained_best_utmos"]
                                              and row["sim"] <= refs.loc[t, "untrained_best_sim"])
            rows.append(row)
    df = pd.DataFrame(rows)
    nothing = df[df["target"] != ALL].groupby("run")["learned_nothing"].any()
    df.loc[df["target"] == ALL, "learned_nothing"] = df.loc[df["target"] == ALL, "run"].map(nothing)
    df["learned_nothing"] = df["learned_nothing"].astype(bool)
    df["non_converged"] = ~df["converged_dev"] | df["learned_nothing"]
    return df


def condition_table(boot, run_tab):
    rows = []
    for arm in ARMS:
        for level in LEVELS:
            for subset in (["a", "b"] if level == 10 else ["a"]):
                for t in TARGETS + [ALL]:
                    flagged = run_tab.query("arm == @arm and level == @level and subset == @subset")
                    flagged = flagged[flagged["target"].isin(TARGETS if t == ALL else [t])]
                    for m in METRICS:
                        est, lo, hi = summarize(boot.value(m, arm, level, subset, t))
                        s1, s2 = (float(boot.seed_value(m, arm, level, subset, s, t)[0]) for s in SEEDS)
                        rows.append({"arm": arm, "level": level, "subset": subset, "target": t, "metric": m,
                                     "estimate": est, "lo": lo, "hi": hi, "seed1": s1, "seed2": s2,
                                     "seed_range": abs(s1 - s2), "non_converged_runs": int(flagged["non_converged"].sum())})
    return pd.DataFrame(rows)


def slope_table(boot):
    rows = []
    for arm in ARMS:
        for t in [ALL] + TARGETS:
            for m in METRICS:
                est, lo, hi = summarize(loss_per_halving(m, boot.curve(m, arm, t)))
                per_seed = [float(loss_per_halving(m, boot.curve(m, arm, t, seeds=(s,)))[0]) for s in SEEDS]
                subset_b = float(loss_per_halving(m, boot.curve(m, arm, t, subset_10="b"))[0])
                rows.append({"arm": arm, "target": t, "metric": m, "loss_per_halving": est, "lo": lo, "hi": hi,
                             "seed1": per_seed[0], "seed2": per_seed[1], "with_subset_b": subset_b})
    return pd.DataFrame(rows)


def gap_table(boot):
    """Advantage of one arm over another (positive = the first arm is better), at every level."""
    rows = []
    pairs = [("G3", "S"), ("G+", "S"), ("G+", "G3")]
    for better, worse in pairs:
        for t in [ALL] + TARGETS:
            for m in METRICS:
                adv = {lv: sign(m) * (boot.value(m, better, lv, "a", t) - boot.value(m, worse, lv, "a", t)) for lv in LEVELS}
                adv_b = sign(m) * (boot.value(m, better, 10, "b", t) - boot.value(m, worse, 10, "b", t))
                growth = adv[10] - adv[120]
                for key, v in [*((str(lv), adv[lv]) for lv in LEVELS), ("10b", adv_b), ("growth_10_vs_120", growth),
                               ("per_halving", sign(m) * (slope(boot.curve(m, worse, t)) - slope(boot.curve(m, better, t))))]:
                    est, lo, hi = summarize(v)
                    rows.append({"arm": better, "versus": worse, "target": t, "metric": m, "at": key,
                                 "advantage": est, "lo": lo, "hi": hi})
    return pd.DataFrame(rows)


def minutes_needed(curve, bar, higher):
    """Fewest minutes at which a curve first reaches a bar, going up from 10 min.

    Linear interpolation on log2 minutes between the last level below the bar and the first level at
    or above it. 10 means 'already at 10 min' (censored: the true value may be lower); inf means the
    bar is not reached even at 120 min. 'First reaches' rather than 'stays above' because some curves
    (G+ on SIM) are not monotone, and a dip at 120 min should not erase a bar met at 10 min.
    """
    ok = curve >= bar if higher else curve <= bar
    first = np.where(ok.any(axis=0), ok.argmax(axis=0), -1)
    out = np.full(curve.shape[1], np.inf)
    out[first == 0] = LEVELS[0]
    mid = first > 0
    cols = np.nonzero(mid)[0]
    k = first[mid]
    y0, y1 = curve[k - 1, cols], curve[k, cols]
    out[mid] = 2 ** (X[k - 1] + (bar - y0) / (y1 - y0) * (X[k] - X[k - 1]))
    return out


def efficiency_table(boot):
    rows = []
    for m, bars in BARS.items():
        for bar in bars:
            for t in [ALL] + TARGETS:
                need = {arm: minutes_needed(boot.curve(m, arm, t), bar, METRICS[m][3]) for arm in ARMS}
                row = {"metric": m, "bar": bar, "target": t}
                for arm in ARMS:
                    v = need[arm]
                    row[f"{arm}_min"] = v[0]
                    row[f"{arm}_lo"] = np.percentile(v[1:], 2.5, method="lower")
                    row[f"{arm}_hi"] = np.percentile(v[1:], 97.5, method="higher")
                for g in GENERIC:
                    with np.errstate(invalid="ignore", divide="ignore"):
                        ratio = need["S"] / need[g]
                    row[f"ratio_S_{g}"] = ratio[0]
                    finite = ratio[1:][~np.isnan(ratio[1:])]
                    row[f"ratio_S_{g}_lo"] = np.percentile(finite, 2.5, method="lower") if len(finite) else np.nan
                    row[f"ratio_S_{g}_hi"] = np.percentile(finite, 97.5, method="higher") if len(finite) else np.nan
                rows.append(row)
    return pd.DataFrame(rows)


def breakdown_table(run_tab):
    """Every run's test WER by arm, target and level, and each arm's breakdown point per target."""
    per_target = run_tab[run_tab["target"] != ALL]
    rows, points = [], []
    for arm in ARMS:
        for t in TARGETS:
            g = per_target.query("arm == @arm and target == @t")
            broken_levels = []
            for level in LEVELS:
                at = g[g["level"] == level]
                broken = at[at["wer"] > FAIL_WER]
                if len(broken):
                    broken_levels.append(level)
                rows.append({"arm": arm, "target": t, "level": level, "runs": len(at), "broken_runs": len(broken),
                             "wer_runs": "; ".join(f"seed {r.seed}{'' if r.subset == 'a' else ' (subset b)'}: {100 * r.wer:.1f}%"
                                                   for r in at.sort_values(["subset", "seed"]).itertuples()),
                             "max_wer": at["wer"].max(), "max_fail_rate": at["fail_rate"].max()})
            # The smallest level from which every run, at that level and above, stays under 50% WER
            # (0 = even 120 min breaks down).
            safe_from = next((lv for lv in LEVELS if all(b < lv for b in broken_levels)), 0)
            points.append({"arm": arm, "target": t, "breakdown_below": safe_from,
                           "broken_levels": ", ".join(map(str, broken_levels)) or "none"})
    return pd.DataFrame(rows), pd.DataFrame(points)


# ---------------------------------------------------------------------------------------------
# 2. The mixed model
# ---------------------------------------------------------------------------------------------

FITS = {
    "planned": ("Planned model: (1 | speaker) + (1 | sentence), main grid", False, "main", False),
    "seed": ("+ a random shift per trained model and target (seed-to-seed variation)", True, "main", False),
    "subset": ("as above, with the second 10-min subset added", True, "all", False),
    "converged": ("as above, main grid without the non-converged runs", True, "main", True),
}


def fit_mixed(clips, run_tab, metric, fit_key):
    _, with_unit, runs_from, drop_failed = FITS[fit_key]
    d = clips if runs_from == "all" else clips[clips["purpose"] == "main"]
    if drop_failed:
        bad = set(run_tab.loc[run_tab["non_converged"], "run"])
        d = d[~d["run"].isin(bad)]
    d = d.assign(y=d[metric] * MODEL_METRICS[metric], l2c=np.log2(d["level"]) - X.mean())
    vc = {"speaker": "0 + C(target)", "sentence": "0 + C(clip_id)"}
    if with_unit:
        vc["model"] = "0 + C(unit)"
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model = smf.mixedlm("y ~ C(arm, Treatment('S')) * l2c", d, groups=np.ones(len(d)), re_formula="0", vc_formula=vc)
        # statsmodels' default (lbfgs) stalls on the planned WER fit; BFGS, Powell and Nelder-Mead all
        # converge there to the same estimates. A list is tried in order until one converges.
        fit = model.fit(reml=True, method=["bfgs", "lbfgs", "powell"])
    notes = sorted({str(w.message).split(".")[0] for w in caught if "Hessian" in str(w.message) or "converge" in str(w.message).lower()})
    if not fit.converged:
        notes.append("did not converge")
    k = MODEL_METRICS[metric]
    fe = fit.fe_params / k
    cov = fit.cov_params().loc[fe.index, fe.index] / k ** 2
    s = sign(metric)

    def lin(weights):
        w = pd.Series(weights).reindex(fe.index, fill_value=0.0)
        return float(w @ fe), float(np.sqrt(w @ cov @ w))

    inter = {g: f"C(arm, Treatment('S'))[T.{g}]:l2c" for g in GENERIC}
    rows = []
    # Loss per halving for each arm, and the H1 and H2 contrasts, all as "positive = supports".
    contrasts = {
        "loss per halving: S": {"l2c": s},
        "loss per halving: G3": {"l2c": s, inter["G3"]: s},
        "loss per halving: G+": {"l2c": s, inter["G+"]: s},
        "H1: S minus G3": {inter["G3"]: -s},
        "H1: S minus G+": {inter["G+"]: -s},
        "H2: G3 minus G+": {inter["G3"]: s, inter["G+"]: -s},
    }
    for name, w in contrasts.items():
        est, se = lin(w)
        z = est / se
        rows.append({"metric": metric, "fit": fit_key, "term": name, "estimate": est, "se": se,
                     "lo": est - 1.96 * se, "hi": est + 1.96 * se, "p": float(2 * stats.norm.sf(abs(z))),
                     "clips": len(d), "runs": d["run"].nunique(), "notes": "; ".join(notes)})
    vcomp = dict(zip(fit.model.exog_vc.names, fit.vcomp))
    for name, v in vcomp.items():
        rows.append({"metric": metric, "fit": fit_key, "term": f"variance: {name}", "estimate": v / k ** 2,
                     "clips": len(d), "runs": d["run"].nunique(), "notes": "; ".join(notes)})
    rows.append({"metric": metric, "fit": fit_key, "term": "variance: residual", "estimate": fit.scale / k ** 2,
                 "clips": len(d), "runs": d["run"].nunique(), "notes": "; ".join(notes)})
    return rows


# ---------------------------------------------------------------------------------------------
# 5. Figures
# ---------------------------------------------------------------------------------------------

def right_y_axis(ax):
    """Put the y-axis (ticks, labels, spine) on the right-hand side of the panel."""
    ax.yaxis.tick_right()
    ax.yaxis.set_label_position("right")
    ax.spines["right"].set_visible(True)
    ax.spines["left"].set_visible(False)


def minutes_axis(ax, smallest=8.0):
    """Log2 minutes from 120 on the left to 10 on the right (less data further right), y-axis on the right."""
    ax.set_xscale("log", base=2)
    ax.xaxis.set_major_locator(FixedLocator(LEVELS))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.set_xlim(150, smallest)
    ax.set_xlabel("minutes of training data per target")
    ax.tick_params(labelbottom=True)
    right_y_axis(ax)


def wer_axis(ax):
    ax.set_yscale("log")
    ticks = [0.5, 1, 2, 5, 10, 20, 50, 100]
    ax.yaxis.set_major_locator(FixedLocator(ticks))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.set_ylim(0.3, 140)


def dodge(level, arm, extra=0.0):
    return level * 2 ** (DODGE[arm] + extra)


ROWS_FIG1 = [("wer", "test WER, HuBERT (%, log scale)"), ("sim", "test SIM, WavLM"), ("utmos", "test UTMOS")]


def reference_lines(ax, metric, refs, t):
    scale = METRICS[metric][2]
    if metric == "wer":
        ax.axhline(refs.loc[t, "real_wer"] * scale, color=REF, lw=1, ls=LS_REAL, zorder=1)
        ax.axhline(refs.loc[t, "untrained_wer"] * scale, color=REF, lw=1, ls=LS_UNTRAINED, zorder=1)
        ax.axhline(FAIL_WER * scale, color=AXIS, lw=0.8, zorder=1)
        ax.annotate("50%: unintelligible", (145, FAIL_WER * scale), xytext=(0, 3), textcoords="offset points",
                    fontsize=7, color=TEXT_2, va="bottom", ha="left")
    elif metric == "sim":
        ax.axhline(refs.loc[t, "sim_ceiling"], color=REF, lw=1, ls=LS_REAL, zorder=1)
        ax.axhline(refs.loc[t, "sim_untrained_mean"], color=REF, lw=1, ls=LS_UNTRAINED, zorder=1)
        ax.axhline(refs.loc[t, "sim_other_speakers"], color=REF, lw=1, ls=LS_OTHER, zorder=1)
    elif metric == "utmos":
        ax.axhline(refs.loc[t, "real_utmos"], color=REF, lw=1, ls=LS_REAL, zorder=1)
        ax.axhline(refs.loc[t, "untrained_utmos"], color=REF, lw=1, ls=LS_UNTRAINED, zorder=1)


def plot_metric_vs_minutes(boot, run_tab, refs):
    fig, axes = plt.subplots(3, 3, figsize=(10.5, 9.6))
    for j, t in enumerate(TARGETS):
        for i, (m, ylabel) in enumerate(ROWS_FIG1):
            ax = axes[i, j]
            scale = METRICS[m][2]
            reference_lines(ax, m, refs, t)
            for arm in ARMS:
                c, mk = COLORS[arm], MARKERS[arm]
                runs_here = run_tab.query("arm == @arm and target == @t")
                # each seed (and each subset-b seed) as a small mark
                for r in runs_here.itertuples():
                    x = dodge(r.level, arm, -0.22 if r.subset == "b" else 0.0)
                    hollow = r.subset == "b"
                    ax.plot(x, getattr(r, m) * scale, mk, ms=3.8, mfc=SURFACE if hollow else c, mec=c, mew=0.9,
                            alpha=0.9 if hollow else 0.45, zorder=2)
                    if r.non_converged:
                        ax.plot(x, getattr(r, m) * scale, "x", ms=7, mec=TEXT, mew=1.3, zorder=6)
                est = np.array([summarize(boot.value(m, arm, lv, "a", t)) for lv in LEVELS]) * scale
                xs = [dodge(lv, arm) for lv in LEVELS]
                ax.plot(xs, est[:, 0], color=c, lw=2, zorder=3)
                ax.errorbar(xs, est[:, 0], yerr=[est[:, 0] - est[:, 1], est[:, 2] - est[:, 0]], fmt=mk, ms=6.5,
                            color=c, mfc=c, mec=SURFACE, mew=1.2, elinewidth=1.4, capsize=0, zorder=4)
            minutes_axis(ax, smallest=6.4)
            ax.set_ylabel(ylabel)
            if m == "wer":
                wer_axis(ax)
            elif m == "sim":
                ax.set_ylim(-0.02, 0.8)
            else:
                ax.set_ylim(1.0, 4.5)
            if i == 0:
                ax.set_title(f"Target {t}")
    handles = [plt.Line2D([], [], color=COLORS[a], lw=2, marker=MARKERS[a], ms=6.5, mec=SURFACE, label=f"{a} (mean of 2 seeds, 95% CI)")
               for a in ARMS]
    handles += [plt.Line2D([], [], ls="none", marker="o", ms=3.8, color=TEXT_2, alpha=0.5, label="one seed"),
                plt.Line2D([], [], ls="none", marker="o", ms=3.8, mfc=SURFACE, mec=TEXT_2, label="one seed, second 10-min subset"),
                plt.Line2D([], [], ls="none", marker="x", ms=7, mec=TEXT, mew=1.3, label="non-converged run"),
                plt.Line2D([], [], color=REF, lw=1, ls=LS_REAL, label="real recordings (ceiling)"),
                plt.Line2D([], [], color=REF, lw=1, ls=LS_UNTRAINED, label="untrained model (floor)"),
                plt.Line2D([], [], color=REF, lw=1, ls=LS_OTHER, label="other speakers (SIM floor)")]
    fig.legend(handles=handles, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.91))
    fig.savefig(FIG_DIR / "metric_vs_minutes.png", dpi=200)
    plt.close(fig)


ROWS_GAP = [("excess_wer", "WER advantage (points)"), ("sim_norm", "normalized SIM advantage"), ("utmos", "UTMOS advantage")]


def plot_gaps(gaps):
    fig, axes = plt.subplots(3, 4, figsize=(11.5, 8.4))
    for j, t in enumerate([ALL] + TARGETS):
        for i, (m, ylabel) in enumerate(ROWS_GAP):
            ax = axes[i, j]
            scale = METRICS[m][2]
            ax.axhline(0, color=AXIS, lw=1, zorder=1)
            for g in GENERIC:
                sub = gaps.query("arm == @g and versus == 'S' and target == @t and metric == @m")
                sub = sub.set_index("at").loc[[str(lv) for lv in LEVELS]]
                xs = [dodge(lv, g) for lv in LEVELS]
                y = sub["advantage"].to_numpy() * scale
                ax.fill_between(xs, sub["lo"] * scale, sub["hi"] * scale, color=COLORS[g], alpha=0.12, lw=0, zorder=2)
                ax.plot(xs, y, color=COLORS[g], lw=2, marker=MARKERS[g], ms=6.5, mec=SURFACE, mew=1.2, zorder=3)
            minutes_axis(ax)
            ax.set_ylabel(f"{ylabel}\n← S better · generic better →" if j == len(TARGETS) else ylabel)
            if i == 0:
                ax.set_title("All targets pooled" if t == ALL else f"Target {t}")
    handles = [plt.Line2D([], [], color=COLORS[g], lw=2, marker=MARKERS[g], ms=6.5, mec=SURFACE, label=f"{g} minus S")
               for g in GENERIC]
    handles += [plt.Rectangle((0, 0), 1, 1, color=TEXT_2, alpha=0.15, lw=0, label="95% CI over sentences (paired)")]
    fig.legend(handles=handles, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.0))
    fig.text(0.5, 0.945, "Positive = the generic arm is better than the specialized models at that level "
             "(lower WER, higher SIM or UTMOS).", ha="center", fontsize=8.5, color=TEXT_2)
    fig.tight_layout(rect=(0, 0, 1, 0.935))
    fig.savefig(FIG_DIR / "gap.png", dpi=200)
    plt.close(fig)


def plot_slopes(slopes):
    panels = [("excess_wer", "WER: points lost per halving"), ("sim_norm", "normalized SIM lost per halving"),
              ("utmos", "UTMOS lost per halving")]
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 5.0), sharey=True)
    labels, ypos = [], []
    y = 0
    for t in [ALL] + TARGETS:
        for arm in ARMS:
            labels.append(f"{'pooled' if t == ALL else t} · {arm}")
            ypos.append(y)
            y -= 1
        y -= 0.6
    for ax, (m, title) in zip(axes, panels):
        scale = METRICS[m][2]
        ax.axvline(0, color=AXIS, lw=1, zorder=1)
        k = 0
        for t in [ALL] + TARGETS:
            for arm in ARMS:
                r = slopes.query("arm == @arm and target == @t and metric == @m").iloc[0]
                ax.errorbar(r.loss_per_halving * scale, ypos[k], xerr=[[(r.loss_per_halving - r.lo) * scale], [(r.hi - r.loss_per_halving) * scale]],
                            fmt=MARKERS[arm], ms=6.5, color=COLORS[arm], mec=SURFACE, mew=1.2, elinewidth=1.4, capsize=0, zorder=3)
                k += 1
        if m == "excess_wer":
            ax.set_xscale("symlog", linthresh=1, linscale=1.2)
            ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
            title += "\n(linear within ±1, log beyond)"
        ax.set_title(title)
        ax.grid(axis="y", visible=False)
        ax.set_xlabel("← gets better · gets worse →  per halving of data")
    axes[0].set_yticks(ypos, labels)
    handles = [plt.Line2D([], [], ls="none", marker=MARKERS[a], ms=6.5, color=COLORS[a], mec=SURFACE, label=a) for a in ARMS]
    handles += [plt.Line2D([], [], color=TEXT_2, lw=1.4, label="95% CI over sentences")]
    fig.legend(handles=handles, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(FIG_DIR / "slopes.png", dpi=200)
    plt.close(fig)


def plot_spread_10(run_tab, refs):
    fig, axes = plt.subplots(3, 3, figsize=(10.5, 8.6))
    offsets = {("a", 1): -0.24, ("a", 2): -0.08, ("b", 1): 0.08, ("b", 2): 0.24}
    for j, t in enumerate(TARGETS):
        for i, (m, ylabel) in enumerate(ROWS_FIG1):
            ax = axes[i, j]
            scale = METRICS[m][2]
            for k, arm in enumerate(ARMS):
                runs_here = run_tab.query("arm == @arm and target == @t and level == 10")
                for r in runs_here.itertuples():
                    x = k + offsets[(r.subset, r.seed)]
                    v, lo, hi = (getattr(r, c) * scale for c in (m, f"{m}_lo", f"{m}_hi"))
                    hollow = r.subset == "b"
                    ax.errorbar(x, v, yerr=[[v - lo], [hi - v]], fmt=MARKERS[arm], ms=6, color=COLORS[arm],
                                mfc=SURFACE if hollow else COLORS[arm], mec=COLORS[arm], mew=1.2, elinewidth=1.3, capsize=0, zorder=3)
                    if r.non_converged:
                        ax.plot(x, v, "x", ms=8, mec=TEXT, mew=1.3, zorder=5)
            if m == "wer":
                ax.axhline(refs.loc[t, "real_wer"] * scale, color=REF, lw=1, ls=LS_REAL, zorder=1)
                ax.axhline(FAIL_WER * scale, color=AXIS, lw=0.8, zorder=1)
                wer_axis(ax)
            elif m == "sim":
                ax.axhline(refs.loc[t, "sim_ceiling"], color=REF, lw=1, ls=LS_REAL, zorder=1)
            else:
                ax.axhline(refs.loc[t, "real_utmos"], color=REF, lw=1, ls=LS_REAL, zorder=1)
            ax.set_xticks(range(len(ARMS)), ARMS)
            ax.set_xlim(-0.6, len(ARMS) - 0.4)
            ax.grid(axis="x", visible=False)
            ax.set_ylabel(ylabel)
            if i == 0:
                ax.set_title(f"Target {t}: every 10-minute run")
    handles = [plt.Line2D([], [], ls="none", marker="o", ms=6, color=TEXT_2, label="subset a: seed 1, seed 2"),
               plt.Line2D([], [], ls="none", marker="o", ms=6, mfc=SURFACE, mec=TEXT_2, label="subset b: seed 1, seed 2"),
               plt.Line2D([], [], ls="none", marker="x", ms=8, mec=TEXT, mew=1.3, label="non-converged run"),
               plt.Line2D([], [], color=REF, lw=1, ls=LS_REAL, label="real recordings"),
               plt.Line2D([], [], color=TEXT_2, lw=1.3, label="95% CI over sentences")]
    fig.legend(handles=handles, loc="upper center", ncol=5, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(FIG_DIR / "spread_10min.png", dpi=200)
    plt.close(fig)


# ---------------------------------------------------------------------------------------------
# Formatting
# ---------------------------------------------------------------------------------------------

def fmt(metric, v, signed=False):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "–"
    _, unit, scale, _ = METRICS[metric]
    d = DIGITS.get(metric, 2)
    s = f"{v * scale:+.{d}f}" if signed else f"{v * scale:.{d}f}"
    return s + ("%" if unit == "%" and not signed else "")


def fmt_ci(metric, est, lo, hi, signed=False):
    return f"{fmt(metric, est, signed)} [{fmt(metric, lo, signed)}, {fmt(metric, hi, signed)}]"


def fmt_min(v):
    if np.isinf(v):
        return ">120"
    if v <= LEVELS[0] + 1e-9:
        return "≤10"
    return f"{v:.0f}"


def fmt_ratio(s_min, g_min):
    """S's minutes over the generic arm's, with the censoring spelled out."""
    if np.isinf(s_min) and np.isinf(g_min):
        return "neither reaches it"
    if np.isinf(g_min):
        return "only S reaches it"
    if np.isinf(s_min):
        return "only the generic arm reaches it"
    r = s_min / g_min
    g_low, s_low = g_min <= LEVELS[0] + 1e-9, s_min <= LEVELS[0] + 1e-9
    if g_low and s_low:
        return "both ≤10 min"
    return ("≥" if g_low else "≤" if s_low else "") + f"{r:.1f}×"


def join_and(items):
    items = list(items)
    return ", ".join(items[:-1]) + " and " + items[-1] if len(items) > 1 else "".join(items)


def first_upper(s):
    return s[:1].upper() + s[1:]


def fmt_p(p):
    return "p < 0.001" if p < 0.001 else f"p = {p:.2g}"


def bar_label(metric, bar):
    if metric == "excess_wer":
        return f"excess WER ≤ {100 * bar:g} point{'' if abs(100 * bar - 1) < 1e-9 else 's'}"
    return f"normalized SIM ≥ {bar:g}"


def unit_word(metric):
    return {"pp": " points", "%": " points"}.get(METRICS[metric][1], "")


def selection_table(runs):
    """What choosing the checkpoint by dev WER cost in dev SIM (pooled over a run's targets)."""
    rows = []
    for run, r in runs.iterrows():
        s = pd.read_csv(RESULTS / run / "selection.csv")
        sel = s[s["selected"]].iloc[0]
        rows.append({"run": run, "arm": r["arm"], "level": r["level_min"], "subset": r["subset"], "seed": r["seed"],
                     "selected_step": int(sel["step"]), "dev_sim_selected": sel["dev_sim_wavlm"],
                     "dev_sim_best": s["dev_sim_wavlm"].max(), "dev_sim_final": s["dev_sim_wavlm"].iloc[-1]})
    df = pd.DataFrame(rows)
    df["dev_sim_left"] = df["dev_sim_best"] - df["dev_sim_selected"]
    return df


def md_table(header, rows):
    return ["| " + " | ".join(header) + " |", "|" + "---|" * len(header), *["| " + " | ".join(map(str, r)) + " |" for r in rows]]


# ---------------------------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------------------------

def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    refs = load_references()
    runs = load_runs()
    clips = merge_clips(runs, refs)
    boot = Boot(clips)

    # Checks: if any fails, the inputs are incomplete or the pooling disagrees with Phase 6.
    checks = []
    summary = pd.read_csv(RESULTS / "summary.csv")
    expected_clips = {run: (100 if r["arm"] == "S" else 300) for run, r in runs.iterrows()}
    counts = clips.groupby("run").size()
    checks.append(("all 50 Phase 6 runs are present (40 main, 10 second subset)", len(runs) == EXPECTED_RUNS
                   and (runs["purpose"] == "main").sum() == 40, f"{len(runs)} runs, {(runs['purpose'] == 'main').sum()} main"))
    checks.append(("every run scored all its test sentences (100 per target)",
                   all(counts.get(r, 0) == n for r, n in expected_clips.items()), f"{len(clips):,} clips"))
    checks.append(("every clip has a real recording of the same sentence and no metric is missing",
                   bool(clips[["wer_real", "sim_wavlm", "utmos", "wer_hubert"]].notna().all().all()), ""))
    s = summary[summary["run_name"].isin(runs.index) & (summary["speaker"] != ALL)].set_index(["run_name", "speaker"])
    run_tab = run_table(boot, runs, refs)
    mine = run_tab[run_tab["target"] != ALL].set_index(["run", "target"])
    worst = max(abs(mine.loc[k, "wer"] - s.loc[k, "wer_hubert"]) for k in s.index)
    worst_sim = max(abs(mine.loc[k, "sim"] - s.loc[k, "sim_wavlm"]) for k in s.index)
    checks.append(("pooled WER and mean SIM per run match results/summary.csv", worst < 1e-5 and worst_sim < 1e-5,
                   f"largest difference {worst:.1e} (WER), {worst_sim:.1e} (SIM)"))

    # Texts, transcripts and audio paths stay in results/<run>/metrics.csv; this file keeps the numbers.
    clips.drop(columns=["one", "unit", "text", "text_norm", "hyp_hubert", "hyp_whisper", "wav"]).to_csv(
        FIG_DIR / "clips.csv", index=False, float_format="%.6g")
    run_tab.to_csv(FIG_DIR / "runs.csv", index=False, float_format="%.6g")
    cond = condition_table(boot, run_tab)
    cond.to_csv(FIG_DIR / "conditions.csv", index=False, float_format="%.6g")
    slopes = slope_table(boot)
    slopes.to_csv(FIG_DIR / "slopes.csv", index=False, float_format="%.6g")
    gaps = gap_table(boot)
    gaps.to_csv(FIG_DIR / "gaps.csv", index=False, float_format="%.6g")
    eff = efficiency_table(boot)
    eff.to_csv(FIG_DIR / "efficiency.csv", index=False, float_format="%.6g")
    breakdown, points = breakdown_table(run_tab)
    breakdown.to_csv(FIG_DIR / "breakdown.csv", index=False, float_format="%.6g")
    sel = selection_table(runs)
    sel.to_csv(FIG_DIR / "selection.csv", index=False, float_format="%.6g")

    mixed = pd.DataFrame([row for m in MODEL_METRICS for f in FITS for row in fit_mixed(clips, run_tab, m, f)])
    mixed.to_csv(FIG_DIR / "mixed_models.csv", index=False, float_format="%.6g")
    checks.append(("every mixed model was fitted", mixed.query("term.str.startswith('H1')", engine="python")["se"].notna().all(),
                   f"{len(MODEL_METRICS) * len(FITS)} fits"))

    plot_metric_vs_minutes(boot, run_tab, refs)
    plot_gaps(gaps)
    plot_slopes(slopes)
    plot_spread_10(run_tab, refs)

    lines = build_report(refs, runs, run_tab, cond, slopes, gaps, eff, breakdown, points, mixed, sel, checks, boot)
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    ok = all(c[1] for c in checks)
    print(f"{sum(c[1] for c in checks)} of {len(checks)} checks passed; wrote {REPORT.relative_to(ROOT)} and {FIG_DIR.relative_to(ROOT)}/")
    for name, passed, ev in checks:
        print(f"  {'PASS' if passed else 'FAIL'}  {name}  {ev}")
    return 0 if ok else 1


# ---------------------------------------------------------------------------------------------
# The report
# ---------------------------------------------------------------------------------------------

def get(df, **kw):
    q = df
    for k, v in kw.items():
        q = q[q[k] == v]
    if len(q) != 1:
        raise KeyError(f"{kw}: {len(q)} rows")
    return q.iloc[0]


def h1_verdict(mixed, metric, arm):
    """Planned model first; the seed-aware fit and the fit without non-converged runs qualify it."""
    p, r, c = (get(mixed, metric=metric, fit=f, term=f"H1: S minus {arm}") for f in ("planned", "seed", "converged"))
    if p.lo > 0 and r.lo > 0:
        v = "supported" if c.lo > 0 else "supported, but only with the two collapsed S-C runs counted"
    elif p.lo > 0:
        v = "supported by the planned model, but not once seed-to-seed variation is modelled"
    elif p.hi < 0:
        v = "contradicted (the generic arm degrades faster)"
    else:
        v = "not supported (the interval includes zero)"
    return v, p, r, c


def build_report(refs, runs, run_tab, cond, slopes, gaps, eff, breakdown, points, mixed, sel, checks, boot):
    L = []
    n_main = (runs["purpose"] == "main").sum()
    nonconv = run_tab[(run_tab["non_converged"]) & ((run_tab["target"] != ALL) | (run_tab["arm"] != "S"))]
    nonconv = nonconv[nonconv["target"] != ALL] if len(nonconv) else nonconv

    def gap(arm, versus, t, m, at):
        return get(gaps, arm=arm, versus=versus, target=t, metric=m, at=at)

    def c(arm, level, t, m, subset="a"):
        return get(cond, arm=arm, level=level, subset=subset, target=t, metric=m)

    # ---- verdicts -------------------------------------------------------------------------
    h1 = {(m, g): h1_verdict(mixed, m, g) for m in PRIMARY for g in GENERIC}
    h1_strong = all(v[0] == "supported" for v in h1.values())
    h1_any = all(v[0].startswith("supported") and "planned model" not in v[0] for v in h1.values())
    h1_lines = []
    for (m, g), (verdict, p, r, cc) in h1.items():
        h1_lines.append(
            f"  - {METRICS[m][0]}, S against {g}: S loses {fmt(m, p.estimate)}{unit_word(m)} more per halving "
            f"[95% CI {fmt(m, p.lo)}, {fmt(m, p.hi)}], {fmt_p(p.p)}. With seed-to-seed variation modelled "
            f"[{fmt(m, r.lo)}, {fmt(m, r.hi)}]; without the two non-converged runs {fmt(m, cc.estimate)} "
            f"[{fmt(m, cc.lo)}, {fmt(m, cc.hi)}]. **{first_upper(verdict)}.**")

    def sl(arm, t, m):
        return fmt(m, get(slopes, arm=arm, target=t, metric=m).loss_per_halving, True)

    g120 = gap("G+", "S", ALL, "sim_norm", "120")
    g10 = {t: gap("G+", "S", t, "sim_norm", "10") for t in [ALL] + TARGETS}
    g3_10 = {t: gap("G3", "S", t, "sim_norm", "10") for t in TARGETS}
    h1_reading = [
        "  What this means in practice:",
        "",
        "  - **WER**: the specialized models lose intelligibility faster on every target, not only on C. Loss",
        "    per halving, S against G3 against G+, in points of WER: "
        + "; ".join(f"{t} {sl('S', t, 'excess_wer')}, {sl('G3', t, 'excess_wer')}, {sl('G+', t, 'excess_wer')}" for t in TARGETS)
        + ". The size of the pooled effect comes from target C, where S collapses at 10 min.",
        "  - **SIM**: \"the generic advantage grows\" means S's lead shrinks. At 30–120 min S is *more* similar to",
        f"    its speaker than either generic arm (G+ minus S at 120 min: {fmt_ci('sim_norm', g120.advantage, g120.lo, g120.hi, True)}).",
        f"    At 10 min the generic arms pull ahead when pooled ({fmt('sim_norm', g10[ALL].advantage, True)} for G+), mostly because S-C",
        f"    collapses (C: {fmt('sim_norm', g10['C'].advantage, True)}); on A and B, G3 is still slightly less similar than S at 10 min "
        f"({fmt('sim_norm', g3_10['A'].advantage, True)}, {fmt('sim_norm', g3_10['B'].advantage, True)}).",
        "  - **UTMOS** (naturalness, not part of H1's wording) agrees: S loses "
        f"{fmt('utmos', get(mixed, metric='utmos', fit='seed', term='H1: S minus G+').estimate)} more UTMOS per halving than G+ "
        f"[{fmt('utmos', get(mixed, metric='utmos', fit='seed', term='H1: S minus G+').lo)}, "
        f"{fmt('utmos', get(mixed, metric='utmos', fit='seed', term='H1: S minus G+').hi)}] with seed variation modelled.",
    ]

    # H2: G+ against G3 at 10 (both subsets) and 30 min, and whether the advantage shrinks by 120 min.
    h2_lines, h2_parts = [], {}
    for m in PRIMARY + ["utmos"]:
        a10, a10b, a30, a120 = (gap("G+", "G3", ALL, m, at) for at in ("10", "10b", "30", "120"))
        shrink = gap("G+", "G3", ALL, m, "growth_10_vs_120")
        slope_h2 = get(mixed, metric=m, fit="seed", term="H2: G3 minus G+")
        if a120.hi < 0:
            end = "reverses: G3 is better at 120 min"
        elif a120.lo > 0:
            end = "stays: G+ is still better at 120 min"
        else:
            end = "closes: no difference at 120 min"
        h2_parts[m] = {"beats10": a10.lo > 0, "beats10b": a10b.lo > 0, "beats30": a30.lo > 0, "shrinks": shrink.lo > 0}
        tag = "" if m in PRIMARY else " (secondary)"
        h2_lines.append(
            f"  - {METRICS[m][0]}{tag}: G+ minus G3 is {fmt_ci(m, a10.advantage, a10.lo, a10.hi, True)} at 10 min "
            f"(second subset {fmt_ci(m, a10b.advantage, a10b.lo, a10b.hi, True)}), {fmt_ci(m, a30.advantage, a30.lo, a30.hi, True)} at 30 min "
            f"and {fmt_ci(m, a120.advantage, a120.lo, a120.hi, True)} at 120 min{', in points of WER' if m == 'excess_wer' else ''}. "
            f"It shrinks by {fmt_ci(m, shrink.advantage, shrink.lo, shrink.hi, True)} from 10 to 120 min and the gap {end}. "
            f"Slope test with seed variation modelled: G3 loses {fmt(m, slope_h2.estimate, True)} more per halving "
            f"[{fmt(m, slope_h2.lo, True)}, {fmt(m, slope_h2.hi, True)}], {fmt_p(slope_h2.p)}.")
    prim = [h2_parts[m] for m in PRIMARY]
    if all(p["beats10"] and p["beats10b"] and p["beats30"] and p["shrinks"] for p in prim):
        h2_verdict = "Supported"
    elif any(p["beats10"] for p in prim):
        h2_verdict = "Partly supported"
    else:
        h2_verdict = "Not supported"
    every = PRIMARY + ["utmos"]
    robust10 = [METRICS[m][0] for m in every if h2_parts[m]["beats10"] and h2_parts[m]["beats10b"]]
    flips10 = [METRICS[m][0] for m in every if h2_parts[m]["beats10"] and not h2_parts[m]["beats10b"]]
    at30 = [METRICS[m][0] for m in every if h2_parts[m]["beats30"]]
    g3_ahead = [METRICS[m][0] for m in every if gap("G+", "G3", ALL, m, "120").hi < 0]
    h2_reading = [
        "  What this means in practice: at 10 min G+ beats G3 on both 10-minute subsets in "
        + (join_and(robust10) or "no metric") + "."
        + (f" On {join_and(flips10)} it wins on the first subset but loses on the second, so that advantage is not robust."
           if flips10 else "")
        + f" At 30 min G+ is ahead only in {join_and(at30) or 'no metric'}."
        + (f" By 120 min the two do not just converge: G3 is ahead in {join_and(g3_ahead)}." if g3_ahead
           else " By 120 min the two have converged."),
    ]

    # H3: breakdown points of S.
    s_points = points[points["arm"] == "S"].set_index("target")
    in_range = [t for t in TARGETS if s_points.loc[t, "breakdown_below"] == 30 and "10" in s_points.loc[t, "broken_levels"].split(", ")]
    h3_lines = []
    for t in TARGETS:
        b10 = breakdown[(breakdown["arm"] == "S") & (breakdown["target"] == t) & (breakdown["level"] == 10)].iloc[0]
        worst = run_tab[(run_tab["arm"] == "S") & (run_tab["target"] == t) & (run_tab["level"] == 10)].sort_values("wer").iloc[-1]
        safe = s_points.loc[t, "breakdown_below"]
        h3_lines.append(
            f"  - Target {t}: {b10.broken_runs} of {b10.runs} S runs at 10 min are above 50% WER; the worst is "
            f"{fmt_ci('wer', worst.wer, worst.wer_lo, worst.wer_hi)} (seed {worst.seed}, subset {worst.subset}). "
            + (f"Every S run is under 50% from {safe} min up, so the breakdown point lies between 10 and {safe} min."
               if safe and safe > 10 else "No S run breaks down anywhere in the 10–120 min range."))
    h3_verdict = ("Supported for " + ", ".join(f"target {t}" for t in in_range) + f" only ({len(in_range)} of 3)"
                  if in_range else "Not supported in the 10–120 min range")
    generic_broken = points[(points["arm"] != "S") & (points["broken_levels"] != "none")]
    generic_c10 = run_tab[(run_tab["arm"] != "S") & (run_tab["level"] == 10) & (run_tab["target"] == "C")]["wer"]

    L += [
        "# Phase 7 analysis",
        "",
        f"Generated by `scripts/analyze.py` from all {len(runs)} Phase 6 runs ({n_main} main runs: 3 arms × 4 levels × 2 seeds,",
        "plus the second 10-minute subset × 2 seeds), each scored on the same 100 test sentences per target.",
        "Every interval is a 95% bootstrap interval over test sentences (2,000 paired draws) unless it says",
        "otherwise. The pilot runs (200k steps, seed 0) are not part of the analysis.",
        "",
        "## Verdicts",
        "",
        f"**H1: the generic model degrades more slowly. "
        f"{'Supported' if h1_strong else 'Supported, with one qualification' if h1_any else 'Not clearly supported'}.** "
        "Mixed model `metric ~ arm * log2(minutes) + (1 | speaker) + (1 | sentence)` on the main grid. The",
        "number is how much more the specialized models lose per halving of data than the generic arm",
        "(positive = H1), then the same with a random shift per trained model (seed-to-seed variation), then",
        "without the two runs that did not converge:",
        "",
        *h1_lines,
        "",
        *h1_reading,
        "",
        f"**H2: G+ beats G3 at 10–30 min and the two converge by 2 hours. {h2_verdict}.** Paired differences, all",
        "targets pooled, mean of 2 seeds (positive = G+ better):",
        "",
        *h2_lines,
        "",
        *h2_reading,
        "",
        f"**H3: specialized models have a breakdown point (test WER above 50%) between 10 and 30 min. {h3_verdict}.**",
        "",
        *h3_lines,
        "  - No generic run (G3 or G+) breaks down at any level, on any target. At 10 min they keep target C at "
        f"{fmt('wer', generic_c10.min())}–{fmt('wer', generic_c10.max())} WER on every seed and subset."
        if generic_broken.empty else f"  - Generic runs that broke down: {generic_broken.to_dict('records')}",
        "  - WER can exceed 100% (inserted words count as errors), so an interval may reach past 100%.",
        "",
    ]

    # ---- data and derived metrics ---------------------------------------------------------
    L += [
        "## 1. Data, references and derived metrics",
        "",
        "Per-clip scores of every run were merged with the scores of the real recordings of the same",
        f"sentences ({len(boot.cells)} run-and-target cells, in `analysis/clips.csv`). Derived metrics:",
        "",
        "- **Excess WER**: the run's HuBERT WER minus the real recordings' WER on the same sentences, both",
        "  pooled over words. 0 means as intelligible as the real speaker; it can dip below 0 by chance.",
        "- **Normalized SIM**: (SIM − floor) / (ceiling − floor), WavLM, per target. 1 means as similar to the",
        "  target as the target's own real test recordings (a model can land slightly above 1 by chance);",
        "  0 means no more similar than another speaker.",
        "- **Failure rate**: the share of sentences whose HuBERT WER is above 50%.",
        "",
    ]
    rows = [[t, f"{100 * refs.loc[t, 'real_wer']:.2f}%", f"{refs.loc[t, 'sim_ceiling']:.3f}",
             f"{refs.loc[t, 'sim_other_speakers']:.3f}", f"{refs.loc[t, 'sim_untrained_mean']:.3f}",
             f"**{refs.loc[t, 'sim_floor']:.3f}** ({refs.loc[t, 'sim_floor_source']})",
             f"{refs.loc[t, 'real_utmos']:.2f}", f"{refs.loc[t, 'untrained_utmos']:.2f}",
             f"{refs.loc[t, 'untrained_best_utmos']:.2f} / {refs.loc[t, 'untrained_best_sim']:.3f}"] for t in TARGETS]
    L += md_table(["target", "real WER", "SIM ceiling (real)", "SIM, other speakers", "SIM, untrained (mean)",
                   "SIM floor used", "UTMOS real", "UTMOS untrained", "untrained best UTMOS / SIM"], rows)
    L += [
        "",
        "The plan uses the untrained models' SIM as the floor only if it is higher than the different-speaker",
        "floor. It is lower for every target (Phase 4), so the different-speaker floor is used.",
        "",
        "**Non-converged runs.** A run is non-converged if its best dev WER is above 50% (README rule) or if,",
        "on a target, its test UTMOS and SIM are both no better than the best untrained model's (Phase 4",
        "rule, last column above). They stay in every table, figure and model, marked.",
        "",
    ]
    if nonconv.empty:
        L += ["No run is non-converged.", ""]
    else:
        rows = [[r.run, r.target, f"{100 * r.dev_wer:.1f}%", fmt("wer", r.wer), f"{r.utmos:.2f}", f"{r.sim:.3f}",
                 "yes" if not r.converged_dev else "no", "yes" if r.learned_nothing else "no"]
                for r in nonconv.itertuples()]
        L += md_table(["run", "target", "best dev WER", "test WER", "test UTMOS", "test SIM",
                       "dev WER > 50%", "at the untrained level"], rows)
        partners = run_tab[(run_tab["arm"] == "S") & (run_tab["target"] == "C") & (run_tab["level"] == 10) & ~run_tab["non_converged"]]
        L += ["", "Both are S-C at 10 min, seed 2, one on each 10-minute subset. They learned something (UTMOS and",
              "SIM are well above the untrained level) but are not intelligible: the model babbles in roughly",
              "the right voice. Seed 1 on the same data reached "
              + " and ".join(fmt("wer", w) for w in partners.sort_values("subset")["wer"])
              + " WER, so at 10 minutes target C sits at the edge where training succeeds or fails depending on",
              "the random seed.", ""]

    summ = pd.read_csv(RESULTS / "summary.csv")
    summ = summ[(summ["purpose"] == "main") & (summ["speaker"] != ALL)]
    pv = summ.groupby(["arm", "level_min"])["passes"].mean().unstack()
    L += ["**Data passes.** Every run trains for the same 150k steps of 32 clips, so the smaller the data, the",
          "more often each clip is seen. With speaker-balanced batches a specialized model sees its speaker",
          "about 3× as often per step as G3 does and about 10× as often as G+. Mean passes over each target's",
          "data up to the selected checkpoint:", ""]
    L += md_table(["arm", *[f"{lv} min" for lv in LEVELS]], [[a, *[f"{pv.loc[a, lv]:,.0f}" for lv in LEVELS]] for a in ARMS])
    L += [""]

    # ---- metric vs minutes ----------------------------------------------------------------
    L += [
        "## 2. Metrics against minutes",
        "",
        "![Test WER, SIM and UTMOS against minutes of data, per target](analysis/metric_vs_minutes.png)",
        "",
        "The minutes axis runs from 120 min on the left to 10 min on the right, so moving right means less",
        "data per speaker; each panel's scale is on its right-hand side. Lines are the mean of the two seeds",
        "with 95% intervals over sentences; small marks are single seeds, hollow marks the second 10-minute",
        "subset, crosses non-converged runs. WER is on a log scale, so that the real-recording ceiling (about",
        "1%) and the untrained floor (100%) both fit.",
        "",
    ]
    for m in PRIMARY + ["utmos"]:
        L += [f"**{METRICS[m][0]}** (mean of 2 seeds, subset a; {'lower' if not METRICS[m][3] else 'higher'} is better):", ""]
        rows = []
        for arm in ARMS:
            for lv in LEVELS_DOWN:
                rows.append([arm, lv, *[fmt_ci(m, *c(arm, lv, t, m)[["estimate", "lo", "hi"]]) for t in [ALL] + TARGETS]])
        L += md_table(["arm", "minutes", "all targets", "A", "B", "C"], rows)
        L += [""]

    # ---- slopes and mixed model -----------------------------------------------------------
    L += [
        "## 3. Loss per halving of data, and the mixed model (H1)",
        "",
        "![Loss per halving for every arm and target](analysis/slopes.png)",
        "",
        "The loss per halving is the least-squares slope of the metric on log2(minutes), signed so that a",
        "positive number means the metric gets worse each time the data is halved. It is fitted to the mean",
        "of the two seeds at 10, 30, 60 and 120 min; the last two columns refit it on each seed alone.",
        "",
    ]
    for m in PRIMARY + ["utmos"]:
        L += [f"**{METRICS[m][0]}**, loss per halving{unit_word(m) and ' (' + unit_word(m).strip() + ')'}:", ""]
        rows = []
        for t in [ALL] + TARGETS:
            for arm in ARMS:
                r = get(slopes, arm=arm, target=t, metric=m)
                rows.append([t, arm, fmt_ci(m, r.loss_per_halving, r.lo, r.hi, True), fmt(m, r.seed1, True), fmt(m, r.seed2, True),
                             fmt(m, r.with_subset_b, True)])
        L += md_table(["target", "arm", "loss per halving [95% CI]", "seed 1 only", "seed 2 only", "with subset b at 10 min"], rows)
        L += [""]

    L += [
        "**Mixed model.** Fitted on every test clip (one row per run and sentence) with `statsmodels`",
        "(REML). `metric ~ arm * log2(minutes) + (1 | speaker) + (1 | sentence)`, S as the reference arm. The",
        "arm × log2(minutes) interaction is the difference in slope between a generic arm and S; it is shown",
        "here as *how much more S loses per halving than the generic arm* (positive = H1), and for H2 as how",
        "much more G3 loses than G+ (positive = G+ more robust). Excess WER and normalized SIM are per",
        "sentence here (not pooled over words), so the numbers differ slightly from the slope table.",
        "",
        "Clips from the same trained model share its seed, so the planned model treats 100 clips from one",
        "run as 100 independent pieces of evidence about that configuration. The second fit adds a random",
        "shift per trained model and target, which absorbs seed-to-seed differences and gives honest (wider)",
        "intervals; it is the one to trust when the two disagree. The last two fits add the second subset, or",
        "leave out the non-converged runs (a sensitivity check only: the plan keeps them).",
        "",
    ]
    for m in MODEL_METRICS:
        L += [f"**{METRICS[m][0]}**{unit_word(m) and ' (' + unit_word(m).strip() + ' per halving)'}:", ""]
        rows = []
        for f, (desc, *_rest) in FITS.items():
            cells = []
            for term in ["H1: S minus G3", "H1: S minus G+", "H2: G3 minus G+"]:
                r = get(mixed, metric=m, fit=f, term=term)
                cells.append(f"{fmt(m, r.estimate, True)} [{fmt(m, r.lo, True)}, {fmt(m, r.hi, True)}], {fmt_p(r.p)}")
            n = get(mixed, metric=m, fit=f, term="H1: S minus G3")
            rows.append([desc, f"{n.runs} / {n.clips:,}", *cells])
        L += md_table(["fit", "runs / clips", "S loses more than G3", "S loses more than G+", "G3 loses more than G+"], rows)
        noted = mixed[(mixed["metric"] == m) & mixed["notes"].fillna("").astype(bool)].drop_duplicates("fit")
        if len(noted):
            L += ["", "Fitting notes: " + "; ".join(f"{FITS[r.fit][0]}: {r.notes}" for r in noted.itertuples()) + "."]
        L += [""]

    # ---- gaps -----------------------------------------------------------------------------
    L += [
        "## 4. The gap between generic and specialized models",
        "",
        "![Generic minus specialized at every level](analysis/gap.png)",
        "",
        "The advantage of each generic arm over S at every level (positive = generic better), and its",
        "growth from 120 to 10 minutes. H1 predicts a growth above zero, i.e. lines that rise to the right",
        "(the minutes axis runs from 120 min on the left to 10 min on the right, as above). Paired bootstrap",
        "over sentences, mean of 2 seeds.",
        "",
    ]
    for m in PRIMARY + ["utmos"]:
        L += [f"**{METRICS[m][0]}**{unit_word(m) and ' (' + unit_word(m).strip() + ')'}:", ""]
        rows = []
        for t in [ALL] + TARGETS:
            for g in GENERIC:
                cells = [fmt_ci(m, *gap(g, "S", t, m, str(lv))[["advantage", "lo", "hi"]], True) for lv in LEVELS]
                gr = gap(g, "S", t, m, "growth_10_vs_120")
                rows.append([t, f"{g} − S", *cells, f"**{fmt_ci(m, gr.advantage, gr.lo, gr.hi, True)}**"])
        L += md_table(["target", "advantage", "10 min", "30 min", "60 min", "120 min", "growth, 120 → 10 min"], rows)
        L += [""]

    L += ["**G+ against G3 (H2)**, positive = G+ better:", ""]
    for m in PRIMARY + ["utmos"]:
        rows = []
        for t in [ALL] + TARGETS:
            cells = [fmt_ci(m, *gap("G+", "G3", t, m, at)[["advantage", "lo", "hi"]], True) for at in ["10", "10b", "30", "60", "120"]]
            gr = gap("G+", "G3", t, m, "growth_10_vs_120")
            rows.append([t, *cells, fmt_ci(m, gr.advantage, gr.lo, gr.hi, True)])
        L += [f"{METRICS[m][0]}:", ""]
        L += md_table(["target", "10 min", "10 min, subset b", "30 min", "60 min", "120 min", "shrinks by, 10 → 120"], rows)
        L += [""]

    # ---- spread across seeds and subsets --------------------------------------------------
    L += [
        "## 5. Spread across seeds and subsets",
        "",
        "![Every 10-minute run, each seed and subset](analysis/spread_10min.png)",
        "",
        "The bootstrap intervals above cover the choice of test sentences only. Training the same",
        "configuration again (another seed) or on another 10 minutes of the same speaker (subset b) moves",
        "the result too. Each 10-minute run, per target:",
        "",
    ]
    for m in PRIMARY:
        rows = []
        for t in TARGETS:
            for arm in ARMS:
                g = run_tab.query("arm == @arm and target == @t and level == 10").set_index(["subset", "seed"])
                rows.append([t, arm, *[fmt(m, g.loc[(sub, sd), m]) + (" ✗" if g.loc[(sub, sd), "non_converged"] else "")
                                       for sub in "ab" for sd in SEEDS]])
        L += [f"{METRICS[m][0]}:", ""]
        L += md_table(["target", "arm", "subset a, seed 1", "subset a, seed 2", "subset b, seed 1", "subset b, seed 2"], rows)
        L += [""]
    # Seed spread against sentence-interval width, over every condition except the broken one.
    tab = cond[(cond["target"] != ALL) & (cond["subset"] == "a")]
    rows, ratio = [], {}
    for m in PRIMARY + ["utmos"]:
        ok_rows = tab[(tab["metric"] == m) & (tab["non_converged_runs"] == 0)]
        half = ((ok_rows["hi"] - ok_rows["lo"]) / 2).median()
        ratio[m] = ok_rows["seed_range"].median() / half
        rows.append([METRICS[m][0], len(ok_rows), fmt(m, ok_rows["seed_range"].median()), fmt(m, ok_rows["seed_range"].max()),
                     fmt(m, half), f"{ratio[m]:.1f}"])
    L += ["How big are seed differences next to the sentence intervals? Over every arm × level × target",
          "condition without a non-converged run (subset a):", ""]
    L += md_table(["metric", "conditions", "median seed 1 vs seed 2 difference", "largest", "median 95% CI half-width",
                   "difference ÷ half-width"], rows)
    seedier = [METRICS[m][0] for m in ratio if ratio[m] >= 1]
    calmer = [METRICS[m][0] for m in ratio if ratio[m] < 1]
    L += ["",
          (f"For {join_and(calmer)}, retraining with another seed typically moves the result less than the choice of "
           "test sentences does. " if calmer else "")
          + (f"For {join_and(seedier)}, it moves it more, so intervals over sentences alone understate the "
             "uncertainty of a single comparison; " if seedier else "")
          + "S-C at 10 min is the extreme case (one seed works, the other collapses). This is why every verdict",
          "is also checked with the mixed model that includes a random shift per trained model.", ""]

    # ---- efficiency and breakdown ---------------------------------------------------------
    L += [
        "## 6. Data efficiency and breakdown points",
        "",
        "**Data-efficiency ratio**: the fewest minutes at which each arm first reaches a quality bar, read off",
        "its curve (mean of 2 seeds) by linear interpolation on log2(minutes). \"≤10\" means the arm is",
        "already there at the smallest level (the true value may be lower); \">120\" means it never gets",
        "there. The ratio is S's minutes divided by the generic arm's: how many times more data per speaker",
        "S needs for the same quality. \"≥\" marks a lower bound, because the generic arm's true value may be",
        "below 10 min. Intervals of the minutes are over sentences.",
        "",
        "All targets pooled:",
        "",
    ]
    rows = []
    for m in PRIMARY:
        for bar in BARS[m]:
            r = get(eff, metric=m, bar=bar, target=ALL)
            bar_s = bar_label(m, bar)
            mins = [f"{fmt_min(r[f'{a}_min'])} [{fmt_min(r[f'{a}_lo'])}, {fmt_min(r[f'{a}_hi'])}]" for a in ARMS]
            ratios = [fmt_ratio(r["S_min"], r[f"{g}_min"]) for g in GENERIC]
            rows.append([("**" + bar_s + "**") if bar == HEADLINE_BAR[m] else bar_s, *mins, *ratios])
    L += md_table(["quality bar", "S needs (min)", "G3 needs (min)", "G+ needs (min)", "S ÷ G3", "S ÷ G+"], rows)
    L += ["", "Per target, at the headline bars (bold above):", ""]
    rows = []
    for m in PRIMARY:
        bar = HEADLINE_BAR[m]
        for t in TARGETS:
            r = get(eff, metric=m, bar=bar, target=t)
            rows.append([bar_label(m, bar), t, *[f"{fmt_min(r[f'{a}_min'])} [{fmt_min(r[f'{a}_lo'])}, {fmt_min(r[f'{a}_hi'])}]" for a in ARMS],
                         *[fmt_ratio(r["S_min"], r[f"{g}_min"]) for g in GENERIC]])
    L += md_table(["quality bar", "target", "S needs (min)", "G3 needs (min)", "G+ needs (min)", "S ÷ G3", "S ÷ G+"], rows)
    hw, hs = (get(eff, metric=m, bar=HEADLINE_BAR[m], target=ALL) for m in PRIMARY)
    strict = get(eff, metric="sim_norm", bar=max(BARS["sim_norm"]), target=ALL)
    L += ["",
          f"At the headline bars, S needs {fmt_min(hw['S_min'])} min per speaker to come within 1 point of the real",
          f"recordings' WER, against {fmt_min(hw['G3_min'])} for G3 and {fmt_min(hw['G+_min'])} for G+ "
          f"({fmt_ratio(hw['S_min'], hw['G3_min'])} and {fmt_ratio(hw['S_min'], hw['G+_min'])} the data); for 90% of the "
          f"way to its speaker's own similarity, {fmt_min(hs['S_min'])} min against {fmt_min(hs['G3_min'])} and "
          f"{fmt_min(hs['G+_min'])}. At the strictest SIM bar (0.95) the order flips: S needs "
          f"{fmt_min(strict['S_min'])} min, G3 {fmt_min(strict['G3_min'])} and G+ {fmt_min(strict['G+_min'])},",
          "because the generic arms level off below their speakers' own similarity.", ""]
    L += [
        "",
        "**Breakdown points**: the smallest level at which every run of an arm (both seeds, and both subsets",
        "at 10 min) stays under 50% test WER. Per run test WER:",
        "",
    ]
    rows = []
    for t in TARGETS:
        for arm in ARMS:
            p = get(points, arm=arm, target=t)
            row10 = get(breakdown, arm=arm, target=t, level=10)
            row30 = get(breakdown, arm=arm, target=t, level=30)
            safe = int(p.breakdown_below)
            rows.append([t, arm, row10.wer_runs, row30.wer_runs,
                         "≤10 min (no breakdown in range)" if safe == 10 else f"between 10 and {safe} min"])
    L += md_table(["target", "arm", "10 min runs", "30 min runs", "breakdown point"], rows)
    L += [""]

    # ---- limitations and checks -----------------------------------------------------------
    sel_main = sel[sel["subset"] == "a"].groupby(["arm", "level"])
    sel_mean = sel_main[["selected_step", "dev_sim_selected", "dev_sim_best", "dev_sim_left"]].mean()
    gp = sel_mean.loc["G+"]
    L += [
        "## 7. Caveats",
        "",
        "- **Two seeds.** Seed-to-seed spread is shown, not bootstrapped; the per-model random shift in the",
        "  mixed model is the only interval that includes it. Where a verdict rests on the planned model",
        "  alone, it says so.",
        "- **Three speakers.** Speaker is a random effect with only three levels, so its variance is poorly",
        "  estimated; the per-target tables are the better guide to how much the speakers differ. Target C",
        "  (the speaker with the longest clips and the lowest real-recording SIM) sets the size of the WER",
        "  result; its direction holds on A and B too (slope tables).",
        "- **A straight line in log2(minutes) is a summary.** S-C's WER is flat from 120 to 30 min and then",
        "  jumps; the slope averages that into one number. The gap plot shows the shape.",
        "- **No breakdown below 10 minutes is measured.** The grid stops at 10 min (decided after the pilot),",
        "  so for targets A and B the breakdown point is only known to be below 10 min.",
        "- **Same steps for every arm.** Specialized models see each clip many more times (data passes",
        "  above); dev-based checkpoint selection keeps an early, better checkpoint when they overfit.",
        "- **G+ gets slightly *less* similar with more target data**, which is what makes G3 the more similar",
        "  generic arm at 120 min. Part of it is checkpoint selection: the checkpoint is chosen by dev WER, and",
        "  SIM was still rising late in training (as in the pilot). But even G+'s best checkpoint by dev SIM",
        f"  is less similar at 120 min ({gp.loc[120, 'dev_sim_best']:.3f}) than at 10 min ({gp.loc[10, 'dev_sim_best']:.3f}).",
        "  A likely reason is the fixed step budget: at 120 min G+ trains on 20 hours of audio and sees each",
        f"  target clip only about {pv.loc['G+', 120]:,.0f} times, so it may simply be less finished than at 10 min. Dev SIM",
        "  (pooled over each run's targets) at the selected and at the best checkpoint, mean of 2 seeds:",
        "",
        *md_table(["arm", "minutes", "selected step", "dev SIM, selected", "dev SIM, best checkpoint", "SIM given up by selecting on WER"],
                  [[a, lv, f"{sel_mean.loc[(a, lv), 'selected_step'] / 1000:.0f}k", f"{sel_mean.loc[(a, lv), 'dev_sim_selected']:.3f}",
                    f"{sel_mean.loc[(a, lv), 'dev_sim_best']:.3f}", f"{sel_mean.loc[(a, lv), 'dev_sim_left']:.3f}"]
                   for a in ARMS for lv in LEVELS_DOWN]),
        "",
        "## Checks",
        "",
        *md_table(["result", "check", "values"], [["PASS" if ok else "FAIL", name, ev] for name, ok, ev in checks]),
    ]
    return L


if __name__ == "__main__":
    sys.exit(main())
