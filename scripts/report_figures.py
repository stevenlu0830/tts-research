"""Phase 11: the figures of the final report, sized for a printed US Letter page.

The Phase 7 figures (reports/analysis/*.png) are drawn 10.5-11.5 inches wide for reading on a screen;
printed 6.5 inches wide, their text shrinks to about 5 points. This script redraws the report's
figures 6.5 inches wide with 7-9 point text on a white page, from the tables Phase 7 already wrote,
so nothing is recomputed: the numbers are exactly those of reports/7_analysis.md.

Figures (reports/report/), in the order the report uses them:
  fig1_design.png             the three training arms and what changes between data levels
  fig2_metric_vs_minutes.png  test WER, SIM and UTMOS against minutes, per target
  fig3_slopes.png             loss per halving of data for every arm and target
  fig4_gap.png                generic minus specialized at every level, all targets pooled
  fig5_spread_10min.png       every 10-minute run: each seed and each 10-minute subset
  figc1_pilot_dev.png         the pilot's dev WER and SIM per checkpoint (Appendix C)

Inputs: reports/analysis/{conditions,runs,gaps,slopes}.csv (Phase 7), reports/pilot/dev_by_target.csv
and results/pilot_*/summary.csv (Phase 5), and the reference scores analyze.py reads (Phases 2 and 4).
Colours, markers and axes follow analyze.py: S red, G3 amber, G+ aqua; minutes run from 120 on the
left to 10 on the right with the y-axis on the right.

Usage: .venv/bin/python scripts/report_figures.py      (a few seconds, no GPU)
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze as A  # noqa: E402  (palette, axes helpers and reference scores, shared with Phase 7)

ROOT = A.ROOT
ANALYSIS = ROOT / "reports" / "analysis"
PILOT = ROOT / "reports" / "pilot"
OUT = ROOT / "reports" / "report"
WIDTH = 6.5  # inches: a US Letter page with 1-inch margins
DPI = 300
PAPER = "#ffffff"

# Print style: white paper, 7-9 pt text at the printed size.
A.SURFACE = PAPER  # analyze.py's helpers fill hollow markers with the surface colour
plt.rcParams.update({
    "figure.facecolor": PAPER, "axes.facecolor": PAPER, "savefig.facecolor": PAPER,
    "axes.titlesize": 8.5, "axes.labelsize": 7.5, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "legend.fontsize": 7.5, "font.size": 7.5, "axes.linewidth": 0.7, "grid.linewidth": 0.5,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "font.family": "DejaVu Sans",
})
LW, MS, MS_SMALL = 1.4, 4.5, 2.8


def save(fig, name):
    fig.savefig(OUT / name, dpi=DPI)
    plt.close(fig)
    print(f"wrote {(OUT / name).relative_to(ROOT)}")


def minutes_axis(ax, smallest=7.0, label=True):
    A.minutes_axis(ax, smallest=smallest)
    ax.set_xlabel("minutes per target" if label else "")


# ---------------------------------------------------------------------------------------------
# Figure 1: the design
# ---------------------------------------------------------------------------------------------

def fig_design():
    fig, ax = plt.subplots(figsize=(WIDTH, 3.0))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 44)
    ax.axis("off")
    target_fill, target_edge = "#eef3fb", "#5b84c4"
    pool_fill, pool_edge = "#efefec", "#9a9993"

    def box(x, y, w, h, fill, edge, lw=0.9, r=1.2):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}",
                                    fc=fill, ec=edge, lw=lw))

    def model(x, y, w, h, name, arm):
        box(x, y, w, h, PAPER, A.AXIS, lw=0.9)
        ax.plot(x + 2.2, y + h - 2.4, A.MARKERS[arm], color=A.COLORS[arm], ms=4.5, mec=PAPER, mew=0.6)
        ax.text(x + 4.2, y + h - 2.4, name, va="center", ha="left", fontsize=8.5, weight="bold", color=A.TEXT)

    def row(x, y, w, text, fill=target_fill, edge=target_edge, h=3.6):
        box(x, y, w, h, fill, edge, lw=0.8, r=0.8)
        ax.text(x + 1.5, y + h / 2, text, va="center", ha="left", fontsize=7.8, color=A.TEXT)

    cols = [(1, "S: specialized", "3 models per level, one per target"),
            (35, "G3: generic, targets only", "1 model per level, 3 speakers"),
            (69, "G+: generic + pool", "1 model per level, 10 speakers")]
    for x, title, sub in cols:
        ax.text(x, 42.5, title, fontsize=9, weight="bold", color=A.TEXT, va="top")
        ax.text(x, 38.6, sub, fontsize=7.8, color=A.TEXT_2, va="top")
    w = 30
    # S: three models
    for k, t in enumerate(["A", "B", "C"]):
        y = 27.5 - k * 9.2
        model(1, y, w, 8.2, f"Model S-{t}", "S")
        row(2.5, y + 0.9, w - 3, f"Speaker {t}: 10–120 min")
    # G3
    model(35, 9.1, w, 26.6, "Model G3", "G3")
    for k, t in enumerate(["A", "B", "C"]):
        row(36.5, 27.2 - k * 4.6, w - 3, f"Speaker {t}: 10–120 min")
    # G+
    model(69, 9.1, w, 26.6, "Model G+", "G+")
    for k, t in enumerate(["A", "B", "C"]):
        row(70.5, 27.2 - k * 4.6, w - 3, f"Speaker {t}: 10–120 min")
    row(70.5, 10.3, w - 3, "Pool: 7 speakers × 2 h", fill=pool_fill, edge=pool_edge, h=5.0)
    box(1, 1.0, 98, 5.0, "#f6f6f3", A.AXIS, lw=0.8)
    ax.text(50, 3.5, "Same in every run: Matcha-TTS, 150k steps, frozen HiFi-GAN vocoder, "
            "100 test sentences per target", ha="center", va="center", fontsize=7.6, color=A.TEXT_2)
    fig.tight_layout(pad=0.2)
    save(fig, "fig1_design.png")


# ---------------------------------------------------------------------------------------------
# Figure 2: metric against minutes, per target
# ---------------------------------------------------------------------------------------------

def fig_metric_vs_minutes(cond, runs, refs):
    rows = [("wer", "WER, HuBERT (%, log)"), ("sim", "SIM, WavLM"), ("utmos", "UTMOS")]
    fig, axes = plt.subplots(3, 3, figsize=(WIDTH, 6.9), sharex=True)
    for j, t in enumerate(A.TARGETS):
        for i, (m, ylabel) in enumerate(rows):
            ax = axes[i, j]
            scale = A.METRICS[m][2]
            A.reference_lines(ax, m, refs, t)
            for txt in list(ax.texts):  # analyze.py's "50%: unintelligible" note, redrawn smaller below
                txt.remove()
            if m == "wer":
                ax.text(140, A.FAIL_WER * scale * 1.12, "50%: unintelligible", fontsize=6, color=A.TEXT_2,
                        va="bottom", ha="left")
            for arm in A.ARMS:
                c, mk = A.COLORS[arm], A.MARKERS[arm]
                for r in runs.query("arm == @arm and target == @t").itertuples():
                    x = A.dodge(r.level, arm, -0.22 if r.subset == "b" else 0.0)
                    hollow = r.subset == "b"
                    v = getattr(r, m) * scale
                    ax.plot(x, v, mk, ms=MS_SMALL, mfc=PAPER if hollow else c, mec=c, mew=0.7,
                            alpha=0.9 if hollow else 0.45, zorder=2)
                    if r.non_converged:
                        ax.plot(x, v, "x", ms=5, mec=A.TEXT, mew=1.0, zorder=6)
                est = cond.query("arm == @arm and target == @t and subset == 'a' and metric == @m").set_index("level")
                est = est.loc[A.LEVELS]
                xs = [A.dodge(lv, arm) for lv in A.LEVELS]
                y, lo, hi = (est[k].to_numpy() * scale for k in ("estimate", "lo", "hi"))
                ax.plot(xs, y, color=c, lw=LW, zorder=3)
                ax.errorbar(xs, y, yerr=[y - lo, hi - y], fmt=mk, ms=MS, color=c, mfc=c, mec=PAPER, mew=0.8,
                            elinewidth=1.0, capsize=0, zorder=4)
            minutes_axis(ax, smallest=6.4, label=(i == 2))
            ax.set_ylabel(ylabel)
            if m == "wer":
                A.wer_axis(ax)
            elif m == "sim":
                ax.set_ylim(-0.02, 0.8)
            else:
                ax.set_ylim(1.0, 4.5)
            if i == 0:
                ax.set_title(f"Target {t}")
    handles = [plt.Line2D([], [], color=A.COLORS[a], lw=LW, marker=A.MARKERS[a], ms=MS, mec=PAPER, label=f"{a}, mean of 2 seeds")
               for a in A.ARMS]
    handles += [plt.Line2D([], [], ls="none", marker="o", ms=MS_SMALL, color=A.TEXT_2, alpha=0.5, label="one seed"),
                plt.Line2D([], [], ls="none", marker="o", ms=MS_SMALL, mfc=PAPER, mec=A.TEXT_2, label="one seed, second 10-min subset"),
                plt.Line2D([], [], ls="none", marker="x", ms=5, mec=A.TEXT, mew=1.0, label="did not converge"),
                plt.Line2D([], [], color=A.REF, lw=0.9, ls=A.LS_REAL, label="real recordings"),
                plt.Line2D([], [], color=A.REF, lw=0.9, ls=A.LS_UNTRAINED, label="untrained model"),
                plt.Line2D([], [], color=A.REF, lw=0.9, ls=A.LS_OTHER, label="other speakers (SIM)")]
    fig.legend(handles=handles, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.0), handlelength=2.2,
               columnspacing=1.2)
    fig.tight_layout(rect=(0, 0, 1, 0.905), h_pad=0.6, w_pad=0.4)
    save(fig, "fig2_metric_vs_minutes.png")


# ---------------------------------------------------------------------------------------------
# Figure 4: the gap, all targets pooled
# ---------------------------------------------------------------------------------------------

def fig_gap(gaps):
    rows = [("excess_wer", "WER advantage (points)"), ("sim_norm", "normalized SIM advantage"), ("utmos", "UTMOS advantage")]
    fig, axes = plt.subplots(1, 3, figsize=(WIDTH, 2.45))
    for ax, (m, ylabel) in zip(axes, rows):
        scale = A.METRICS[m][2]
        ax.axhline(0, color=A.AXIS, lw=0.9, zorder=1)
        for g in A.GENERIC:
            sub = gaps.query("arm == @g and versus == 'S' and target == 'all' and metric == @m")
            sub = sub.set_index("at").loc[[str(lv) for lv in A.LEVELS]]
            xs = [A.dodge(lv, g) for lv in A.LEVELS]
            ax.fill_between(xs, sub["lo"] * scale, sub["hi"] * scale, color=A.COLORS[g], alpha=0.15, lw=0, zorder=2)
            ax.plot(xs, sub["advantage"] * scale, color=A.COLORS[g], lw=LW, marker=A.MARKERS[g], ms=MS, mec=PAPER,
                    mew=0.8, zorder=3)
        minutes_axis(ax)
        ax.set_ylabel(ylabel)
    handles = [plt.Line2D([], [], color=A.COLORS[g], lw=LW, marker=A.MARKERS[g], ms=MS, mec=PAPER, label=f"{g} minus S")
               for g in A.GENERIC]
    handles += [plt.Rectangle((0, 0), 1, 1, color=A.TEXT_2, alpha=0.15, lw=0, label="95% CI over sentences"),
                plt.Line2D([], [], color=A.AXIS, lw=0.9, label="no difference (above = generic better)")]
    fig.legend(handles=handles, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.0), columnspacing=1.2)
    fig.tight_layout(rect=(0, 0, 1, 0.88), w_pad=0.6)
    save(fig, "fig4_gap.png")


# ---------------------------------------------------------------------------------------------
# Figure 3: loss per halving
# ---------------------------------------------------------------------------------------------

def fig_slopes(slopes):
    panels = [("excess_wer", "WER points lost per halving\n(linear within ±1, log beyond)"),
              ("sim_norm", "normalized SIM lost\nper halving"), ("utmos", "UTMOS lost\nper halving")]
    fig, axes = plt.subplots(1, 3, figsize=(WIDTH, 3.5), sharey=True)
    labels, ypos, y = [], [], 0
    for t in [A.ALL] + A.TARGETS:
        for arm in A.ARMS:
            labels.append(f"{'pooled' if t == A.ALL else t} · {arm}")
            ypos.append(y)
            y -= 1
        y -= 0.6
    for ax, (m, title) in zip(axes, panels):
        scale = A.METRICS[m][2]
        ax.axvline(0, color=A.AXIS, lw=0.9, zorder=1)
        k = 0
        for t in [A.ALL] + A.TARGETS:
            for arm in A.ARMS:
                r = slopes.query("arm == @arm and target == @t and metric == @m").iloc[0]
                ax.errorbar(r.loss_per_halving * scale, ypos[k],
                            xerr=[[(r.loss_per_halving - r.lo) * scale], [(r.hi - r.loss_per_halving) * scale]],
                            fmt=A.MARKERS[arm], ms=MS, color=A.COLORS[arm], mec=PAPER, mew=0.8, elinewidth=1.0,
                            capsize=0, zorder=3)
                k += 1
        if m == "excess_wer":
            ax.set_xscale("symlog", linthresh=1, linscale=1.2)
            ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax.set_title(title)
        ax.grid(axis="y", visible=False)
        ax.set_xlabel("← better · worse →")
    axes[0].set_yticks(ypos, labels)
    handles = [plt.Line2D([], [], ls="none", marker=A.MARKERS[a], ms=MS, color=A.COLORS[a], mec=PAPER, label=a) for a in A.ARMS]
    handles += [plt.Line2D([], [], color=A.TEXT_2, lw=1.0, label="95% CI over sentences")]
    fig.legend(handles=handles, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.93), w_pad=0.8)
    save(fig, "fig3_slopes.png")


# ---------------------------------------------------------------------------------------------
# Figure 5: every 10-minute run
# ---------------------------------------------------------------------------------------------

def fig_spread(runs, refs):
    rows = [("wer", "WER, HuBERT (%, log)"), ("sim", "SIM, WavLM")]
    offsets = {("a", 1): -0.27, ("a", 2): -0.09, ("b", 1): 0.09, ("b", 2): 0.27}
    fig, axes = plt.subplots(2, 3, figsize=(WIDTH, 4.1))
    for j, t in enumerate(A.TARGETS):
        for i, (m, ylabel) in enumerate(rows):
            ax = axes[i, j]
            scale = A.METRICS[m][2]
            for k, arm in enumerate(A.ARMS):
                for r in runs.query("arm == @arm and target == @t and level == 10").itertuples():
                    x = k + offsets[(r.subset, r.seed)]
                    v, lo, hi = (getattr(r, c) * scale for c in (m, f"{m}_lo", f"{m}_hi"))
                    hollow = r.subset == "b"
                    ax.errorbar(x, v, yerr=[[v - lo], [hi - v]], fmt=A.MARKERS[arm], ms=MS, color=A.COLORS[arm],
                                mfc=PAPER if hollow else A.COLORS[arm], mec=A.COLORS[arm], mew=0.9, elinewidth=1.0,
                                capsize=0, zorder=3)
                    if r.non_converged:
                        ax.plot(x, v, "x", ms=6, mec=A.TEXT, mew=1.0, zorder=5)
            if m == "wer":
                ax.axhline(refs.loc[t, "real_wer"] * scale, color=A.REF, lw=0.9, ls=A.LS_REAL, zorder=1)
                ax.axhline(A.FAIL_WER * scale, color=A.AXIS, lw=0.8, zorder=1)
                A.wer_axis(ax)
                ax.set_title(f"Target {t}")
            else:
                ax.axhline(refs.loc[t, "sim_ceiling"], color=A.REF, lw=0.9, ls=A.LS_REAL, zorder=1)
                ax.set_ylim(0.2, 0.75)
            ax.set_xticks(range(len(A.ARMS)), A.ARMS)
            ax.set_xlim(-0.6, len(A.ARMS) - 0.4)
            ax.grid(axis="x", visible=False)
            ax.set_ylabel(ylabel)
    handles = [plt.Line2D([], [], ls="none", marker="o", ms=MS, color=A.TEXT_2, label="first 10-min subset: seed 1, seed 2"),
               plt.Line2D([], [], ls="none", marker="o", ms=MS, mfc=PAPER, mec=A.TEXT_2, label="second subset: seed 1, seed 2"),
               plt.Line2D([], [], ls="none", marker="x", ms=6, mec=A.TEXT, mew=1.0, label="did not converge"),
               plt.Line2D([], [], color=A.REF, lw=0.9, ls=A.LS_REAL, label="real recordings"),
               plt.Line2D([], [], color=A.AXIS, lw=0.8, label="50% WER (unintelligible)")]
    fig.legend(handles=handles, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.0), columnspacing=1.2)
    fig.tight_layout(rect=(0, 0, 1, 0.9), h_pad=0.8, w_pad=0.6)
    save(fig, "fig5_spread_10min.png")


# ---------------------------------------------------------------------------------------------
# Figure C1: the pilot's dev curves (Appendix C)
# ---------------------------------------------------------------------------------------------

def fig_pilot(refs_raw):
    dev = pd.read_csv(PILOT / "dev_by_target.csv")
    selected = {}
    for arm, run in [("S-A", "pilot_s_a_010_seed0"), ("G+", "pilot_gp_010_seed0")]:
        selected[arm] = int(pd.read_csv(ROOT / "results" / run / "summary.csv")["selected_step"].iloc[0])
    colors = {"S-A": A.COLORS["S"], "G+": A.COLORS["G+"]}
    markers = {"S-A": A.MARKERS["S"], "G+": A.MARKERS["G+"]}
    vocoder = refs_raw[refs_raw["condition"] == "vocoder"].set_index("speaker")
    fig, axes = plt.subplots(2, 3, figsize=(WIDTH, 4.0), sharex=True)
    for j, t in enumerate(A.TARGETS):
        for i, (col, ref_col, ylabel, scale) in enumerate([("dev_wer", "wer_hubert", "dev WER (%)", 100),
                                                          ("dev_sim", "sim_wavlm", "dev SIM, WavLM", 1)]):
            ax = axes[i, j]
            ax.axhline(vocoder.loc[t, ref_col] * scale, color=A.REF, lw=0.9, ls=A.LS_REAL, zorder=1)
            for arm, g in dev[dev["target"] == t].groupby("arm"):
                g = g.sort_values("step")
                ax.plot(g["step"] / 1000, g[col] * scale, color=colors[arm], lw=1.1, marker=markers[arm], ms=2.6,
                        mec=PAPER, mew=0.4, zorder=3)
                s = g[g["step"] == selected[arm]]
                ax.plot(s["step"] / 1000, s[col] * scale, "o", ms=7, mfc="none", mec=A.TEXT, mew=0.9, zorder=4)
            ax.axvline(150, color=A.AXIS, lw=0.8, ls=(0, (2, 2)), zorder=1)
            ax.set_ylabel(ylabel)
            if i == 0:
                ax.set_title(f"Target {t}" + (" (S-A and G+)" if t == "A" else " (G+ only)"))
                ax.set_ylim(0, 13)
            else:
                ax.set_ylim(0.28, 0.72)
                ax.set_xlabel("training step (thousands)")
            ax.set_xticks([0, 50, 100, 150, 200])
    handles = [plt.Line2D([], [], color=colors[a], lw=1.1, marker=markers[a], ms=2.6, label=a) for a in colors]
    handles += [plt.Line2D([], [], color=A.REF, lw=0.9, ls=A.LS_REAL, label="vocoder copy (test set)"),
                plt.Line2D([], [], color=A.AXIS, lw=0.8, ls=(0, (2, 2)), label="150k budget"),
                plt.Line2D([], [], ls="none", marker="o", ms=7, mfc="none", mec=A.TEXT, label="selected checkpoint")]
    fig.legend(handles=handles, loc="upper center", ncol=5, bbox_to_anchor=(0.5, 1.0), columnspacing=1.0)
    fig.tight_layout(rect=(0, 0, 1, 0.93), h_pad=0.6, w_pad=0.6)
    save(fig, "figc1_pilot_dev.png")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    refs = A.load_references()
    cond = pd.read_csv(ANALYSIS / "conditions.csv")
    runs = pd.read_csv(ANALYSIS / "runs.csv")
    runs = runs[runs["target"] != A.ALL]
    gaps = pd.read_csv(ANALYSIS / "gaps.csv", dtype={"at": str})
    slopes = pd.read_csv(ANALYSIS / "slopes.csv")
    fig_design()
    fig_metric_vs_minutes(cond, runs, refs)
    fig_slopes(slopes)
    fig_gap(gaps)
    fig_spread(runs, refs)
    fig_pilot(pd.read_csv(A.REF_DIR / "summary.csv"))
    return 0


if __name__ == "__main__":
    np.seterr(all="ignore")
    sys.exit(main())
