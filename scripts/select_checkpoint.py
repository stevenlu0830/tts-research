"""Phase 3: choose a run's checkpoint by dev WER, ties broken by SIM.

For every kept checkpoint (train/checkpoints/step_*.ckpt) it synthesizes the run's dev sentences
(50 per target) with synthesize.py's fixed settings, scores them with evaluate.py's HuBERT WER and
WavLM SIM, and keeps the checkpoint with the lowest pooled dev WER. Checkpoints with exactly the
same WER are told apart by mean SIM (higher wins), then by the earlier step. The test set is never
touched here; it is scored once, on the chosen checkpoint.

Always using the final checkpoint would penalize small-data runs that overfit early, which is why
selection happens per run. A run whose best dev WER is above 50% is marked as not converged
(README, "Failed runs"); it still gets test audio and metrics.

Outputs, in <out-root>/<run>/select/:
  step_XXXXXXX/<clip_id>.wav, step_XXXXXXX/scores.csv   dev clips and per-clip scores per checkpoint
  selection.csv                                       one row per checkpoint, the chosen one marked
  best.txt                                            path of the chosen checkpoint
Checkpoints already synthesized and scored are reused, so an interrupted selection resumes.
With --interim it can run while the run is still training: it scores the checkpoints saved so far and
writes select/interim.csv only, so the final selection still happens and reuses those scores.

Usage: .venv/bin/python scripts/select_checkpoint.py --run s_a_010_seed1 [--limit N]
"""

import argparse
import time
from pathlib import Path

import pandas as pd

import evaluate as ev
import synthesize as syn

METRICS = ["wer", "sim"]
NOT_CONVERGED_WER = 0.5  # best dev WER above this = non-converged run


def score_checkpoint(ckpt, sents, out_dir, device, synth_device):
    """Per-clip dev scores of one checkpoint (cached in <out_dir>/scores.csv)."""
    scores = Path(out_dir) / "scores.csv"
    if scores.exists() and len(pd.read_csv(scores)) == len(sents):
        return pd.read_csv(scores)
    syn.synthesize(ckpt, sents, out_dir, synth_device)
    df = ev.score(ev.load_clips(out_dir, [Path(out_dir) / "sentences.tsv"]), METRICS, device)
    df.to_csv(scores, index=False, float_format="%.6g")
    return df


def checkpoint_row(step, ckpt, df):
    total = ev.summarize(df).set_index("speaker").loc["all"]
    return {
        "step": step,
        "dev_wer": total["wer_hubert"],
        "dev_cer": total["cer_hubert"],
        "dev_sim_wavlm": total["sim_wavlm"],
        "dev_sim_ecapa": total["sim_ecapa"],
        "clips": len(df),
        "ckpt": str(ckpt),
    }


def choose(table):
    """Lowest dev WER; exact ties go to the higher SIM, then the earlier step."""
    order = table.assign(wer_key=table["dev_wer"].round(9)).sort_values(
        ["wer_key", "dev_sim_wavlm", "step"], ascending=[True, False, True]
    )
    return order.index[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--run", required=True, help="run name from configs/runs.csv")
    parser.add_argument("--out-root", default=syn.OUT_ROOT, help="folder holding <run>/ (default: %(default)s)")
    parser.add_argument("--limit", type=int, default=None, help="first N dev sentences per target (smoke test)")
    parser.add_argument("--device", default=None, help="device for scoring (default: the fastest available)")
    parser.add_argument("--synth-device", default=None, help="device for synthesis (default: cuda if available, else cpu)")
    parser.add_argument(
        "--interim",
        action="store_true",
        help="while the run is still training: score the checkpoints saved so far and write select/interim.csv only, "
        "never selection.csv or best.txt (the final selection reuses these scores)",
    )
    args = parser.parse_args()

    run_dir = Path(args.out_root) / args.run
    ckpts = sorted((run_dir / "train" / "checkpoints").glob("step_*.ckpt"))
    if args.interim:  # a checkpoint written in the last 2 minutes may still be being saved
        ckpts = [c for c in ckpts if time.time() - c.stat().st_mtime > 120]
    if not ckpts:
        raise SystemExit(f"no step_*.ckpt in {run_dir / 'train' / 'checkpoints'}")
    sents = syn.sentences(args.run, "dev", args.limit)

    rows = []
    for i, ckpt in enumerate(ckpts, 1):
        step = int(ckpt.stem.split("_")[1])
        print(f"[{i}/{len(ckpts)}] {args.run} step {step}: {len(sents)} dev sentences")
        df = score_checkpoint(ckpt, sents, run_dir / "select" / ckpt.stem, args.device, args.synth_device)
        rows.append(checkpoint_row(step, ckpt, df))

    table = pd.DataFrame(rows)
    best = choose(table)
    if args.interim:
        table["best_so_far"] = table.index == best
        table.to_csv(run_dir / "select" / "interim.csv", index=False, float_format="%.6g")
        print(table.drop(columns="ckpt").round(4).to_string(index=False))
        print(f"\nBest so far: step {table.loc[best, 'step']} (dev WER {table.loc[best, 'dev_wer']:.3f}); "
              "interim only, nothing selected")
        return
    table["selected"] = table.index == best
    table["converged"] = table.loc[best, "dev_wer"] <= NOT_CONVERGED_WER
    table.to_csv(run_dir / "select" / "selection.csv", index=False, float_format="%.6g")
    (run_dir / "select" / "best.txt").write_text(table.loc[best, "ckpt"] + "\n", encoding="utf-8")

    print(table.drop(columns="ckpt").round(4).to_string(index=False))
    print(f"\nSelected step {table.loc[best, 'step']} (dev WER {table.loc[best, 'dev_wer']:.3f})")
    if not table.loc[best, "converged"]:
        print(f"Not converged: best dev WER is above {NOT_CONVERGED_WER:.0%}")


if __name__ == "__main__":
    main()
