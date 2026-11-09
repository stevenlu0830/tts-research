"""Phase 3: copy one finished run's small result files into results/<run>/ and add its metric rows.

run_queue.sh calls this as the last step of every run. results/ holds only small text files, so it
is the folder to copy back from the GPU machine (checkpoints and audio stay in outputs/runs/).

  results/<run>/train_config.yaml   the configuration the run trained with, overrides included
  results/<run>/train_metrics.csv   training and validation losses by step (no gradient norms)
  results/<run>/selection.csv       dev WER and SIM of every checkpoint, the chosen one marked
  results/<run>/metrics.csv         per-clip test metrics of the chosen checkpoint
  results/<run>/summary.csv         the run's metric rows: one per target and one for all targets
  results/<run>/DONE                written last; run_queue.sh skips runs that have it
  results/summary.csv               every finished run's rows together

A summary row has the run's design (arm, target, level, subset, seed), the chosen step, its dev
WER, whether the run converged, how many times the speaker's training clips were seen up to the
chosen step (`passes`), and evaluate.py's per-speaker test means.

Usage: .venv/bin/python scripts/collect_results.py --run s_a_010_seed1 [--out-root ...] [--results ...]
"""

import argparse
import os
import shutil
from collections import Counter
from pathlib import Path

import pandas as pd
from omegaconf import OmegaConf

import data_utils as du
import evaluate as ev
import synthesize as syn

RESULTS = "results"
RUN_COLUMNS = ["run_name", "purpose", "arm", "target", "level_min", "subset", "seed", "n_spks"]


def train_metrics(train_dir):
    """Loss curves from Lightning's CSV logs; one file per (re)start of training, joined by step."""
    files = sorted(Path(train_dir).glob("csv/version_*/metrics.csv"), key=lambda p: int(p.parent.name.split("_")[1]))
    if not files:
        return pd.DataFrame()
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    keep = [c for c in df.columns if c in ("epoch", "step") or c.startswith(("loss/", "sub_loss/"))]
    df = df[keep].dropna(how="all", subset=[c for c in keep if c not in ("epoch", "step")])
    # A resumed run repeats the steps between its last.ckpt and the crash; keep the later values.
    return df.groupby("step", as_index=False).last()


def passes(run_cfg, step):
    """Times each speaker's training clips were seen up to `step`: {speaker ID (0 for S): passes}."""
    data = run_cfg["data"]
    lines = du.repo_path(data["train_filelist_path"]).read_text(encoding="utf-8").splitlines()
    spks = [int(line.split("|")[1]) if data["n_spks"] > 1 else 0 for line in lines]
    counts = Counter(spks)
    samples = step * data["batch_size"]
    if data.get("balanced_sampler"):  # every speaker equally often
        return {spk: samples / len(counts) / n for spk, n in counts.items()}
    return {spk: samples / len(spks) for spk in counts}  # plain shuffling: every clip equally often


def summary_rows(run, run_cfg, selection, metrics):
    best = selection[selection["selected"]].iloc[0]
    rows = ev.summarize(metrics)
    spk_id = {s["label"]: (s["spk_id"] if run["n_spks"] > 1 else 0) for s in du.speakers(du.load_config())}
    seen = passes(run_cfg, int(best["step"]))
    rows.insert(2, "passes", [seen.get(spk_id.get(label), float("nan")) for label in rows["speaker"]])
    meta = {c: run[c] for c in RUN_COLUMNS}
    meta.update(
        max_steps=run_cfg["trainer"]["max_steps"],
        selected_step=int(best["step"]),
        dev_wer=best["dev_wer"],
        dev_sim_wavlm=best["dev_sim_wavlm"],
        converged=bool(best["converged"]),
    )
    return pd.concat([pd.DataFrame([meta] * len(rows)), rows], axis=1)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--run", required=True, help="run name from configs/runs.csv")
    parser.add_argument("--out-root", default=syn.OUT_ROOT, help="folder holding <run>/ (default: %(default)s)")
    parser.add_argument("--results", default=RESULTS, help="results folder (default: %(default)s)")
    args = parser.parse_args()

    run = syn.run_info(args.run)
    run_dir = Path(args.out_root) / args.run
    dest = Path(args.results) / args.run
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "DONE").unlink(missing_ok=True)

    # Hydra stores the config with its ${...} references unresolved; OmegaConf resolves them on access.
    run_cfg = OmegaConf.load(run_dir / "train" / ".hydra" / "config.yaml")
    shutil.copy(run_dir / "train" / ".hydra" / "config.yaml", dest / "train_config.yaml")
    shutil.copy(run_dir / "train" / ".hydra" / "overrides.yaml", dest / "train_overrides.yaml")
    train_metrics(run_dir / "train").to_csv(dest / "train_metrics.csv", index=False, float_format="%.6g")
    selection = pd.read_csv(run_dir / "select" / "selection.csv")
    selection.to_csv(dest / "selection.csv", index=False, float_format="%.6g")
    metrics = pd.read_csv(run_dir / "metrics.csv")
    shutil.copy(run_dir / "metrics.csv", dest / "metrics.csv")

    summary = summary_rows(run, run_cfg, selection, metrics)
    summary.to_csv(dest / "summary.csv", index=False, float_format="%.6g")
    (dest / "DONE").write_text("", encoding="utf-8")

    finished = sorted(p.parent / "summary.csv" for p in Path(args.results).glob("*/DONE"))
    # Written to a temporary file and renamed, so a second queue finishing at the same moment can
    # never leave a half-written summary. The next run to finish rewrites it from every DONE run.
    tmp = Path(args.results) / f".summary.{os.getpid()}.csv"
    pd.concat([pd.read_csv(p) for p in finished], ignore_index=True).to_csv(tmp, index=False, float_format="%.6g")
    os.replace(tmp, Path(args.results) / "summary.csv")
    print(summary.round(4).to_string(index=False))
    print(f"\n{args.run}: results in {dest}; {len(finished)} finished runs in {Path(args.results) / 'summary.csv'}")


if __name__ == "__main__":
    main()
