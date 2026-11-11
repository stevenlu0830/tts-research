"""Phase 6: export a run's models for the demo app (Phases 8 and 9) as weights-only checkpoints.

A training checkpoint is 210-240 MB, about two thirds of it Adam's optimizer state. The demo app only
synthesizes, so it needs just what synthesize.load_model reads: the weights, the model's
hyperparameters and the data module's (cleaners, add_blank, sample rate). This keeps those, in the
same layout as Phase 4's step-0 checkpoints, and drops the rest: 70-80 MB per checkpoint.

What is exported, into --dest (default checkpoints/demo/):
  <run>.ckpt               the selected checkpoint (select/best.txt), for every run
  <run>/step_XXXXXXX.ckpt  every kept checkpoint, only for the 10 seed-1 main runs at 10 and 120 min
                           (first subset), so the demo can play a model as it learns

run_queue.sh calls this after checkpoint selection, before collect_results.py marks the run DONE,
so a finished run always has its demo models, and they exist before any checkpoint could be deleted.
Each file records which checkpoint it came from; a file already exported from the same checkpoint
is skipped, so rerunning is cheap. Each export is reloaded and compared tensor by tensor.

Usage:
  .venv/bin/python scripts/export_demo_models.py --run s_a_010_seed1 [--run ...]
  .venv/bin/python scripts/export_demo_models.py --run pilot_gp_010_seed0 --out-root outputs/runs --dest checkpoints/demo
Copy checkpoints/demo/ back to the Mac for the demo app (about 16 GB for all 52 runs).
"""

import argparse
import os
from pathlib import Path

import pandas as pd
import torch

import data_utils as du

OUT_ROOT = "outputs/runs"
DEST = "checkpoints/demo"
# Kept from the training checkpoint; everything else (optimizer, loops, callbacks, precision plugin) is dropped.
KEEP = (
    "epoch",
    "global_step",
    "pytorch-lightning_version",
    "state_dict",
    "hparams_name",
    "hyper_parameters",
    "datamodule_hparams_name",
    "datamodule_hyper_parameters",
)
EVERY_STEP_LEVELS = (10, 120)  # minutes per target whose seed-1 runs keep every step for the demo


def every_step(run_name):
    """True for the 10 runs whose every kept checkpoint is exported: main runs, seed 1, first subset,
    10 or 120 minutes per target (every arm and target at the two extremes of the grid)."""
    runs = pd.read_csv(du.repo_path(du.load_config()["paths"]["runs_table"]))
    row = runs[runs["run_name"] == run_name]
    if row.empty:
        raise SystemExit(f"{run_name} is not in configs/runs.csv")
    r = row.iloc[0]
    return r["purpose"] == "main" and int(r["seed"]) == 1 and r["subset"] == "a" and int(r["level_min"]) in EVERY_STEP_LEVELS


def exported_from(path):
    """The source checkpoint recorded in an exported file, or None when there is no usable file."""
    try:
        return torch.load(path, map_location="cpu", weights_only=False).get("demo_source")
    except Exception:  # missing, or a file cut short
        return None


def export(src, dest, run_name):
    """Write the weights-only copy of checkpoint `src` to `dest`; returns 'exported' or 'up to date'."""
    source = {"run": run_name, "ckpt": str(src)}
    if dest.exists() and exported_from(dest) == source:
        return "up to date"
    full = torch.load(src, map_location="cpu", weights_only=False)
    missing = [k for k in KEEP if k not in full]
    if missing:
        raise SystemExit(f"{src} has no {', '.join(missing)}")
    slim = {k: full[k] for k in KEEP}
    slim["demo_source"] = source

    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".partial")  # renamed when complete, so a crash leaves no half file
    torch.save(slim, tmp)
    back = torch.load(tmp, map_location="cpu", weights_only=False)
    same = back["state_dict"].keys() == full["state_dict"].keys() and all(
        torch.equal(back["state_dict"][k], v) for k, v in full["state_dict"].items()
    )
    if not same or back["global_step"] != full["global_step"]:
        tmp.unlink()
        raise SystemExit(f"{tmp}: the exported weights differ from {src}")
    tmp.replace(dest)
    return "exported"


def export_run(run_name, out_root, dest_root):
    run_dir = Path(out_root) / run_name
    best = run_dir / "select" / "best.txt"
    if not best.exists():
        raise SystemExit(f"{best} is missing: run select_checkpoint.py first")
    jobs = [(Path(best.read_text(encoding="utf-8").strip()), Path(dest_root) / f"{run_name}.ckpt")]
    if every_step(run_name):
        ckpts = sorted((run_dir / "train" / "checkpoints").glob("step_*.ckpt"))
        if not ckpts:
            raise SystemExit(f"no step_*.ckpt in {run_dir / 'train' / 'checkpoints'}")
        jobs += [(c, Path(dest_root) / run_name / c.name) for c in ckpts]
    for src, dest in jobs:
        status = export(src, dest, run_name)
        print(f"{run_name}: {src} -> {dest} ({status}, {dest.stat().st_size / 1e6:.0f} MB)")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--run", required=True, action="append", help="run name from configs/runs.csv (repeatable)")
    parser.add_argument("--out-root", default=OUT_ROOT, help="folder holding <run>/ (default: %(default)s)")
    parser.add_argument("--dest", default=DEST, help="folder for the exported models (default: %(default)s)")
    args = parser.parse_args()
    os.chdir(du.REPO_ROOT)  # best.txt holds paths relative to the repo
    for run_name in args.run:
        export_run(run_name, args.out_root, args.dest)


if __name__ == "__main__":
    main()
