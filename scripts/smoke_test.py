"""Phase 3 done check: a CPU smoke test of the whole harness, from run config to metric rows.

Runs scripts/run_queue.sh on two real run configs, one S run (s_a_010_seed1) and one G+ run
(gp_010_seed1), with only these changes:
  - training data: a 2-minute slice of each speaker's training clips (outputs/smoke/filelists/);
  - 300 steps on the CPU at batch size 8, a checkpoint every 100 steps, validation every 100 steps
    on 4 dev batches;
  - checkpoint selection and the test set use the first 10 sentences per target.
Everything else (configs, sampler, selection, synthesis, evaluation, collection) is the code the GPU
runs use. The audio is expected to be noise after 300 steps; this tests the plumbing, not quality.

Checks, per run:
  1. the training loss falls (mean of the last 5 logged steps below the first 5);
  2. checkpoints exist at steps 100, 200 and 300, and one was selected by dev WER;
  3. the demo models were exported (selected and every step), at under half the size;
  4. results/<run>/summary.csv has a metric row for all targets with WER, SIM, UTMOS and MCD.

With --gpu, training runs on the GPU in mixed precision (16-mixed), as the real runs do, instead of
on the CPU in 32-bit; run it this way on the rented GPU machine before the pilot.

Outputs go to outputs/smoke/ (git-ignored), removed at the start unless --resume.
Usage: .venv/bin/python scripts/smoke_test.py [--resume] [--gpu]   (about 20 minutes on an M4 Pro)
Exit code 0 = all checks passed.
"""

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd
import soundfile as sf
import torch
import yaml

import data_utils as du

RUNS = ["s_a_010_seed1", "gp_010_seed1"]
SMOKE = Path("outputs/smoke")
SLICE_SEC = 120  # per speaker
STEPS = 300
CKPT_EVERY = 100
LIMIT = 10
TRAIN_OVERRIDES = [
    "trainer=cpu",
    "trainer.precision=32",
    f"trainer.max_steps={STEPS}",
    "trainer.val_check_interval=100",
    "trainer.log_every_n_steps=10",
    "+trainer.limit_val_batches=4",
    f"callbacks.model_checkpoint.every_n_train_steps={CKPT_EVERY}",
    "callbacks.last_checkpoint.every_n_train_steps=50",
    "callbacks.progress_bar.refresh_rate=10",
    "data.batch_size=8",
    "data.num_workers=2",
    f"data.train_filelist_path={SMOKE}/filelists/${{data.name}}/train.txt",
]


def make_slice(data_config):
    """The first SLICE_SEC seconds of each speaker's clips in the configuration's training filelist."""
    with open(du.repo_path(f"configs/data/{data_config}.yaml"), encoding="utf-8") as f:
        data = yaml.safe_load(f)
    lines = du.repo_path(data["train_filelist_path"]).read_text(encoding="utf-8").splitlines()
    used, out = {}, []
    for line in lines:
        spk = line.split("|")[1] if data["n_spks"] > 1 else "0"
        if used.get(spk, 0) < SLICE_SEC:
            used[spk] = used.get(spk, 0) + sf.info(du.repo_path(line.split("|")[0])).duration
            out.append(line)
    path = du.repo_path(SMOKE / "filelists" / data["name"] / "train.txt")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(out) + "\n", encoding="utf-8")
    return len(out), len(used), sum(used.values())


def check_run(run):
    checks = []
    train = du.repo_path(SMOKE / "runs" / run / "train")
    curves = pd.read_csv(du.repo_path(SMOKE / "results" / run / "train_metrics.csv"))
    loss = curves.dropna(subset=["loss/train_step"])["loss/train_step"]
    first, last = loss.head(5).mean(), loss.tail(5).mean()
    checks.append(("training loss falls", last < first, f"{first:.3f} (first 5 logged steps) -> {last:.3f} (last 5)"))
    if "loss/val_epoch" in curves:
        val = curves.dropna(subset=["loss/val_epoch"])
        print(f"  {run}: validation loss by step: " + ", ".join(f"{s}: {v:.3f}" for s, v in zip(val["step"], val["loss/val_epoch"])))

    expected = [f"step_{s:07d}.ckpt" for s in range(CKPT_EVERY, STEPS + 1, CKPT_EVERY)]
    found = sorted(p.name for p in (train / "checkpoints").glob("step_*.ckpt"))
    selection = pd.read_csv(du.repo_path(SMOKE / "results" / run / "selection.csv"))
    chosen = selection.loc[selection["selected"], "step"].tolist()
    checks.append(("checkpoints kept and one selected", found == expected and len(chosen) == 1, f"{found}, selected step {chosen}"))

    # Both smoke runs are seed-1 runs at 10 min, so every kept checkpoint is exported as well.
    demo = du.repo_path(SMOKE / "demo")
    exported = sorted(p.name for p in (demo / run).glob("step_*.ckpt"))
    selected = demo / f"{run}.ckpt"
    full_mb = (train / "checkpoints" / expected[-1]).stat().st_size / 1e6
    slim_mb = selected.stat().st_size / 1e6 if selected.exists() else 0
    ok = exported == expected and selected.exists() and slim_mb < full_mb / 2
    checks.append(("demo models exported", ok, f"{run}.ckpt {slim_mb:.0f} MB (training checkpoint {full_mb:.0f} MB), steps {exported}"))

    summary = pd.read_csv(du.repo_path(SMOKE / "results" / run / "summary.csv"))
    row = summary[summary["speaker"] == "all"]
    cols = ["wer_hubert", "wer_whisper", "sim_wavlm", "sim_ecapa", "utmos", "mcd", "log_f0_rmse"]
    ok = len(row) == 1 and row[cols].notna().all(axis=None)
    detail = ", ".join(f"{c} {row[c].iloc[0]:.3f}" for c in cols) if len(row) else "no row"
    checks.append(("metric row written", ok, detail))
    return checks


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--resume", action="store_true", help="keep outputs/smoke/ from an earlier attempt")
    parser.add_argument("--gpu", action="store_true", help="train on the GPU in mixed precision, as the real runs do")
    args = parser.parse_args()
    os.chdir(du.REPO_ROOT)

    if not args.resume and SMOKE.exists():
        shutil.rmtree(SMOKE)
    runs = pd.read_csv(du.repo_path("configs/runs.csv")).set_index("run_name")
    for run in RUNS:
        clips, spks, sec = make_slice(runs.loc[run, "data_config"])
        print(f"{run}: {clips} clips, {spks} speakers, {sec / 60:.1f} min of training audio")

    overrides = TRAIN_OVERRIDES
    if args.gpu:
        if not torch.cuda.is_available():
            sys.exit("--gpu needs a CUDA GPU")
        overrides = ["trainer=gpu", "trainer.precision=16-mixed", *TRAIN_OVERRIDES[2:]]
    env = {
        **os.environ,
        "OUT_ROOT": str(SMOKE / "runs"),
        "RESULTS": str(SMOKE / "results"),
        "DEMO": str(SMOKE / "demo"),  # never the real checkpoints/demo/: its files would look exported
        "LIMIT": str(LIMIT),
        "SHUTDOWN": "0",
        "TRAIN_OVERRIDES": " ".join(overrides),
    }
    queue = subprocess.run(["bash", "scripts/run_queue.sh", *RUNS], env=env)

    print()
    results = [("run_queue.sh exit code 0", queue.returncode == 0, f"exit code {queue.returncode}")]
    for run in RUNS:
        try:
            results += [(f"{run}: {name}", ok, detail) for name, ok, detail in check_run(run)]
        except FileNotFoundError as e:
            results.append((f"{run}: outputs exist", False, str(e)))
    print()
    for name, ok, detail in results:
        print(f"{'PASS' if ok else 'FAIL'}  {name}: {detail}")
    failed = sum(not ok for _, ok, _ in results)
    print(f"\n{len(results) - failed}/{len(results)} checks passed.")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
