"""Phase 5: measure how fast runs that are training right now advance, and how full the GPUs are.

Reads each run's latest training step from Lightning's CSV log (written every 100 steps), waits,
reads it again, and prints steps per second. Then prints each GPU's memory use and load from
nvidia-smi. Run it while training is going; the pilot uses it to compare one run per GPU with two.

The rate covers everything a run does between those two moments, including validation every 2,000
steps and checkpoint saving, so use at least 10 minutes: shorter windows over- or undercount the
validation pauses.

Usage:
  .venv/bin/python scripts/step_rate.py pilot_s_a_010_seed0 pilot_gp_010_seed0   # runs in outputs/runs/
  .venv/bin/python scripts/step_rate.py outputs/pair_test/train --minutes 20     # or a training folder
"""

import argparse
import csv
import shutil
import subprocess
import time
from pathlib import Path

OUT_ROOT = Path("outputs/runs")


def train_dir(arg):
    return Path(arg) if "/" in arg else OUT_ROOT / arg / "train"


def latest_step(train):
    """The highest step in the newest CSV log of a training folder, or None if there is none yet."""
    logs = sorted(train.glob("csv/version_*/metrics.csv"), key=lambda p: int(p.parent.name.split("_")[1]))
    if not logs:
        return None
    steps = []
    with open(logs[-1], newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            try:
                steps.append(int(row["step"]))
            except (KeyError, TypeError, ValueError):  # a line still being written
                pass
    return max(steps, default=None)


def gpu_status():
    if not shutil.which("nvidia-smi"):
        return "nvidia-smi not found: no NVIDIA GPU on this machine"
    query = "index,name,memory.used,memory.total,utilization.gpu"
    out = subprocess.run(
        ["nvidia-smi", f"--query-gpu={query}", "--format=csv,noheader"], capture_output=True, text=True, check=False
    )
    return "GPU, name, memory used, memory total, load\n" + out.stdout.strip()


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("runs", nargs="+", help="run names (outputs/runs/<run>/train) or training folders")
    parser.add_argument("--minutes", type=float, default=10, help="how long to measure (default: %(default)s)")
    args = parser.parse_args()

    dirs = [train_dir(r) for r in args.runs]
    start = {d: latest_step(d) for d in dirs}
    for d, step in start.items():
        print(f"{d}: step {step if step is not None else '- (no CSV log yet)'}")
    t0 = time.time()
    print(f"Measuring for {args.minutes:g} minutes...")
    time.sleep(args.minutes * 60)
    seconds = time.time() - t0

    print()
    for d in dirs:
        end = latest_step(d)
        if start[d] is None or end is None or end <= start[d]:
            print(f"{d}: no progress measured (step {start[d]} -> {end}); is it training?")
            continue
        rate = (end - start[d]) / seconds
        print(f"{d}: step {start[d]} -> {end}, {rate:.2f} steps/s, {100_000 / rate / 3600:.1f} h per 100k steps")
    print()
    print(gpu_status())


if __name__ == "__main__":
    main()
