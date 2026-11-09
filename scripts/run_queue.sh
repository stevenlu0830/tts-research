#!/usr/bin/env bash
# Phase 3: take every unfinished run from its config to a row of metrics.
#
# For each run: train -> select checkpoint -> synthesize the test set -> evaluate -> collect results.
#   train     matcha/train.py with configs/experiment/<run>.yaml; resumes from last.ckpt if one exists
#   select    scripts/select_checkpoint.py: dev WER at every kept checkpoint, best one chosen
#   test      scripts/synthesize.py: the test sentences from the chosen checkpoint
#   evaluate  scripts/evaluate.py: every metric, one row per test clip
#   collect   scripts/collect_results.py: small result files into results/<run>/, then DONE
# Each step leaves a marker, so a rerun (after a crash, or on a restarted machine) picks up where it
# stopped. Runs with results/<run>/DONE are skipped. A run that fails is reported and the queue moves
# on to the next one; rerunning the queue retries it.
#
# Usage:
#   bash scripts/run_queue.sh                                      # configs/queue.txt, in order
#   bash scripts/run_queue.sh pilot_s_a_010_seed0 pilot_gp_010_seed0   # named runs
#   GPU=1 bash scripts/run_queue.sh                                # this queue on the second GPU
# Several queues may run at once, on one GPU or one per GPU: each run is locked while a queue works
# on it, so every other queue takes the next free run. On a machine with two GPUs, start one queue
# with GPU=0 and one with GPU=1; without GPU=, every queue trains on the first GPU.
#
# Settings, as environment variables:
#   GPU=N                     the GPU this queue uses for every step (sets CUDA_VISIBLE_DEVICES)
#   OUT_ROOT=outputs/runs     checkpoints, audio and logs (outputs/runs/<run>/queue.log)
#   RESULTS=results           small result files to copy back to the Mac
#   PYTHON=.venv/bin/python
#   TRAIN_OVERRIDES="..."     extra Hydra overrides for every run, e.g. "logger=tensorboard_csv_wandb"
#   LIMIT=N                   only the first N dev and test sentences per target (smoke test only)
#   SHUTDOWN=auto             auto: stop the machine at the end when on vast.ai or RunPod; 1: always;
#                             0: never. Not while another queue is still running.

set -uo pipefail
cd "$(dirname "$0")/.."

OUT_ROOT=${OUT_ROOT:-outputs/runs}
RESULTS=${RESULTS:-results}
PYTHON=${PYTHON:-.venv/bin/python}
TRAIN_OVERRIDES=${TRAIN_OVERRIDES:-}
LIMIT=${LIMIT:-}
SHUTDOWN=${SHUTDOWN:-auto}
GPU=${GPU:-}

say() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*"; }

# Pin every step of this queue (training, selection, synthesis, evaluation) to one GPU. The child
# processes then see that GPU as their only one, "cuda:0".
if [[ -n $GPU ]]; then
  export CUDA_VISIBLE_DEVICES=$GPU
  say "using GPU $GPU"
elif [[ -z ${CUDA_VISIBLE_DEVICES:-} ]] && command -v nvidia-smi > /dev/null \
    && [[ $(nvidia-smi -L 2> /dev/null | grep -c '^GPU') -gt 1 ]]; then
  say "several GPUs and no GPU= set: this queue uses GPU 0 (start the other with GPU=1)"
fi

# A variable of the container's own environment. Shells opened over SSH or in tmux may not inherit
# the variables vast.ai sets, but the container's first process always has them.
container_env() {
  local name=$1
  if [[ -n ${!name:-} ]]; then
    echo "${!name}"
  elif [[ -r /proc/1/environ ]]; then
    tr '\0' '\n' < /proc/1/environ | sed -n "s/^$name=//p" | head -n 1
  fi
}

# How the machine is stopped at the end, decided now, so a missing tool is reported before hours of
# training instead of after them.
VAST_ID=$(container_env CONTAINER_ID)
VAST_KEY=$(container_env CONTAINER_API_KEY)
RUNPOD_ID=$(container_env RUNPOD_POD_ID)
stop_with=""
if [[ $SHUTDOWN == 1 || ( $SHUTDOWN == auto && ( -n $VAST_ID || -n $RUNPOD_ID ) ) ]]; then
  if [[ -n $VAST_ID ]]; then
    vastai=$(command -v vastai || true)
    [[ -z $vastai && -x $(dirname "$PYTHON")/vastai ]] && vastai=$(dirname "$PYTHON")/vastai
    if [[ -z $vastai ]]; then
      say "cannot stop this vast.ai instance at the end: no vastai command."
      say "Install it with: uv pip install --python .venv vastai   (or run with SHUTDOWN=0)"
      exit 1
    fi
    stop_with=vast
  elif [[ -n $RUNPOD_ID ]] && command -v runpodctl > /dev/null; then
    stop_with=runpod
  else
    stop_with=shutdown
  fi
fi

read -r -a train_overrides <<< "$TRAIN_OVERRIDES"
limit_args=()
[[ -n $LIMIT ]] && limit_args=(--limit "$LIMIT")

if [[ $# -gt 0 ]]; then
  runs=("$@")
else
  runs=()
  while read -r line; do
    [[ -z $line || $line == \#* ]] || runs+=("$line")
  done < configs/queue.txt
fi

# A run is locked while a queue works on it: <run>/queue.lock holds that queue's process ID and the
# time that process started. The start time matters after a restart, when the same process ID is
# often given to a new process (even to the restarted queue itself): such a lock is stale.
proc_start() {
  if [[ -r /proc/$1/stat ]]; then
    sed 's/^.*) //' "/proc/$1/stat" | cut -d' ' -f20  # field 22, counted after the "(name)" field
  else
    ps -o lstart= -p "$1" 2> /dev/null | tr -s ' ' '_'
  fi
}
lock_pid() { cut -d' ' -f1 "$1"; }
lock_alive() {
  [[ -f $1 ]] || return 1
  local pid started now
  read -r pid started < "$1"
  now=$(proc_start "$pid")
  [[ -n $now && $now == "${started:-}" ]]
}

run_one() {
  set -e
  local run=$1 dir=$OUT_ROOT/$1
  local ckpt_dir=$dir/train/checkpoints

  if [[ ! -f $dir/train/DONE ]]; then
    local resume=()
    if [[ -f $ckpt_dir/last.ckpt ]]; then
      say "$run: resuming training from $ckpt_dir/last.ckpt"
      resume=("ckpt_path=$PWD/$ckpt_dir/last.ckpt")
    else
      say "$run: training"
    fi
    "$PYTHON" third_party/Matcha-TTS/matcha/train.py --config-dir "$PWD/configs" "experiment=$run" \
      "hydra.run.dir=$dir/train" ${resume[@]+"${resume[@]}"} ${train_overrides[@]+"${train_overrides[@]}"}
    # Lightning exits cleanly (code 0) when stopped by SIGTERM, as when a pod is stopped, so the
    # exit code alone does not mean training finished: check that last.ckpt reached max_steps.
    "$PYTHON" - "$dir/train" <<'EOF'
import sys
from pathlib import Path

import torch
from omegaconf import OmegaConf

train = Path(sys.argv[1])
max_steps = OmegaConf.load(train / ".hydra" / "config.yaml").trainer.max_steps
step = torch.load(train / "checkpoints" / "last.ckpt", map_location="cpu", weights_only=False)["global_step"]
if step < max_steps:
    sys.exit(f"training stopped at step {step} of {max_steps}; rerun the queue to resume")
EOF
    touch "$dir/train/DONE"
  fi

  if [[ ! -f $dir/select/best.txt ]]; then
    say "$run: selecting the checkpoint"
    "$PYTHON" scripts/select_checkpoint.py --run "$run" --out-root "$OUT_ROOT" ${limit_args[@]+"${limit_args[@]}"}
  fi

  if [[ ! -f $dir/metrics.csv ]]; then
    say "$run: synthesizing the test set"
    "$PYTHON" scripts/synthesize.py --run "$run" --out-root "$OUT_ROOT" ${limit_args[@]+"${limit_args[@]}"}
    say "$run: evaluating"
    "$PYTHON" scripts/evaluate.py --clips "$dir/test" --sentences "$dir/test/sentences.tsv" --out "$dir/metrics.csv"
  fi

  say "$run: collecting results"
  "$PYTHON" scripts/collect_results.py --run "$run" --out-root "$OUT_ROOT" --results "$RESULTS"
}

# Stopping the queue (Ctrl-C, kill) also stops the run it started, instead of leaving it running alone.
trap 'trap - INT TERM; say "queue stopped"; kill 0' INT TERM

done_runs=() failed_runs=() skipped_runs=()
for run in "${runs[@]}"; do
  if [[ ! -f configs/experiment/$run.yaml ]]; then
    say "$run: no configs/experiment/$run.yaml (run scripts/make_grid.py?)"
    failed_runs+=("$run")
    continue
  fi
  if [[ -f $RESULTS/$run/DONE ]]; then
    skipped_runs+=("$run")
    continue
  fi
  lock=$OUT_ROOT/$run/queue.lock
  if lock_alive "$lock"; then
    say "$run: another queue (process $(lock_pid "$lock")) is working on it, skipping"
    continue
  fi
  mkdir -p "$OUT_ROOT/$run"
  rm -f "$lock"  # stale: left by a queue that no longer runs
  # noclobber (-C) creates the lock only if it does not exist yet, so of two queues that reach the
  # same run at the same moment, only one gets it.
  if ! (set -C; echo "$$ $(proc_start $$)" > "$lock") 2> /dev/null; then
    say "$run: another queue took it just now, skipping"
    continue
  fi
  start=$(date +%s)
  # In the background with `wait`: bash runs the stop trap only between commands, and `wait` is the
  # one command a signal interrupts. Not inside an `if`, where bash would ignore run_one's `set -e`.
  (run_one "$run") > >(tee -a "$OUT_ROOT/$run/queue.log") 2>&1 &
  wait $!
  if [[ $? -eq 0 ]]; then
    say "$run: done in $(( ($(date +%s) - start) / 60 )) min"
    done_runs+=("$run")
  else
    say "$run: FAILED, see $OUT_ROOT/$run/queue.log"
    failed_runs+=("$run")
  fi
  rm -f "$lock"
done

say "queue finished: ${#done_runs[@]} done, ${#skipped_runs[@]} already done, ${#failed_runs[@]} failed${failed_runs[*]:+ (${failed_runs[*]})}"

if [[ -n $stop_with ]]; then
  for other in "$OUT_ROOT"/*/queue.lock; do
    if lock_alive "$other"; then
      say "not shutting down: another queue is still working on $(basename "$(dirname "$other")")"
      exit 0
    fi
  done
  say "shutting down"
  case $stop_with in
    # Both stop GPU billing and keep the disk and its files (storage is still billed). A stopped
    # vast.ai instance restarts only if its GPUs have not been rented by someone else meanwhile.
    vast) "$vastai" stop instance "$VAST_ID" --api-key "$VAST_KEY" ;;
    runpod) runpodctl stop pod "$RUNPOD_ID" ;;
    *) shutdown -h now || sudo shutdown -h now ;;
  esac
fi
[[ ${#failed_runs[@]} -eq 0 ]]
