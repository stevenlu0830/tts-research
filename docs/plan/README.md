# Implementation plan

How the study in the [project README](../../README.md) gets built, in twelve phases (0–11). Phases 0–4
run on the Mac and cost nothing. The GPU is rented only once the pipeline works end to end, so no
money is spent finding bugs. Weeks match the 12-week timeline in the project README and assume
roughly full-time work; part-time, stretch Phases 1–3 to about 4 weeks.

## At a glance

| Phase | Weeks | Where | Done when | Status |
| --- | --- | --- | --- | --- |
| [0. Decisions and setup](#phase-0-decisions-and-setup) | W1 (days 1–2) | Mac | Matcha's own pretrained model speaks a sentence on the Mac | Done |
| [1. Data pipeline](#phase-1-data-pipeline) | W1–W2 | Mac | Filelists for all 52 runs exist and pass automatic checks | Done |
| [2. Evaluation pipeline](#phase-2-evaluation-pipeline) | W2 | Mac | Reference scores on real recordings look sane | Done |
| [3. Training harness](#phase-3-training-harness) | W2–W3 | Mac | One command takes a config all the way to a row of metrics | Done |
| [4. Untrained baseline](#phase-4-untrained-baseline) | W3 (1 day) | Mac | Every metric has an untrained-model floor | Done |
| [5. Pilot](#phase-5-pilot) | W3 | vast.ai | Go/no-go decision, real time per run, step budget fixed | Done |
| [6. Main training grid](#phase-6-main-training-grid) | W4–W8 | vast.ai | 50 runs done, each with test audio and metrics | Done |
| [7. Analysis](#phase-7-analysis) | W6–W9 | Mac | Final figures, slope tests, a verdict on H1–H3 | Done |
| [8. Demo app](#phase-8-demo-app) | W7 (3–4 days) | Mac | The page plays a clip for every speaker, model and reference, using stand-in models | Done |
| [9. Demo with trained models](#phase-9-demo-with-trained-models) | W9 (1–2 days) | Mac | Every finished run plays from its trained model, with its test scores | Done |
| [10. Listening test](#phase-10-listening-test) | — | — | — | Dropped |
| [11. Writing](#phase-11-writing) | W9–W12 | Mac | Thesis submitted | First full draft written |

The main risks to the schedule are the speaker-balanced sampler and checkpoint selection in Phase 3,
and alignment in Phase 5. Everything else is routine scripting.

## Phase 0: Decisions and setup

**Decisions** (recorded in the project README):

- GPU: one RTX 4090 rented on RunPod. Changed in Phase 5 to one vast.ai instance with two RTX 4090s.
- Language: English only.
- Human listening test: not run; UTMOS measures naturalness.
- Pretrain-and-fine-tune stretch arm: undecided, first to be cut.

**Setup:**

- Private GitHub repo with the layout in the project README.
- Python 3.10 with pinned versions in `requirements.txt`, generated from `requirements.in`.
- Matcha-TTS vendored into `third_party/Matcha-TTS/` because the study modifies it. Every change is
  listed in `third_party/README.md`.
- Weights & Biases account for watching training from the Mac.

**Done when:** Matcha's pretrained VCTK multi-speaker checkpoint plus the universal HiFi-GAN vocoder
synthesize a sentence on the Mac (`scripts/phase0_check.sh`). This proves the install, the phoneme
converter (espeak-ng) and the vocoder all work.

## Phase 1: Data pipeline

1. **Download** Hi-Fi TTS (about 41 GB) to the Mac. Preprocessing needs no GPU, and the processed
   result is only about 4 GB to upload later.
2. **`speaker_stats.py`:** hours of usable audio per speaker. Pick targets A, B and C (clean audio,
   mixed gender); the other 7 become the pool. Output: `reports/1_speaker_stats.md`.
3. **`prepare_data.py`:**
   - keep clips of 1–15 s;
   - drop clips whose ASR transcript has CER above about 5–10% (Whisper runs fast on Apple Silicon);
   - convert to mono, resample to 22.05 kHz, trim silence, normalize loudness;
   - convert text to phonemes.
4. **`make_splits.py`:**
   - lock 50 dev and 100 test sentences per target first;
   - then build the nested 10/30/60/120-minute subsets with a fixed seed;
   - build the second 10-minute subset from unused clips;
   - take 2 h per pool speaker.
5. **`make_filelists.py`:** `path|spk_id|text` for G3 and G+, `path|text` for S. Compute each run's
   mel mean and standard deviation.
6. **`check_data.py`:** automatic checks that every smaller subset is inside the larger one,
   durations are within ±2% of target, no dev or test text appears in any training set, and speaker
   IDs are consistent.

**Done when:** `check_data.py` passes for all 52 run configurations.

**Progress:** done. `check_data.py` passes for all 52 run configurations (25 data configurations
in `configs/data/`, runs in `configs/runs.csv`). Whisper rejected 0.6–2.4% of clips per speaker
(`reports/1_prepare_data.md`); every split is within 0.3% of its target length (`splits/summary.md`);
mel statistics per configuration are in `reports/1_data_configs.md`.

## Phase 2: Evaluation pipeline

Build this before any training.

1. **`evaluate.py`:** takes a folder of clips plus their texts and returns one CSV row per clip with:
   - WER and CER (HuBERT-large CTC, text normalized, scored with `jiwer`), with Whisper as a second
     check;
   - SIM (WavLM-large and ECAPA-TDNN);
   - UTMOS;
   - MCD and log-F0 error.

   Reuse existing implementations of these metrics where possible rather than writing new ones; it
   saves time and keeps the numbers comparable to published work.
2. **Real-recording references:** WER of the real test recordings, the same-speaker SIM ceiling, the
   different-speaker SIM floor, and UTMOS.
3. **Vocoder-only reference:** convert real recordings to mel spectrograms and back through HiFi-GAN,
   then score them. This is the best result any model in this setup can reach.

**Done when:** real-recording WER is low (a few percent), same-speaker SIM is clearly above
different-speaker SIM, and the vocoder-only result sits just below the real recordings. If any of
these fails, the metric setup is wrong, not the models.

**Progress:** done. `scripts/eval_references.py` passes all 21 checks (`reports/2_eval_references.md`):

- Real-recording WER (HuBERT) is 1.4%, 1.6% and 0.7% for A, B and C.
- Same-speaker SIM (WavLM) is 0.55–0.72, against a different-speaker floor of 0.07–0.08. No other
  speaker comes closer than 0.19.
- Vocoder-only is 0.1–0.2 WER points, 0.03–0.04 SIM and 0.3–0.4 UTMOS below the real recordings,
  with MCD 3.2 dB and log-F0 RMSE 0.17 (mostly pitch-tracker octave jumps; see the report's notes).

For Phase 3:

- `synthesize.py` must vocode exactly as `eval_references.vocode` does (Matcha's `to_waveform`,
  denoiser strength 0.00025, 22.05 kHz PCM_24), or the vocoder-only reference no longer bounds the
  models.
- `select_checkpoint.py` can call `evaluate.score(clips, metrics=["wer", "sim"])` on the dev clips.
  SIM never compares a clip with the recording of its own sentence, so dev scoring is fair.

## Phase 3: Training harness

**Changes to Matcha-TTS** (keep them small and list each one in `third_party/README.md`):

- **Count training in steps, not epochs.** At 10 minutes an epoch is only a few steps. Set
  `max_steps`, run validation every N steps, and save a checkpoint every 10k steps, keeping all of
  them.
- **Speaker-balanced sampler** for G3 and G+, so the 14 h pool doesn't drown out a 10-minute target.
  This is the one real code change.
- **Configurable per run:** `n_spks` (1, 3 or 10), seed, and per-run statistics, all set from config.

**Scripts:**

- **`make_grid.py`:** writes the 52 run configs (50 main + 2 pilot) from one table of arms, speakers,
  levels, seeds and subsets.
- **`select_checkpoint.py`:** synthesizes the 50 dev sentences at each checkpoint, scores dev WER, and
  keeps the best (ties broken by SIM).
- **`synthesize.py`:** generates the test sentences with fixed settings for every run: Matcha's
  default sampling steps and temperature, speaking rate 1.0, and a fixed seed per sentence.
- **`run_queue.sh`:** for each unfinished run: train → select checkpoint → synthesize → evaluate →
  copy results. Resumes from the latest checkpoint, skips finished runs, and shuts the machine down
  at the end.

**Done when:** a CPU smoke test (300 steps on a 2-minute slice, one S run and one G+ run) shows the
loss falling and produces a metrics row. The audio will be garbage at that point; the test is of the
plumbing, not the quality.

**Progress:** done. `scripts/smoke_test.py` passes all 7 checks on the M4 Pro in 20 minutes: 7 minutes
for the S run and 11 for G+, about 5 of each for training:

| Run | Training loss (first → last 5 logged steps) | Validation loss (step 100 → 300) | Metric row |
| --- | --- | --- | --- |
| S-A, 10 min config, 2 min slice | 4.37 → 3.52 | 3.49 → 3.29 | written (WER 116%, UTMOS 1.27: noise, as expected) |
| G+, 10 min config, 2 min per speaker | 4.73 → 3.49 | 3.64 → 3.44 | written (WER 107%, UTMOS 1.27) |

Also tested: a finished run is skipped; a run stopped mid-training (SIGTERM, as when a pod is
stopped) is reported as unfinished and resumes from `last.ckpt` on the next start of the queue; the
balanced sampler gives every G+ speaker exactly 10% of samples and uses all of a small speaker's
clips evenly. Two fixes to upstream Matcha were needed besides the planned ones (seed 0 was never
seeded; matplotlib 3.10 broke the validation plots); all are in `third_party/README.md`.

For the pilot (Phase 5):

- `configs/training.yaml` holds the step budget: 150k for main runs, confirmed by the pilot
  ([Phase 5 result](#pilot-result)), and 200k for the two pilot runs, so the point where dev WER
  stops improving falls inside them.
- Each kept checkpoint is about 250 MB (weights plus optimizer state): 15 per 150k-step run, about
  3.8 GB per run and about 190 GB for all 52 if none are deleted. Size the instance's disk for that
  (on vast.ai it cannot be grown later), or delete all but the selected checkpoint after each run.
- The pilot's commands are in [Phase 5](#phase-5-pilot); its loss and dev-WER curves end up in
  `results/<run>/train_metrics.csv` and `selection.csv`.

## Phase 4: Untrained baseline

Score a Matcha model that has had no training at all: random weights, sent through the same
synthesize → evaluate chain as every trained run. This answers "what does a model that learned
nothing score?" and gives every metric a bottom reference, to go with the real-recording ceiling and
the vocoder-only best case from Phase 2. It needs no GPU: nothing is trained, and synthesis and
scoring run on the Mac.

Why it is worth a day:

- **A floor for every metric.** WER has a natural worst case (about 100%), but SIM, UTMOS, MCD and
  log-F0 error do not. The floor shows where "learned nothing" sits on each scale, so Phase 7 can
  say how far a run got from it, not only how far it is from the real recordings.
- **A rule for "did not converge".** The risk table in the project README expects S models at
  10–30 min to produce noise. A run whose test scores fall inside the untrained models' range counts
  as non-converged, by a rule fixed before any GPU result is seen.
- **A check on what the metrics give for free.** Each model turns its output back into a mel
  spectrogram with its own run's mel mean and standard deviation, so even random weights produce
  roughly the target speaker's average spectrum. If untrained SIM sits clearly above the
  different-speaker floor (0.07–0.08), part of SIM comes from those statistics rather than from
  learning, and normalized SIM in Phase 7 should use the untrained score as its floor.
- **A test of the pipeline on bad audio.** A random duration predictor probably gives one or two
  frames per phoneme, so clips will be well under a second long. Trained runs that fail produce the
  same kind of clip; better to find out now whether UTMOS, F0 extraction or MCD's alignment break on
  them.

Steps:

1. **`untrained_baseline.py`:** for each model shape, build Matcha with random weights from a real
   run config and save it as a step-0 checkpoint: S-A, S-B and S-C (`n_spks` 1, each with its
   target's own mel statistics), G3 (`n_spks` 3) and G+ (`n_spks` 10), each with seeds 1 and 2 for
   the random weights. That makes 10 models. Use the 10-minute configs; mel statistics barely differ
   between levels.
2. **Synthesize** each model's test sentences with `synthesize.py`, using the same fixed settings as
   every trained run.
3. **Score** them with `evaluate.py` on every metric. Write `reports/4_untrained_baseline.md` with the
   mean and range of each metric per arm and target, plus clip lengths, and keep the per-clip CSVs
   as for the Phase 2 references.

**Done when:** all 10 untrained models have test metrics in `reports/4_untrained_baseline.md`, every
metric gives a number for every clip (or each failure is understood and handled), WER is near or
above 100%, and UTMOS is near the bottom of its scale (the smoke test's 300-step models scored
about 1.3).

**Progress:** done. `scripts/untrained_baseline.py` passes all 4 checks in about an hour on the M4
Pro (1,800 clips; synthesis takes a few minutes on the CPU, the rest is scoring). Each untrained
model is the real run's own step-0 state (same config, seed and order of instantiation as
`matcha/train.py`), so the floor belongs to exactly the models that are trained later. Per target,
over the six untrained models (S, G3, G+; two seeds):

| Target | HuBERT WER | WavLM SIM (other-speaker floor) | UTMOS | MCD | log-F0 RMSE |
| --- | --- | --- | --- | --- | --- |
| A | 100% | 0.027 (0.081) | 1.34 | 16.5 dB | 0.92 |
| B | 100% | 0.036 (0.070) | 1.36 | 17.8 dB | 0.79 |
| C | 100% | 0.054 (0.081) | 1.37 | 18.8 dB | 0.90 |

What it showed:

- **Clips are not sub-second.** They run 0.66–10.4 s (mean 3.0 s, real 4.6 s): Matcha puts a blank
  token between phonemes, so the text is twice as long as the phonemes, and the random duration
  predictor gives each token one or more frames. No clip fell below evaluate.py's 0.1 s limit, and
  every metric scored every clip except 2 of 1,800 log-F0 values (no frame voiced in both clips
  after alignment, which ESPnet reports as NaN). The pipeline handles failed-run audio.
- **SIM comes from learning, not from the mel statistics.** Untrained SIM sits *below* the
  different-speaker floor for every target and both SIM models, so normalized SIM in Phase 7 keeps
  the different-speaker floor. An untrained model lands slightly below 0 on that scale.
- **HuBERT hears nothing** (an empty transcript for 88% of clips), so WER is pinned at 100% and
  cannot tell degrees of failure apart. Whisper invents "Thank you." for half the clips instead.
- **log-F0 RMSE is a weak floor:** 0.6–1.25 across untrained models, because the pitch tracker
  finds pitch in noise at random. Read it alongside MCD, not on its own.
- **Rule for "did not converge"**, fixed now: a run is *at the untrained level* for a target when
  its test UTMOS and WavLM SIM are both no better than the best untrained model for that target
  (A: UTMOS 1.38, SIM 0.046; B: 1.39, 0.072; C: 1.44, 0.074; in
  `reports/untrained_baseline/floor.csv`). Such runs are non-converged and plotted as "learned
  nothing". WER is left out because it is pinned at 100%. The README's 50% dev-WER rule still
  applies to every run.

## Phase 5: Pilot

The first GPU rental: one [vast.ai](https://cloud.vast.ai/create/) instance with **two RTX 4090s**.
This replaces Phase 0's single RunPod 4090. The price per GPU-hour is about the same, and the two
pilot runs train side by side, one per GPU, so the pilot takes half the time.

**Renting the instance** (vast.ai's Create page, filtered to 2× RTX 4090):

- **On-demand**, not interruptible: an interruptible instance is paused when someone outbids it.
- A **verified** host with **at least 16 CPU cores** and 64 GB of RAM. Each run has 8 data-loading
  workers, so two runs need 16 cores, and four runs (two per GPU) need 32.
- **Max CUDA 12.8 or newer**: `requirements.txt` installs PyTorch 2.8 built for CUDA 12.8.
- **Disk: 100 GB.** It is fixed when the instance is created and cannot be grown later. The two
  200k-step pilot runs keep about 10 GB of checkpoints. The Python environment, data and evaluation
  models take about 25 GB. Phase 6 needs about 300 GB, so it gets its own instance (see step 5).
- vast.ai's **PyTorch template** with direct SSH. Add your SSH public key to vast.ai before creating
  the instance.
- Check the live price before renting. The cost estimates below assume $0.30–0.60 per GPU-hour.

**Steps:**

1. **Set up and run the smoke test.** Connect with the instance's direct SSH command (under its
   Connect button); vast.ai opens a tmux session, so a dropped connection does not stop anything.
   Install the system packages:

   ```bash
   apt-get update && apt-get install -y espeak-ng build-essential rsync
   mkdir -p /workspace/tts
   ```

   From the Mac, in the repo folder, upload the code and the processed data together (about 4 GB).
   Copying from the Mac means the rented machine never needs your GitHub login. The raw dataset,
   outputs, checkpoints and the Mac's own environment and compiled files stay behind:

   ```bash
   rsync -avP -e "ssh -p <port>" --exclude .venv --exclude hi_fi_tts_v0 --exclude outputs \
     --exclude checkpoints --exclude data/cache --exclude data/logs --exclude __pycache__ \
     --exclude '*.so' --exclude '*.egg-info' --exclude .DS_Store ./ root@<ip>:/workspace/tts/
   ```

   Back on the instance:

   ```bash
   cd /workspace/tts
   pip install uv
   uv venv --python 3.10 .venv && uv pip install --python .venv -r requirements.txt
   uv pip install --python .venv vastai   # lets run_queue.sh stop the instance when it finishes
   .venv/bin/wandb login
   bash scripts/phase0_check.sh           # also downloads the HiFi-GAN vocoder that synthesis uses
   ```

   `nvidia-smi` must list both GPUs, and `.venv/bin/python scripts/smoke_test.py --gpu` must pass
   9/9 (7/7 before the demo export was added in Phase 6). With `--gpu` it trains on the GPU in
   mixed precision, as the real runs do. The Mac version trains on the CPU. The first run also
   downloads the 6 GB of evaluation models.
2. **Train S-A at 10 min and G+ at 10 min at the same time, one per GPU**, each in its own tmux
   window:

   ```bash
   GPU=0 SHUTDOWN=0 TRAIN_OVERRIDES="logger=tensorboard_csv_wandb" bash scripts/run_queue.sh pilot_s_a_010_seed0
   GPU=1 SHUTDOWN=0 TRAIN_OVERRIDES="logger=tensorboard_csv_wandb" bash scripts/run_queue.sh pilot_gp_010_seed0
   ```

   `SHUTDOWN=0` keeps the instance running when the runs finish, for step 3 and for copying results.
   Watch alignment (the attention images in TensorBoard or W&B), loss and dev WER over time. W&B is
   optional: leave out `TRAIN_OVERRIDES` to log to TensorBoard and CSV only. To see TensorBoard on
   the Mac, start it on the instance on a free port (vast.ai's own portal holds 6006):
   `.venv/bin/tensorboard --logdir outputs/runs --port 6010`, then tunnel it with
   `ssh -N -p <port> -L 6010:localhost:6010 root@<ip>` and open http://localhost:6010.
   `select_checkpoint.py --run <run> --interim` scores the checkpoints saved so far while a run is
   still training, to see whether dev WER has flattened.
3. **Measure:**
   - Steps per second, with `scripts/step_rate.py pilot_s_a_010_seed0 pilot_gp_010_seed0` (10
     minutes, validation pauses included). It also shows each GPU's memory use and load.
   - The step at which dev WER stops improving: `results/<run>/selection.csv` once a run finishes.
   - Whether two runs per GPU pay off. When the pilot runs are past 20k steps, start a throwaway
     third run on GPU 0 for about half an hour:

     ```bash
     CUDA_VISIBLE_DEVICES=0 .venv/bin/python third_party/Matcha-TTS/matcha/train.py --config-dir "$PWD/configs" \
       experiment=s_b_010_seed1 hydra.run.dir=outputs/pair_test/train trainer.max_steps=20000
     ```

     Then run `step_rate.py pilot_s_a_010_seed0 outputs/pair_test/train`. If the two runs' rates
     added together beat the solo rate by more than about 1.2×, Phase 6 runs two per GPU (see
     [Speeding up Phase 6](#speeding-up-phase-6)). Stop the test run with Ctrl-C and delete
     `outputs/pair_test/`.
4. **Copy back to the Mac** `results/` and each pilot run's selected checkpoint (its path is in
   `outputs/runs/<run>/select/best.txt`, about 250 MB each). The demo app's pilot option (Phase 8)
   needs them.

   ```bash
   rsync -avP -e "ssh -p <port>" root@<ip>:/workspace/tts/results/ results/
   for r in pilot_s_a_010_seed0 pilot_gp_010_seed0; do
     ckpt=$(ssh -p <port> root@<ip> "cat /workspace/tts/outputs/runs/$r/select/best.txt")
     rsync -avPR -e "ssh -p <port>" root@<ip>:/workspace/tts/./$ckpt \
       root@<ip>:/workspace/tts/./outputs/runs/$r/select/best.txt \
       root@<ip>:/workspace/tts/./outputs/runs/$r/train/tensorboard \
       root@<ip>:/workspace/tts/./outputs/runs/$r/test ./
     rsync -avPRm -e "ssh -p <port>" --include='*/' --include='*.csv' --include='*.tsv' --include='*.yaml' \
       --exclude='*' root@<ip>:/workspace/tts/./outputs/runs/$r/select root@<ip>:/workspace/tts/./outputs/runs/$r/train/csv ./
   done
   ```

   The second loop copies each checkpoint's per-clip dev scores and the CSV training logs, which
   `pilot_report.py` needs (a few MB).
5. **Destroy the instance**; do not just stop it. A stopped vast.ai instance is still billed for its
   disk, and it restarts only if nobody else has rented its GPUs in the meantime. Phase 6 rents a
   fresh 2× 4090 instance with about 300 GB of disk and repeats step 1. That takes about 30 minutes.
6. **Write the pilot report** on the Mac: `.venv/bin/python scripts/pilot_report.py` writes
   `reports/5_pilot.md` with the figures in `reports/pilot/`: dev WER and SIM per checkpoint, loss
   curves, S-A against G+ on target A's test set, the go/no-go checks and the step budget.

**Go/no-go:**

- **Go** if G+ at 10 min is intelligible and the pipeline ran on the cloud without help. Fix the step
  budget at about 1.5× the point where dev WER stopped improving (`max_steps` in
  `configs/training.yaml`, then rerun `make_grid.py`), and recompute the total cost.
- **No-go** if alignment fails even for G+: switch every arm to FastSpeech2 with MFA alignments. This
  costs about one extra week.
- Also decide on the optional 5-minute level here (decided: not added, see below).

### Pilot result

Run on 10–11 November 2026; the full report with figures is [reports/5_pilot.md](../../reports/5_pilot.md).

- **Go.** Both runs trained 200k steps and went through selection, test synthesis and evaluation on
  the cloud. G+ at 10 min is as intelligible as the vocoder allows: test HuBERT WER 1.25%, 1.76% and
  1.18% on A, B and C, against 1.47%, 1.84% and 0.86% for vocoder-only. Alignment worked in both
  arms, so the FastSpeech2 fallback is not needed. S-A at 10 min is intelligible too (2.88%).
- **Step budget: 150k** (`max_steps` unchanged, so the run configs did not change). Pooled dev WER
  flattened at 50k (S-A) and 70k (G+), so the rule "1.5× the WER plateau" alone gives 110k. But G+'s
  dev SIM kept rising on every target until 130–150k, and a budget that stops the multi-speaker arms
  while their similarity still improves would bias the comparison against them. The budget is
  therefore the larger of 1.5× the WER plateau and the SIM plateau. G+ gains at most 0.009 SIM
  between 150k and 200k.
- **Speed.** The runs first trained at 2.7 steps per second with the GPUs at 5–15% load. The cause
  was Matcha's logging of every parameter's gradient norm, about 300 GPU-to-CPU waits per step;
  logging only the total norm (listed in `third_party/README.md`) raised it to 4.0 (S-A) and 4.5
  (G+) steps per second. One run still leaves the GPU partly idle, because the alignment search
  (MAS) runs on the CPU every step.
- **Two runs per GPU pay off.** Measured with a third run on a busy GPU for 10 minutes: S-A + S-B
  together 3.97 + 4.37 = 8.3 steps per second (2.1× one run), peaking at 14.4 GB; G+ + G+ together
  4.25 + 4.08 = 8.3 (1.8×), but peaking at 23.8 of 24.6 GB, too close to running out. So Phase 6
  runs two queues per GPU, and `run_queue.sh` never trains two G3/G+ runs on the same GPU.
- **Time after training:** checkpoint selection took 15 min (S-A, 50 dev sentences × 20
  checkpoints) and 27 min (G+, 150 × 20); test synthesis and evaluation 4 and 9 min. With 15
  checkpoints per 150k-step run that is about 0.25 h per S run and 0.45 h per G3/G+ run.
- **A first look at the question** (one seed, so a preview only): on target A's test set G+ beats
  S-A on WER, SIM (0.688 against 0.664) and UTMOS (4.03 against 3.60); S-A is slightly closer on
  MCD.
- **Practical lessons:** the W&B login page was blocked in the browser, so the pilot logged to
  TensorBoard and CSV only. A 100 GB disk was enough. A stopped Mac does not stop the training: it
  runs in tmux on the instance.

**Decided: no 5-minute level** (2026-11-11). S-A at 10 min is already close to the vocoder ceiling
on WER, so a 5-minute level would have been the only way to look for the specialized model's
breakdown point below 10 minutes. It would have added 10 runs (about 1.1 days and $25) and a change
to the Phase 1 subsets; the grid stays at 10–120 minutes instead. Consequence for the thesis: if the
main grid confirms the pilot, H3 is answered as "no breakdown between 10 and 120 minutes", the
breakdown point (if any) lies below the tested range, and that is stated as a limitation. The
comparison then rests on how far each arm stays from the ceiling (WER, SIM, UTMOS), not on
intelligible against unintelligible.

## Phase 6: Main training grid

Run in priority order, so that a budget or time cut still leaves a complete story:

1. Seed 1, all arms, at **10 and 120 min**: the two extremes already answer H1 and H3.
2. Seed 1 at **30 min**, then **60 min**.
3. Seed 2 for everything.
4. The second 10-minute subset.
5. The stretch arm, if in scope.

Run it on a fresh 2× RTX 4090 vast.ai instance with about 300 GB of disk, at least 32 CPU cores and
at least 64 GB of RAM, set up as in Phase 5 step 1. The disk, estimated from the pilot's file sizes:
about 175 GB of checkpoints (15 per run plus `last.ckpt`, 210–240 MB each, none deleted), 20 GB of
dev clips kept by checkpoint selection, 16 GB of demo models, 5 GB of test audio and logs, and 25 GB
for the environment, data and evaluation models: about 240 GB, so 250 GB would leave too little room
(it cannot be grown later, and a full disk crashes all four runs at their next checkpoint).

Start four queues, two per GPU, all on the same `configs/queue.txt`. From the Mac, each in its own
tmux window on the instance:

```bash
ssh -p <port> root@<ip> "tmux new-window -d -n q0a 'cd /workspace/tts && GPU=0 bash scripts/run_queue.sh; exec bash'"
ssh -p <port> root@<ip> "tmux new-window -d -n q0b 'cd /workspace/tts && GPU=0 bash scripts/run_queue.sh; exec bash'"
ssh -p <port> root@<ip> "tmux new-window -d -n q1a 'cd /workspace/tts && GPU=1 bash scripts/run_queue.sh; exec bash'"
ssh -p <port> root@<ip> "tmux new-window -d -n q1b 'cd /workspace/tts && GPU=1 bash scripts/run_queue.sh; exec bash'"
```

Each run is locked while a queue works on it, so the queues take turns through the list in priority
order and stage 1 still finishes first. Two G3/G+ runs never share a GPU (the pilot measured two G+
runs at 23.8 of 24.6 GB): a queue whose GPU already trains one takes the next S run instead and
returns to the skipped run afterwards. The last queue to finish stops the instance. Add
`TRAIN_OVERRIDES="logger=tensorboard_csv_wandb"` to send the curves to W&B as well.

Every day or two, copy `results/` and `checkpoints/demo/` back to the Mac (on the Mac, in the repo
folder) and track GPU-hours spent against the budget:

```bash
rsync -avP -e "ssh -p <port>" root@<ip>:/workspace/tts/results/ results/
rsync -avP -e "ssh -p <port>" root@<ip>:/workspace/tts/checkpoints/demo/ checkpoints/demo/
```

A stopped instance restarts only if its GPUs are still free, so results left only on its disk can be
out of reach for a while. Use the waiting time to draft the Method chapter.

**Done when:** all 50 runs have a selected checkpoint, test audio and metric rows. Runs that didn't
converge are recorded, not deleted. Before any checkpoint is deleted, `run_queue.sh` exports the
weights for the demo app (Phases 8 and 9): the selected checkpoint of every run, and every 10k-step
checkpoint of the 10 seed-1 runs at 10 and 120 min. This is `scripts/export_demo_models.py`, run for
each run after evaluation and before `collect_results.py` marks it done (added before Phase 6
started; see [Phase 8](#phase-8-demo-app) step 2).

**Progress:** done. All 50 runs finished and were copied back to the Mac (`results/<run>/` and
`results/summary.csv`, plus the demo weights in `checkpoints/demo/`). Two runs did not converge, both
S-C at 10 min with seed 2 (one per 10-minute subset); they are kept and marked. Phase 7's checks
confirm every run scored all of its test sentences.

### Expected training time

Measured in the pilot (see [Pilot result](#pilot-result)). Every run gets the same 150k steps, so
training time is about the same for every arm: a 10-minute S run takes as long as a 120-minute G+
run.

| Step per run, two runs sharing a GPU | S run | G3/G+ run |
| --- | --- | --- |
| Training: 150k steps at about 4.1 steps per second | 10.2 h | 10.2 h |
| Checkpoint selection (15 checkpoints), test synthesis, evaluation | 0.25 h | 0.45 h |
| **Total per run** | **≈ 10.5 h** | **≈ 10.7 h** |

Four runs train at once (two per GPU), so the 50 runs (30 S, 20 G3/G+) take about
(30 × 10.5 h + 20 × 10.7 h) / 4 ≈ 132 hours of instance time.

| Stage (four runs at a time on 2× 4090) | Runs | Running time |
| --- | --- | --- |
| 1. Seed 1 at 10 and 120 min | 10 | ~1.1 days |
| 2. Seed 1 at 30 and 60 min | 10 | ~1.1 days |
| 3. Seed 2, all levels | 20 | ~2.2 days |
| 4. Second 10-min subset, 2 seeds | 10 | ~1.1 days |
| **Main grid** | **50** | **≈ 5.5 days** |
| Margin for crashes and reruns (+20%) | — | ~1.1 days |
| **Total** | | **≈ 6.6 days** |
| 5. Stretch arm (optional) | | ~1.1 days |

At the pilot instance's price ($0.95 per hour for both GPUs) that is about $125 for the main grid
and about $150 with the margin, plus disk. The rule on the GPUs costs almost nothing: the 20 G3/G+
runs need 214 hours of one slot, and two slots for them (one per GPU) cover that in 107 hours,
less than the 132 hours the grid takes anyway.

### Speeding up Phase 6

| Setup (50 runs, 150k steps) | Instance hours | Finishes in | Cost at $0.95/h |
| --- | --- | --- | --- |
| 2 GPUs, 1 run each (about 4.3 steps/s per run) | ~252 | ~10.5 days | ~$240 |
| **2 GPUs, 2 runs each (chosen)** | **~132** | **~5.5 days** | **~$125** |

- **Two runs per GPU (chosen).** Measured in the pilot at 1.8–2.1× the steps per second of one run.
  It needs 32 CPU cores for four runs' data loading.
- **Caching mel spectrograms** is not pursued: what still leaves the GPU idle is the alignment search
  on the CPU, not data loading.

Disk is billed separately on vast.ai, per GB per month, for as long as the instance exists, stopped
or not: the offer shows the rate. Destroy each instance once its results are copied back.

## Phase 7: Analysis

1. Merge the per-clip CSVs. Compute excess WER (model WER minus real-recording WER), normalized SIM
   ((SIM − floor) / (ceiling − floor), with the untrained SIM from Phase 4 as the floor if it is
   higher than the different-speaker floor) and failure rate (share of sentences with WER above
   50%). Mark runs whose test scores fall inside the untrained range as non-converged.
2. Fit the slope per halving of data for each arm and speaker, and the mixed model
   `metric ~ arm * log2(minutes) + (1 | speaker) + (1 | sentence)`. The `arm × log2(minutes)`
   interaction is the test of H1.
3. Bootstrap confidence intervals over sentences; show the spread across seeds and subsets.
4. Compute the data-efficiency ratio (minutes each arm needs to reach a fixed quality bar) and the
   breakdown points.
5. Make the figures: metric against minutes, the gap plot, the slope table. Draw the untrained
   floor and the real-recording ceiling as reference lines.

**Done when:** each hypothesis has a verdict backed by a number with a confidence interval.

**Progress:** done. `scripts/analyze.py` writes [reports/7_analysis.md](../../reports/7_analysis.md) and
its figures and CSVs in `reports/analysis/` in about a minute on the Mac, and passes all 5 of its
checks (all 50 runs present, every test sentence scored, pooled scores equal Phase 6's summary).
Decisions made while doing it:

- **Normalized SIM keeps the different-speaker floor:** the untrained models' mean SIM is lower for
  every target, as Phase 4 predicted.
- **Mixed model:** fitted with `statsmodels` (added to `requirements.in`), with crossed random
  effects for speaker and sentence. The planned model counts 100 clips from one trained model as 100
  independent results, so three more fits check it: with a random shift per trained model and target
  (seed-to-seed variation; the interval to trust), with the second subset added, and without the two
  non-converged runs.
- **Intervals:** 2,000 paired bootstrap draws over test sentences, the same draws for every run.
  Seed spread is shown next to them: for WER, seeds move results less than the choice of sentences
  does; for SIM and UTMOS, they move them more.
- **Data-efficiency ratio:** the fewest minutes at which an arm *first* reaches a bar (excess WER
  ≤ 1 point, normalized SIM ≥ 0.9, plus a stricter and a looser bar), because G+'s SIM curve is not
  monotone.

Verdicts (numbers and intervals in the report):

| Hypothesis | Verdict | Headline number |
| --- | --- | --- |
| H1: generic degrades more slowly | Supported | S loses 5.6 more WER points per halving than G+ (95% CI 1.2–10.1, seed-aware); also faster on SIM and UTMOS. The direction holds on all three targets. |
| H2: G+ beats G3 at 10–30 min, converges by 120 | Partly supported | At 10 min G+ − G3 = 0.8 WER points better (0.4–1.2) on both subsets, and 0.36 UTMOS; SIM advantage flips on subset b; at 120 min G3 is ahead on SIM. |
| H3: S breaks down between 10 and 30 min | Supported for target C only | S-C at 10 min: 2 of 4 runs above 50% WER (96% and 99%); every S run at most 3% WER from 30 min up, S-A/S-B under 6% even at 10 min. |

Two findings to carry into the thesis: S-C at 10 min succeeds or fails depending on the seed, and
G+ gets slightly *less* similar with more target data (likely the fixed 150k-step budget: at 120
min it sees each target clip only about 150 times).

## Phase 8: Demo app

A web page, run on the Mac, where you type any text, pick a target speaker and a model, and hear
that model say it. It is not part of the study's results; it is a way to show them (to a supervisor,
at the defence) and to listen to the models beyond the 100 fixed test sentences. It is split into two
phases because the trained models only exist after Phase 6: this phase builds and tests the app with
stand-in models during the Phase 6 waiting time, and [Phase 9](#phase-9-demo-with-trained-models)
swaps in the trained ones.

**What the page offers:**

| Choice | Options |
| --- | --- |
| Text | Free text, up to about 500 characters, or a test sentence picked from a list |
| Speaker | A, B or C |
| Model | Independent, G3 or G+, each untrained or at 10, 30, 60 or 120 min (15 options), plus Matcha's pretrained VCTK model |
| Advanced (hidden by default) | Seed, 10-minute subset, training step |
| References (test sentences only) | The real recording and its vocoder-only copy |

How a main-menu choice maps to a trained run (seed 1, first 10-minute subset, selected checkpoint):

| Model | Speaker A | Speaker B | Speaker C |
| --- | --- | --- | --- |
| Independent at *N* min | `s_a_<NNN>_seed1` | `s_b_<NNN>_seed1` | `s_c_<NNN>_seed1` |
| G3 at *N* min | `g3_<NNN>_seed1`, speaker ID of A | same model, ID of B | same model, ID of C |
| G+ at *N* min | `gp_<NNN>_seed1`, speaker ID of A | same model, ID of B | same model, ID of C |

`<NNN>` is the level in three digits (010, 030, 060, 120). That is 36 combinations served by 20 models
(12 Independent, 4 G3, 4 G+).

**Extra models and references,** most useful first:

- **Untrained** (Phase 4), as a level of its own in each arm: the random-weight step-0 model
  (`outputs/untrained/<arm>_010_seed1/step_0000000.ckpt`), the "learned nothing" floor. It is
  already on the Mac.
- **Real recording and vocoder-only copy** (Phase 2): they exist only for the fixed test sentences,
  so picking a test sentence from the list fills the text box and adds two players next to the
  model's clip: the speaker's own recording and its HiFi-GAN copy
  (`outputs/eval_references/vocoder/`), the best any model here can reach.
- **Matcha's pretrained VCTK model** (Phase 0, `checkpoints/pretrained/matcha_tts/matcha_vctk.ckpt`):
  fully trained by Matcha's authors, so it shows what good Matcha output sounds like. It speaks with
  VCTK's 108 speakers, not A, B or C, so choosing it swaps the speaker choice for a VCTK speaker
  number, and the page says it cannot be compared with the targets on speaker likeness.
- **Advanced options,** behind a switch so the main menu stays simple:
  - *Seed:* 1 (default) or 2, the same run trained again from a different random start. Shows how
    much a model changes from training randomness alone.
  - *10-minute subset:* first (default) or second (`<arm>_010b_seed*`), the 10-minute models trained
    on a different 10 minutes of audio. Shows whether *which* clips were used matters.
  - *Pilot:* seed 0, only for S-A and G+ at 10 min, the two Phase 5 runs trained for 200k steps.
  - *Training step:* the selected checkpoint (default) or any 10k-step checkpoint, to hear a model
    learn over time. Only for the 10 seed-1 runs at 10 and 120 min (every arm and target at the two
    extremes); keeping every step for all runs would take too much disk.
- **If in scope after the pilot:** the pretrain-and-fine-tune stretch arm (the 5-minute level was
  not added). Its runs appear in `configs/runs.csv` if it is added, and the model table picks them
  up from there, so nothing extra is built for them.

Disk on the Mac, at about 73 MB per weights-only checkpoint: the selected checkpoint of all 52 runs
is about 3.8 GB; every 10k-step checkpoint of the 10 runs above (15 per run at 150k steps) is about
11 GB more.

**Decisions:**

- **Default: seed 1, first subset, selected checkpoint.** Seed-1 runs are trained first in Phase 6,
  so they are ready earliest. Everything else is an advanced option.
- **[Gradio](https://www.gradio.app/) for the page.** It is a Python library that builds a page with a
  text box, menus and an audio player in a few dozen lines and calls the existing Python code
  directly, so there is no separate JavaScript frontend or API server to write. It serves the page at
  `http://localhost:7860`. Add it to `requirements.in` and regenerate `requirements.txt`; if that
  changes the pinned torch or numpy versions, put Gradio in its own virtual environment instead.
- **Local only.** No public share link: the models imitate real people's voices.
- **On the Mac's CPU,** for the same reason as `synthesize.py` (Apple's GPU keeps memory for every
  new input length). Phase 4 synthesized 1,800 clips on the CPU in a few minutes, so one sentence
  takes well under a second.
- **Exactly the study's synthesis settings,** so the page plays what was evaluated: the same text
  conversion (`data_utils.phonemize`, espeak-ng via Matcha's `english_cleaners2`, then the
  checkpoint's own cleaners) and the same fixed settings as `synthesize.py` (10 ODE steps,
  temperature 0.667, speaking rate 1.0, HiFi-GAN with the denoiser). The noise seed comes from the
  text, so the same sentence starts from the same noise in every model: differences you hear come
  from the models, and generating twice gives the same audio. The VCTK model gets the same settings.

**Steps:**

1. **Share one synthesis function.** Move the body of `synthesize.py`'s loop into a function
   (phonemes, speaker ID and seed in, waveform out) that both `synthesize.py` and the app call, so
   the two cannot drift apart. `synthesize.py`'s output must not change (checked in step 5).
2. **`export_demo_models.py`:** copy a checkpoint to `checkpoints/demo/` without the optimizer state:
   about 73 MB instead of 250 MB, like the Phase 4 step-0 checkpoints. Keep what
   `synthesize.load_model` reads (the weights and both sets of hyperparameters). For every run it
   exports the selected checkpoint (from `select/best.txt`) as `<run>.ckpt`; for the 10 seed-1 runs
   at 10 and 120 min it also exports every 10k-step checkpoint as `<run>/step_<N>.ckpt`.
   **Done before Phase 6** (2026-11-11), so it runs on the pod before any checkpoint can be
   deleted: `run_queue.sh` calls it for each run after evaluation, and `smoke_test.py` checks it.
   The two pilot models are exported on the Mac (73 and 84 MB); audio synthesized from them is
   identical, sample for sample, to audio from the full training checkpoints.
3. **Model table** (`demo_models.py`, or inside the app): for every combination of speaker, arm,
   level, seed, subset and step, the run name, speaker ID, checkpoint and status:
   - *trained*, when the exported checkpoint exists;
   - *stand-in*, the Phase 4 random-weight model of the same arm and target. It has the real model's
     shape and speaker IDs, so all the wiring can be tested, but it outputs noise;
   - *missing* otherwise (for example an advanced option whose run is not trained yet).

   Built from `configs/runs.csv`, so runs added later appear without code changes. The untrained
   level and the VCTK model are fixed entries.
4. **`demo_app.py`,** the Gradio page:
   - a text box with a few example sentences and a list of the target's test sentences, a speaker
     choice (A, B, C, or a VCTK speaker number for the VCTK model), a model menu grouped by arm,
     and an "Advanced" switch that shows the seed, subset and step menus (only the options that
     exist for the chosen model);
   - a Generate button, an audio player with a download button, and a line saying which run and
     checkpoint step produced the clip and whether it is trained, a stand-in or untrained;
   - when the text is a test sentence, two more players: the real recording and the vocoder-only
     copy;
   - models are loaded the first time they are chosen and the 20 most recently used are kept in
     memory (about 1.5 GB); the vocoder is loaded once;
   - long text is split into sentences, synthesized one at a time and joined with a short pause,
     because Matcha was trained on 1–15 s clips and gets worse on much longer input;
   - empty text, text over the limit, and text that espeak-ng turns into symbols the model doesn't
     know (`data_utils.phonemes_are_valid`) give a message on the page, not a crash.
5. **`demo_check.py`,** the test without a browser. It calls the same function as the Generate
   button and checks that:
   - every entry of the model table that is not *missing* returns audio, including the untrained
     level and the VCTK model;
   - each of the 3 targets' test sentences finds its real recording and vocoder-only copy;
   - each bad input from step 4 returns its message;
   - for 3 test sentences, the app's function and `synthesize.py` give the same waveform on the same
     device, so the page plays exactly what the study evaluated.

**Done when:** `demo_check.py` passes with the stand-in models, and the page opens at
`http://localhost:7860` and plays a clip for any choice.

**Progress:** done (2026-11-17). Built after Phase 6, so the trained models were already on the Mac:
`demo_check.py --stand-ins` passes 20/20 (36 stand-ins, 18 untrained models, VCTK; 0.3 min) and
`demo_check.py` passes 19/19 on the trained models (all 383 entries of the model table return audio,
none missing; 2.5 min). The page was tried in a browser: test sentence with references, the pilot
(step 180k), the untrained level, the VCTK model and the error messages. `synthesize.py`'s output is
byte-for-byte unchanged by the shared `synthesize_waveform` (9 clips compared). Decisions made while
doing it:

- **Gradio 5.14 in the main environment.** Adding Gradio left torch and numpy unchanged; it lowered
  pillow (12.3 to 11.3) and markupsafe (3.0 to 2.1). `huggingface_hub<0.26` caps Gradio at 5.14,
  whose `gradio_client` crashes on every page load with pydantic 2.11 or later ("argument of type
  'bool' is not iterable"). `demo_app.patch_gradio_client` reads those schemas the way later
  releases do; it only touches the description of the page's API.
- **Stand-ins only in the main menu.** A run that is not trained shows its Phase 4 random-weight
  model only for seed 1, first subset and the selected checkpoint; advanced options without a
  checkpoint are *missing* and not offered on the page.
- **Clips do not depend on what the model said before.** Matcha's text encoder caches its rotary
  position tables at the longest input seen so far, and a shorter sentence reusing them comes out
  about 1e-7 different (a few steps of 24-bit audio, inaudible); `demo_check.py` found it. The app
  clears that cache before each sentence, so every clip equals a freshly loaded model's, and
  `synthesize.py` on the same sentence gives the identical waveform. `synthesize.py` itself is left
  as it is, so within one run its later clips can carry this inaudible difference.
- **espeak-ng never produced an unknown symbol** for any printable character (english_cleaners2 turns
  all text into ASCII first), so the unknown-symbol message is checked on made-up phonemes. Text with
  nothing to say (emoji, a dash alone) gets its own message; emoji used to crash the phonemizer.
- **The VCTK model reads the IPA as it is:** it was trained with `english_cleaners2` on raw text, so
  `synthesize.model_cleaners` gives it `phonemes_passthrough`, the same text it would have produced.

Phase 9's steps 1 and 3 are therefore already done; step 2 (scores next to the audio) and the
listening check remain.

## Phase 9: Demo with trained models

The main menu needs only Phase 6's seed-1 runs (stages 1 and 2), so it can be switched over before
Phase 6 ends; the advanced options fill in as the remaining runs finish.

1. Copy `checkpoints/demo/` back to the Mac (about 16 GB in all; `run_queue.sh` exported each run's
   checkpoints on the pod). Export any run it missed with `export_demo_models.py`.
2. Show each model's test scores next to the audio, from `results/summary.csv`: WER, SIM, UTMOS,
   and the "did not converge" label from Phase 7. A 10-minute Independent model that only produces
   noise is then visibly a result, not a bug in the page. The untrained level shows the Phase 4
   floor; the VCTK model has no scores on the targets.
3. Rerun `demo_check.py`: every main-menu combination must now report *trained*, and every
   advanced option whose run finished in Phase 6 too.

Optional, cut first: a "compare" view that says one sentence with all 15 options of one speaker (or
every 10k step of one run) side by side.

**Done when:** `demo_check.py` passes with every finished run on trained models and nothing
*missing* in the main menu, and listening to one sentence per arm at 120 min, each sounds like the
chosen speaker.

**Progress:** done (2026-11-18). Step 1 needed no work: all 52 runs (50 + 2 pilots) and the 10
every-step runs were already in `checkpoints/demo/`. Step 2 is `demo_scores.py`, shown under each
clip by `demo_app.py`. Step 3: `demo_check.py` passes 32/32 on the trained models (all 383 entries return audio; 36/36
main-menu choices and all 364 options of the 52 finished runs are trained, nothing missing; 3.7
min) and 22/22 with `--stand-ins`. Decisions and findings:

- **What the scores table shows.** The model's WER (HuBERT), SIM (WavLM) and UTMOS on the speaker's
  100 test sentences, with three reference rows for the same speaker: the real recordings, their
  vocoder copies, and the untrained model of the same arm (Phase 4, the floor). A legend says what
  each metric means in plain words and what the speaker's own recordings and other people's voices
  score on SIM. The untrained level shows its own Phase 4 scores; the VCTK model and stand-ins say
  why they have none.
- **"Did not converge" comes from Phase 7** (`reports/analysis/runs.csv`), so it sits on exactly
  the two S-C 10-minute seed-2 runs; the two pilots, which Phase 7 did not analyse, get the dev-WER
  half of the rule.
- **10k-step checkpoints** were only scored on the dev sentences (during checkpoint selection), so
  the table shows the run's selected checkpoint and a note gives that step's dev WER and SIM.
- **The page's clip of a test sentence is not the study's clip.** It equals `synthesize.py`'s on the
  Mac, but the study synthesized the trained models' clips on the GPU machine, and CUDA turns the
  same seed into different noise than the CPU (checked on the pilot: same length, different
  waveform). So the page plays a new sample of the same model, and only whole-test-set scores are
  shown, not the study's score for that one sentence. The Phase 8 wording that called it "the
  study's clip, sample for sample" is corrected.
- **The vocoder copy is not the best on every metric:** S-A at 120 min beats it on SIM (0.712 vs
  0.688) and UTMOS (4.05 vs 3.95), because the metrics also reward smooth output. Its player is now
  labelled "what a perfect model would give" instead of "the best any model here can reach".
- **The listening check is partly automatic.** `demo_check.py` says the same two sentences (not in
  the data) with each arm at 120 min for each speaker and checks that WavLM finds the clip closest to
  the chosen speaker among A, B and C (B and C are both men, so this also tests that G3 and G+ get the
  right speaker ID) and that HuBERT hears the words. All 9 pass by a wide margin: SIM with the chosen
  speaker 0.53–0.74, with the other two at most 0.12; WER 0% (5% for Independent on C, one word).
  The 9 clips and one real recording per speaker are kept in `outputs/demo_check/` for the human
  listening part.
- **The compare view** (optional) was not built.
- **A help page** was added afterwards (2026-11-18): `demo_help.py`, served by `demo_app.py` at
  `http://localhost:7860/help` and linked from the top of the page. It explains the three kinds of
  model, shows a diagram of Matcha-TTS from text and speaker number to audio, and says how the
  models were trained and chosen and what Generate does. Gradio 5.14 has no multi-page support, so
  the page is one more route on Gradio's web server. Its numbers come from `configs/`, and
  `demo_check.py` check 9 compares the voices it states per arm with the checkpoints' speaker
  tables (it caught a first draft that called the VCTK model's 0–107 range "108 speakers"; its
  table has 109 rows). `demo_check.py` now passes 34/34 (3.5 min) and 24/24 with `--stand-ins`.

## Phase 10: Listening test

Dropped in Phase 0: naturalness is measured with UTMOS only. If it comes back into scope, it needs
ethics approval (start in Phase 5, approvals are slow), clips from the 10 and 30 min conditions with
real recordings mixed in as anchors, and 15–20 listeners.

## Phase 11: Writing

Introduction and Method can be written during Phase 6, and Results during Phase 7. Weeks 11–12 are
for Discussion, supervisor feedback and revisions.

**Progress:** first full draft written (2026-11-30) as a formal work term report:
[reports/11_report.docx](../../reports/11_report.docx) (to edit) and
[reports/11_report.pdf](../../reports/11_report.pdf) (to read), 29 pages on US Letter with 1-inch
margins. It has a letter of transmittal, title page, summary, table of contents, lists of figures and
tables, introduction, methods and materials, discussion, conclusions, recommendations, references,
bibliography and appendices A–E (data, complete results, pilot, training settings, software). The
body from the introduction to the recommendations is 2,974 words, inside the 1,000–3,000 limit
(headings, tables, captions and notes not counted). Pages before the introduction are numbered i, ii,
… with the title page counted as i but not numbered; the body starts at 1 (not shown on its first
page) and the appendices continue it; every major section starts on a new page.

```bash
.venv/bin/python scripts/report_figures.py   # print-sized figures in reports/report/
.venv/bin/python scripts/build_report.py     # reports/11_report.docx, and the PDF through Word
```

Decisions made while doing it:

- **Word, not a Claude doc or Markdown:** the page numbering rules (Roman then Arabic, unnumbered
  title and first body page, lists with page numbers) need a paginated format. `build_report.py`
  writes the .docx from plain XML, so no new package was added; Word then fills in the contents and
  both lists and exports the PDF. Once revisions start in Word, the .docx is the master copy:
  rerunning the script overwrites hand edits.
- **The letter of transmittal comes first, before the title page,** and is not numbered, so the title
  page can be page i as the guidelines say. Move it after the title page if the coordinator wants it
  there.
- **Placeholders** for everything only the author knows (names, addresses, student number, manager,
  department, company, dates, confidentiality) are highlighted in yellow. The letter must be signed by
  hand after printing.
- **The H1 interval quoted is the seed-aware fit** (random effect per trained model), as Phase 7
  recommends; Appendix B, Table B3 gives every fit.
- **Citations were checked** against publisher records (Crossref, ISCA Archive, PMLR, NeurIPS
  proceedings). Jia et al. (2018) has conflicting page numbers in different sources; the publisher's
  (4480–4490) is used.
