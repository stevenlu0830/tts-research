# Generic vs. Specialized TTS Under Data Scarcity

This thesis tests whether one shared multi-speaker TTS model loses quality more slowly than separate
per-speaker models as each speaker's training data shrinks from 2 hours to 10 minutes. It trains 20
configurations (×2 seeds) from scratch on Hi-Fi TTS and compares them on intelligibility (WER),
speaker similarity (SIM) and naturalness, for an estimated 200–300 GPU-hours over 12 weeks.

The phase-by-phase implementation plan is in [docs/plan/README.md](docs/plan/README.md).
How the code fits together and what each file does is in
[docs/architecture/README.md](docs/architecture/README.md).

## Contents

- [Research question and hypotheses](#research-question-and-hypotheses)
- [Prior work and contribution](#prior-work-and-contribution)
- [Data](#data)
- [Experimental design](#experimental-design)
- [Training protocol](#training-protocol)
- [Evaluation and analysis](#evaluation-and-analysis)
- [Compute and resources](#compute-and-resources)
- [Timeline](#timeline)
- [Risks and mitigations](#risks-and-mitigations)
- [Decisions](#decisions)
- [Repository](#repository)
- [Sources](#sources)

## Research question and hypotheses

**Question:** as each target speaker's training data falls from 120 to 10 minutes, which degrades
more slowly: one generic multi-speaker model, or a specialized model per speaker?

- **H1: The generic model degrades more slowly.** Its advantage in WER and SIM over specialized
  models grows as per-speaker data shrinks.
- **H2: The number of speakers matters, not only total data.** At 10–30 minutes per target, a
  generic model with 7 extra fixed-size speakers (G+) beats one trained on the 3 targets alone (G3).
  The two converge by 2 hours.
- **H3: Specialized models have a breakdown point.** Below some per-speaker amount, expected between
  10 and 30 minutes, they stop producing intelligible speech, defined here as test WER above 50%.

## Prior work and contribution

The closest prior study already favours the generic approach, so this thesis extends it rather than
overturning it. [Latorre et al. (ICASSP 2019)](https://arxiv.org/abs/1811.06315) found that
Tacotron2-style models trained on 5k sentences from 7 speakers sounded more natural than
single-speaker models trained on 15k sentences, and were more stable.

This study adds four things:

1. **A modern architecture:** a non-autoregressive model (Matcha-TTS) instead of Tacotron2.
2. **Much less data per target:** down to 10 minutes (about 150 sentences), where their smallest
   target set was 1,250 sentences.
3. **Data vs. speakers, separated:** comparing G3 with G+ shows whether gains come from more total
   data or from more speakers.
4. **Breakdown points:** the per-speaker amount where each approach fails, measured with objective
   metrics over multiple seeds.

Large pretrained and zero-shot models are the practical answer to low-resource TTS today. This study
instead asks a controlled from-scratch question, which matters where no pretrained model exists,
such as low-resource languages.

## Data

The study uses Hi-Fi TTS because it has 17+ hours for each of 10 speakers. The usual multi-speaker
corpora give each speaker under 30 minutes.

| Dataset | Speakers | Audio per speaker | Fit |
| --- | --- | --- | --- |
| [Hi-Fi TTS (SLR109)](https://openslr.org/109) | 10 | 17+ h, 44.1 kHz, CC BY 4.0 | Used |
| [VCTK](https://huggingface.co/datasets/CSTR-Edinburgh/vctk) | 110 | about 24 min (around 400 sentences) | Too little for the 2 h level |
| LibriTTS | about 2,450 | about 14 min on average | Too little for the 2 h level |

- **Targets (A, B, C):** 3 Hi-Fi TTS speakers with clean audio and mixed gender.
- **Extra-speaker pool:** the other 7 speakers, fixed at 2 h each (14 h total) at every data level.
  Only G+ uses them.
- **Audio:** resampled from 44.1 to 22.05 kHz to match the vocoder; leading and trailing silence
  trimmed; loudness normalized to −23 LUFS.
- **Transcript check:** a clip is dropped if Whisper's transcript of it differs from its text by
  more than 5% CER (small.en first, rejected clips re-checked with large-v3-turbo).
- **Held-out sets per target:** 50 dev sentences for checkpoint selection and 100 test sentences for
  results. Both have real recordings and are never trained on.
- **Nested subsets:** each target's 120 min set contains its 60 min set, which contains its 30 min
  set, and so on down to 10 min. Durations are measured after trimming.
- **Subset variance:** a second, independently drawn 10 min subset per target shows how much the
  choice of sentences matters at the smallest level.

### Speakers chosen

From [reports/1_speaker_stats.md](reports/1_speaker_stats.md). "Usable" means 1–15 s clips whose text
has no digits or symbols.

| Role | Speaker ID | Hi-Fi TTS reader | Gender | Subset | Usable hours |
| --- | --- | --- | --- | --- | --- |
| Target A | 0 | 92 (Cori Samuel) | F | clean | 27.0 |
| Target B | 1 | 6097 (Phil Benson) | M | clean | 29.7 |
| Target C | 2 | 9017 (John Van Stan) | M | clean | 55.7 |
| Pool P1 | 3 | 6670 (Mike Pelton) | M | other | 17.6 |
| Pool P2 | 4 | 6671 (Tony Oliva) | M | other | 23.9 |
| Pool P3 | 5 | 8051 (Maria Kasper) | F | other | 30.2 |
| Pool P4 | 6 | 9136 (Helen Taylor) | F | other | 24.1 |
| Pool P5 | 7 | 11614 (Sylviamb) | F | other | 22.0 |
| Pool P6 | 8 | 11697 (Celine Major) | F | other | 26.0 |
| Pool P7 | 9 | 12787 (LikeManyWaters) | F | other | 27.2 |

## Experimental design

Three training arms are crossed with four per-speaker data levels: 10, 30, 60 and 120 minutes. Across
levels, only the target speakers' data changes. The architecture, vocoder, step budget and
extra-speaker pool stay fixed.

| Arm | Training data per run | Speaker conditioning | Runs per seed |
| --- | --- | --- | --- |
| **S**: specialized | 1 target speaker at the level | None | 3 targets × 4 levels = 12 |
| **G3**: generic, targets only | A + B + C, each at the level | Learned speaker-ID embedding | 4 |
| **G+**: generic + pool | A + B + C at the level, plus 7 pool speakers × 2 h | Learned speaker-ID embedding | 4 |
| **Total** | | | 20 per seed, 40 with 2 seeds |

- **No 5 min level:** it was optional, to find where the models break below 10 min. The pilot
  showed that even S is intelligible at 10 min, and the level was not added: the study covers 10 to
  120 min, and a breakdown below 10 min is left as a limitation.
- **Stretch arm (if time allows):** pretrain on the pool, then fine-tune per target. This is the
  method used in practice and answers the obvious examiner question.

Only the target data shrinks; the extra-speaker pool stays fixed. Each box below is one trained model
and the rows inside it are its training data (5 models per data level):

```
S: specialized             G3: generic, targets only    G+: generic + pool
3 models, one per target   1 model, 3 speakers          1 model, 10 speakers

+----------------------+   +------------------------+   +------------------------+
| Model S-A            |   | Model G3               |   | Model G+               |
|  [A: 10-120 min]     |   |  [A: 10-120 min]       |   |  [A: 10-120 min]       |
+----------------------+   |  [B: 10-120 min]       |   |  [B: 10-120 min]       |
+----------------------+   |  [C: 10-120 min]       |   |  [C: 10-120 min]       |
| Model S-B            |   +------------------------+   |  (pool: 7 speakers,    |
|  [B: 10-120 min]     |                                |   2 h each, fixed)     |
+----------------------+                                +------------------------+
+----------------------+
| Model S-C            |
|  [C: 10-120 min]     |
+----------------------+

[ ] target data: 10, 30, 60 or 120 min per speaker, the only thing that changes
( ) extra-speaker pool: the same in every run
Same in every arm: architecture, step budget, frozen vocoder, test sentences
```

Moving from 120 to 10 minutes shrinks every `[ ]` row at once. The pool, the architecture and the
training budget never change.

## Training protocol

Every acoustic model trains from scratch with one shared recipe. Only the training data and the
speaker conditioning differ between arms.

- **Model:** Matcha-TTS, about 18M parameters. It is small, trains quickly, learns its own
  text-to-audio alignment and supports multiple speakers out of the box. If alignment learning fails
  in the pilot, switch to FastSpeech2 with MFA alignments. Whichever model is chosen is used for
  every arm.
- **Vocoder:** one pretrained universal HiFi-GAN, frozen and shared by every arm. It is the only
  pretrained component and is identical everywhere; this is stated as a limitation.
- **Not VITS:** it trains its own vocoder end to end, takes far longer and struggles with small data.
- **Step budget:** every model gets the same steps, batch size and learning-rate schedule: 150k
  steps, fixed by the pilot ([reports/5_pilot.md](reports/5_pilot.md)). S-A's dev curves flattened by
  50k; G+'s similarity kept improving until about 150k.
- **Sampling in G3 and G+:** speaker-balanced batches, so a 10 min target is not drowned out by the
  14 h pool. A specialized model still sees its speaker about 3× more often per step than G3 does;
  the thesis reports this.
- **Checkpoint selection:** save every 10k steps and keep the checkpoint with the lowest dev WER,
  ties broken by SIM. The test set is scored once, on that checkpoint. Always using the final
  checkpoint would unfairly penalize small-data models that overfit early.
- **Seeds:** 2 per configuration (3 if budget allows), plus the second 10 min subset.
- **Failed runs:** a run whose best dev WER is above 50% counts as non-converged. It is plotted as a
  marked point, never dropped. A run whose test UTMOS and SIM are both no better than the best
  untrained (random-weight) model for that target is also marked as having learned nothing; the
  bounds are in [reports/4_untrained_baseline.md](reports/4_untrained_baseline.md).

## Evaluation and analysis

Each chosen checkpoint synthesizes the same 100 test sentences per target. Every metric is reported
next to its value on real recordings, so the reader can tell good from broken.

| Metric | Measures | Tool | Reference reported |
| --- | --- | --- | --- |
| WER, CER (lower is better) | Intelligibility | HuBERT-large CTC ASR as primary: it has no language model, so it cannot "fix" mumbled speech. Whisper large-v3 as a secondary check. Both texts normalized with Whisper's English normalizer, then scored with jiwer. | WER of the real test recordings |
| SIM (higher is better) | Speaker similarity | Mean cosine similarity between a clip and the target's 50 real dev recordings, using WavLM-large + ECAPA-TDNN (the seed-tts-eval SIM model); SpeechBrain ECAPA-TDNN as a check | Ceiling: the target's own real test recordings. Floor: real recordings of the 9 other speakers |
| UTMOS (higher is better) | Predicted naturalness | UTMOS22 strong learner (SpeechMOS) | UTMOS of the real recordings |
| MCD, log-F0 RMSE (lower is better) | Spectral and pitch distance from the real recording | ESPnet's DTW-aligned mel-cepstral distortion and log-F0 RMSE | 0 = identical to the recording |
| MOS | Human-rated naturalness | Not run (see [Decisions](#decisions)); UTMOS stands in for it | — |

A vocoder-only reference (real recordings turned into mel spectrograms and back through the frozen
HiFi-GAN) marks the best score any model in this setup can reach. All reference numbers are in
[reports/2_eval_references.md](reports/2_eval_references.md). At the other end, untrained models with
random weights mark where "learned nothing" sits on every metric (WER 100%, SIM 0.03–0.05, UTMOS
about 1.35, MCD 17–19 dB): [reports/4_untrained_baseline.md](reports/4_untrained_baseline.md).

- **Main figures:** WER, SIM and UTMOS against per-speaker minutes on a log x-axis. One line per arm,
  one panel per target, error bars across seeds.
- **Statistics:** test sentences are shared across conditions, so arms are compared at each level
  with paired bootstrap 95% confidence intervals.
- **Reading the results:**
  - H1 holds if the gap between S and the generic arms grows as minutes fall.
  - H2 holds if G+ beats G3 at 10–30 min and the gap closes by 120 min.
  - H3's breakdown point is the smallest level where S stays under 50% WER across seeds.
  - If S matches or beats G3 at low data, that is evidence of interference between speakers in a
    small shared model. That is a valid finding too.
- **Results** (Phase 7, details and every interval in [reports/7_analysis.md](reports/7_analysis.md)):
  - **H1: supported.** Specialized models lose 5.6 more points of WER per halving of data than G+
    (95% CI 1.2–10.1 with seed-to-seed variation modelled), and more similarity. The direction holds
    on every target; the size comes from target C, where S collapses at 10 min. On similarity, S is
    ahead at 30–120 min and only falls behind at 10 min.
  - **H2: partly supported.** At 10 min G+ is more intelligible and more natural than G3 on both
    10-minute subsets, but not reliably more similar. At 30 min only its naturalness lead remains, and
    at 120 min G3 is ahead on similarity and naturalness.
  - **H3: supported for one target of three.** S-C breaks down (WER above 50%) in 2 of 4 runs at
    10 min and in none at 30 min; S-A and S-B stay under 6% WER even at 10 min. No generic run breaks
    down.

## Compute and resources

The full grid runs on one vast.ai instance with two RTX 4090s, four runs at a time (two per GPU).
The pilot measured the speed: about 5.5 days of running time, 6.6 with a margin for reruns, and
about $125–150 plus disk.

| Item | Measured in the pilot |
| --- | --- |
| Runs | 40 main (20 configurations × 2 seeds), 10 for the second 10 min subset, 2 pilot (done) |
| Time per run | about 10.5 h at 150k steps while sharing a GPU with a second run (4.1 steps per second) |
| Total instance time | about 132 hours (≈ 265 GPU-hours) |
| Cloud cost | about $125, $150 with the margin, at $0.95 per hour for both GPUs, plus disk |
| Disk | about 250 GB on the instance: every run keeps 15 checkpoints of 250 MB (≈ 190 GB in all) |

A laptop without an NVIDIA GPU can handle data preparation, all evaluation, plotting and a short
training smoke test, but not the 40-run grid. Every tool listed here is open source.

## Timeline

A week-3 pilot gates the five-week training grid. The plan is counted in weeks from the thesis start.

```
                              W1  W2  W3  W4  W5  W6  W7  W8  W9  W10 W11 W12
Data prep and eval pipeline   ███████  W1-W2
Pilot: S vs G+ at 10 min              ███  W3
Go/no-go decision                        ◆ end of W3: go if alignment works and run time is measured
Main training grid                        ███████████████████  W4-W8
Evaluation and statistics                         ███████████████  W6-W9
Demo app (text to speech)                             ███     ███  W7 build, W9 trained models
Write the thesis                                              ███████████████  W9-W12
```

The pilot fixes the model and step budget before the main grid spends its GPU-hours. Evaluation
starts while the last runs are still training. Calendar dates depend on the start date, which is
still open (see [Decisions](#decisions)).

## Risks and mitigations

The most likely failure, specialized models collapsing at 10 min, is a result rather than a problem.
The real threats are alignment failure and compute access.

| Risk | Likelihood | Mitigation |
| --- | --- | --- |
| Specialized models produce noise at 10–30 min | High | Expected; this is the H3 result. Log it and plot it as non-converged. |
| Alignment learning fails at low data in every arm | Medium | The pilot tests 10 min first. Fallback: FastSpeech2 with MFA alignments for all arms. |
| GPU access is late or the budget runs short | Medium | Cut in this order: stretch arm, third seed, 60 min level. Keep S and G+ at 10, 30 and 120 min for H1 and H3, then G3 for H2. |
| One target speaker behaves unlike the others | Medium | Report every speaker separately. Replace the speaker before the main grid if the pilot flags it. |
| Examiner asks why not fine-tune a pretrained model | Medium | Framing in Prior work, plus the optional pretrain-and-fine-tune arm. |
| Comparison looks unfair because S sees its data more often | Low | Same step budget, dev-based checkpoint selection, and data passes per run reported. |

## Decisions

The proposal's open questions, as answered in Phase 0:

| Question | Decision |
| --- | --- |
| GPU | One RTX 4090 rented on RunPod; changed in Phase 5 to one vast.ai instance with two RTX 4090s (same cost per GPU-hour, half the waiting). The Mac handles data prep, evaluation and smoke tests. |
| Language | English only (Hi-Fi TTS). |
| Human listening test | Not run; naturalness is measured with UTMOS only. |
| Pretrain-and-fine-tune stretch arm | Undecided; it is the first item cut if GPU time runs short. |
| Start date and submission deadline | Open; these fix the 12-week timeline to the calendar. |
| Step budget (decided in the Phase 5 pilot) | 150k steps for every main run; the pilot passed the go criterion. |
| 5-minute level (decided after the pilot) | Not added; the grid stays at 10, 30, 60 and 120 min. |

## Repository

### Layout

```
configs/
  data_pipeline.yaml  # every Phase 1 setting: speakers, seed, filters, levels  [Phase 1]
  data/          # one Matcha data config per (arm, speaker, level, subset)   [Phase 1]
  runs.csv       # the 52 training runs and the data config each one uses     [Phase 1]
  training.yaml  # the training recipe every run shares: steps, intervals, batch size [Phase 3]
  experiment/    # one Matcha Hydra config per run, written by make_grid.py   [Phase 3]
  queue.txt      # the 50 main runs in Phase 6 priority order                  [Phase 3]
  callbacks/, logger/  # step-based checkpoints; TensorBoard + CSV (+ W&B) logging [Phase 3]
scripts/         # data prep, grid generation, run queue, synthesis, evaluation, analysis, demo app
reports/         # data reports [Phase 1]; evaluation reference scores, 2_eval_references.md [Phase 2];
                 # untrained-model floor, 4_untrained_baseline.md [Phase 4]; 5_pilot.md [Phase 5];
                 # verdicts, figures and tables, 7_analysis.md + analysis/ [Phase 7];
                 # the final report, 11_report.docx/.pdf + figures in report/ [Phase 11]
results/         # per-run result files and results/summary.csv, copied back from the GPU [Phase 6]
splits/          # candidate lists, locked dev/test sets, nested training subsets [Phase 1]
docs/plan/       # phase-by-phase implementation plan
third_party/
  Matcha-TTS/    # vendored Matcha-TTS source; local changes listed in third_party/README.md
hi_fi_tts_v0/    # raw dataset download, git-ignored
data/            # processed audio, filelists and caches from Phase 1, git-ignored
checkpoints/     # pretrained + trained model files; demo models in checkpoints/demo/ [exported in Phase 6], git-ignored
outputs/         # synthesised audio, checkpoints and logs per run (outputs/runs/<run>/), git-ignored
```

### Setup (macOS)

```bash
brew install espeak-ng
uv venv --python 3.10 .venv
uv pip install --python .venv -r requirements.txt
.venv/bin/wandb login
bash scripts/phase0_check.sh
```

On the Linux GPU machine (vast.ai), install espeak-ng and a C compiler with
`apt-get install -y espeak-ng build-essential` instead of Homebrew, and add the vast.ai command-line
tool with `uv pip install --python .venv vastai` so the run queue can stop the instance; the other
commands are the same. The full cloud setup is in Phase 5 of the [plan](docs/plan/README.md#phase-5-pilot).

`phase0_check.sh` downloads the pretrained Matcha VCTK model and universal HiFi-GAN into
`checkpoints/pretrained/` and writes one sentence to `outputs/phase0/`.

### Data pipeline (Phase 1, on the Mac)

With Hi-Fi TTS unpacked in `hi_fi_tts_v0/`, run the scripts in order. All settings are in
`configs/data_pipeline.yaml`; every random choice uses its fixed seed, so a rerun gives the same
clips.

```bash
.venv/bin/python scripts/speaker_stats.py    # reports/1_speaker_stats.md
.venv/bin/python scripts/prepare_data.py     # data/wavs/, splits/candidates/ (Whisper check: about 1 h)
.venv/bin/python scripts/make_splits.py      # splits/<speaker>/ dev, test and training sets
.venv/bin/python scripts/make_filelists.py   # data/filelists/, configs/data/, configs/runs.csv
.venv/bin/python scripts/check_data.py       # exit code 0 = Phase 1 done
```

`prepare_data.py` caches Whisper transcripts in `data/cache/asr/`, so an interrupted run resumes
where it stopped. `make_splits.py` refuses to change a dev or test set that already exists.
To train elsewhere, copy `data/wavs/` and `data/filelists/` (about 4 GB) next to the cloned repo.

### Evaluation pipeline (Phase 2)

`evaluate.py` scores a folder of clips laid out as `<folder>/<clip_id>.wav` against the split files
that hold their texts and real recordings, and writes one CSV row per clip. It runs on the Mac
(Apple GPU) or a CUDA machine; the first run downloads about 6 GB of evaluation models.

```bash
.venv/bin/python scripts/evaluate.py --clips outputs/<run>/test --sentences splits/A_92/test.tsv --out outputs/<run>/metrics.csv
.venv/bin/python scripts/eval_references.py  # real and vocoder-only references, SIM ceiling/floor; exit code 0 = Phase 2 done
```

`--metrics wer sim` scores only some metrics (checkpoint selection needs only these two). The
reference run takes about 25 minutes on an M4 Pro and writes `reports/2_eval_references.md` with its
per-clip CSVs in `reports/eval_references/`. Each model runs in its own short-lived process, because
PyTorch on Apple GPUs keeps memory for every new input length and only hands it back when the
process ends.

### Training harness (Phase 3)

`make_grid.py` joins the run table (`configs/runs.csv`) with the shared recipe
(`configs/training.yaml`) into one Hydra config per run. `run_queue.sh` then takes every unfinished
run from config to metrics: train, choose the checkpoint with the lowest dev WER, synthesize the
test sentences, evaluate them, export weights-only copies of its models for the demo app into
`checkpoints/demo/` and copy the small result files into `results/<run>/`.

```bash
.venv/bin/python scripts/make_grid.py      # configs/experiment/<run>.yaml (52) and configs/queue.txt
bash scripts/run_queue.sh                  # every run in configs/queue.txt, in priority order
bash scripts/run_queue.sh pilot_s_a_010_seed0 pilot_gp_010_seed0   # or named runs (the Phase 5 pilot)
.venv/bin/python scripts/smoke_test.py     # CPU test of the whole chain on 2-minute slices; exit code 0 = Phase 3 done
.venv/bin/python scripts/smoke_test.py --gpu   # the same, training on the GPU in mixed precision (on the GPU machine)
```

- **Resuming:** training saves `last.ckpt` every 1,000 steps and each later step leaves a marker,
  so rerunning the queue continues where it stopped. Runs with `results/<run>/DONE` are skipped.
- **Shutting down:** on vast.ai and RunPod the queue stops the instance when it finishes
  (`SHUTDOWN=0` to keep it running); on other machines only with `SHUTDOWN=1`. On vast.ai it needs
  the `vastai` tool and refuses to start without it.
- **Two GPUs:** start one queue per GPU, `GPU=0 bash scripts/run_queue.sh` and
  `GPU=1 bash scripts/run_queue.sh`. Without `GPU=` every queue trains on the first GPU.
- **Two runs per GPU:** start a second queue with the same `GPU=` (Phase 6 runs four queues). Each
  run is locked while a queue works on it, so every other queue takes the next free run, and only
  the last queue to finish shuts the machine down. Two multi-speaker runs (G3, G+) never train on
  the same GPU, since together they nearly fill a 4090's 24 GB: the queue takes the next S run
  instead and comes back for the skipped one later.
- **Speed:** `scripts/step_rate.py <run> ...` measures steps per second of runs that are training,
  plus each GPU's memory and load.
- **Watching training:** curves go to TensorBoard (`outputs/runs/<run>/train/tensorboard/`) and,
  with `TRAIN_OVERRIDES="logger=tensorboard_csv_wandb"`, to Weights & Biases.
- **Disk:** every kept checkpoint is 210-240 MB, so a 150k-step run keeps about 3.5 GB; none is
  deleted. The demo export adds 70-80 MB per exported checkpoint (about 16 GB for all 52 runs).

The scripts can also be run one at a time (`--help` on each): `select_checkpoint.py --run <run>`,
`synthesize.py --run <run>`, `export_demo_models.py --run <run>` and `collect_results.py --run <run>`.

### Untrained baseline (Phase 4)

```bash
.venv/bin/python scripts/untrained_baseline.py   # 10 random-weight models -> every metric; exit code 0 = Phase 4 done
```

Builds the 10 main 10-minute runs' models (S-A, S-B, S-C, G3, G+; seeds 1 and 2) exactly as
training starts them, before any step, and scores their test sentences with the same synthesis and
metrics as trained runs. It writes `reports/4_untrained_baseline.md` (the floor of every metric and
the rule for "did not converge") with per-clip CSVs in `reports/untrained_baseline/`; checkpoints
and audio go to `outputs/untrained/` (git-ignored). Each step is skipped when its output exists.

### Pilot (Phase 5)

The pilot trains S-A and G+ at 10 min for 200k steps on the GPU machine (commands in the
[plan](docs/plan/README.md#phase-5-pilot)). Back on the Mac, with its results copied back:

```bash
.venv/bin/python scripts/pilot_report.py   # reports/5_pilot.md + figures in reports/pilot/
```

It draws dev WER and SIM per checkpoint, the loss curves and S-A against G+ on target A's test set,
checks go/no-go and derives the step budget. While a run is still training,
`select_checkpoint.py --run <run> --interim` scores the checkpoints saved so far.

### Analysis (Phase 7)

With every run's `results/<run>/` copied back from the GPU machine:

```bash
.venv/bin/python scripts/analyze.py   # reports/7_analysis.md + figures and CSVs in reports/analysis/; exit code 0 = checks passed
```

It merges all 50 runs' per-clip scores with the real recordings', derives excess WER, normalized SIM
and failure rate, fits the loss per halving and the mixed model for H1 (`statsmodels`), bootstraps
paired 95% intervals over sentences, computes the data-efficiency ratio and breakdown points, and
writes a verdict on each hypothesis. It takes about a minute and needs no GPU.

### Demo app (Phases 8 and 9)

A local web page that says any text with any model of the study, for showing the results and for
listening beyond the 100 test sentences:

```bash
.venv/bin/python scripts/demo_app.py               # opens http://localhost:7860 in Google Chrome
.venv/bin/python scripts/demo_app.py --no-browser  # start the page without opening a browser
.venv/bin/python scripts/demo_check.py             # the same without a browser; exit code 0 = Phases 8 and 9 done
.venv/bin/python scripts/demo_check.py --stand-ins # as before Phase 6: random-weight stand-ins
.venv/bin/python scripts/demo_scores.py            # print every main-menu model's test scores
```

Type text (up to 500 characters) or pick one of the speaker's test sentences, choose speaker A, B
or C and a model (Independent, G3 or G+, untrained or at 10, 30, 60 or 120 minutes, or Matcha's
pretrained VCTK model) and press Generate. "Advanced options" add the second seed, the second
10-minute subset, the two pilot runs and every 10k-step checkpoint of the seed-1 runs at 10 and 120
minutes. A test sentence also plays the real recording and its vocoder-only copy. Under each clip,
the page shows the model's scores on the speaker's 100 test sentences (WER, SIM, UTMOS) next to the
real recordings, their vocoder copies and the untrained model, and marks the two runs Phase 7 found
did not converge, so a model that babbles is visibly a result. The page uses the study's synthesis
exactly (`synthesize.synthesize_waveform`, on the CPU), runs on this Mac only, and never makes a
public link, because the models imitate real people's voices. It loads the weights-only models in
`checkpoints/demo/`, the untrained models in `outputs/untrained/` and the VCTK model in
`checkpoints/pretrained/`; `demo_models.py` prints which choice plays which checkpoint.

A help page at `http://localhost:7860/help`, linked from the top of the demo page, explains the study
at a high level: the three kinds of model (Independent, G3, G+), a diagram of what is inside one
Matcha-TTS model, how one shared model speaks with several voices, and what happens when you press
Generate. Its numbers are read from the configs (`demo_help.py`; run it on its own to write
`outputs/demo_help.html` and view the page without the app).

### Report (Phase 11)

The final report, a formal work term report (letter of transmittal, title page, summary, contents,
lists of figures and tables, introduction, methods, discussion, conclusions, recommendations,
references, bibliography, appendices), built from Phase 7's tables:

```bash
.venv/bin/python scripts/report_figures.py   # print-sized figures in reports/report/
.venv/bin/python scripts/build_report.py     # reports/11_report.docx, then the PDF through Microsoft Word
```

`build_report.py` needs no extra packages. With Microsoft Word installed it opens the file in Word
(by name, leaving other documents alone), fills in the table of contents and both lists with page
numbers, saves the .docx and exports `reports/11_report.pdf`; `--no-word` writes only the .docx, and
Word then fills in the page numbers when the file is opened. Yellow highlights mark what only the
author can fill in. Once you start revising in Word, edit the .docx directly: rerunning the script
overwrites it.

### Dependencies

- Edit `requirements.in` (direct dependencies, with the reason for each pin).
- Regenerate the pinned lock file, which covers both macOS and Linux:

  ```bash
  uv pip compile requirements.in --universal --python-version 3.10 -o requirements.txt
  ```

## Sources

- Latorre et al., [Effect of data reduction on sequence-to-sequence neural TTS](https://arxiv.org/abs/1811.06315), ICASSP 2019
- Bakhturina et al., [Hi-Fi Multi-Speaker English TTS Dataset](https://arxiv.org/abs/2104.01497), Interspeech 2021; data at [OpenSLR SLR109](https://openslr.org/109)
- [CSTR VCTK corpus dataset card](https://huggingface.co/datasets/CSTR-Edinburgh/vctk)
- Mehta et al., [Matcha-TTS: A fast TTS architecture with conditional flow matching](https://arxiv.org/abs/2309.03199), 2023
- Saeki et al., [UTMOS: UTokyo-SaruLab System for VoiceMOS Challenge 2022](https://arxiv.org/abs/2204.02152), Interspeech 2022
- Hsu et al., [HuBERT: Self-supervised speech representation learning by masked prediction of hidden units](https://arxiv.org/abs/2106.07447), 2021
- Radford et al., [Robust speech recognition via large-scale weak supervision](https://arxiv.org/abs/2212.04356) (Whisper), 2022
- Chen et al., [WavLM: Large-scale self-supervised pre-training for full stack speech processing](https://arxiv.org/abs/2110.13900), 2022
- Desplanques et al., [ECAPA-TDNN: Emphasized channel attention, propagation and aggregation in TDNN based speaker verification](https://arxiv.org/abs/2005.07143), Interspeech 2020
- Anastassiou et al., [Seed-TTS: A family of high-quality versatile speech generation models](https://arxiv.org/abs/2406.02430), 2024 (source of the SIM and WER evaluation protocol, [seed-tts-eval](https://github.com/BytedanceSpeech/seed-tts-eval))
- Hayashi et al., [ESPnet-TTS: Unified, reproducible, and integratable open source end-to-end text-to-speech toolkit](https://arxiv.org/abs/1910.10909), ICASSP 2020 (MCD and log-F0 RMSE scripts)
- Kong et al., [HiFi-GAN: Generative adversarial networks for efficient and high fidelity speech synthesis](https://arxiv.org/abs/2010.05646), NeurIPS 2020
