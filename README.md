# generic-tts-vs-independent-tts

Undergraduate thesis: does one generic multi-speaker TTS model degrade more slowly than separate
per-speaker (specialized) models as each speaker's training data shrinks from 2 hours to 10 minutes?
Models are Matcha-TTS trained from scratch on Hi-Fi TTS (OpenSLR SLR109), with a frozen universal
HiFi-GAN vocoder.

## Decisions (Phase 0)

- GPU: one RTX 4090 rented on RunPod. The Mac handles data prep, evaluation and smoke tests.
- Language: English only (Hi-Fi TTS).
- Listening test: not run; naturalness is measured with UTMOS only.
- Pretrain-and-fine-tune stretch arm: undecided; it is the first item cut if GPU time runs short.

## Layout

```
configs/
  data/          # one filelist config per (arm, speaker, level, subset)      [Phase 1]
  experiment/    # Matcha Hydra configs: n_spks, step budget, seed            [Phase 3]
scripts/         # data prep, grid generation, run queue, synthesis, evaluation
analysis/        # notebooks for curves, slopes, confidence intervals         [Phase 6]
third_party/
  Matcha-TTS/    # vendored Matcha-TTS source; local changes listed in third_party/README.md
hi_fi_tts_v0/    # raw dataset download, git-ignored
data/            # processed audio from the data-prep scripts, git-ignored
checkpoints/     # pretrained + trained model files, git-ignored
outputs/         # synthesised audio and run results, git-ignored
```

## Setup (macOS)

```bash
brew install espeak-ng
uv venv --python 3.10 .venv
uv pip install --python .venv -r requirements.txt
.venv/bin/wandb login
bash scripts/phase0_check.sh
```

On the Linux GPU machine (RunPod), install espeak-ng with `apt-get install -y espeak-ng` instead of
Homebrew; the other commands are the same.

`phase0_check.sh` downloads the pretrained Matcha VCTK model and universal HiFi-GAN into
`checkpoints/pretrained/` and writes one sentence to `outputs/phase0/`.

## Dependencies

- Edit `requirements.in` (direct dependencies, with the reason for each pin).
- Regenerate the pinned lock file, which covers both macOS and Linux:

  ```bash
  uv pip compile requirements.in --universal --python-version 3.10 -o requirements.txt
  ```
