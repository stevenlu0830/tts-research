# Third-party code

## Matcha-TTS

- Upstream: https://github.com/shivammehta25/Matcha-TTS (MIT licence, see `Matcha-TTS/LICENSE`)
- Vendored from commit `bd4d90d93214b37f7a159cf205ae85762c2c10aa` (2025-09-17), package version 0.0.7.2
- Copied without its `.git` history or `.github/` CI folder, so our changes are tracked in this repo.

The source is vendored (copied in) rather than installed from PyPI because the study modifies it
(Phase 3: speaker-balanced sampling, step-based training). Every change to upstream code is listed
below so the thesis can report exactly what differs from the original.

### Local changes

| File | Change | Why |
|---|---|---|
| `requirements.txt` | Commented out `hydra-optuna-sweeper`, `pre-commit`, `notebook`, `ipywidgets`, `gradio` | Not needed to train or synthesise; `gradio==3.43.2` and the optuna sweeper pull in old, conflicting packages |
| `matcha/cli.py` | Added `checkpoint_safe_globals()` and load checkpoints inside `torch.serialization.safe_globals(...)` | PyTorch >= 2.6 loads with `weights_only=True`, which rejects the Hydra config objects stored in Matcha checkpoints |
| `matcha/cli.py` | Save the spectrogram PNG into `--output_folder` instead of the current directory | Upstream bug left `.png` files in whatever folder the command was run from |
| `matcha/text/cleaners.py` | Added `phonemes_passthrough` cleaner | The Phase 1 filelists already hold IPA from `english_cleaners2`, so training reads them as they are instead of re-running espeak-ng on every sample |
| `matcha/data/text_mel_datamodule.py` | Added `SpeakerBalancedSampler` and the `balanced_sampler` option (default off): each round of samples visits every speaker once in random order, and each speaker's clips are reshuffled when used up | Phase 3: in G3 and G+ a 10-minute target would otherwise be drowned out by the 14 h pool. Each speaker gets an equal share of samples (1/3 in G3, 1/10 in G+); the order depends only on seed and epoch, so resumed runs continue the same sequence. This is the one real change to training |
| `matcha/data/text_mel_datamodule.py` | Added the `persistent_workers` option (default off) for the training loader | A 10-minute set is only a few steps per epoch, so restarting the data-loading workers every epoch would waste a large part of each run |
| `matcha/train.py` | Seed when `seed` is set, not only when it is non-zero | Upstream's `if cfg.get("seed")` skipped seeding for seed 0, the seed of the two pilot runs |
| `matcha/train.py` | `trainer.fit(..., weights_only=False)` | Resuming from `last.ckpt` failed on PyTorch >= 2.6 for the same reason as the `cli.py` fix above; these are checkpoints the training itself wrote |
| `matcha/models/baselightningmodule.py` | Stopped logging `step` as a metric; validation images use `global_step` instead of `current_epoch` | Phase 3 counts training in steps. Matcha's own `step` value is logged before the optimizer step, so it is one behind Lightning's and named the step-10000 checkpoint `step_0009999` |
| `matcha/models/baselightningmodule.py` | `on_before_optimizer_step` logs only the total gradient norm (`grad_norm/total`, via `torch.nn.utils.get_total_norm`) instead of every parameter's norm through Lightning's `grad_norm` | Lightning's `grad_norm` builds the total with `torch.tensor(list of GPU tensors)`: about 300 GPU-to-CPU copies per step, each waiting for the GPU. In the Phase 5 pilot this held two RTX 4090s at 5–15% load and 2.7 steps per second. Logging only; the weights are updated exactly as before |
| `matcha/utils/utils.py` | `save_figure_to_numpy` uses `canvas.buffer_rgba()` | matplotlib 3.10 removed `canvas.tostring_rgb()`, which crashed the first validation |

Counting training in steps needs no code change: the run configs written by `scripts/make_grid.py`
set Lightning's `max_steps`, `val_check_interval` (with `check_val_every_n_epoch: null`) and two
step-based `ModelCheckpoint` callbacks (`configs/callbacks/steps.yaml`). `n_spks`, the seed and the
mel statistics were already read from config; the run configs set them per run.

## Evaluation code copied into `scripts/`

The Phase 2 metrics reuse published implementations, so the numbers stay comparable to other work.
Two small pieces of code are copied in rather than installed, because their projects are not
packages:

| File | Copied from | Licence | Changes |
|---|---|---|---|
| `scripts/wavlm_ecapa.py` | [huggingface/open-tts-leaderboard](https://github.com/huggingface/open-tts-leaderboard) `transformers/score_similarity.py` at `1645e63` (its `wavlm_seed_tts` backend; the ECAPA-TDNN head comes from [microsoft/UniSpeech](https://github.com/microsoft/UniSpeech/tree/main/downstreams/speaker_verification)) | Apache-2.0 (head: MIT) | Kept only the WavLM-Large backend, pinned the checkpoint mirror's revision, `embed()` takes one waveform |
| `scripts/espnet_mcd_f0.py` | [espnet/espnet](https://github.com/espnet/espnet) `egs2/TEMPLATE/asr1/pyscripts/utils/evaluate_mcd.py` and `evaluate_f0.py` at `24c3676` | Apache-2.0 | One pair of clips per call instead of two folders; NaN instead of a crash for clips that are too short or share no voiced frames |

Models downloaded at run time, each pinned to an exact revision in `scripts/evaluate.py`:
HuBERT-large CTC (`facebook/hubert-large-ls960-ft`), Whisper large-v3 (`openai/whisper-large-v3`),
the UniSpeech WavLM-large speaker checkpoint (`bezzam/wavlm_large_finetune_seed_tts_eval`, a
verbatim mirror checked by SHA-256), SpeechBrain ECAPA-TDNN (`speechbrain/spkrec-ecapa-voxceleb`)
and UTMOS22 strong (`tarepan/SpeechMOS` v1.2.0 through torch.hub, checkpoint checked by SHA-256).
