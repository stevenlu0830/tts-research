# Third-party code

## Matcha-TTS

- Upstream: https://github.com/shivammehta25/Matcha-TTS (MIT licence, see `Matcha-TTS/LICENSE`)
- Vendored from commit `bd4d90d93214b37f7a159cf205ae85762c2c10aa` (2025-09-17), package version 0.0.7.2
- Copied without its `.git` history or `.github/` CI folder, so our changes are tracked in this repo.

The source is vendored (copied in) rather than installed from PyPI because the study modifies it
(Phase 3: step-based training, speaker-balanced sampling). Every change to upstream code is listed
below so the thesis can report exactly what differs from the original.

### Local changes

| File | Change | Why |
|---|---|---|
| `requirements.txt` | Commented out `hydra-optuna-sweeper`, `pre-commit`, `notebook`, `ipywidgets`, `gradio` | Not needed to train or synthesise; `gradio==3.43.2` and the optuna sweeper pull in old, conflicting packages |
| `matcha/cli.py` | Added `checkpoint_safe_globals()` and load checkpoints inside `torch.serialization.safe_globals(...)` | PyTorch >= 2.6 loads with `weights_only=True`, which rejects the Hydra config objects stored in Matcha checkpoints |
| `matcha/cli.py` | Save the spectrogram PNG into `--output_folder` instead of the current directory | Upstream bug left `.png` files in whatever folder the command was run from |
| `matcha/text/cleaners.py` | Added `phonemes_passthrough` cleaner | The Phase 1 filelists already hold IPA from `english_cleaners2`, so training reads them as they are instead of re-running espeak-ng on every sample |
