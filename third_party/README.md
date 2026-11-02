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
