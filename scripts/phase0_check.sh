#!/usr/bin/env bash
# Phase 0 check: the pretrained Matcha-TTS VCTK model plus the universal HiFi-GAN vocoder
# synthesise one sentence. Passing proves the install, espeak-ng phonemisation, the compiled
# alignment extension and the vocoder all work on this machine.
#
# Usage: bash scripts/phase0_check.sh   (from the repo root, with .venv set up)
set -euo pipefail

cd "$(dirname "$0")/.."

# Keep downloaded pretrained checkpoints inside the repo (git-ignored) instead of ~/Library.
export MATCHA_HOME="$PWD/checkpoints/pretrained"
mkdir -p "$MATCHA_HOME"

OUT_DIR="outputs/phase0"

.venv/bin/matcha-tts \
  --model matcha_vctk \
  --vocoder hifigan_univ_v1 \
  --spk 0 \
  --text "The quick brown fox jumps over the lazy dog." \
  --output_folder "$OUT_DIR"

echo
echo "Phase 0 check passed. Listen to the result in $OUT_DIR/"
