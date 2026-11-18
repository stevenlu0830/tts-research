"""Phase 3: synthesize a run's test (or dev) sentences from one checkpoint, with fixed settings.

Every run and every checkpoint uses the same settings, so differences between clips come from the
models alone:
  - Matcha's default sampling: 10 ODE steps, temperature 0.667 (as matcha/cli.py);
  - speaking rate 1.0 (length_scale);
  - a fixed noise seed per sentence, derived from its clip ID: the same sentence starts from the
    same noise in every run, so paired comparisons between arms are not blurred by sampling luck;
  - the frozen HiFi-GAN vocoder and denoiser exactly as scripts/eval_references.py vocodes, so the
    vocoder-only reference stays the upper bound for every model.

The text is the IPA in the split files' `phonemes` column, read with the cleaners the model was
trained with (stored in its checkpoint). G3 and G+ models get the target's speaker ID; S has none.
One sentence is made by synthesize_waveform, which the demo app (demo_app.py) calls too.

Outputs <out>/<clip_id>.wav for every sentence and <out>/sentences.tsv, the split rows that were
synthesized, which evaluate.py takes as --sentences. Clips already written are skipped, so an
interrupted run continues where it stopped.

Usage:
  .venv/bin/python scripts/synthesize.py --run s_a_010_seed1               # test set, selected checkpoint
  .venv/bin/python scripts/synthesize.py --run gp_010_seed1 --split dev --ckpt <path> --out <dir>
  --limit N keeps the first N sentences per target (smoke test only).
"""

import argparse
import os
import zlib
from pathlib import Path

import pandas as pd
import soundfile as sf
import torch
from tqdm import tqdm

import data_utils as du
import eval_references as er

N_TIMESTEPS = 10  # Matcha's default number of ODE steps
TEMPERATURE = 0.667  # Matcha's default noise temperature
LENGTH_SCALE = 1.0  # speaking rate 1.0
OUT_ROOT = "outputs/runs"


def pick_device():
    """CUDA when there is one, else the CPU. Not Apple's GPU: it keeps memory for every new input
    length (see evaluate.run_isolated), and on the CPU synthesis of a test set takes a few minutes."""
    return "cuda" if torch.cuda.is_available() else "cpu"


def run_info(run_name):
    """The run's row of configs/runs.csv."""
    cfg = du.load_config()
    runs = pd.read_csv(du.repo_path(cfg["paths"]["runs_table"]))
    row = runs[runs["run_name"] == run_name]
    if row.empty:
        raise SystemExit(f"{run_name} is not in {cfg['paths']['runs_table']}")
    return row.iloc[0]


def sentences(run_name, split, limit=None):
    """The run's target sentences of one split (dev or test), with each target's speaker ID."""
    cfg = du.load_config()
    labels = list(run_info(run_name)["target"])  # "A" for S-A, "ABC" for G3 and G+
    frames = []
    for spk in du.speakers(cfg):
        if spk["label"] in labels:
            df = du.read_tsv(er.split_path(cfg, spk, split))
            df = df.head(limit) if limit else df
            frames.append(df.assign(spk_id=spk["spk_id"]))
    return pd.concat(frames, ignore_index=True)


def sentence_seed(key):
    """The noise seed of a sentence: CRC-32 of its clip ID (the demo app uses the text of free input)."""
    return zlib.crc32(key.encode("utf-8"))


def load_model(ckpt, device):
    """The Matcha model of a checkpoint and the text settings it was trained with."""
    from matcha.cli import checkpoint_safe_globals, load_matcha

    with torch.serialization.safe_globals(checkpoint_safe_globals()):
        data_hparams = torch.load(ckpt, map_location="cpu", weights_only=False)["datamodule_hyper_parameters"]
    model = load_matcha(Path(ckpt).stem, ckpt, device)
    return model, data_hparams


def load_vocoder(device):
    """The frozen HiFi-GAN vocoder and its denoiser, as eval_references.vocode loads them."""
    from matcha.cli import load_vocoder as matcha_load_vocoder

    return matcha_load_vocoder(er.VOCODER, du.repo_path(er.VOCODER_CKPT), device)


def model_cleaners(data_hparams):
    """The cleaners that turn our IPA into the model's symbol IDs. The text is always IPA from
    english_cleaners2 (data_utils.phonemize, or the split files' `phonemes` column), so a model trained
    on raw text with english_cleaners2 (Matcha's pretrained VCTK model) reads it as it is, like the
    study's models (phonemes_passthrough). Every model the study trained already uses passthrough."""
    return ["phonemes_passthrough" if c == "english_cleaners2" else c for c in data_hparams["cleaners"]]


def synthesize_waveform(model, data_hparams, vocoder, denoiser, phonemes, spk_id, seed, device):
    """One sentence with the study's fixed settings: IPA phonemes, speaker ID (ignored by a
    one-speaker model) and noise seed in, waveform out (1-D float tensor at data_hparams['sample_rate']).
    synthesize.py and the demo app (demo_app.py) both call this, so the two cannot drift apart."""
    from matcha.cli import to_waveform
    from matcha.text import text_to_sequence
    from matcha.utils.utils import intersperse

    ids = text_to_sequence(phonemes, model_cleaners(data_hparams))[0]
    if data_hparams["add_blank"]:
        ids = intersperse(ids, 0)
    x = torch.tensor(ids, dtype=torch.long, device=device)[None]
    x_lengths = torch.tensor([x.shape[-1]], dtype=torch.long, device=device)
    spks = torch.tensor([spk_id], dtype=torch.long, device=device) if model.n_spks > 1 else None

    torch.manual_seed(seed)
    with torch.no_grad():
        output = model.synthesise(
            x, x_lengths, n_timesteps=N_TIMESTEPS, temperature=TEMPERATURE, spks=spks, length_scale=LENGTH_SCALE
        )
        return to_waveform(output["mel"], vocoder, denoiser, er.DENOISER_STRENGTH)


def synthesize(ckpt, sents, out_dir, device=None):
    """Write <out_dir>/<clip_id>.wav for every row of `sents` (from `sentences`) with checkpoint `ckpt`."""
    device = torch.device(device or pick_device())
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    du.write_tsv(sents.drop(columns="spk_id"), out_dir / "sentences.tsv")
    todo = sents[[not (out_dir / f"{cid}.wav").exists() for cid in sents["clip_id"]]]
    if todo.empty:
        return

    model, data_hparams = load_model(ckpt, device)
    vocoder, denoiser = load_vocoder(device)
    for row in tqdm(todo.itertuples(), total=len(todo), desc=f"Synthesizing ({Path(ckpt).stem})", leave=False):
        wav = synthesize_waveform(
            model, data_hparams, vocoder, denoiser, row.phonemes, row.spk_id, sentence_seed(row.clip_id), device
        )
        path = out_dir / f"{row.clip_id}.wav"
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.stem + ".partial.wav")  # renamed when complete, so a crash leaves no half clip
        sf.write(tmp, wav.numpy(), data_hparams["sample_rate"], "PCM_24")  # as Matcha's save_to_folder
        os.replace(tmp, path)


def selected_checkpoint(run_dir):
    """The checkpoint select_checkpoint.py chose for a run."""
    best = Path(run_dir) / "select" / "best.txt"
    if not best.exists():
        raise SystemExit(f"{best} is missing: run select_checkpoint.py first, or pass --ckpt")
    return best.read_text(encoding="utf-8").strip()


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--run", required=True, help="run name from configs/runs.csv")
    parser.add_argument("--split", default="test", choices=["test", "dev"])
    parser.add_argument("--ckpt", default=None, help="checkpoint (default: the one select_checkpoint.py chose)")
    parser.add_argument("--out-root", default=OUT_ROOT, help="folder holding <run>/ (default: %(default)s)")
    parser.add_argument("--out", default=None, help="output folder (default: <out-root>/<run>/<split>)")
    parser.add_argument("--limit", type=int, default=None, help="first N sentences per target (smoke test)")
    parser.add_argument("--device", default=None, help="cuda or cpu (default: cuda if available)")
    args = parser.parse_args()

    run_dir = Path(args.out_root) / args.run
    ckpt = args.ckpt or selected_checkpoint(run_dir)
    out = Path(args.out or run_dir / args.split)
    sents = sentences(args.run, args.split, args.limit)
    synthesize(ckpt, sents, out, args.device)
    print(f"{len(sents)} {args.split} sentences of {args.run} from {ckpt} in {out}")


if __name__ == "__main__":
    main()
