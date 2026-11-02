"""Phase 2: score a folder of clips against their sentences, one CSV row per clip.

Metrics (see "Evaluation and analysis" in the README); every one reuses a published implementation:
  wer      transcribe with HuBERT-large CTC (no language model, so it cannot guess mumbled words),
           normalize both texts with Whisper's English normalizer and score them with jiwer:
           wer_hubert, cer_hubert. This is the primary intelligibility metric.
  whisper  the same with Whisper large-v3 (seed-tts-eval's English ASR) as a second check:
           wer_whisper, cer_whisper.
  sim      speaker similarity: the mean cosine similarity between the clip and the speaker's
           reference recordings (their 50 real dev clips, never including the recording of the
           clip's own sentence), with two speaker models: sim_wavlm (WavLM-large + ECAPA-TDNN, the
           SIM model of seed-tts-eval) and sim_ecapa (SpeechBrain ECAPA-TDNN).
  utmos    predicted naturalness on a 1-5 MOS scale (UTMOS22 strong learner, SpeechMOS).
  mcd      mcd and log_f0_rmse against the real recording of the same sentence (ESPnet's scripts),
           after DTW alignment. Left empty when the clip is that recording itself.

Input: a folder laid out as <clips>/<clip_id>.wav, plus one or more split files
(splits/<speaker>/test.tsv or dev.tsv) giving each clip's text and real recording. The real
recordings live at data/wavs/<clip_id>.wav, so `--clips data/wavs` scores the recordings themselves.

Usage:
  .venv/bin/python scripts/evaluate.py --clips outputs/<run>/test \
      --sentences splits/A_92/test.tsv --out outputs/<run>/metrics.csv
  .venv/bin/python scripts/evaluate.py ... --metrics wer sim    # only some metrics

Other scripts import `load_clips`, `score` and `summarize`. Each model runs in its own short-lived
process (see `run_isolated`), so only one is in memory at a time and its memory is fully returned
when it ends. Keeping them all in one process made a 24 GB Mac run out of memory.
"""

import os

# Let the few operations Apple's GPU backend lacks run on the CPU instead of failing.
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import argparse
import functools
import gc
import multiprocessing
import re
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import jiwer
import librosa
import numpy as np
import pandas as pd
import soundfile as sf
import torch
from tqdm import tqdm

import data_utils as du
import espnet_mcd_f0
import wavlm_ecapa

# Deprecation notices from library code we do not change (HiFi-GAN, SpeechBrain, SpeechMOS).
warnings.filterwarnings("ignore", message=".*weight_norm.* is deprecated")
warnings.filterwarnings("ignore", message=".*list_audio_backends.*")

METRICS = ("wer", "whisper", "sim", "utmos", "mcd")
SAMPLE_RATE = 16000  # input rate of every model here; MCD and F0 use the clips' own 22.05 kHz
MIN_SAMPLES = SAMPLE_RATE // 10  # a clip shorter than 0.1 s counts as empty: no transcript, no scores

# Every model is pinned to an exact revision so a later upload cannot change the numbers.
HUBERT = ("facebook/hubert-large-ls960-ft", "ece5fabbf034c1073acae96d5401b25be96709d8")
WHISPER = ("openai/whisper-large-v3", "06f233fe06e710322aca913c1bc4249a0d71fce1")
WHISPER_BATCH = 4  # as fast as 8 on the Mac, with 4 GB less memory at its peak
ECAPA = ("speechbrain/spkrec-ecapa-voxceleb", "0f99f2d0ebe89ac095bcc5903c4dd8f72b367286")
SPEECHMOS_REPO = "tarepan/SpeechMOS:ed25eacbfa42b99156c36ebec67a733b5dbb9b79"  # tag v1.2.0
UTMOS_CKPT_URL = "https://github.com/tarepan/SpeechMOS/releases/download/v1.0.0/utmos22_strong_step7459_v1.pt"
UTMOS_CKPT_SHA256 = "38aa51ab79e2a4e09a1449758a4b37e9cbb2e8235a49662a732d33a9ba1e9bff"
SIM_MODELS = ("wavlm", "ecapa")
# Each MCD worker process re-imports torch and transformers (about 0.5 GB), so not one per core.
MCD_WORKERS = min(6, os.cpu_count())

# Columns of the per-clip CSV, in order. Rates are fractions (0.05 = 5%).
COLUMNS = [
    "clip_id", "speaker", "reader", "sec", "text", "text_norm", "n_words", "n_chars",
    "hyp_hubert", "wer_hubert", "cer_hubert", "hyp_whisper", "wer_whisper", "cer_whisper",
    "sim_wavlm", "sim_ecapa", "utmos", "mcd", "log_f0_rmse", "wav",
]
# Averaged per speaker by `summarize`. Word and character error rates are pooled over the whole set
# (total errors / total words), the usual way to report WER; the rest are plain means.
POOLED = {"wer_hubert": "n_words", "cer_hubert": "n_chars", "wer_whisper": "n_words", "cer_whisper": "n_chars"}
MEANS = ["sim_wavlm", "sim_ecapa", "utmos", "mcd", "log_f0_rmse"]


def pick_device():
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def run_isolated(fn, *args):
    """Run fn(*args) in a fresh process and return its result.

    On Apple GPUs, PyTorch keeps memory for every new input length it sees and never hands it back
    (about 12 MB per clip for HuBERT), even after the model is freed. Over a few hundred clips and
    several models that filled a 24 GB Mac. A process that ends returns all of its memory.
    """
    with ProcessPoolExecutor(max_workers=1, mp_context=multiprocessing.get_context("spawn")) as pool:
        return pool.submit(fn, *args).result()


def load_16k(path):
    """Mono float waveform at 16 kHz."""
    x, sr = sf.read(path, dtype="float32")
    if x.ndim > 1:
        x = x.mean(axis=1)
    return librosa.resample(x, orig_sr=sr, target_sr=SAMPLE_RATE) if sr != SAMPLE_RATE else x


# --- Clips and reference recordings ------------------------------------------------------------


def load_clips(clips_dir, sentence_tsvs):
    """One row per sentence: the clip to score, its text, its speaker and its real recording."""
    cfg = du.load_config()
    label = {s["reader"]: s["label"] for s in du.speakers(cfg)}
    clips = pd.concat([du.read_tsv(t)[["clip_id", "wav", "text"]] for t in sentence_tsvs], ignore_index=True)
    clips = clips.rename(columns={"wav": "recording"})
    if clips["clip_id"].duplicated().any():
        raise ValueError("the same sentence appears in more than one --sentences file")
    clips["reader"] = clips["clip_id"].str.split("_").str[0]
    clips["speaker"] = clips["reader"].map(label)
    clips["recording"] = [str(du.repo_path(p)) for p in clips["recording"]]
    clips["wav"] = [str(Path(clips_dir) / f"{cid}.wav") for cid in clips["clip_id"]]
    missing = [p for p in clips["wav"] if not Path(p).exists()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} clips missing from {clips_dir}, e.g. {missing[0]}")
    return clips


def reference_set(reader):
    """The speaker's SIM references: their real dev recordings (clip_id, wav)."""
    cfg = du.load_config()
    spk = next(s for s in du.speakers(cfg) if s["reader"] == reader)
    path = du.repo_path(cfg["paths"]["splits_dir"]) / f"{spk['label']}_{reader}" / "dev.tsv"
    refs = du.read_tsv(path)[["clip_id", "wav"]]
    refs["wav"] = [str(du.repo_path(p)) for p in refs["wav"]]
    return refs


# --- Models (each loaded once per process) ------------------------------------------------------


@functools.cache
def whisper_normalizer():
    from transformers import WhisperTokenizer
    from transformers.models.whisper.english_normalizer import EnglishTextNormalizer

    tokenizer = WhisperTokenizer.from_pretrained(WHISPER[0], revision=WHISPER[1])
    return EnglishTextNormalizer(tokenizer.english_spelling_normalizer)


def normalize_text(text):
    """Whisper's English normalizer: lowercase, no punctuation, contractions and numbers spelled out,
    British spellings mapped to American. Applied to both the reference and the transcript.

    It deletes everything between parentheses (meant for Whisper's own "(laughs)"), but in book text
    those words are read aloud, so the parentheses become spaces first.
    """
    return whisper_normalizer()(re.sub(r"[()]", " ", text))


@functools.cache
def hubert(device):
    from transformers import HubertForCTC, Wav2Vec2Processor

    processor = Wav2Vec2Processor.from_pretrained(HUBERT[0], revision=HUBERT[1])
    model = HubertForCTC.from_pretrained(HUBERT[0], revision=HUBERT[1]).to(device).eval()
    return processor, model


@functools.cache
def whisper(device):
    from transformers import WhisperForConditionalGeneration, WhisperProcessor

    processor = WhisperProcessor.from_pretrained(WHISPER[0], revision=WHISPER[1])
    model = WhisperForConditionalGeneration.from_pretrained(WHISPER[0], revision=WHISPER[1], torch_dtype=torch.float32)
    return processor, model.to(device).eval()


@functools.cache
def speaker_model(name, device):
    if name == "wavlm":
        return wavlm_ecapa.WavLMSeedTtsEmbedder(device)
    from speechbrain.inference.speaker import EncoderClassifier
    from speechbrain.utils.fetching import FetchConfig

    return EncoderClassifier.from_hparams(
        source=ECAPA[0],
        savedir=str(du.repo_path("checkpoints/pretrained/spkrec-ecapa-voxceleb")),
        fetch_config=FetchConfig(revision=ECAPA[1]),
        run_opts={"device": device},
    )


@functools.cache
def utmos_model(device):
    # pretrained=False, then load the checkpoint ourselves, so its digest is checked.
    model = torch.hub.load(SPEECHMOS_REPO, "utmos22_strong", trust_repo=True, pretrained=False, skip_validation=True)
    ckpt = Path(torch.hub.get_dir()) / "checkpoints" / f"{UTMOS_CKPT_SHA256}.pt"
    if not ckpt.exists():
        ckpt.parent.mkdir(parents=True, exist_ok=True)
        torch.hub.download_url_to_file(UTMOS_CKPT_URL, str(ckpt), hash_prefix=UTMOS_CKPT_SHA256)
    model.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))
    return model.to(device).eval()


def empty_cache():
    """Hand the memory the GPU allocator keeps for reuse back to the system."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    elif torch.backends.mps.is_available():
        torch.mps.empty_cache()


# --- Metrics ------------------------------------------------------------------------------------


def transcribe_hubert(audio, device):
    """Greedy CTC transcripts, one clip at a time so no padding reaches the model."""
    processor, model = hubert(device)
    out = []
    for x in tqdm(audio, desc="HuBERT ASR", leave=False):
        if len(x) < MIN_SAMPLES:
            out.append("")
            continue
        inputs = processor(x, sampling_rate=SAMPLE_RATE, return_tensors="pt")
        with torch.no_grad():
            logits = model(inputs.input_values.to(device)).logits
        out.append(processor.batch_decode(logits.argmax(dim=-1))[0])
    return out


def transcribe_whisper(audio, device):
    """English transcription, greedy decoding, as seed-tts-eval runs Whisper large-v3."""
    processor, model = whisper(device)
    out = [""] * len(audio)
    todo = [i for i, x in enumerate(audio) if len(x) >= MIN_SAMPLES]
    for start in tqdm(range(0, len(todo), WHISPER_BATCH), desc="Whisper ASR", leave=False):
        idx = todo[start : start + WHISPER_BATCH]
        inputs = processor([audio[i] for i in idx], sampling_rate=SAMPLE_RATE, return_tensors="pt", return_attention_mask=True)
        with torch.no_grad():
            ids = model.generate(
                inputs.input_features.to(device), attention_mask=inputs.attention_mask.to(device), language="en", task="transcribe"
            )
        for i, text in zip(idx, processor.batch_decode(ids, skip_special_tokens=True)):
            out[i] = text.strip()
        # Generation leaves many odd-sized blocks in the allocator's cache; without this the
        # Mac's GPU memory grows by several GB.
        empty_cache()
    return out


def error_rates(refs, hyps):
    """Per clip (WER, CER) between a normalized reference and a raw transcript."""
    out = []
    for ref, hyp in zip(refs, hyps):
        hyp = normalize_text(hyp)
        out.append((jiwer.process_words(ref, hyp).wer, jiwer.process_characters(ref, hyp).cer))
    return out


def embed(name, audio, device):
    """Unit-length speaker embeddings (N, D); NaN rows for clips too short to embed."""
    model = speaker_model(name, device)
    out = []
    for x in tqdm(audio, desc=f"{name} embeddings", leave=False):
        if len(x) < MIN_SAMPLES:
            out.append(None)
        elif name == "wavlm":
            out.append(model.embed(x).numpy())
        else:
            with torch.no_grad():
                e = model.encode_batch(torch.from_numpy(x).unsqueeze(0)).squeeze().cpu()
            out.append(torch.nn.functional.normalize(e, dim=0).numpy())
    dim = next((e.shape[0] for e in out if e is not None), 1)
    return np.stack([np.full(dim, np.nan) if e is None else e for e in out])


def similarity_matrix(name, audio, clip_ids, readers, device):
    """Mean SIM of every clip with every listed speaker's references -> array (clips, readers).

    A clip is never compared with the recording of its own sentence, should it be a reference.
    """
    emb = embed(name, audio, device)
    out = np.empty((len(audio), len(readers)))
    for j, reader in enumerate(readers):
        refs = reference_set(reader)
        ref_emb = embed(name, [load_16k(p) for p in refs["wav"]], device)
        for i, cid in enumerate(clip_ids):
            keep = (refs["clip_id"] != cid).to_numpy()
            out[i, j] = np.mean(ref_emb[keep] @ emb[i])
    return out


def utmos(audio, device):
    model = utmos_model(device)
    out = []
    for x in tqdm(audio, desc="UTMOS", leave=False):
        if len(x) < MIN_SAMPLES:
            out.append(np.nan)
            continue
        with torch.no_grad():
            out.append(model(torch.from_numpy(x).unsqueeze(0).to(device), SAMPLE_RATE).item())
    return out


def mcd_f0(pairs):
    """(MCD, log-F0 RMSE) for each (clip, recording) pair, on all CPU cores."""
    with ProcessPoolExecutor(max_workers=MCD_WORKERS) as pool:
        futures = [pool.submit(espnet_mcd_f0.score_pair, gen, gt) for gen, gt in pairs]
        return [f.result() for f in tqdm(futures, desc="MCD and log-F0", leave=False)]


# --- Scoring ------------------------------------------------------------------------------------


def score(clips, metrics=METRICS, device=None):
    """Score every clip in `clips` (from load_clips) with the chosen metrics; one row per clip."""
    device = device or pick_device()
    out = clips[["clip_id", "speaker", "reader", "text", "wav"]].reset_index(drop=True)
    audio = [load_16k(p) for p in tqdm(out["wav"], desc="Loading clips", leave=False)]
    out["sec"] = [len(x) / SAMPLE_RATE for x in audio]
    out["text_norm"] = [normalize_text(t) for t in out["text"]]
    out["n_words"] = [len(t.split()) for t in out["text_norm"]]
    out["n_chars"] = [len(t) for t in out["text_norm"]]

    for metric, asr, transcribe in (("wer", "hubert", transcribe_hubert), ("whisper", "whisper", transcribe_whisper)):
        if metric not in metrics:
            continue
        hyps = run_isolated(transcribe, audio, device)
        out[f"hyp_{asr}"] = hyps
        out[[f"wer_{asr}", f"cer_{asr}"]] = error_rates(out["text_norm"], hyps)

    if "sim" in metrics:
        readers = sorted(out["reader"].unique())
        column = [readers.index(r) for r in out["reader"]]
        for name in SIM_MODELS:
            sims = run_isolated(similarity_matrix, name, audio, list(out["clip_id"]), readers, device)
            out[f"sim_{name}"] = sims[np.arange(len(out)), column]

    if "utmos" in metrics:
        out["utmos"] = run_isolated(utmos, audio, device)

    if "mcd" in metrics:
        recordings = clips["recording"].reset_index(drop=True)
        todo = [
            i for i in range(len(out))
            if len(audio[i]) >= MIN_SAMPLES and Path(out["wav"][i]).resolve() != Path(recordings[i]).resolve()
        ]
        out["mcd"] = np.nan
        out["log_f0_rmse"] = np.nan
        if todo:
            results = mcd_f0([(out["wav"][i], recordings[i]) for i in todo])
            out.loc[todo, ["mcd", "log_f0_rmse"]] = np.array(results)

    return out[[c for c in COLUMNS if c in out.columns]]


def summarize(df):
    """Per speaker, plus all speakers together: pooled error rates and mean scores."""
    groups = [(spk, g) for spk, g in df.groupby("speaker")] + [("all", df)]
    rows = []
    for spk, g in groups:
        row = {"speaker": spk, "clips": len(g)}
        for col, weight in POOLED.items():
            if col in g:
                row[col] = (g[col] * g[weight]).sum() / g[weight].sum()
        for col in MEANS:
            if col in g:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)
                    row[col] = np.nanmean(g[col])
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--clips", required=True, help="folder holding <clip_id>.wav for every sentence")
    parser.add_argument("--sentences", nargs="+", required=True, help="split files with the texts and real recordings")
    parser.add_argument("--out", required=True, help="per-clip CSV to write")
    parser.add_argument("--metrics", nargs="+", choices=METRICS, default=list(METRICS))
    parser.add_argument("--device", default=None, help="cuda, mps or cpu (default: the fastest available)")
    args = parser.parse_args()

    df = score(load_clips(args.clips, args.sentences), args.metrics, args.device)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False, float_format="%.6g")
    print(f"Wrote {len(df)} rows to {out}\n")
    print(summarize(df).round(4).to_string(index=False))


if __name__ == "__main__":
    main()
