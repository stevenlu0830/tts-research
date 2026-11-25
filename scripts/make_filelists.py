"""Step 4 of Phase 1: Matcha filelists, data configs (with mel statistics) and the run table.

Data configurations (25): one per arm x level, plus the second 10-minute subset ("b"):
  s_<a|b|c>_<010|030|060|120|010b>  specialized: one target speaker, `path|phonemes`
  g3_<level>                        generic: targets A, B, C, `path|spk_id|phonemes`
  gp_<level>                        generic + pool: targets plus 7 pool speakers at 120 min each
The validation filelist is the dev set of the target speakers in that configuration. The text
column holds IPA phonemes, so the data configs use Matcha's `phonemes_passthrough` cleaner.

Mel statistics (mean/std used by Matcha to normalize spectrograms) are computed from each
configuration's own training clips, with Matcha's own mel_spectrogram function. Per-clip sums are
cached in data/cache/mel_sums.tsv.

Run table (configs/runs.csv, 52 rows): 20 main configurations x 2 seeds, the second 10-minute
subset (5 configurations) x 2 seeds, and the 2 pilot runs.

Writes data/filelists/<config>/{train,val}.txt, configs/data/<config>.yaml, configs/runs.csv and
reports/1_data_configs.md.

Usage: .venv/bin/python scripts/make_filelists.py
"""

import math
import os
import warnings
from concurrent.futures import ProcessPoolExecutor

import pandas as pd
import torch
import torchaudio
from tqdm import tqdm

import data_utils as du

# Matcha's audio settings for the universal HiFi-GAN vocoder (same as its LJSpeech config).
MEL = dict(n_fft=1024, n_feats=80, sample_rate=22050, hop_length=256, win_length=1024, f_min=0, f_max=8000)


def level_tag(minutes, suffix=""):
    return f"{minutes:03d}{suffix}"


def data_configs(cfg):
    """Every data configuration: which split sets it trains on and which dev sets it validates on."""
    spks = du.speakers(cfg)
    targets = [s for s in spks if s["role"] == "target"]
    pool = [s for s in spks if s["role"] == "pool"]
    pool_set = f"train_{cfg['subsets']['pool_min']:03d}min"
    levels = [(m, "a", f"train_{m:03d}min", level_tag(m)) for m in cfg["subsets"]["target_levels_min"]]
    m_b = cfg["subsets"]["second_subset_min"]
    levels.append((m_b, "b", f"train_{m_b:03d}min_b", level_tag(m_b, "b")))

    out = []
    for minutes, subset, set_name, tag in levels:
        for t in targets:
            out.append({
                "name": f"s_{t['label'].lower()}_{tag}", "arm": "S", "target": t["label"], "level_min": minutes,
                "subset": subset, "n_spks": 1, "train": [(t, set_name)], "val": [t],
            })
        out.append({
            "name": f"g3_{tag}", "arm": "G3", "target": "ABC", "level_min": minutes, "subset": subset,
            "n_spks": len(targets), "train": [(t, set_name) for t in targets], "val": targets,
        })
        out.append({
            "name": f"gp_{tag}", "arm": "G+", "target": "ABC", "level_min": minutes, "subset": subset,
            "n_spks": len(spks), "train": [(t, set_name) for t in targets] + [(p, pool_set) for p in pool],
            "val": targets,
        })
    return out


def read_set(cfg, spk, set_name):
    return du.read_tsv(du.repo_path(cfg["paths"]["splits_dir"]) / f"{spk['label']}_{spk['reader']}" / f"{set_name}.tsv")


def filelist_lines(df, spk, n_spks):
    if n_spks == 1:
        return [f"{r.wav}|{r.phonemes}" for r in df.itertuples()]
    return [f"{r.wav}|{spk['spk_id']}|{r.phonemes}" for r in df.itertuples()]


def mel_sums(wav_rel):
    """(frames, sum, sum of squares) of one clip's log-mel spectrogram, as Matcha's loader computes it."""
    from matcha.utils.audio import mel_spectrogram

    torch.set_num_threads(1)
    warnings.filterwarnings("ignore", message="In 2.9")  # torchaudio.load deprecation notice
    audio, sr = torchaudio.load(du.repo_path(wav_rel))
    assert sr == MEL["sample_rate"], f"{wav_rel}: {sr} Hz"
    mel = mel_spectrogram(
        audio, MEL["n_fft"], MEL["n_feats"], sr, MEL["hop_length"], MEL["win_length"], MEL["f_min"], MEL["f_max"],
        center=False,
    ).squeeze().double()
    return mel.shape[-1], mel.sum().item(), (mel**2).sum().item()


def load_mel_cache(cfg, wavs):
    """Mel sums for every clip in `wavs`, computing (in parallel) and caching the missing ones."""
    path = du.repo_path(cfg["paths"]["cache_dir"]) / "mel_sums.tsv"
    cache = {}
    if path.exists():
        cache = {r.wav: (int(r.frames), float(r.sum), float(r.sumsq)) for r in du.read_tsv(path).itertuples()}
    todo = sorted(set(wavs) - set(cache))
    if todo:
        with ProcessPoolExecutor(max_workers=max(1, (os.cpu_count() or 2) - 2)) as ex:
            results = list(tqdm(ex.map(mel_sums, todo, chunksize=64), total=len(todo), desc="mel statistics", leave=False))
        cache.update(zip(todo, results))
        rows = [{"wav": w, "frames": f, "sum": s, "sumsq": q} for w, (f, s, q) in sorted(cache.items())]
        du.write_tsv(pd.DataFrame(rows), path)
    return cache


def mel_stats(cache, wavs):
    """Mean and standard deviation over every mel value of every frame, as Matcha's own
    generate_data_statistics.py computes them."""
    values = sum(cache[w][0] for w in wavs) * MEL["n_feats"]
    total = sum(cache[w][1] for w in wavs)
    total_sq = sum(cache[w][2] for w in wavs)
    mean = total / values
    return mean, math.sqrt(total_sq / values - mean**2)


def describe(cfg, dc):
    labels = {s["label"]: s for s in du.speakers(cfg)}
    if dc["arm"] == "S":
        t = labels[dc["target"]]
        who = f"target {t['label']} (reader {t['reader']}, {t['gender']})"
    elif dc["arm"] == "G3":
        who = "targets A, B, C (speaker IDs 0-2)"
    else:
        who = f"targets A, B, C (IDs 0-2) + 7 pool speakers at {cfg['subsets']['pool_min']} min each (IDs 3-9)"
    subset = "second, disjoint subset" if dc["subset"] == "b" else "nested subset"
    return f"Arm {dc['arm']}: {who}; {dc['level_min']} min per target ({subset})"


def write_data_config(path, cfg, dc, mean, std):
    fl = cfg["paths"]["filelists_dir"]
    text = f"""# Generated by scripts/make_filelists.py from configs/data_pipeline.yaml - do not edit by hand.
# {describe(cfg, dc)}
_target_: matcha.data.text_mel_datamodule.TextMelDataModule
name: {dc['name']}
train_filelist_path: {fl}/{dc['name']}/train.txt
valid_filelist_path: {fl}/{dc['name']}/val.txt
batch_size: 32
num_workers: 8
pin_memory: True
cleaners: [phonemes_passthrough]  # filelists already hold IPA phonemes
add_blank: True
n_spks: {dc['n_spks']}
n_fft: {MEL['n_fft']}
n_feats: {MEL['n_feats']}
sample_rate: {MEL['sample_rate']}
hop_length: {MEL['hop_length']}
win_length: {MEL['win_length']}
f_min: {MEL['f_min']}
f_max: {MEL['f_max']}
data_statistics:  # computed from this configuration's training clips
  mel_mean: {mean:.6f}
  mel_std: {std:.6f}
seed: ${{seed}}
load_durations: false
"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def run_table(cfg, dcs):
    seeds = cfg["runs"]["seeds"]
    rows = []
    for dc in dcs:
        purpose = "main" if dc["subset"] == "a" else "second_subset"
        for seed in seeds:
            rows.append({
                "run_name": f"{dc['name']}_seed{seed}", "purpose": purpose, "arm": dc["arm"], "target": dc["target"],
                "level_min": dc["level_min"], "subset": dc["subset"], "seed": seed, "n_spks": dc["n_spks"],
                "data_config": dc["name"],
            })
    # Pilot (Phase 4): S-A and G+ at the smallest level, with their own seed.
    m = min(cfg["subsets"]["target_levels_min"])
    for name, arm, target, n in ((f"s_a_{m:03d}", "S", "A", 1), (f"gp_{m:03d}", "G+", "ABC", len(du.speakers(cfg)))):
        seed = cfg["runs"]["pilot_seed"]
        rows.append({
            "run_name": f"pilot_{name}_seed{seed}", "purpose": "pilot", "arm": arm, "target": target,
            "level_min": m, "subset": "a", "seed": seed, "n_spks": n, "data_config": name,
        })
    return pd.DataFrame(rows)


def main():
    cfg = du.load_config()
    dcs = data_configs(cfg)
    fl_root = du.repo_path(cfg["paths"]["filelists_dir"])

    built = []
    for dc in dcs:
        train_lines, val_lines, train_wavs, target_min = [], [], [], 0.0
        for spk, set_name in dc["train"]:
            df = read_set(cfg, spk, set_name)
            train_lines += filelist_lines(df, spk, dc["n_spks"])
            train_wavs += df.wav.tolist()
            if spk["role"] == "target":
                target_min += df.sec.astype(float).sum() / 60
        for spk in dc["val"]:
            val_lines += filelist_lines(read_set(cfg, spk, "dev"), spk, dc["n_spks"])
        folder = fl_root / dc["name"]
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "train.txt").write_text("\n".join(train_lines) + "\n", encoding="utf-8")
        (folder / "val.txt").write_text("\n".join(val_lines) + "\n", encoding="utf-8")
        built.append((dc, train_wavs, target_min))

    cache = load_mel_cache(cfg, [w for _, wavs, _ in built for w in wavs])
    summary = []
    for dc, train_wavs, target_min in built:
        mean, std = mel_stats(cache, train_wavs)
        write_data_config(du.repo_path(cfg["paths"]["data_configs_dir"]) / f"{dc['name']}.yaml", cfg, dc, mean, std)
        total_min = sum(cache[w][0] for w in train_wavs) * MEL["hop_length"] / MEL["sample_rate"] / 60
        summary.append({
            "data_config": dc["name"], "arm": dc["arm"], "n_spks": dc["n_spks"], "train_clips": len(train_wavs),
            "target_min": round(target_min, 1), "total_min": round(total_min, 1),
            "mel_mean": round(mean, 4), "mel_std": round(std, 4),
        })

    runs = run_table(cfg, dcs)
    runs.to_csv(du.repo_path(cfg["paths"]["runs_table"]), index=False)
    summary = pd.DataFrame(summary)
    with open(du.repo_path(cfg["paths"]["reports_dir"]) / "1_data_configs.md", "w", encoding="utf-8") as f:
        f.write("# Data configurations\n\n")
        f.write(
            "Generated by `scripts/make_filelists.py`. `target_min` = target-speaker audio summed over the "
            "targets in the configuration; `total_min` adds the pool. Mel statistics come from each "
            "configuration's own training clips.\n\n"
        )
        f.write(du.markdown_table(summary))
        f.write(f"\n\nRuns: {len(runs)} in `{cfg['paths']['runs_table']}` ")
        f.write("(" + ", ".join(f"{k} {v}" for k, v in runs.purpose.value_counts().items()) + ").\n")
    print(summary.to_string(index=False))
    print(f"\n{len(dcs)} data configurations, {len(runs)} runs -> {cfg['paths']['runs_table']}")
    print(runs.purpose.value_counts().to_string())


if __name__ == "__main__":
    main()
