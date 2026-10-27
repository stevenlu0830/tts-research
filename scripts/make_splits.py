"""Step 3 of Phase 1: turn the kept candidates into the dev, test and training sets.

For each target speaker (A, B, C):
  - test (100) and dev (50): the first held-out candidates, in the fixed shuffled order, that were
    kept and are 3-10 s after trimming. These are locked first and never trained on: once written,
    a rerun that would change them stops with an error instead (delete the files to re-draw).
  - train_010min ... train_120min: prefixes of ONE shuffled list of kept training clips, each cut at
    the prefix whose total duration is closest to the target. Because they are prefixes of the same
    list, every smaller set is automatically inside every larger one (nested).
  - train_010min_b: the second 10-minute subset, taken from the clips after the 120-minute prefix,
    so it shares no clip with any other training set.
For each pool speaker: train_120min, built the same way.

Writes splits/<label>_<reader>/<set>.tsv and splits/summary.md.

Usage: .venv/bin/python scripts/make_splits.py
"""

import sys

import numpy as np
import pandas as pd

import data_utils as du

COLUMNS = ["clip_id", "wav", "sec", "text", "phonemes"]
LOCKED = ("test", "dev")


def closest_prefix(seconds, target_sec, start=0):
    """Number of clips from `start` whose total duration is closest to target_sec."""
    cum = np.cumsum(seconds[start:])
    if len(cum) == 0 or cum[-1] < target_sec * 0.9:
        raise ValueError(f"only {cum[-1] / 60 if len(cum) else 0:.1f} min available, need {target_sec / 60:.1f}")
    return int(np.argmin(np.abs(cum - target_sec))) + 1


def split_name(minutes, suffix=""):
    return f"train_{minutes:03d}min{suffix}"


def build_speaker(cfg, spk):
    cand = du.read_tsv(du.repo_path(cfg["paths"]["candidates_dir"]) / f"{spk['reader']}.tsv")
    if (cand.reject_reason == "asr_pending").any():
        raise SystemExit(f"reader {spk['reader']}: ASR not finished, run prepare_data.py first")
    cand["order"] = cand["order"].astype(int)
    cand["sec"] = cand["sec"].astype(float)
    kept = cand[cand.keep == "True"].sort_values("order")

    sets = {}
    s = cfg["subsets"]
    if spk["role"] == "target":
        h = cfg["heldout"]
        heldout = kept[(kept["pool"] == "heldout") & kept.sec.between(h["min_sec"], h["max_sec"])]
        if len(heldout) < h["test"] + h["dev"]:
            raise SystemExit(
                f"reader {spk['reader']}: only {len(heldout)} held-out clips pass the filters, "
                f"need {h['test'] + h['dev']}; raise heldout.candidate_factor"
            )
        sets["test"] = heldout.iloc[:h["test"]]
        sets["dev"] = heldout.iloc[h["test"]:h["test"] + h["dev"]]

        train = kept[kept["pool"] == "train"]
        secs = train.sec.to_numpy()
        for m in s["target_levels_min"]:
            sets[split_name(m)] = train.iloc[:closest_prefix(secs, m * 60)]
        used = len(sets[split_name(max(s["target_levels_min"]))])
        n_b = closest_prefix(secs, s["second_subset_min"] * 60, start=used)
        sets[split_name(s["second_subset_min"], "_b")] = train.iloc[used:used + n_b]
    else:
        train = kept[kept["pool"] == "train"]
        sets[split_name(s["pool_min"])] = train.iloc[:closest_prefix(train.sec.to_numpy(), s["pool_min"] * 60)]
    return sets


def check_locked(path, part):
    """Refuse to overwrite a dev/test set that already exists with different clips."""
    if not path.exists():
        return
    old = du.read_tsv(path).clip_id.tolist()
    if old != part.clip_id.tolist():
        sys.exit(f"{path} would change. Dev/test sets are locked; delete the file deliberately to re-draw it.")


def target_minutes(cfg, name):
    if name.startswith("train_"):
        return int(name.split("_")[1].removesuffix("min"))
    return None


def main():
    cfg = du.load_config()
    root = du.repo_path(cfg["paths"]["splits_dir"])
    summary = []
    for spk in du.speakers(cfg):
        try:
            sets = build_speaker(cfg, spk)
        except ValueError as e:
            sys.exit(f"reader {spk['reader']}: {e}; raise subsets.candidate_factor")
        folder = root / f"{spk['label']}_{spk['reader']}"
        for name in LOCKED:
            if name in sets:
                check_locked(folder / f"{name}.tsv", sets[name])
        for name, part in sets.items():
            du.write_tsv(part[COLUMNS], folder / f"{name}.tsv")
            minutes = part.sec.sum() / 60
            target = target_minutes(cfg, name)
            summary.append({
                "speaker": f"{spk['label']} ({spk['reader']}, {spk['gender']})",
                "set": name,
                "clips": len(part),
                "minutes": round(minutes, 2),
                "target_min": target or "",
                "deviation": f"{(minutes - target) / target:+.2%}" if target else "",
                "mean_clip_sec": round(part.sec.mean(), 2),
            })

    df = pd.DataFrame(summary)
    with open(root / "summary.md", "w", encoding="utf-8") as f:
        f.write("# Data splits\n\nGenerated by `scripts/make_splits.py` from `configs/data_pipeline.yaml`.\n\n")
        f.write(du.markdown_table(df))
        f.write("\n")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
