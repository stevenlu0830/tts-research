"""Step 1 of Phase 1: how much usable audio each Hi-Fi TTS reader has.

Reads the raw manifests (no audio), applies the same duration/text rules as prepare_data.py and
writes reports/1_speaker_stats.md, so the target and pool choices in configs/data_pipeline.yaml
can be justified with numbers.

Usage: .venv/bin/python scripts/speaker_stats.py
"""

import collections
import re

import pandas as pd

import data_utils as du


def readme_readers(raw_dir):
    """Reader ID -> (name, gender) from the statistics table in the dataset README."""
    out = {}
    row = re.compile(r"║\s*(\d+)\s*│\s*(.+?)\s*│\s*([FM])\s*│")
    with open(raw_dir / "README.txt", encoding="utf-8") as f:
        for line in f:
            m = row.search(line)
            if m:
                out[m.group(1)] = (m.group(2), m.group(3))
    return out


def main():
    cfg = du.load_config()
    raw = du.repo_path(cfg["paths"]["raw_dir"])
    names = readme_readers(raw)
    bandwidth = pd.read_csv(raw / "books_bandwidth.tsv", sep="\t", dtype={"RI": str})
    study = {(s["reader"], s["quality"]): s for s in du.speakers(cfg)}

    print("Counting how often each sentence occurs across the whole dataset...")
    text_counts = collections.Counter(du.all_manifest_texts(cfg))

    c, h = cfg["clips"], cfg["heldout"]
    rows = []
    for path in sorted(raw.glob("*_manifest_*_train.json")):
        reader, _, quality, _ = path.stem.split("_")
        clips = du.load_manifests(cfg, reader, quality)
        usable = [
            r for r in clips
            if c["min_sec"] <= r["duration"] <= c["max_sec"] and du.text_is_allowed(r["text_normalized"])
        ]
        heldout_ok = [
            r for r in usable
            if h["min_sec"] <= r["duration"] <= h["max_sec"]
            and text_counts[du.normalize_for_match(r["text_normalized"])] == 1
        ]
        bw = bandwidth[(bandwidth.RI == reader) & (bandwidth.AQ == quality)]
        name, gender = names.get(reader, ("?", "?"))
        s = study.get((reader, quality))
        rows.append({
            "reader": reader,
            "name": name,
            "gender": gender,
            "quality": quality,
            "books": len({r["audio_filepath"].split("/")[2] for r in clips}),
            "clips": len(clips),
            "hours": round(sum(r["duration"] for r in clips) / 3600, 1),
            "usable_hours": round(sum(r["duration"] for r in usable) / 3600, 1),
            "mean_clip_sec": round(sum(r["duration"] for r in usable) / max(len(usable), 1), 2),
            "heldout_candidates": len(heldout_ok),
            "mean_bandwidth_hz": int(bw.BANDWIDTH.mean()),
            "study_role": f"{s['role']} {s['label']} (spk {s['spk_id']})" if s else "not used",
        })

    df = pd.DataFrame(rows)
    df = df.sort_values(["quality", "reader"], key=lambda col: col.astype(int) if col.name == "reader" else col)
    out_dir = du.repo_path(cfg["paths"]["reports_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / "speaker_stats.csv", index=False)
    with open(out_dir / "1_speaker_stats.md", "w", encoding="utf-8") as f:
        f.write("# Hi-Fi TTS speaker statistics\n\n")
        f.write(
            f"Usable = {c['min_sec']:g}-{c['max_sec']:g} s and text without digits or symbols. Held-out candidates = usable, "
            f"{h['min_sec']:g}-{h['max_sec']:g} s, and a sentence that occurs only once in the whole dataset.\n\n"
        )
        f.write(du.markdown_table(df))
        f.write("\n")
    print(df.to_string(index=False))
    print(f"\nWrote {out_dir / '1_speaker_stats.md'}")


if __name__ == "__main__":
    main()
