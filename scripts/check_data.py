"""Step 5 of Phase 1: automatic checks on everything the pipeline produced.

Phase 1 is done when this script passes. It checks:
  - splits:    dev/test sizes and durations, nesting of the 10/30/60/120-minute subsets, the second
               10-minute subset sharing no clip with them, every training set within +-2% of its
               target duration, and no dev/test sentence in any training set of any speaker;
  - audio:     every clip in a split exists as 22.05 kHz mono 16-bit WAV of the expected length;
  - each of the 25 data configurations: its filelists contain exactly the expected split sets, use
               the right line format and consistent speaker IDs, hold only known phoneme symbols,
               and the mel statistics in its config match its training clips; one batch then
               loads through Matcha's own data loader;
  - the run table: 52 runs, each pointing to a valid data configuration with matching settings.
It then reports, for each of the 52 runs, whether everything that run depends on passed.

The expected contents are rebuilt here from configs/data_pipeline.yaml, independently of
make_filelists.py, so a mistake in one script is not silently repeated in the other.

Usage: .venv/bin/python scripts/check_data.py
Exit code 0 = all checks passed, 1 = at least one failed.
"""

import collections
import math
import random
import sys
import warnings

import pandas as pd
import soundfile as sf
import yaml

import data_utils as du
import make_filelists as mf

TOLERANCE = 0.02  # allowed relative deviation of a training set from its target duration
GLOBAL = "global"  # scope of checks every run depends on


class Checks:
    """Collects pass/fail results, each tagged with the scope (global, a data config or a run) it affects."""

    def __init__(self):
        self.failures = collections.defaultdict(list)
        self.count = collections.Counter()

    def check(self, scope, ok, message):
        self.count[scope] += 1
        if not ok:
            self.failures[scope].append(message)
        return ok


def expected_configs(cfg):
    """name -> (arm, n_spks, {speaker label: split set}, [val speaker labels]), rebuilt from the config."""
    targets = list(cfg["targets"])
    pool = [f"P{i + 1}" for i in range(len(cfg["pool"]))]
    s = cfg["subsets"]
    levels = [(f"{m:03d}", f"train_{m:03d}min") for m in s["target_levels_min"]]
    levels.append((f"{s['second_subset_min']:03d}b", f"train_{s['second_subset_min']:03d}min_b"))
    pool_set = f"train_{s['pool_min']:03d}min"
    out = {}
    for tag, set_name in levels:
        for t in targets:
            out[f"s_{t.lower()}_{tag}"] = ("S", 1, {t: set_name}, [t])
        out[f"g3_{tag}"] = ("G3", len(targets), {t: set_name for t in targets}, targets)
        out[f"gp_{tag}"] = ("G+", len(targets) + len(pool), {**{t: set_name for t in targets}, **{p: pool_set for p in pool}}, targets)
    return out


def set_minutes(name, cfg):
    if name.startswith("train_"):
        return int(name.split("_")[1].removesuffix("min"))
    return None


def check_splits(c, cfg, spks, splits):
    """Per-speaker split checks. `splits[label][set_name]` is the split DataFrame."""
    h, s = cfg["heldout"], cfg["subsets"]
    for spk in spks:
        label, sets = spk["label"], splits[spk["label"]]
        cand = du.read_tsv(du.repo_path(cfg["paths"]["candidates_dir"]) / f"{spk['reader']}.tsv").set_index("clip_id")
        for name, df in sets.items():
            ids = df.clip_id
            c.check(GLOBAL, ids.is_unique, f"{label} {name}: duplicate clips")
            if not c.check(GLOBAL, ids.isin(cand.index).all(), f"{label} {name}: clips that are not candidates of reader {spk['reader']}"):
                continue
            c.check(GLOBAL, (cand.loc[ids, "keep"] == "True").all(), f"{label} {name}: contains rejected candidates")
            expected_pool = "heldout" if name in ("dev", "test") else "train"
            c.check(GLOBAL, (cand.loc[ids, "pool"] == expected_pool).all(), f"{label} {name}: clips not from the {expected_pool} pool")
            target = set_minutes(name, cfg)
            if target:
                minutes = df.sec.sum() / 60
                c.check(GLOBAL, abs(minutes - target) <= TOLERANCE * target,
                        f"{label} {name}: {minutes:.2f} min, more than {TOLERANCE:.0%} from {target} min")

        if spk["role"] == "target":
            for name, n in (("test", h["test"]), ("dev", h["dev"])):
                c.check(GLOBAL, len(sets[name]) == n, f"{label} {name}: {len(sets[name])} clips, expected {n}")
                c.check(GLOBAL, sets[name].sec.between(h["min_sec"], h["max_sec"]).all(),
                        f"{label} {name}: clips outside {h['min_sec']}-{h['max_sec']} s")
            c.check(GLOBAL, not set(sets["dev"].clip_id) & set(sets["test"].clip_id), f"{label}: dev and test share clips")

            levels = sorted(s["target_levels_min"])
            for small, large in zip(levels, levels[1:]):
                a, b = sets[f"train_{small:03d}min"].clip_id, sets[f"train_{large:03d}min"].clip_id
                c.check(GLOBAL, set(a) <= set(b), f"{label}: train_{small:03d}min is not inside train_{large:03d}min")
                c.check(GLOBAL, list(a) == list(b[:len(a)]), f"{label}: train_{small:03d}min is not a prefix of train_{large:03d}min")
            second = set(sets[f"train_{s['second_subset_min']:03d}min_b"].clip_id)
            c.check(GLOBAL, not second & set(sets[f"train_{max(levels):03d}min"].clip_id),
                    f"{label}: the second {s['second_subset_min']}-minute subset shares clips with the nested subsets")
        else:
            c.check(GLOBAL, set(sets) == {f"train_{s['pool_min']:03d}min"}, f"{label}: unexpected split sets {sorted(sets)}")

    # No dev/test sentence (or clip) in any training set of any speaker.
    heldout = pd.concat([splits[t][n] for t in cfg["targets"] for n in ("dev", "test")])
    heldout_text = {du.normalize_for_match(t) for t in heldout.text}
    for label, sets in splits.items():
        for name, df in sets.items():
            if not name.startswith("train_"):
                continue
            leaked = [t for t in df.text if du.normalize_for_match(t) in heldout_text]
            c.check(GLOBAL, not leaked, f"{label} {name}: {len(leaked)} dev/test sentences, e.g. {leaked[:1]}")
            c.check(GLOBAL, not set(df.clip_id) & set(heldout.clip_id), f"{label} {name}: contains dev/test clips")


def check_audio(cfg, splits):
    """wav -> problem (empty string when fine) for every clip in any split."""
    a = cfg["audio"]
    expected = {}
    for sets in splits.values():
        for df in sets.values():
            expected.update(zip(df.wav, df.sec))
    problems = {}
    for wav, sec in expected.items():
        path = du.repo_path(wav)
        if not path.exists():
            problems[wav] = "missing"
            continue
        info = sf.info(path)
        if info.samplerate != a["sample_rate"] or info.channels != 1 or info.subtype != "PCM_16":
            problems[wav] = f"{info.samplerate} Hz, {info.channels} ch, {info.subtype}"
        elif abs(info.duration - sec) > 0.002:
            problems[wav] = f"{info.duration:.3f} s, split says {sec:.3f} s"
        elif not cfg["clips"]["min_sec"] <= info.duration <= cfg["clips"]["max_sec"]:
            problems[wav] = f"{info.duration:.2f} s"
        else:
            problems[wav] = ""
    return problems


def read_filelist(path):
    with open(path, encoding="utf-8") as f:
        return [line.rstrip("\n").split("|") for line in f if line.strip()]


def check_data_config(c, cfg, name, spec, spks, splits, audio, mel_cache):
    arm, n_spks, train_sets, val_labels = spec
    by_label = {s["label"]: s for s in spks}
    by_wav_dir = {f"{cfg['paths']['wav_dir']}/{s['reader']}_{s['quality']}/": s for s in spks}
    scope = f"config {name}"

    def speaker_of(wav):
        return next((s for prefix, s in by_wav_dir.items() if wav.startswith(prefix)), None)

    # Data config file.
    path = du.repo_path(cfg["paths"]["data_configs_dir"]) / f"{name}.yaml"
    if not c.check(scope, path.exists(), f"{path} missing"):
        return
    dc = yaml.safe_load(path.read_text(encoding="utf-8"))
    c.check(scope, dc["n_spks"] == n_spks, f"n_spks {dc['n_spks']}, expected {n_spks}")
    c.check(scope, dc["cleaners"] == ["phonemes_passthrough"], f"cleaners {dc['cleaners']}")
    c.check(scope, all(dc[k] == v for k, v in mf.MEL.items()), "audio/mel settings differ from the vocoder's")
    files = {}
    for kind in ("train", "valid"):
        fl = du.repo_path(dc[f"{kind}_filelist_path"])
        if c.check(scope, fl.exists(), f"{fl} missing"):
            files[kind] = read_filelist(fl)
    if len(files) < 2:
        return

    # Line format, speaker IDs, phonemes.
    n_fields = 2 if n_spks == 1 else 3
    for kind, lines in files.items():
        c.check(scope, all(len(f) == n_fields for f in lines), f"{kind}: lines without exactly {n_fields} fields")
        lines = [f for f in lines if len(f) == n_fields]
        for f in lines:
            owner = speaker_of(f[0])
            if not c.check(scope, owner is not None, f"{kind}: {f[0]} belongs to no study speaker"):
                break
            if n_spks > 1 and not c.check(scope, f[1] == str(owner["spk_id"]),
                                          f"{kind}: {f[0]} has speaker ID {f[1]}, expected {owner['spk_id']}"):
                break
        c.check(scope, all(du.phonemes_are_valid(f[-1]) for f in lines), f"{kind}: phonemes Matcha's symbol table does not know")
        c.check(scope, all(f[-1] == f[-1].strip() for f in lines), f"{kind}: phonemes with leading/trailing spaces")

    # Exactly the expected clips: train = the split sets, val = the targets' dev sets.
    expected_train = [w for lab, s in train_sets.items() for w in splits[lab][s].wav]
    expected_val = [w for lab in val_labels for w in splits[lab]["dev"].wav]
    train_wavs = [f[0] for f in files["train"]]
    val_wavs = [f[0] for f in files["valid"]]
    c.check(scope, collections.Counter(train_wavs) == collections.Counter(expected_train),
            f"train filelist differs from the split sets {train_sets}")
    c.check(scope, collections.Counter(val_wavs) == collections.Counter(expected_val), "val filelist differs from the dev sets")
    c.check(scope, {speaker_of(w)["label"] for w in train_wavs if speaker_of(w)} == set(train_sets),
            f"train speakers differ from {sorted(train_sets)}")
    heldout = {w for t in cfg["targets"] for n in ("dev", "test") for w in splits[t][n].wav}
    c.check(scope, not set(train_wavs) & heldout, "train filelist contains dev/test clips")
    heldout_phonemes = {p for t in cfg["targets"] for n in ("dev", "test") for p in splits[t][n].phonemes}
    c.check(scope, not {f[-1] for f in files["train"]} & heldout_phonemes, "train filelist contains a dev/test sentence")

    # Durations per speaker within tolerance of the level (targets) or pool amount.
    secs = {w: s for sets in splits.values() for df in sets.values() for w, s in zip(df.wav, df.sec)}
    per_speaker = collections.defaultdict(float)
    for w in train_wavs:
        if w in secs and speaker_of(w):
            per_speaker[speaker_of(w)["label"]] += secs[w] / 60
    for label, set_name in train_sets.items():
        target = set_minutes(set_name, cfg)
        got = per_speaker.get(label, 0.0)
        c.check(scope, abs(got - target) <= TOLERANCE * target,
                f"{label}: {got:.2f} min in train, more than {TOLERANCE:.0%} from {target} min")

    # Audio files.
    bad = [f"{w} ({audio.get(w, 'not in any split')})" for w in set(train_wavs) | set(val_wavs) if audio.get(w) != ""]
    c.check(scope, not bad, f"{len(bad)} bad audio files, e.g. {bad[:2]}")

    # Mel statistics recomputed from the cached per-clip sums.
    if c.check(scope, all(w in mel_cache for w in train_wavs), "mel sums missing for some training clips"):
        mean, std = mf.mel_stats(mel_cache, train_wavs)
        stats = dc["data_statistics"]
        c.check(scope, math.isclose(stats["mel_mean"], mean, abs_tol=1e-5) and math.isclose(stats["mel_std"], std, abs_tol=1e-5),
                f"mel statistics {stats} do not match the training clips ({mean:.6f}, {std:.6f})")
        c.check(scope, -12 < mean < 0 and 0.5 < std < 5, f"implausible mel statistics {mean:.3f}, {std:.3f}")

    # One batch through Matcha's own dataset and collate function.
    try:
        from matcha.data.text_mel_datamodule import TextMelBatchCollate, TextMelDataset

        ds = TextMelDataset(
            du.repo_path(dc["train_filelist_path"]), n_spks, dc["cleaners"], dc["add_blank"], dc["n_fft"], dc["n_feats"],
            dc["sample_rate"], dc["hop_length"], dc["win_length"], dc["f_min"], dc["f_max"], dc["data_statistics"], 1234,
            dc["load_durations"],
        )
        ds.filepaths_and_text = [[str(du.repo_path(f[0])), *f[1:]] for f in ds.filepaths_and_text]
        batch = TextMelBatchCollate(n_spks)([ds[i] for i in range(8)])
        ok = batch["y"].shape[1] == dc["n_feats"] and bool(batch["y"].isfinite().all()) and batch["x"].shape[0] == 8
        if n_spks > 1:
            ok = ok and batch["spks"] is not None and int(batch["spks"].max()) < n_spks
        c.check(scope, ok, f"Matcha batch looks wrong: x {tuple(batch['x'].shape)}, y {tuple(batch['y'].shape)}")
    except Exception as e:  # pylint: disable=broad-except
        c.check(scope, False, f"Matcha data loader failed: {type(e).__name__}: {e}")


def check_across_configs(c, cfg, expected):
    """Nesting holds in the filelists themselves, and every G+ run sees the same pool clips."""
    fl = du.repo_path(cfg["paths"]["filelists_dir"])
    train = {name: [f[0] for f in read_filelist(fl / name / "train.txt")] for name in expected if (fl / name / "train.txt").exists()}
    levels = [f"{m:03d}" for m in sorted(cfg["subsets"]["target_levels_min"])]
    prefixes = [f"s_{t.lower()}_" for t in cfg["targets"]] + ["g3_", "gp_"]
    for prefix in prefixes:
        for small, large in zip(levels, levels[1:]):
            a, b = train.get(prefix + small), train.get(prefix + large)
            if a is not None and b is not None:
                c.check(GLOBAL, set(a) <= set(b), f"{prefix}{small} is not inside {prefix}{large}")
    pool_dirs = tuple(f"{cfg['paths']['wav_dir']}/{p['reader']}_{p['quality']}/" for p in cfg["pool"])
    pools = {name: sorted(w for w in wavs if w.startswith(pool_dirs)) for name, wavs in train.items() if name.startswith("gp_")}
    c.check(GLOBAL, len({tuple(p) for p in pools.values()}) == 1, "G+ configurations use different pool clips")


def check_mel_cache(c, cfg, mel_cache, n=20):
    """Recompute a random sample of cached mel sums to make sure the cache is not stale."""
    sample = random.Random(0).sample(sorted(mel_cache), min(n, len(mel_cache)))
    for w in sample:
        frames, total, total_sq = mf.mel_sums(w)
        cached = mel_cache[w]
        c.check(GLOBAL, frames == cached[0] and math.isclose(total, cached[1], rel_tol=1e-6) and math.isclose(total_sq, cached[2], rel_tol=1e-6),
                f"cached mel sums for {w} are stale")


def check_runs(c, cfg, expected):
    runs = pd.read_csv(du.repo_path(cfg["paths"]["runs_table"]), dtype={"subset": str})
    seeds, pilot_seed = cfg["runs"]["seeds"], cfg["runs"]["pilot_seed"]
    n_main = sum(1 for n in expected if not n.endswith("b")) * len(seeds)
    n_b = sum(1 for n in expected if n.endswith("b")) * len(seeds)
    c.check(GLOBAL, len(runs) == n_main + n_b + 2, f"{len(runs)} runs, expected {n_main + n_b + 2}")
    c.check(GLOBAL, runs.run_name.is_unique, "duplicate run names")
    counts = runs.purpose.value_counts().to_dict()
    c.check(GLOBAL, counts == {"main": n_main, "second_subset": n_b, "pilot": 2}, f"runs per purpose {counts}")
    c.check(GLOBAL, set(runs.data_config) == set(expected), "run table does not use exactly the expected data configurations")
    for r in runs.itertuples():
        scope = f"run {r.run_name}"
        spec = expected.get(r.data_config)
        if not c.check(scope, spec is not None, f"unknown data config {r.data_config}"):
            continue
        arm, n_spks, _, _ = spec
        c.check(scope, r.arm == arm and r.n_spks == n_spks, f"arm/n_spks {r.arm}/{r.n_spks}, data config has {arm}/{n_spks}")
        c.check(scope, r.subset == ("b" if r.data_config.endswith("b") else "a"), f"subset {r.subset} for {r.data_config}")
        c.check(scope, r.seed == pilot_seed if r.purpose == "pilot" else r.seed in seeds, f"seed {r.seed} for a {r.purpose} run")
        c.check(scope, r.run_name.endswith(f"{r.data_config}_seed{r.seed}"), f"run name {r.run_name} does not match its config and seed")
    for name in expected:
        for seed in seeds:
            c.check(GLOBAL, ((runs.data_config == name) & (runs.seed == seed) & (runs.purpose != "pilot")).sum() == 1,
                    f"{name} does not have exactly one run with seed {seed}")
    return runs


def main():
    warnings.filterwarnings("ignore", message="In 2.9")  # torchaudio.load deprecation notice
    cfg = du.load_config()
    spks = du.speakers(cfg)
    c = Checks()

    split_dir = du.repo_path(cfg["paths"]["splits_dir"])
    splits = {}
    for spk in spks:
        folder = split_dir / f"{spk['label']}_{spk['reader']}"
        sets = {p.stem: du.read_tsv(p) for p in sorted(folder.glob("*.tsv"))}
        for df in sets.values():
            df["sec"] = df.sec.astype(float)
        splits[spk["label"]] = sets
    expected_sets = {"test", "dev"} | {f"train_{m:03d}min" for m in cfg["subsets"]["target_levels_min"]}
    expected_sets.add(f"train_{cfg['subsets']['second_subset_min']:03d}min_b")
    for spk in spks:
        want = expected_sets if spk["role"] == "target" else {f"train_{cfg['subsets']['pool_min']:03d}min"}
        if not c.check(GLOBAL, set(splits[spk["label"]]) == want, f"{spk['label']}: split sets {sorted(splits[spk['label']])}, expected {sorted(want)}"):
            print("\n".join(c.failures[GLOBAL]))
            sys.exit("Split files are missing; run make_splits.py first.")

    print("Checking splits...")
    check_splits(c, cfg, spks, splits)
    print("Checking audio files...")
    audio = check_audio(cfg, splits)
    bad = {w: p for w, p in audio.items() if p}
    c.check(GLOBAL, not any(w in bad for t in cfg["targets"] for w in splits[t]["test"].wav), "bad audio in a test set")

    expected = expected_configs(cfg)
    mel_path = du.repo_path(cfg["paths"]["cache_dir"]) / "mel_sums.tsv"
    mel_cache = {}
    if c.check(GLOBAL, mel_path.exists(), f"{mel_path} missing; run make_filelists.py"):
        mel_cache = {r.wav: (int(r.frames), float(r.sum), float(r.sumsq)) for r in du.read_tsv(mel_path).itertuples()}
        check_mel_cache(c, cfg, mel_cache)
    print(f"Checking {len(expected)} data configurations (filelists, speaker IDs, mel statistics, Matcha loader)...")
    for name, spec in expected.items():
        check_data_config(c, cfg, name, spec, spks, splits, audio, mel_cache)
    check_across_configs(c, cfg, expected)
    print("Checking the run table...")
    runs = check_runs(c, cfg, expected)

    # Verdict per run: it passes when the global checks, its data config and its own row pass.
    rows = []
    for r in runs.itertuples():
        failed = [s for s in (GLOBAL, f"config {r.data_config}", f"run {r.run_name}") if c.failures.get(s)]
        rows.append({"run": r.run_name, "data_config": r.data_config, "status": "FAIL" if failed else "pass"})
    verdict = pd.DataFrame(rows)
    n_checks = sum(c.count.values())
    n_failed = sum(len(v) for v in c.failures.values())
    print(f"\n{n_checks - n_failed}/{n_checks} checks passed ({len(bad)} bad audio files among {len(audio)}).")
    for scope, messages in c.failures.items():
        for m in messages[:20]:
            print(f"  FAIL [{scope}] {m}")
        if len(messages) > 20:
            print(f"  ... and {len(messages) - 20} more in {scope}")
    n_pass = (verdict.status == "pass").sum()
    print(f"\n{n_pass}/{len(verdict)} run configurations pass.")
    if n_pass < len(verdict):
        print(verdict[verdict.status == "FAIL"].to_string(index=False))
    sys.exit(0 if n_failed == 0 else 1)


if __name__ == "__main__":
    main()
