"""Phase 8: the demo app's model table. Which checkpoint plays for each choice on the page.

One entry per combination of arm, target speaker, level, seed, 10-minute subset and checkpoint step,
with the run name, the speaker ID the model gets, the checkpoint file and a status:
  trained     the run's exported checkpoint exists in checkpoints/demo/ (export_demo_models.py);
  stand-in    main menu only (seed 1, first subset, selected checkpoint) when the run is not trained
              yet: the Phase 4 random-weight model of the same arm and target plays instead. It has
              the real model's shape and speaker IDs, so the whole page can be tested, but it outputs
              noise;
  untrained   the "untrained" level of each arm: Phase 4's step-0 model, the "learned nothing" floor
              (outputs/untrained/<run>/step_0000000.ckpt, seeds 1 and 2);
  pretrained  Matcha's own VCTK model, fully trained by Matcha's authors on VCTK's speakers;
  missing     anything else that is not there (an advanced option whose run is not trained yet).

Every entry comes from configs/runs.csv, so runs added later (for example a stretch arm) appear
without code changes. A run's every-10k-step checkpoints are listed for the runs that
export_demo_models.every_step picks (seed 1, first subset, 10 and 120 min). The untrained level and
the VCTK model are fixed entries.

Usage: .venv/bin/python scripts/demo_models.py [--stand-ins]   prints the table's counts by status;
--stand-ins ignores checkpoints/demo/, as before Phase 6 (used by demo_check.py --stand-ins).
"""

import argparse
from collections import Counter
from dataclasses import dataclass

import pandas as pd
import yaml

import data_utils as du
import export_demo_models as exp

DEMO_DIR = exp.DEST  # checkpoints/demo
UNTRAINED_DIR = "outputs/untrained"  # Phase 4
UNTRAINED_CKPT = "step_0000000.ckpt"
VCTK_CKPT = "checkpoints/pretrained/matcha_tts/matcha_vctk.ckpt"
VCTK_SPEAKERS = (0, 107)  # first and last VCTK speaker number, as matcha/cli.py's spk_range
UNTRAINED = 0  # the level of the untrained models
VCTK = "VCTK"  # arm name of Matcha's pretrained VCTK model
ARM_NAMES = {"S": "Independent", "G3": "G3", "G+": "G+", VCTK: "Matcha VCTK"}
ARM_COLOURS = {"S": "#e34948", "G3": "#ecbb0a", "G+": "#1baf7a", VCTK: "#7d7d7d"}  # as the thesis figures


@dataclass(frozen=True)
class Entry:
    arm: str  # S, G3, G+ (or a later arm from runs.csv), or VCTK
    target: str  # A, B or C; "" for the VCTK model, whose speaker is a VCTK number chosen on the page
    level: int  # minutes of target audio; 0 = untrained
    seed: int  # 0 = the Phase 5 pilot
    subset: str  # a = first 10-minute subset, b = second
    step: int | None  # None = the run's own checkpoint (the selected one, or step 0 when untrained)
    run: str
    spk_id: int | None  # the target's speaker ID (one-speaker models ignore it)
    ckpt: str  # the file that plays, relative to the repository
    status: str  # trained, stand-in, untrained, pretrained or missing
    stands_in_for: str = ""  # stand-in only: the exported checkpoint it replaces

    @property
    def key(self):
        return (self.arm, self.target, self.level, self.seed, self.subset, self.step)

    @property
    def available(self):
        return self.status != "missing"

    @property
    def is_default(self):
        """A main-menu choice: seed 1, first subset, the run's own checkpoint."""
        return self.seed == 1 and self.subset == "a" and self.step is None


def training_steps():
    """Every checkpoint step a 150k-step run keeps (10k, 20k, ... 150k), from configs/training.yaml."""
    with open(du.repo_path("configs/training.yaml"), encoding="utf-8") as f:
        t = yaml.safe_load(f)
    every = int(t["checkpoint_every_steps"])
    return list(range(every, int(t["max_steps"]) + 1, every))


def _exists(rel):
    return du.repo_path(rel).exists()


def build(demo_dir=DEMO_DIR, stand_ins=False):
    """The model table as a list of Entry. stand_ins=True ignores demo_dir (no run trained yet)."""
    cfg = du.load_config()
    runs = pd.read_csv(du.repo_path(cfg["paths"]["runs_table"]))
    spk_ids = {s["label"]: s["spk_id"] for s in du.speakers(cfg) if s["role"] == "target"}
    steps = training_steps()

    # Phase 4's step-0 models: the main 10-minute runs, first subset, seeds 1 and 2.
    untrained = {}  # (arm, target, seed) -> run name
    is_untrained_run = (runs["purpose"] == "main") & (runs["level_min"] == 10) & (runs["subset"] == "a")
    for r in runs[is_untrained_run].itertuples():
        for t in r.target:
            untrained[(r.arm, t, int(r.seed))] = r.run_name

    def trained(rel):
        return not stand_ins and _exists(rel)

    entries = []
    for r in runs.itertuples():
        seed, level = int(r.seed), int(r.level_min)
        for t in r.target:  # "A" for S-A, "ABC" for G3 and G+
            common = dict(arm=r.arm, target=t, level=level, seed=seed, subset=r.subset, run=r.run_name, spk_id=spk_ids[t])
            selected = f"{demo_dir}/{r.run_name}.ckpt"
            standin = untrained.get((r.arm, t, 1))
            standin_ckpt = f"{UNTRAINED_DIR}/{standin}/{UNTRAINED_CKPT}" if standin else None
            default = r.purpose == "main" and seed == 1 and r.subset == "a"
            if trained(selected):
                entries.append(Entry(**common, step=None, ckpt=selected, status="trained"))
            elif default and standin_ckpt and _exists(standin_ckpt):
                entries.append(Entry(**common, step=None, ckpt=standin_ckpt, status="stand-in", stands_in_for=selected))
            else:
                entries.append(Entry(**common, step=None, ckpt=selected, status="missing"))
            if exp.every_step(r.run_name):
                for step in steps:
                    path = f"{demo_dir}/{r.run_name}/step_{step:07d}.ckpt"
                    entries.append(Entry(**common, step=step, ckpt=path, status="trained" if trained(path) else "missing"))

    for (arm, t, seed), run in untrained.items():
        path = f"{UNTRAINED_DIR}/{run}/{UNTRAINED_CKPT}"
        entries.append(
            Entry(arm=arm, target=t, level=UNTRAINED, seed=seed, subset="a", step=None, run=run, spk_id=spk_ids[t],
                  ckpt=path, status="untrained" if _exists(path) else "missing")
        )

    entries.append(
        Entry(arm=VCTK, target="", level=UNTRAINED, seed=1, subset="a", step=None, run="matcha_vctk", spk_id=None,
              ckpt=VCTK_CKPT, status="pretrained" if _exists(VCTK_CKPT) else "missing")
    )
    return entries


class ModelTable:
    """The table with lookups for the page: one entry per choice, and the options that exist."""

    def __init__(self, entries):
        self.entries = entries
        self.by_key = {e.key: e for e in entries}

    def get(self, arm, target, level, seed=1, subset="a", step=None):
        if arm == VCTK:
            return self.by_key.get((VCTK, "", UNTRAINED, 1, "a", None))
        return self.by_key.get((arm, target, level, seed, subset, step))

    def arms(self):
        return list(dict.fromkeys(e.arm for e in self.entries))

    def levels(self, arm):
        return sorted({e.level for e in self.entries if e.arm == arm})

    def _available(self, **match):
        return [e for e in self.entries if e.available and all(getattr(e, k) == v for k, v in match.items())]

    def seeds(self, arm, target, level):
        """Seeds with an available model; 1 first (the default), the pilot's 0 last."""
        found = {e.seed for e in self._available(arm=arm, target=target, level=level)}
        return sorted(found, key=lambda s: (s == 0, s))

    def subsets(self, arm, target, level, seed):
        return sorted({e.subset for e in self._available(arm=arm, target=target, level=level, seed=seed)})

    def steps(self, arm, target, level, seed, subset):
        """None (the run's own checkpoint) first, then every available 10k step."""
        found = {e.step for e in self._available(arm=arm, target=target, level=level, seed=seed, subset=subset)}
        return sorted(found, key=lambda s: (s is not None, s or 0))

    def counts(self):
        return Counter(e.status for e in self.entries)


def load(demo_dir=DEMO_DIR, stand_ins=False):
    return ModelTable(build(demo_dir, stand_ins))


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--stand-ins", action="store_true", help="ignore checkpoints/demo/ (as before Phase 6)")
    args = parser.parse_args()
    table = load(stand_ins=args.stand_ins)
    df = pd.DataFrame([e.__dict__ for e in table.entries])
    df["menu"] = ["main" if e.is_default else "advanced" for e in table.entries]
    print(f"{len(df)} entries, {df['ckpt'].nunique()} checkpoint files")
    print(df.groupby(["menu", "status"]).size().to_string())
    missing = df[(df["status"] == "missing") & (df["menu"] == "main")]
    if len(missing):
        print("Missing from the main menu:", ", ".join(sorted(set(missing["run"]))))


if __name__ == "__main__":
    main()
