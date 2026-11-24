"""Phase 9: the test scores the demo page shows next to each clip.

The study scored every model on its target speakers' 100 test sentences. For the model that made a
clip, the page shows the three headline scores, next to reference rows for the same speaker, and
Phase 7's "did not converge" label:

  WER    share of words the speech recognizer (HuBERT) gets wrong, pooled over words; lower is better
  SIM    speaker similarity (WavLM) to the speaker's real dev recordings; higher is better
  UTMOS  predicted naturalness, 1 (bad) to 5 (excellent)

Where the numbers come from:
  trained, selected checkpoint   results/summary.csv (Phase 6), the run's row for the speaker;
  trained, 10k-step checkpoint   only the selected checkpoint was scored on the test sentences, so the
                                 table shows that one, and a note gives this step's dev WER and SIM
                                 from results/<run>/selection.csv (Phase 3's checkpoint selection);
  untrained                      reports/untrained_baseline/summary.csv (Phase 4), the floor;
  VCTK model, stand-in           no scores (not part of the study; random weights).
Reference rows: the speaker's real recordings and their vocoder-only copies
(reports/eval_references/summary.csv, Phase 2) and the untrained model of the same arm, seed 1
(Phase 4). The card also carries two SIM landmarks for the legend: the speaker's own real recordings
(0.55-0.72, not 1, because no two recordings of a voice are the same) and other people's voices
(Phase 2's different-speaker floor).

"Did not converge" is Phase 7's label (reports/analysis/runs.csv, non_converged): best dev WER above
50%, or test UTMOS and SIM no better than the best untrained model's. The two pilot runs, which
Phase 7 did not analyse, get the dev-WER half of the rule from results/summary.csv.

The scores describe the model. The page's own clip of a test sentence is a new sample of that model
(see demo_app.py), not the clip the study scored.

Usage: .venv/bin/python scripts/demo_scores.py   prints every main-menu model's scores and label.
"""

import math
from dataclasses import dataclass, field

import pandas as pd

import data_utils as du
import demo_models as dm

SUMMARY = "results/summary.csv"  # Phase 6
SELECTION = "results/{run}/selection.csv"  # Phase 3, per run
UNTRAINED = "reports/untrained_baseline/summary.csv"  # Phase 4
REFERENCES = "reports/eval_references/summary.csv"  # Phase 2
ANALYSIS = "reports/analysis/runs.csv"  # Phase 7
NOT_CONVERGED_WER = 0.5  # the README rule, as select_checkpoint.py
COLUMNS = {"wer": "wer_hubert", "sim": "sim_wavlm", "utmos": "utmos"}


@dataclass(frozen=True)
class Row:
    label: str
    wer: float | None = None
    sim: float | None = None
    utmos: float | None = None
    this: bool = False  # the model that made the clip

    def values(self):
        return [self.wer, self.sim, self.utmos]

    def complete(self):
        return all(v is not None and math.isfinite(v) for v in self.values())


@dataclass(frozen=True)
class Card:
    """Everything the page shows about a clip's scores."""

    rows: list = field(default_factory=list)  # empty: no scores, the note says why
    title: str = ""  # what the rows are scored on
    note: str = ""  # where the scores come from, or why there are none
    non_converged: bool = False
    reason: str = ""  # why Phase 7 marks it, as a clause ("its best dev WER was 93%, ...")
    sim_floor: float | None = None  # SIM of other people's voices against this speaker (Phase 2)
    sim_real: float | None = None  # SIM of the speaker's own real recordings

    @property
    def this(self):
        return next((r for r in self.rows if r.this), None)


def _read(rel):
    """A CSV relative to the repository, or None when the phase that writes it has not run."""
    path = du.repo_path(rel)
    return pd.read_csv(path) if path.exists() else None


def _scores(row):
    return {k: float(row[c]) for k, c in COLUMNS.items()}


def pct(x):
    """A WER as a percentage: whole numbers from 10%, one decimal below."""
    return f"{100 * x:.0f}%" if x >= 0.095 else f"{100 * x:.1f}%"


class Scores:
    """The study's scores, loaded once; card(entry) gives what the page shows for one model."""

    def __init__(self, table):
        # The untrained level of each arm and target (seed 1) is the floor row.
        self.floor_run = {(e.arm, e.target): e.run for e in table.entries if e.level == dm.UNTRAINED and e.seed == 1}
        self.trained, self.untrained, self.refs, self.sim_floor, self.labels, self.dev_rule = {}, {}, {}, {}, {}, {}
        summary = _read(SUMMARY)
        if summary is not None:
            for r in summary.itertuples():
                self.trained[(r.run_name, r.speaker)] = {**_scores(r._asdict()), "selected_step": int(r.selected_step)}
                self.dev_rule[r.run_name] = (bool(r.converged), float(r.dev_wer))
        untrained = _read(UNTRAINED)
        if untrained is not None:
            for r in untrained.itertuples():
                self.untrained[(r.run_name, r.target)] = _scores(r._asdict())
        refs = _read(REFERENCES)
        if refs is not None:
            for r in refs.itertuples():
                if r.condition in ("real", "vocoder"):
                    self.refs[(r.condition, r.speaker)] = _scores(r._asdict())
                elif r.condition == "sim_floor":
                    self.sim_floor[r.speaker] = float(r.sim_wavlm)
        analysis = _read(ANALYSIS)
        if analysis is not None:
            for r in analysis.itertuples():
                self.labels[(r.run, r.target)] = (bool(r.non_converged), bool(r.converged_dev), bool(r.learned_nothing), float(r.dev_wer))
        self._selection = {}

    def selection(self, run):
        """The run's dev scores at every kept checkpoint (Phase 3), indexed by step."""
        if run not in self._selection:
            df = _read(SELECTION.format(run=run))
            self._selection[run] = None if df is None else df.set_index("step")
        return self._selection[run]

    def convergence(self, run, target):
        """(non_converged, reason): Phase 7's label, or the dev-WER rule for runs it did not analyse."""
        if (run, target) in self.labels:
            non_converged, converged_dev, learned_nothing, dev_wer = self.labels[(run, target)]
        elif run in self.dev_rule:
            converged_dev, dev_wer = self.dev_rule[run]
            learned_nothing, non_converged = False, not converged_dev
        else:
            return False, ""
        reasons = []
        if not converged_dev:
            reasons.append(f"its best dev WER was {pct(dev_wer)}, above the {NOT_CONVERGED_WER:.0%} limit")
        if learned_nothing:
            reasons.append("its test UTMOS and SIM are no better than an untrained model's")
        return non_converged, " and ".join(reasons)

    def reference_rows(self, arm, target, with_untrained=True):
        rows = []
        for condition, label in (("real", "Real recordings"), ("vocoder", "Real recordings through the vocoder")):
            if (condition, target) in self.refs:
                rows.append(Row(label, **self.refs[(condition, target)]))
        floor_run = self.floor_run.get((arm, target))
        if with_untrained and (floor_run, target) in self.untrained:
            rows.append(Row("Untrained model (the floor)", **self.untrained[(floor_run, target)]))
        return rows

    def card(self, e):
        """The scores card of one model-table entry."""
        if e.arm == dm.VCTK:
            return Card(note="No scores: Matcha's VCTK model was not part of the study, and it speaks VCTK's speakers, not A, B or C.")
        if e.status == "stand-in":
            return Card(note="No scores: this run is not trained yet, so a random-weight stand-in plays.")
        title = f"Scores on speaker {e.target}'s 100 test sentences"
        sims = {"sim_floor": self.sim_floor.get(e.target), "sim_real": self.refs.get(("real", e.target), {}).get("sim")}

        if e.status == "untrained":
            s = self.untrained.get((e.run, e.target))
            if s is None:
                return Card(note=f"No scores: {UNTRAINED} has no row for {e.run}, speaker {e.target}.")
            rows = [Row("This model: untrained, step 0", **s, this=True)] + self.reference_rows(e.arm, e.target, False)
            note = "Phase 4 scored the untrained models on the same sentences: what a model that learned nothing gets."
            return Card(rows, title, note, **sims)

        s = self.trained.get((e.run, e.target))
        if s is None:
            return Card(note=f"No test scores for {e.run}, speaker {e.target}, in {SUMMARY}.")
        selected = s["selected_step"]
        scores = {k: s[k] for k in COLUMNS}
        if e.step is None or e.step == selected:
            rows = [Row(f"This model (step {selected // 1000}k)", **scores, this=True)]
            note = "From the study (Phase 6), on the clips it synthesized."
        else:
            rows = [Row(f"This run's selected checkpoint (step {selected // 1000}k)", **scores, this=True)]
            note = self.step_note(e, selected)
        non_converged, reason = self.convergence(e.run, e.target)
        return Card(rows + self.reference_rows(e.arm, e.target), title, note, non_converged, reason, **sims)

    def step_note(self, e, selected):
        """A 10k-step checkpoint: only the selected one was scored on the test sentences."""
        sel = self.selection(e.run)
        head = "Only the selected checkpoint was scored on the test sentences."
        if sel is None or e.step not in sel.index or selected not in sel.index:
            return head
        here, best = sel.loc[e.step], sel.loc[selected]
        whose = f"speaker {e.target}'s" if e.arm == "S" else "all three speakers'"
        return (
            f"{head} During checkpoint selection, this checkpoint (step {e.step // 1000}k) got WER "
            f"{pct(here['dev_wer'])} and SIM {here['dev_sim_wavlm']:.3f} on {whose} {int(here['clips'])} dev "
            f"sentences; the selected one got {pct(best['dev_wer'])} and {best['dev_sim_wavlm']:.3f}."
        )


def main():
    table = dm.load()
    scores = Scores(table)
    for e in table.entries:
        if not (e.is_default and e.available):
            continue
        c = scores.card(e)
        this = c.this
        values = "no scores" if this is None else f"WER {pct(this.wer)}  SIM {this.sim:.3f}  UTMOS {this.utmos:.2f}"
        flag = f"  DID NOT CONVERGE: {c.reason}" if c.non_converged else ""
        print(f"{e.run:<20} {e.target or '-':<2} {e.status:<10} {values}{flag}")


if __name__ == "__main__":
    main()
