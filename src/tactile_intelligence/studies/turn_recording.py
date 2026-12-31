"""Record the sets of turning objects. The recordings stay in ``runs/``; the index is committed."""

from __future__ import annotations

import itertools
from pathlib import Path

from tactile_intelligence.experiments.turn_dataset import record_turn_sets
from tactile_intelligence.experiments.turn_scenarios import TURN_SIZE, TurnSet
from tactile_intelligence.studies.output import Row, write_csv, write_summary

RECORDINGS = Path("runs/turn_dataset")


def run(output: Path, workers: int | None = None) -> None:
    rows = record_turn_sets(list(TurnSet), RECORDINGS, workers)
    names = itertools.chain.from_iterable([s] * TURN_SIZE[s] for s in TurnSet)
    index: list[Row] = [{"set": which, **row} for which, row in zip(names, rows, strict=True)]
    write_csv(output / "turn_dataset.csv", index)
    summary = {}
    for which in TurnSet:
        chosen = [r for r in index if r["set"] == which]
        slips = [r for r in chosen if r["gross_s"] is not None]
        failed = [r for r in chosen if r["failure_s"] is not None]
        summary[str(which)] = {
            "episodes": len(chosen),
            "gross_slip": len(slips),
            "failure": len(failed),
            "warnable": sum(r["gross_s"] - r["near_limit_s"] >= 0.05 for r in slips),
            "failure_before_gross_slip": sum(
                r["gross_s"] is None or r["failure_s"] < r["gross_s"] for r in failed
            ),
        }
    write_summary(output / "turn_dataset_summary.json", summary)
