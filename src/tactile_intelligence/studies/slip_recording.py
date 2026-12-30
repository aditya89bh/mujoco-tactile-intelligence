"""Record every slip scenario set. The recordings stay in ``runs/``; the index is committed."""

from __future__ import annotations

import itertools
from pathlib import Path

from tactile_intelligence.experiments.slip_dataset import record_sets
from tactile_intelligence.experiments.slip_scenarios import SET_SIZE, SlipSet
from tactile_intelligence.studies.output import Row, write_csv, write_summary

RECORDINGS = Path("runs/slip_dataset")


def run(output: Path, workers: int | None = None) -> None:
    rows = record_sets(list(SlipSet), RECORDINGS, workers)
    index: list[Row] = [
        {"set": which, **row}
        for which, row in zip(
            itertools.chain.from_iterable([s] * SET_SIZE[s] for s in SlipSet), rows, strict=True
        )
    ]
    write_csv(output / "slip_dataset.csv", index)
    summary = {}
    for which in SlipSet:
        chosen = [r for r in index if r["set"] == which]
        slips = [r for r in chosen if r["gross_s"] is not None]
        summary[str(which)] = {
            "episodes": len(chosen),
            "gross_slip": len(slips),
            "failure": sum(r["failure_s"] is not None for r in chosen),
            "warnable": sum(r["gross_s"] - r["near_limit_s"] >= 0.05 for r in slips),
        }
    write_summary(output / "slip_dataset_summary.json", summary)
