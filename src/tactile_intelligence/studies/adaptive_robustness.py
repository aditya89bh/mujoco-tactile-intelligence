"""Do the primary comparisons depend on two choices of the analysis? Added after the results.

Two readings beside the planned one: a dropped object ends the exposure instead of carrying
the last set-point forward, and the ten off-centre balls that no force loop can reach are
left out. Neither replaces the planned result, and no claim rests on them.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from tactile_intelligence.analysis.curves import compare_success, resamples
from tactile_intelligence.experiments.adaptive_scenarios import Load
from tactile_intelligence.studies.adaptive_benchmark import (
    COMPARISONS,
    FROZEN,
    load_frozen,
    read_episodes,
    runs_of,
)
from tactile_intelligence.studies.output import Row, write_csv


def readings(rows: Sequence[Row]) -> dict[str, Sequence[Row]]:
    unreachable = {
        r["scenario"] for r in rows if r["load"] == Load.OFF_CENTRE and r["shape"] == "sphere"
    }
    return {
        "as planned": rows,
        "exposure ends with a drop": [{**r, "exposure_n": r["exposure_zero_n"]} for r in rows],
        "without off-centre balls": [r for r in rows if r["scenario"] not in unreachable],
    }


def run(folder: Path, workers: int | None = None, frozen: Path = FROZEN) -> None:
    middle = load_frozen(frozen).levels["0.7"]
    table: list[Row] = []
    for reading, rows in readings(read_episodes(folder / "episodes.csv")).items():
        scenarios = len({r["scenario"] for r in rows})
        weights = resamples(scenarios)
        for name, (a, b) in COMPARISONS.items():
            found = compare_success(runs_of(rows, a), runs_of(rows, b), middle, weights)
            table.append(
                {
                    "reading": reading,
                    "comparison": name,
                    "scenarios": scenarios,
                    "exposure_n": middle,
                    "first_value": found.first,
                    "second_value": found.second,
                    "difference": found.value,
                    "low": found.low,
                    "high": found.high,
                    "p": found.p,
                }
            )
    write_csv(folder / "robustness.csv", table)
