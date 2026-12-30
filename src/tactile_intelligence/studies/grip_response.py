"""How fast the bench can raise its grip: the last part of the time between alarm and effect.

An effort step from 5 to 7.5 N on a held object at rest, measured at the taxels. The bench
actuator is an ideal force source on a moving mass, so this is a lower bound for hardware.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from tactile_intelligence.environments.base import EnvironmentCommand
from tactile_intelligence.environments.bench import GripperBench
from tactile_intelligence.experiments.tactile_episodes import preliminary_configs
from tactile_intelligence.studies.output import Row, write_csv, write_summary

BEFORE_N, AFTER_N = 5.0, 7.5


def step_response(index: int) -> Row:
    config = preliminary_configs()[index]
    bench = GripperBench(config)
    still = np.zeros(6)
    for _ in range(600):
        bench.step(EnvironmentCommand(BEFORE_N, 0.0), still)
    force = []
    for _ in range(200):
        bench.step(EnvironmentCommand(AFTER_N, 0.0), still)
        patches = bench.ground_truth().patches
        assert patches is not None
        force.append(float(np.mean([p.normal_n.sum() for p in patches])))
    share = (np.array(force) - BEFORE_N) / (AFTER_N - BEFORE_N)
    ms = 1000 * config.solver.timestep_s
    return {
        "object": config.object.shape,
        **{f"reached_{q}_ms": ms * (int(np.argmax(share >= q / 100)) + 1) for q in (10, 50, 90)},
        "largest_share": float(share.max()),
    }


def run(output: Path, workers: int | None = None) -> None:
    names = [c.name for c in preliminary_configs()]
    rows = [step_response(i) for i, n in enumerate(names) if n.endswith("0.6-stable")]
    write_csv(output / "grip_response.csv", rows)
    write_summary(
        output / "grip_response_summary.json",
        {"slowest_90_percent_ms": max(r["reached_90_ms"] for r in rows)},
    )
