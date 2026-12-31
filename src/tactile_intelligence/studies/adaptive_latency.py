"""Computing time of one decision of each controller, on this machine.

All controllers see the same recorded observations, so that only the computing differs. The
time includes the signal, the law and the common force loop, but no reading of a sensor.
"""

from __future__ import annotations

import os
import platform
import time
from pathlib import Path
from typing import Any

import numpy as np

from tactile_intelligence.experiments.adaptive_batch import C1, DONORS, build
from tactile_intelligence.experiments.adaptive_episodes import run_adaptive
from tactile_intelligence.experiments.adaptive_scenarios import AdaptiveSet, sample_adaptive
from tactile_intelligence.interfaces import GripMode, GripRequest, Observation
from tactile_intelligence.studies.adaptive_benchmark import FROZEN, load_frozen
from tactile_intelligence.studies.adaptive_validation import frozen_detectors
from tactile_intelligence.studies.output import write_csv, write_summary

SCENARIO = 4  # sudden shear
REPEATS = 5


def run(
    output: Path, workers: int | None = None, frozen: Path = FROZEN, repeats: int = REPEATS
) -> None:
    """Always one process: ``workers`` is there for the common command line only."""
    del workers
    rules, designs = load_frozen(frozen), frozen_detectors()
    config = sample_adaptive(AdaptiveSet.PILOT, SCENARIO).config
    seen: list[Observation] = []
    force = rules.settings[C1][3]
    run_adaptive(
        config,
        build(C1, force, config, rules.laws, designs),
        on_control=lambda _bench, observation, _time: seen.append(observation),
    )
    carrying = round(
        (config.sequence.lift_s + config.sequence.hold_s) / config.controller.period_s
    )
    requests = [
        GripRequest(GripMode.GRIP, force, k >= len(seen) - carrying) for k in range(len(seen))
    ]
    rows: list[dict[str, Any]] = []
    for name, settings in rules.settings.items():
        if name in DONORS:
            continue  # replays a list, nothing to compute
        controller = build(name, settings[3], config, rules.laws, designs)
        spent: list[float] = []
        for _ in range(repeats):
            controller.reset()
            for observation, request in zip(seen, requests, strict=True):
                begin = time.perf_counter()
                controller.update(observation, request)
                if request.carrying:
                    spent.append(1e3 * (time.perf_counter() - begin))
        rows.append(
            {
                "controller": name,
                "decisions": len(spent),
                "median_ms": float(np.median(spent)),
                "p99_ms": float(np.quantile(spent, 0.99)),
                "slowest_ms": max(spent),
                "share_of_period": float(np.median(spent)) / (1e3 * config.controller.period_s),
            }
        )
    write_csv(output / "latency.csv", rows)
    write_summary(
        output / "latency_summary.json",
        {
            "period_ms": 1e3 * config.controller.period_s,
            "processors": os.cpu_count(),
            "machine": platform.machine(),
            "median_ms": {r["controller"]: r["median_ms"] for r in rows},
        },
    )
