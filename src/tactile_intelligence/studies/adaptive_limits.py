"""Why does the oracle do so much better? Exploratory, planned after the comparison was seen.

The oracle has three advantages over a tactile controller: it sees a load before it comes, it
knows the friction, and it may relax to any force. Here they are taken away or given one at a
time. All cases use privileged information, so none is a candidate. Tuning scenarios only.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Any

from tactile_intelligence.analysis.curves import exposure_for, success_at
from tactile_intelligence.config import ExperimentConfig
from tactile_intelligence.controllers.adaptive import CEILING_N, ScheduledForceController
from tactile_intelligence.experiments.adaptive_batch import C1, C3_AGG, INNER, Laws, build
from tactile_intelligence.experiments.adaptive_episodes import run_adaptive
from tactile_intelligence.experiments.adaptive_scenarios import (
    ADAPTIVE_SIZE,
    AdaptiveSet,
    oracle_schedule,
    sample_adaptive,
)
from tactile_intelligence.experiments.batch import parallel_map
from tactile_intelligence.interfaces import GripController
from tactile_intelligence.studies.adaptive_benchmark import (
    FROZEN,
    load_frozen,
    runs_of,
    setting_rows,
)
from tactile_intelligence.studies.output import write_csv, write_summary

ASSUMED_FRICTION = 0.2  # of the aggregate signal
LOW_FLOOR_N = 3.0
# How far ahead the oracle sees. Negative: how late it learns of the need.
SIGHT_S = {"need 0.2 s ahead": 0.2, "need now": 0.0, "need 50 ms late": -0.05}
KNOWN = "C3 aggregate, friction known"
RELAXED = "C3 aggregate, friction known, floor 3 N"
FACTORS = (1.0, 1.25, 1.5, 1.8, 2.2, 3.0)
SHARES = (0.3, 0.4, 0.5, 0.65, 0.8, 1.0)


def make(name: str, setting: float, config: ExperimentConfig, laws: Laws) -> GripController:
    if name in SIGHT_S:
        ahead = SIGHT_S[name]
        plan = oracle_schedule(config, setting, max(ahead, 0.0))

        def schedule(since_lift_s: float) -> float:
            return plan(max(since_lift_s + min(ahead, 0.0), 0.0))

        base = min(max(schedule(0.0), 1.0), CEILING_N)
        return ScheduledForceController(
            INNER, config.gripper.max_force_n, base, schedule, floor_n=1.0
        )
    if name in (KNOWN, RELAXED):
        if name == RELAXED:
            laws = dataclasses.replace(
                laws, load=dataclasses.replace(laws.load, floor_n=LOW_FLOOR_N)
            )
        # The signal divides by the assumed friction, so this target uses the true one.
        target = setting * config.object.friction / ASSUMED_FRICTION
        return build(C3_AGG, target, config, laws, {})
    return build(name, setting, config, laws, {})


def _run(task: tuple[str, float, int, Laws]) -> dict[str, Any]:
    name, setting, index, laws = task
    scenario = sample_adaptive(AdaptiveSet.TUNE, index)
    outcome = run_adaptive(scenario.config, make(name, setting, scenario.config, laws)).outcome
    return {
        "controller": name,
        "setting": setting,
        "scenario": index,
        "family": scenario.family,
        "steps": 0,
        "step_total_n": 0.0,
        **outcome,
    }


def run(output: Path, workers: int | None = None, frozen: Path = FROZEN) -> None:
    rules = load_frozen(frozen)
    settings = {
        C1: rules.settings[C1],
        **dict.fromkeys(SIGHT_S, FACTORS),
        **dict.fromkeys((KNOWN, RELAXED), SHARES),
    }
    tasks = [
        (name, value, index, rules.laws)
        for name, values in settings.items()
        for value in values
        for index in range(ADAPTIVE_SIZE[AdaptiveSet.TUNE])
    ]
    rows = parallel_map(_run, tasks, workers)
    write_csv(output / "limits.csv", setting_rows(rows))
    write_summary(
        output / "limits_summary.json",
        {
            name: {
                "success_at_middle": float(
                    success_at(runs_of(rows, name), rules.levels["0.7"])[0]
                ),
                "exposure_for_70_percent": float(exposure_for(runs_of(rows, name), 0.7)[0]),
                "exposure_for_80_percent": float(exposure_for(runs_of(rows, name), 0.8)[0]),
            }
            for name in settings
        },
    )
