"""How much do the continuous controllers depend on the sensor? Secondary.

Runs on the tuning scenarios, which are used up already, with everything as frozen. The
development set stays untouched.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Any

from tactile_intelligence.analysis.curves import advantage, exposure_for, success_at
from tactile_intelligence.config import SensorErrorConfig, TactileConfig
from tactile_intelligence.experiments.adaptive_batch import C1, C3_AGG, C3_DIST, Laws, build
from tactile_intelligence.experiments.adaptive_episodes import run_adaptive
from tactile_intelligence.experiments.adaptive_scenarios import (
    ADAPTIVE_SIZE,
    MODERATE_ERRORS,
    AdaptiveSet,
    sample_adaptive,
)
from tactile_intelligence.experiments.batch import parallel_map
from tactile_intelligence.sensors.wrench import WrenchCell, WrenchErrors
from tactile_intelligence.studies.adaptive_benchmark import (
    FROZEN,
    PROBES,
    load_frozen,
    runs_of,
    setting_rows,
)
from tactile_intelligence.studies.output import write_csv, write_summary

_DOUBLED = ("noise_n", "resolution_n", "bias_n", "gain_error", "crosstalk", "hysteresis_n")
CONDITIONS: dict[str, SensorErrorConfig] = {
    "ideal": SensorErrorConfig(),
    "moderate": MODERATE_ERRORS,
    "high": dataclasses.replace(
        MODERATE_ERRORS, **{n: 2 * getattr(MODERATE_ERRORS, n) for n in _DOUBLED}
    ),
    "delay 30 ms": dataclasses.replace(MODERATE_ERRORS, delay_s=0.03),
    "dropout 5 %": dataclasses.replace(MODERATE_ERRORS, dropout=0.05),
}
CELL = "separate force and torque cell"


def _run(task: tuple[str, float, str, int, Laws]) -> dict[str, Any]:
    name, setting, condition, index, laws = task
    config = sample_adaptive(AdaptiveSet.TUNE, index).config
    assert config.tactile is not None
    seed = config.tactile.errors.seed
    # The cell has a shorter chain than a scanned array: 2 ms.
    errors = CONDITIONS.get(condition, SensorErrorConfig(delay_s=0.002))
    config = dataclasses.replace(
        config, tactile=TactileConfig(errors=dataclasses.replace(errors, seed=seed))
    )
    alter = WrenchCell(WrenchErrors(), seed) if condition == CELL else None
    outcome = run_adaptive(config, build(name, setting, config, laws, {}), alter=alter).outcome
    return {
        "controller": f"{name} | {condition}" if condition else name,
        "setting": setting,
        "scenario": index,
        "family": sample_adaptive(AdaptiveSet.TUNE, index).family,
        "steps": 0,
        "step_total_n": 0.0,
        **outcome,
    }


def run(output: Path, workers: int | None = None, frozen: Path = FROZEN) -> None:
    rules = load_frozen(frozen)
    cases = [(C1, "", rules.settings[C1])]
    cases += [(n, c, PROBES[n]) for c in CONDITIONS for n in (C3_AGG, C3_DIST)]
    cases.append((C3_AGG, CELL, PROBES[C3_AGG]))
    tasks = [
        (name, setting, condition, index, rules.laws)
        for name, condition, settings in cases
        for setting in settings
        for index in range(ADAPTIVE_SIZE[AdaptiveSet.TUNE])
    ]
    rows = parallel_map(_run, tasks, workers)
    write_csv(output / "sensors.csv", setting_rows(rows))
    reference = runs_of(rows, C1)
    middle = rules.levels["0.7"]
    names = [f"{n} | {c}" for n, c, _ in cases if c]
    write_summary(
        output / "sensors_summary.json",
        {
            name: {
                "advantage_over_c1": advantage(runs_of(rows, name), reference),
                "success_at_middle": float(success_at(runs_of(rows, name), middle)[0]),
                "exposure_for_70_percent": float(exposure_for(runs_of(rows, name), 0.7)[0]),
            }
            for name in names
        },
    )
