"""C1 gain selection on the tuning split.

Rule, fixed before the first run: among gain sets whose worst-case overshoot is at
most 5 % of the target and whose worst hold error is at most 1 %, take the one with
the shortest mean settling time. Ties go to the smaller integral, then proportional
gain. If no set qualifies, report that instead of relaxing the rule.

Two earlier designs without a setpoint taper had no qualifying set among 48 each
(results/phase_01/c1_tuning_rejected_design_*.csv), so the design changed and the
rule did not.
"""

from __future__ import annotations

import dataclasses
import itertools
from pathlib import Path

import numpy as np

from tactile_intelligence.config import ControllerConfig, SequenceConfig
from tactile_intelligence.experiments.batch import parallel_map
from tactile_intelligence.experiments.episode import run_episode
from tactile_intelligence.experiments.scenarios import Split, sample_scenario, split_seed
from tactile_intelligence.experiments.sequence import Phase
from tactile_intelligence.studies.output import Row, write_csv, write_summary

SCENARIOS = 8
TARGETS_N = (5.0, 20.0)
# kp = 1.6 was unstable with the 2 ms control period in the second sweep.
KP = (0.2, 0.4, 0.8)
KI_PER_S = (10.0, 20.0, 40.0)
RATE_N_S = (100.0, 200.0)
TAPER_S = (0.03, 0.045, 0.06)
MAX_OVERSHOOT = 0.05
MAX_HOLD_ERROR = 0.01
SETTLING_BAND = 0.05
SEQUENCE = SequenceConfig(
    grasp_s=1.2, lift_s=0.01, lift_height_m=1e-6, hold_s=0.01, release_s=0.01
)


def _evaluate(controller: ControllerConfig) -> Row:
    """Step response while grasping an object that rests on the support."""
    overshoot, error, settling = [], [], []
    for index, target in itertools.product(range(SCENARIOS), TARGETS_N):
        scenario = sample_scenario(split_seed(Split.TUNING, index), calibrated=False)
        config = dataclasses.replace(
            scenario,
            controller=dataclasses.replace(controller, target_force_n=target),
            sequence=SEQUENCE,
            disturbances=(),
        )
        trace = run_episode(config).trace
        grasp = trace["phase"] == Phase.GRASP
        force = trace["truth/pad_normal_n"][grasp].mean(axis=1) / target
        touching = np.flatnonzero(force > 0)
        outside = np.flatnonzero(np.abs(force - 1) > SETTLING_BAND)
        overshoot.append(float(force.max()) - 1)
        error.append(float(np.abs(force[-100:] - 1).max()))
        # Time from first contact until the force stays inside the band.
        settling.append(float(outside[-1] + 1 - touching[0]) * config.solver.timestep_s)
    return {
        "kp": controller.kp,
        "ki_per_s": controller.ki_per_s,
        "force_rate_n_s": controller.force_rate_n_s,
        "setpoint_taper_s": controller.setpoint_taper_s,
        "worst_overshoot": max(overshoot),
        "worst_hold_error": max(error),
        "mean_settling_s": float(np.mean(settling)),
    }


def select(rows: list[Row]) -> Row | None:
    eligible = [
        r
        for r in rows
        if r["worst_overshoot"] <= MAX_OVERSHOOT and r["worst_hold_error"] <= MAX_HOLD_ERROR
    ]
    if not eligible:
        return None
    return min(eligible, key=lambda r: (r["mean_settling_s"], r["ki_per_s"], r["kp"]))


def run(output: Path, workers: int | None = None) -> None:
    grid = [
        ControllerConfig(
            kind="c1_force", kp=kp, ki_per_s=ki, force_rate_n_s=rate, setpoint_taper_s=taper
        )
        for kp, ki, rate, taper in itertools.product(KP, KI_PER_S, RATE_N_S, TAPER_S)
    ]
    rows = parallel_map(_evaluate, grid, workers)
    write_csv(output / "c1_tuning.csv", rows)
    selected = select(rows)
    eligible = sum(
        r["worst_overshoot"] <= MAX_OVERSHOOT and r["worst_hold_error"] <= MAX_HOLD_ERROR
        for r in rows
    )
    write_summary(
        output / "c1_tuning_summary.json",
        {
            "split": Split.TUNING,
            "scenarios": SCENARIOS,
            "targets_n": TARGETS_N,
            "candidates": len(rows),
            "eligible": eligible,
            "selected": selected,
        },
    )
