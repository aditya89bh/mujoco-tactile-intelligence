"""Preliminary paired comparison of C0 and C1 on the development split.

Both controllers get the same scenarios and the same force target, with a
calibrated drive (gain exactly 1) and an uncalibrated one (gain about 1 +- 0.1).
Success means HELD: carried to the end of the hold with at most 1 mm of slip.
"""

from __future__ import annotations

import dataclasses
import itertools
from pathlib import Path

from tactile_intelligence.analysis.friction import minimum_grip_force, tangential_load
from tactile_intelligence.config import ControllerConfig, ControllerKind, ExperimentConfig
from tactile_intelligence.experiments.batch import parallel_map
from tactile_intelligence.experiments.episode import run_episode
from tactile_intelligence.experiments.metrics import Outcome
from tactile_intelligence.experiments.scenarios import (
    Split,
    sample_scenario,
    split_seed,
    with_controller,
)
from tactile_intelligence.experiments.sequence import peak_lift_acceleration
from tactile_intelligence.experiments.statistics import (
    mcnemar_exact,
    paired_bootstrap,
    wilson_interval,
)
from tactile_intelligence.studies.output import Row, write_csv, write_summary

SCENARIOS = 60
TARGETS_N = (5.0, 10.0, 15.0, 20.0)
KINDS: tuple[ControllerKind, ...] = ("c0_fixed", "c1_force")


@dataclasses.dataclass(frozen=True)
class Trial:
    index: int
    calibrated: bool
    target_n: float
    kind: ControllerKind


def required_force(config: ExperimentConfig) -> float:
    """Largest rigid-body requirement over the lift and the disturbed hold."""
    obj, gravity = config.object, config.solver.gravity_m_s2
    lift = tangential_load(obj.mass_kg, gravity, peak_lift_acceleration(config.sequence))
    disturbed = [
        tangential_load(obj.mass_kg, gravity, 0.0, d.force_n) for d in config.disturbances
    ]
    return minimum_grip_force(max([lift, *disturbed]), obj.friction)


def _run(trial: Trial) -> Row:
    seed = split_seed(Split.DEVELOPMENT, trial.index)
    scenario = sample_scenario(seed, calibrated=trial.calibrated)
    controller = ControllerConfig(kind=trial.kind, target_force_n=trial.target_n)
    metrics = run_episode(with_controller(scenario, controller)).metrics
    return {
        "seed": seed,
        "drive": "calibrated" if trial.calibrated else "uncalibrated",
        "target_n": trial.target_n,
        "controller": trial.kind,
        "shape": scenario.object.shape,
        "mass_kg": scenario.object.mass_kg,
        "friction": scenario.object.friction,
        "effort_gain": scenario.gripper.effort_gain,
        "friction_loss_n": scenario.gripper.friction_loss_n,
        "required_force_n": required_force(scenario),
        **dataclasses.asdict(metrics),
    }


def _compare(rows: list[Row], drive: str, target: float) -> Row:
    pairs = [
        [r for r in rows if (r["drive"], r["target_n"], r["controller"]) == (drive, target, kind)]
        for kind in KINDS
    ]
    c0, c1 = pairs
    assert [r["seed"] for r in c0] == [r["seed"] for r in c1]
    held = [[r["outcome"] == Outcome.HELD for r in rows] for rows in pairs]
    summary: dict[str, object] = {"drive": drive, "target_n": target, "pairs": len(c0)}
    for name, successes in zip(("c0", "c1"), held, strict=True):
        low, high = wilson_interval(sum(successes), len(successes))
        summary |= {f"{name}_held": sum(successes), f"{name}_low": low, f"{name}_high": high}
    c0_only = sum(a and not b for a, b in zip(*held, strict=True))
    c1_only = sum(b and not a for a, b in zip(*held, strict=True))
    summary |= {
        "c0_only": c0_only,
        "c1_only": c1_only,
        "mcnemar_p": mcnemar_exact(c0_only, c1_only),
        "sufficient_by_theory": sum(r["required_force_n"] <= target for r in c0),
    }
    # Force metrics are comparable only where both controllers kept the object.
    both = [(a, b) for a, b, x, y in zip(c0, c1, *held, strict=True) if x and y]
    for metric in ("hold_force_error_n", "peak_grip_force_n"):
        mean, low, high = paired_bootstrap([b[metric] - a[metric] for a, b in both])
        summary |= {
            f"c0_{metric}": sum(a[metric] for a, _ in both) / len(both),
            f"c1_{metric}": sum(b[metric] for _, b in both) / len(both),
            f"{metric}_diff": mean,
            f"{metric}_diff_low": low,
            f"{metric}_diff_high": high,
        }
    return summary


def run(output: Path, workers: int | None = None) -> None:
    trials = [
        Trial(index, calibrated, target, kind)
        for calibrated, target, index, kind in itertools.product(
            (True, False), TARGETS_N, range(SCENARIOS), KINDS
        )
    ]
    rows = parallel_map(_run, trials, workers)
    write_csv(output / "baseline_episodes.csv", rows)
    comparison = [
        _compare(rows, drive, target)
        for drive, target in itertools.product(("calibrated", "uncalibrated"), TARGETS_N)
    ]
    write_csv(output / "baseline_comparison.csv", comparison)
    # Agreement with the rigid-body model where the drive delivers its command.
    c1 = [r for r in rows if r["controller"] == "c1_force"]
    agree = sum((r["required_force_n"] <= r["target_n"]) == (r["outcome"] == "held") for r in c1)
    write_summary(
        output / "baseline_summary.json",
        {
            "split": Split.DEVELOPMENT,
            "episodes": len(rows),
            "c1_episodes": len(c1),
            "c1_outcomes_matching_theory": agree,
            "not_grasped": sum(r["outcome"] == Outcome.NOT_GRASPED for r in rows),
        },
    )
