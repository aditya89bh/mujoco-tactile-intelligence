"""C0 against C1 on the arm, exactly as docs/baseline_evaluation_protocol.md prescribes."""

from __future__ import annotations

import dataclasses
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from tactile_intelligence.config import ControllerConfig, ControllerKind
from tactile_intelligence.experiments.arm_scenarios import (
    FAMILIES,
    Family,
    sample_arm_scenario,
    scenario_seed,
    with_arm_controller,
)
from tactile_intelligence.experiments.batch import parallel_map
from tactile_intelligence.experiments.manipulation import CARRY, Status, run_manipulation
from tactile_intelligence.experiments.metrics import kept_in_place
from tactile_intelligence.experiments.scenarios import Split
from tactile_intelligence.experiments.statistics import (
    holm,
    mcnemar_exact,
    paired_bootstrap,
    wilson_interval,
)
from tactile_intelligence.studies.output import Row, write_csv, write_summary

KINDS: tuple[ControllerKind, ...] = ("c0_fixed", "c1_force")
TARGETS_N = (5.0, 10.0, 15.0, 20.0, 25.0, 30.0, 40.0)
TUNING_PER_FAMILY = 10
PAIRS_PER_FAMILY = 40
REQUIRED_KEPT = 0.90
# ``profile`` repeats the objects of ``transport``; pooling both would count them twice.
POOLED: tuple[Family, ...] = tuple(f for f in FAMILIES if f != "profile")
FORCE_METRICS = ("carry_force_error_n", "peak_grip_force_n", "mean_grip_force_n")


@dataclasses.dataclass(frozen=True)
class Trial:
    split: Split
    family: Family
    index: int
    target_n: float
    kind: ControllerKind


def run_trial(trial: Trial) -> Row:
    seed = scenario_seed(trial.split, trial.family, trial.index)
    scenario = sample_arm_scenario(seed, trial.family)
    controller = ControllerConfig(kind=trial.kind, target_force_n=trial.target_n)
    result = run_manipulation(with_arm_controller(scenario, controller))
    if result.status in (Status.UNREACHABLE, Status.ARM_FAULT):
        # Not the grip's doing. The protocol forbids replacing the scenario silently.
        raise RuntimeError(f"{scenario.episode.name}: {result.status}: {result.detail}")
    metrics, trace, obj = result.metrics, result.trace, scenario.episode.object
    kept = metrics is not None and kept_in_place(metrics)
    error = None
    if trace is not None and metrics is not None:
        carry = np.isin(trace["phase"], CARRY)
        force = trace["truth/pad_normal_n"][carry].mean(axis=1)
        error = float(np.sqrt(np.mean((force - trial.target_n) ** 2)))
    return {
        "split": str(trial.split),
        "family": trial.family,
        "seed": seed,
        "controller": trial.kind,
        "target_n": trial.target_n,
        "shape": obj.shape,
        "mass_kg": obj.mass_kg,
        "friction": obj.friction,
        "effort_gain": scenario.episode.gripper.effort_gain,
        "friction_loss_n": scenario.episode.gripper.friction_loss_n,
        "status": str(result.status),
        "outcome": str(metrics.outcome) if metrics else "not_grasped",
        "kept": kept,
        "max_displacement_m": metrics.max_displacement_m if metrics else None,
        "max_rotation_rad": metrics.max_rotation_rad if metrics else None,
        "mean_grip_force_n": metrics.mean_grip_force_n if metrics else None,
        "peak_grip_force_n": metrics.peak_grip_force_n if metrics else None,
        "carry_force_error_n": error,
    }


def select_target(kept: dict[float, tuple[int, int]]) -> tuple[float, bool]:
    """The rule of the protocol: target, and whether it met the requirement.

    ``kept`` maps each target to (scenarios kept, scenarios run).
    """
    for target in sorted(kept):
        count, total = kept[target]
        if count >= REQUIRED_KEPT * total:
            return target, True
    # max() returns the first, hence smallest, of equal targets.
    return max(sorted(kept), key=lambda t: kept[t][0]), False


def compare(name: str, c0: Sequence[Row], c1: Sequence[Row]) -> Row:
    """Paired comparison of rows that share their scenarios, in the same order."""
    if [r["seed"] for r in c0] != [r["seed"] for r in c1]:
        raise ValueError("rows are not paired")
    summary: dict[str, object] = {
        "scenarios": name,
        "pairs": len(c0),
        "c0_target_n": c0[0]["target_n"],
        "c1_target_n": c1[0]["target_n"],
    }
    for label, rows in (("c0", c0), ("c1", c1)):
        kept = sum(r["kept"] for r in rows)
        low, high = wilson_interval(kept, len(rows))
        summary |= {f"{label}_kept": kept, f"{label}_low": low, f"{label}_high": high}
    c0_only = sum(a["kept"] and not b["kept"] for a, b in zip(c0, c1, strict=True))
    c1_only = sum(b["kept"] and not a["kept"] for a, b in zip(c0, c1, strict=True))
    summary |= {
        "c0_only": c0_only,
        "c1_only": c1_only,
        "mcnemar_p": mcnemar_exact(c0_only, c1_only),
    }
    both = [(a, b) for a, b in zip(c0, c1, strict=True) if a["kept"] and b["kept"]]
    summary["both_kept"] = len(both)
    for metric in FORCE_METRICS:
        values: tuple[float | None, ...] = (None,) * 5
        if both:
            mean, low, high = paired_bootstrap([b[metric] - a[metric] for a, b in both])
            c0_mean = sum(a[metric] for a, _ in both) / len(both)
            values = (c0_mean, c0_mean + mean, mean, low, high)
        names = ("c0_{}", "c1_{}", "{}_diff", "{}_diff_low", "{}_diff_high")
        summary |= {n.format(metric): v for n, v in zip(names, values, strict=True)}
    return summary


def _tune(output: Path, workers: int | None) -> dict[ControllerKind, tuple[float, bool]]:
    trials = [
        Trial(Split.TUNING, family, index, target, kind)
        for family in FAMILIES
        for index in range(TUNING_PER_FAMILY)
        for target in TARGETS_N
        for kind in KINDS
    ]
    rows = parallel_map(run_trial, trials, workers)
    write_csv(output / "arm_target_tuning_episodes.csv", rows)
    table, selected = [], {}
    for kind in KINDS:
        kept = {}
        for target in TARGETS_N:
            group = [r for r in rows if (r["controller"], r["target_n"]) == (kind, target)]
            count = sum(r["kept"] for r in group)
            kept[target] = (count, len(group))
            low, high = wilson_interval(count, len(group))
            table.append(
                {
                    "controller": kind,
                    "target_n": target,
                    "scenarios": len(group),
                    "kept": count,
                    "low": low,
                    "high": high,
                }
            )
        selected[kind] = select_target(kept)
    write_csv(output / "arm_target_tuning.csv", table)
    return selected


def run(output: Path, workers: int | None = None) -> None:
    selected = _tune(output, workers)
    chosen = {kind: target for kind, (target, _) in selected.items()}
    trials = {
        Trial(Split.DEVELOPMENT, family, index, chosen[kind], kind): None
        for family in FAMILIES
        for index in range(PAIRS_PER_FAMILY)
        for kind in KINDS
    }
    # The curve of success against force shares the episodes at the selected targets.
    trials |= {
        Trial(Split.DEVELOPMENT, "combined", index, target, kind): None
        for target in TARGETS_N
        for index in range(PAIRS_PER_FAMILY)
        for kind in KINDS
    }
    results = dict(zip(trials, parallel_map(run_trial, trials, workers), strict=True))
    write_csv(output / "arm_benchmark_episodes.csv", list(results.values()))

    def rows(kind: ControllerKind, family: Family, target: float) -> list[Row]:
        return [
            results[Trial(Split.DEVELOPMENT, family, index, target, kind)]
            for index in range(PAIRS_PER_FAMILY)
        ]

    def at_selected(families: Sequence[Family]) -> list[list[Row]]:
        return [[r for f in families for r in rows(kind, f, chosen[kind])] for kind in KINDS]

    primary = compare("pooled", *at_selected(POOLED))
    families = [compare(family, *at_selected([family])) for family in FAMILIES]
    adjusted = holm([row["mcnemar_p"] for row in families])
    table = [
        {**primary, "holm_p": None},
        *({**row, "holm_p": p} for row, p in zip(families, adjusted, strict=True)),
    ]
    write_csv(output / "arm_benchmark_comparison.csv", table)
    curve = [
        compare(f"combined at {target:g} N", *(rows(kind, "combined", target) for kind in KINDS))
        for target in TARGETS_N
    ]
    write_csv(output / "arm_success_by_force.csv", curve)
    # The same controller with a smooth and with an abrupt speed profile.
    profile = {
        kind: compare(
            kind,
            rows(kind, "transport", chosen[kind]),
            rows(kind, "profile", chosen[kind]),
        )
        for kind in KINDS
    }
    write_summary(
        output / "arm_benchmark_summary.json",
        {
            "tuning_split": Split.TUNING,
            "evaluation_split": Split.DEVELOPMENT,
            "selected_target_n": chosen,
            "requirement_met": {kind: met for kind, (_, met) in selected.items()},
            "evaluation_episodes": len(results),
            "profile_effect": {
                kind: {
                    "minimum_jerk_kept": row["c0_kept"],
                    "trapezoidal_kept": row["c1_kept"],
                    "mcnemar_p": row["mcnemar_p"],
                }
                for kind, row in profile.items()
            },
        },
    )
