"""Fingertip designs against the gates under rotation, the old gates and the arm checks.

Criteria and candidates: docs/fingertip_design_validation.md, fixed before any candidate ran.
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from tactile_intelligence.config import (
    ControllerConfig,
    DisturbanceConfig,
    ExperimentConfig,
    FingertipConfig,
    GripperConfig,
    ObjectConfig,
    SequenceConfig,
    SolverConfig,
)
from tactile_intelligence.environments.bench import GripperBench
from tactile_intelligence.experiments.batch import parallel_map
from tactile_intelligence.experiments.episode import run_episode
from tactile_intelligence.experiments.manipulation import run_manipulation
from tactile_intelligence.experiments.metrics import (
    SLIP_DISPLACEMENT_M,
    SLIP_ROTATION_RAD,
    kept_in_place,
)
from tactile_intelligence.experiments.sequence import Phase
from tactile_intelligence.studies import arm_tactile, tactile_gates
from tactile_intelligence.studies.arm_physics import (
    LimitCase,
    _part,
    _trace,
    limit_cases,
    measure_limit,
)
from tactile_intelligence.studies.offcentre import (
    SKIN,
    ArmTurn,
    TurnCase,
    arm_reference,
    least_force,
    reference,
    scaled_skin,
    simulate,
)
from tactile_intelligence.studies.output import Row, write_csv, write_summary
from tactile_intelligence.studies.rotation_rig import (
    TwistCase,
    measure_twist,
    measure_twist_history,
    moment_about_centre,
)
from tactile_intelligence.studies.tactile_gates import _gate

GRAVITY = 9.81
DESIGNS: dict[str, FingertipConfig] = {
    "6 current": SKIN,
    "7 flatter": dataclasses.replace(SKIN, curvature_radius_m=0.08),
    "8 nearly flat": dataclasses.replace(SKIN, curvature_radius_m=0.16),
    "9 coupled": dataclasses.replace(SKIN, coupling=0.25),
    "10 strongly coupled": dataclasses.replace(SKIN, coupling=0.5),
    "11 thin layer": scaled_skin(4.0, 4.0),
    "12 soft in shear": scaled_skin(1.0, 1 / 3),
    "13 fine": dataclasses.replace(SKIN, taxels=16),
}
MOMENTS = ((10.0, 0.5), (2.0, 0.5), (20.0, 0.5), (10.0, 0.3), (10.0, 0.8))
SHEARS = (0.3, 0.6, 0.8)
LEVERS_M = (0.003, 0.006, 0.010, 0.014)
# After T2 and T3 had failed at 2 N: the probe's inertia makes the ramp dynamic for so weak a
# grip. The same measurement with a tenth of the inertia is a diagnosis and not a gate.
LIGHT_PROBE_KG_M2 = 2e-5


def lift_cases(skin: FingertipConfig) -> list[TurnCase]:
    """Lifts at 1.3 times the static prediction (T12, T14)."""
    cases = [TurnCase(lever_m=lever, skin=skin, ratio=1.3) for lever in LEVERS_M]
    cases += [
        TurnCase(obj=ObjectConfig(mass_kg=mass, friction=friction), skin=skin, ratio=1.3)
        for mass, friction in ((0.1, 0.3), (0.8, 0.8))
    ]
    return cases


def measure_lift(case: TurnCase) -> Row:
    _, metrics, warnings = simulate(case)
    fine, _, _ = _timed(case, 0.0005)
    model = reference(case).largest_twist_rad
    return {
        "lever_mm": case.lever_m * 1e3,
        "mass_kg": case.obj.mass_kg,
        "friction": case.obj.friction,
        "grip_n": case.force_n(),
        "turn_mrad": metrics.max_rotation_rad * 1e3,
        "turn_half_step_mrad": fine * 1e3,
        "reference_mrad": model * 1e3,
        "over_reference": metrics.max_rotation_rad / model,
        "timestep_error": abs(fine / metrics.max_rotation_rad - 1),
        "shift_um": metrics.max_displacement_m * 1e6,
        "outcome": str(metrics.outcome),
        "warnings": warnings,
    }


def _timed(case: TurnCase, step: float) -> tuple[float, float, int]:
    changed = dataclasses.replace(case, solver=SolverConfig(timestep_s=step))
    _, metrics, warnings = simulate(changed)
    return metrics.max_rotation_rad, metrics.max_displacement_m, warnings


def measure_still(case: TurnCase) -> Row:
    """Equilibrium and drift at the end of a 2 s hold (T1, T6)."""
    config = ExperimentConfig(
        object=case.held,
        gripper=GripperConfig(friction_loss_n=0.0),
        controller=ControllerConfig(target_force_n=case.force_n()),
        sequence=SequenceConfig(settle_s=0.05, lift_s=case.lift_s, hold_s=2.0, release_s=0.02),
        fingertip=case.skin,
    )
    bench = GripperBench(config)
    places = bench.observe().tactile
    if places is None:
        raise ValueError("needs a compliant fingertip")
    last = round((config.sequence.duration_s - 0.05) / config.solver.timestep_s)
    balance, count = [], 0

    def on_step() -> bool:
        nonlocal count
        count += 1
        if count != last:
            return True
        truth = bench.ground_truth()
        if truth.patches is None:
            raise ValueError("needs a compliant fingertip")
        moment = sum(
            float(patch.pad_rotation[0, 0]) * moment_about_centre(frame.positions_m, patch.shear_n)
            for patch, frame in zip(truth.patches, places, strict=True)
        )
        turn = np.asarray(truth.object_rotation_in_gripper).reshape(3, 3)
        centre = np.asarray(truth.object_in_gripper_m) + turn @ [0.0, case.lever_m, 0.0]
        balance.append(moment / (case.obj.mass_kg * GRAVITY * float(centre[1])) - 1)
        return True

    trace = run_episode(config, bench, on_step).trace
    hold = np.flatnonzero(trace["phase"] == Phase.HOLD)
    matrices = trace["truth/object_rotation_in_gripper"][hold].reshape(-1, 3, 3)
    angle = np.arctan2(matrices[:, 2, 1], matrices[:, 1, 1])
    offset = trace["truth/object_in_gripper_m"][hold]
    return {
        "lever_mm": case.lever_m * 1e3,
        "mass_kg": case.obj.mass_kg,
        "grip_n": case.force_n(),
        "moment_error": abs(balance[0]),
        "drift_mrad_s": abs(float(angle[-1] - angle[-1000])) * 1e3,
        "drift_um_s": float(np.linalg.norm(offset[-1, 1:] - offset[-1000, 1:])) * 1e6,
        "finite": bool(np.isfinite(offset).all()),
    }


def measure_spin(skin: FingertipConfig, grip_n: float, friction: float) -> Row:
    """Grip force while a held object is made to spin between the pads (T10)."""
    capacity = 2 * friction * grip_n * 0.006
    config = ExperimentConfig(
        object=ObjectConfig(mass_kg=0.1, friction=friction),
        gripper=GripperConfig(friction_loss_n=0.0),
        controller=ControllerConfig(target_force_n=grip_n),
        sequence=SequenceConfig(settle_s=0.05, hold_s=0.6, release_s=0.02),
        disturbances=(DisturbanceConfig(0.1, 0.5, torque_n_m=(1.2 * capacity, 0.0, 0.0)),),
        fingertip=skin,
    )
    trace = run_episode(config).trace
    matrices = trace["truth/object_rotation_in_gripper"].reshape(-1, 3, 3)
    angle = np.unwrap(np.arctan2(matrices[:, 2, 1], matrices[:, 1, 1]))
    rate = np.abs(np.gradient(angle, config.solver.timestep_s))
    # From the first real turn to a third of a revolution; the box is then still on the pads.
    turns = (trace["phase"] == Phase.HOLD) & (np.abs(angle) > 0.1) & (np.abs(angle) < 2.0)
    force = trace["truth/pad_normal_n"][turns].mean(axis=1) / grip_n
    return {
        "grip_n": grip_n,
        "friction": friction,
        "samples": int(turns.sum()),
        "fastest_rad_s": float(rate[turns].max()) if turns.any() else math.nan,
        "force_mean": float(force.mean()) if turns.any() else math.nan,
        "force_ripple": float(force.std()) if turns.any() else math.nan,
    }


def _spin(task: tuple[FingertipConfig, float, float]) -> Row:
    return measure_spin(*task)


def rotation_gates(
    skin: FingertipConfig, workers: int | None = None
) -> tuple[list[Row], dict[str, list[Row]]]:
    """T1 to T14 for one design, with the measurements behind them."""
    pure = [TwistCase(skin, n, mu) for n, mu in MOMENTS]
    beside = [TwistCase(skin, 10.0, 0.5, share) for share in SHEARS]
    twists = parallel_map(measure_twist, [*pure, *beside], workers)
    history = parallel_map(measure_twist_history, [TwistCase(skin)], 1)[0]
    lifts: list[Row] = parallel_map(measure_lift, lift_cases(skin), workers)
    stills = parallel_map(
        measure_still,
        [TurnCase(lever_m=lever, skin=skin, ratio=1.5) for lever in LEVERS_M],
        workers,
    )
    spins = parallel_map(_spin, [(skin, 10.0, 0.5), (skin, 5.0, 0.3), (skin, 20.0, 0.5)], workers)
    alone, combined = twists[: len(pure)], twists[len(pure) :]

    def furthest(rows: Sequence[Row], name: str) -> float:
        values = np.nan_to_num([r[name] for r in rows])
        return float(values[np.abs(values - 1).argmax()])

    turned = [
        abs(r[f"twist_{q}_mrad"] / r[f"twist_{q}_brush_mrad"] - 1) for r in alone for q in (50, 80)
    ]
    light = parallel_map(
        measure_twist,
        [dataclasses.replace(c, probe_inertia_kg_m2=LIGHT_PROBE_KG_M2) for c in pure],
        workers,
    )
    warnings = sum(r["warnings"] for r in [*twists, history, *lifts])
    broken = sum(not r["finite"] for r in stills)
    many = float("inf")
    found: dict[str, list[Row]] = {
        "twist": [*twists],
        "twist_light_probe": [*light],
        "history": [history],
        "lifts": [*lifts],
        "stills": [*stills],
        "spins": [*spins],
    }
    gates = [
        _gate("T1", "moment error, held", max(r["moment_error"] for r in stills), 0, 0.01),
        _gate("T2", "angle error against brush", max(turned), 0, 0.10),
        _gate("T3", "moment capacity over brush", furthest(alone, "turns_away_at"), 0.95, 1.05),
        _gate("T4", "the same beside shear", furthest(combined, "turns_away_at"), 0.93, 1.07),
        _gate("T5", "moment reading error", max(r["reading_error"] for r in twists), 0, 0.01),
        _gate("T6", "turning, held (mrad/s)", max(r["drift_mrad_s"] for r in stills), 0, 1),
        _gate("T6", "sliding, held (um/s)", max(r["drift_um_s"] for r in stills), 0, 10),
        _gate("T7", "sliding share error", max(r["share_error"] for r in alone), 0, 0.05),
        _gate(
            "T7",
            "first slip, radius over mean",
            min(r["first_slide_radius_over_mean"] for r in alone),
            1.0,
            many,
        ),
        _gate("T8", "all taxels slide at", furthest(alone, "all_slide_at"), 0.97, 1.10),
        _gate("T9", "creep at 90 % (mrad/s)", history["creep_mrad_s"], 0, 1),
        _gate("T10", "force ripple, spinning", max(r["force_ripple"] for r in spins), 0, 0.05),
        _gate("T11", "warnings and non-finite", warnings + broken, 0, 0),
        _gate(
            "T11",
            "10th load cycle over 1st",
            history["cycle_10_mrad"] / history["cycle_1_mrad"],
            0,
            1.05,
        ),
        _gate("T12", "lift, 0.5 against 1 ms", max(r["timestep_error"] for r in lifts), 0, 0.02),
        _gate(
            "T13",
            "loop work over stored energy",
            history["loop_work_uj"] / history["stored_uj"],
            -0.01,
            many,
        ),
        _gate("T14", "lift over reference", furthest(lifts, "over_reference"), 0.8, 1.2),
    ]
    return gates, found


# --- The second check on the arm, beside A2 -------------------------------------------


def dynamic_cases(skin: FingertipConfig) -> list[ArmTurn]:
    """The four cases of A2, and four with other masses, friction and levers."""
    old = {case.label: case for case in limit_cases()}
    names = (
        "pads 6 mm beside the centre",
        "pads 14 mm beside the centre",
        "centre of mass 6 mm off",
        "bar, pitch 45 deg in 0.8 s",
    )
    cases = [
        ArmTurn(name, old[name].obj, old[name].offset, old[name].motions, skin) for name in names
    ]
    cases += [
        ArmTurn("new: 0.15 kg, 0.7, pads 8 mm beside", _part(0.15, 0.7), (0.008, 0.0), skin=skin),
        ArmTurn("new: 0.5 kg, 0.4, pads 4 mm beside", _part(0.5, 0.4), (-0.004, 0.0), skin=skin),
        ArmTurn(
            "new: 0.8 kg, 0.6, centre of mass 10 mm off",
            _part(0.8, 0.6, centre_of_mass_shift_m=(0.0, 0.010, 0.0)),
            skin=skin,
        ),
        ArmTurn("new: 0.2 kg, 0.3, pads 12 mm beside", _part(0.2, 0.3), (0.012, 0.0), skin=skin),
    ]
    return cases


def dynamic_limit(case: ArmTurn) -> Row:
    """Force that keeps the object in place on the arm, over the reference's (A2d)."""
    motion = None if case.upright_lift else _trace(case.config(40.0))

    def modelled(grip: float) -> bool:
        record = arm_reference(case, grip, motion)
        return (
            record.largest_twist_rad <= SLIP_ROTATION_RAD
            and record.largest_shift_m <= SLIP_DISPLACEMENT_M
        )

    peak = case.obj.mass_kg * GRAVITY / (2 * case.obj.friction)
    expected = least_force(modelled, 1.5 * peak, 8)

    def held(ratio: float) -> bool:
        metrics = run_manipulation(case.config(ratio * expected)).metrics
        return metrics is not None and kept_in_place(metrics)

    low, high = 0.8, 1.25
    found = not held(low) and held(high)
    if found:
        for _ in range(5):
            middle = (low + high) / 2
            low, high = (low, middle) if held(middle) else (middle, high)
    return {
        "case": case.label,
        "reference_n": expected,
        "measured_over_reference": (low + high) / 2 if found else math.nan,
    }


@dataclass(frozen=True)
class _ArmTask:
    """One long measurement on the arm, so that all of them share the workers."""

    design: str
    case: LimitCase | ArmTurn


def _arm_task(task: _ArmTask) -> Row:
    row = dynamic_limit(task.case) if isinstance(task.case, ArmTurn) else measure_limit(task.case)
    return {"design": task.design, **row}


def run(output: Path, workers: int | None = None) -> None:
    """Every design on the bench; check A2 for all, the other arm checks if the bench passes."""
    gates: list[Row] = []
    details: dict[str, list[Row]] = {}
    passed = []
    for name, skin in DESIGNS.items():
        turning, found = rotation_gates(skin, workers)
        # The rig cannot be compared with the brush model where taxels pull each other.
        rig, _ = tactile_gates.rig_gates(skin, workers)
        bench, _, _ = tactile_gates.bench_gates(skin, workers)
        rows = [{"design": name, **g} for g in (*turning, *rig, *bench)]
        gates += rows
        if all(r["passed"] for r in rows):
            passed.append(name)
        for key, values in found.items():
            details.setdefault(key, []).extend({"design": name, **v} for v in values)
        write_csv(output / "design_gates.csv", gates)
    for key, values in details.items():
        write_csv(output / f"design_{key}.csv", values)
    run_arm(output, passed, workers)


def run_arm(output: Path, passed: list[str], workers: int | None = None) -> None:
    full = [name for name in DESIGNS if name in passed or name == "6 current"]
    tasks = []
    for name, skin in DESIGNS.items():
        for case in arm_tactile.tactile_limit_cases(skin):
            if name in full or case.label in {c.label for c in dynamic_cases(skin)}:
                tasks.append(_ArmTask(name, case))
        # The reference knows independent taxels only.
        if name in full and skin.coupling == 0:
            tasks += [_ArmTask(name, case) for case in dynamic_cases(skin)]
    rows = parallel_map(_arm_task, tasks, workers)
    limits = [r for r in rows if "measured_over_predicted" in r]
    dynamic = [r for r in rows if "measured_over_reference" in r]
    write_csv(output / "design_arm_limits.csv", limits)
    write_csv(output / "design_arm_dynamic.csv", dynamic)
    checks: list[Row] = []
    for name in full:
        own = [r for r in limits if r["design"] == name]
        found = arm_tactile.check_design(DESIGNS[name], own, workers)
        checks += [{"design": name, **c} for c in found]
        ratios = [r["measured_over_reference"] for r in dynamic if r["design"] == name]
        if ratios:
            extra = arm_tactile._check("A2d", "limit over dynamic reference", ratios, 0.90, 1.10)
            checks.append({"design": name, **extra})
    write_csv(output / "design_arm_checks.csv", checks)
    accepted = [
        name
        for name in passed
        if all(c["passed"] for c in checks if c["design"] == name and c["check"] != "A2d")
    ]
    write_summary(
        output / "design_summary.json",
        {
            "designs": len(DESIGNS),
            "passed_every_bench_gate": passed,
            "passed_every_arm_check": accepted,
        },
    )
