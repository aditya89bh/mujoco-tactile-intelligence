"""The compliant fingertip on the arm, against the criteria fixed for it.

Criteria: docs/tactile_physics_validation.md, checks A1 to A8. The cases are those of the
Phase 02 study, with the fingertip in place of the rigid pads.
"""

from __future__ import annotations

import dataclasses
import functools
import itertools
import time
from pathlib import Path
from typing import Any

import numpy as np

from tactile_intelligence.analysis.partial_slip import BrushPatch
from tactile_intelligence.analysis.slip_labels import SlipState
from tactile_intelligence.config import (
    ControllerConfig,
    DisturbanceConfig,
    ExperimentConfig,
    FingertipConfig,
    GripperConfig,
    MotionConfig,
    SequenceConfig,
    SolverConfig,
)
from tactile_intelligence.environments.panda_cell import PandaCell
from tactile_intelligence.experiments.batch import parallel_map
from tactile_intelligence.experiments.manipulation import Stage, run_manipulation
from tactile_intelligence.experiments.tactile_episodes import record_episode
from tactile_intelligence.simulation.library import LIBRARY
from tactile_intelligence.simulation.taxels import taxel_stiffness
from tactile_intelligence.studies.arm_physics import (
    BENCH_LIFT,
    CENTRE_LIFT,
    GRAVITY,
    MOTIONS,
    SHORT_HOLD,
    LimitCase,
    _carry,
    _config,
    _part,
    limit_cases,
    measure_limit,
)
from tactile_intelligence.studies.output import Row, write_csv, write_summary
from tactile_intelligence.studies.physics import SPEED_BINS_MM_S

SKIN = FingertipConfig()
MASS_KG, FORCE_N = 0.3, 15.0


def tactile_limit_cases(skin: FingertipConfig = SKIN) -> list[LimitCase]:
    """Part of the Phase 02 cases: one per shape and per kind of load."""
    grid = {"cuboid 0.3 kg 0.5", "cylinder 0.8 kg 0.3", "sphere 0.1 kg 0.8"}
    labels = grid | {
        "across 0.12 m in 0.6 s",
        "lift 0.10 m in 0.4 s",
        "roll 45 deg in 0.8 s",
        "bar, pitch 45 deg in 0.8 s",
        "pads 6 mm beside the centre",
        "pads 14 mm beside the centre",
        "pads 15 mm above the centre",
        "centre of mass 6 mm off",
    }
    return [
        dataclasses.replace(case, fingertip=skin) for case in limit_cases() if case.label in labels
    ]


@dataclasses.dataclass(frozen=True)
class CarryCase:
    motion: str
    compliant: bool = True
    correct: bool = True
    timestep_s: float = 0.001
    skin: FingertipConfig = SKIN


def carry(case: CarryCase) -> Row:
    """Fast motion in a firm grip: displacement, drift, sensor error, force balance."""
    config = _config(
        _part(MASS_KG),
        (CENTRE_LIFT, MOTIONS[case.motion], SHORT_HOLD),
        FORCE_N,
        solver=SolverConfig(timestep_s=case.timestep_s),
        correct=case.correct,
        fingertip=case.skin if case.compliant else None,
    )
    cell = PandaCell(config)
    readings: list[tuple[float, float]] = []

    def on_step() -> bool:
        frames = cell.observe().tactile
        if frames is not None:
            readings.append((float(frames[0].normal_n.sum()), float(frames[1].normal_n.sum())))
        return True

    begin = time.perf_counter()
    result = run_manipulation(config, cell, on_step)
    wall = time.perf_counter() - begin
    trace = result.trace
    if trace is None or result.metrics is None:
        raise RuntimeError(result.detail)
    index = np.flatnonzero(_carry(trace))
    offset = trace["truth/object_in_gripper_m"]
    hold = np.flatnonzero(trace["phase"] == Stage.HOLD)
    moved = np.linalg.norm(offset[hold[-1]] - offset[hold[-1] - hold.size // 2])
    free = index[trace["truth/support_normal_n"][index] == 0]
    forces = trace["truth/pad_force_n"][free]
    needed = MASS_KG * (trace["truth/object_acceleration_m_s2"][free] + [0.0, 0.0, GRAVITY])
    residual = np.linalg.norm(forces[:, :3] + forces[:, 3:] - needed, axis=1)
    normal = trace["truth/pad_normal_n"]
    row: dict[str, Any] = {
        "motion": case.motion,
        "pads": "taxels" if case.compliant else "rigid",
        "bias_corrected": case.correct,
        "timestep_ms": case.timestep_s * 1e3,
        "displacement_um": float(np.linalg.norm(offset[index] - offset[index[0]], axis=1).max())
        * 1e6,
        "drift_um_s": float(moved) * 1e6 / (hold.size // 2 * case.timestep_s),
        "rotation_mrad": result.metrics.max_rotation_rad * 1e3,
        "force_residual_share": float(residual.max()) / (MASS_KG * GRAVITY),
        "sensor_error_moving": None,
        "sensor_error_held": None,
        "warnings": int(sum(w.number for w in cell.data.warning)),
        "finite": bool(np.isfinite(offset).all()),
        "wall_s_per_simulated_s": wall / float(trace["time_s"][-1]),
    }
    if readings:
        # The trace and the callback see every physics step, in the same order.
        error = np.abs(np.array(readings)[: len(normal)] - normal).max(axis=1) / FORCE_N
        row["sensor_error_moving"] = float(error[index].max())
        row["sensor_error_held"] = float(error[hold[hold.size // 2 :]].max())
    return row


def slide(case: tuple[bool, float, float, float], skin: FingertipConfig = SKIN) -> list[Row]:
    """Grip force while an extra pull drags the object out of a held grasp."""
    compliant, force, pull, mass = case
    config = _config(
        _part(mass),
        (BENCH_LIFT, MotionConfig("hold", 0.5)),
        force,
        disturbances=(DisturbanceConfig(0.1, 0.25, (0.0, 0.0, -pull), shape="step"),),
        fingertip=skin if compliant else None,
    )
    trace = run_manipulation(config).trace
    if trace is None:
        raise RuntimeError("motion rejected")
    index = np.flatnonzero(trace["phase"] == Stage.HOLD)
    offset = trace["truth/object_in_gripper_m"][index, 2]
    normal = trace["truth/pad_normal_n"][index].mean(axis=1) / force
    speed = np.abs(np.gradient(offset, 0.001)) * 1e3
    on_pad = np.abs(offset - offset[0]) < 0.012
    rows: list[Row] = []
    for low, high in itertools.pairwise((*SPEED_BINS_MM_S, 600)):
        values = normal[on_pad & (speed >= low) & (speed < high)]
        if values.size >= 5:
            rows.append(
                {
                    "pads": "taxels" if compliant else "rigid",
                    "grip_force_n": force,
                    "pull_n": pull,
                    "speed_low_mm_s": low,
                    "speed_high_mm_s": high,
                    "samples": int(values.size),
                    "normal_over_command_mean": float(values.mean()),
                    "normal_over_command_std": float(values.std()),
                }
            )
    return rows


def handle(task: tuple[str, bool]) -> Row:
    """A library object through a combined move with a sideways push."""
    name, compliant = task
    config = _config(
        LIBRARY[name],
        (
            CENTRE_LIFT,
            MotionConfig("transport", 0.7, (0.05, 0.15, 0.0), (0.4, 0.3, 0.5)),
            MotionConfig("hold", 0.4),
        ),
        30.0,
        disturbances=(DisturbanceConfig(0.05, 0.1, (4.0, 0.0, 0.0), shape="half_sine"),),
        fingertip=SKIN if compliant else None,
    )
    result = run_manipulation(config)
    if result.metrics is None:
        raise RuntimeError(result.detail)
    return {
        "object": name,
        "pads": "taxels" if compliant else "rigid",
        "outcome": str(result.metrics.outcome),
        "displacement_um": result.metrics.max_displacement_m * 1e6,
        "rotation_mrad": result.metrics.max_rotation_rad * 1e3,
    }


def slow_moment(lever_m: float) -> Row:
    """Force and moment raised slowly on a held object, against the brush model.

    A diagnosis of check A2, added after it had failed. Without lift-off the patch is
    loaded quasi-statically, which is what the brush model describes.
    """
    grip, friction, ramp_s = 10.0, 0.5, 2.0
    weight = MASS_KG * GRAVITY
    # Per newton of extra pull there is the moment of the whole load at this lever.
    pull = 2.6 * friction * grip - weight
    torque = lever_m * (weight + pull)
    config = ExperimentConfig(
        object=_part(MASS_KG),
        gripper=GripperConfig(friction_loss_n=0.0),
        controller=ControllerConfig(target_force_n=grip),
        sequence=SequenceConfig(grasp_s=0.6, lift_s=0.8, hold_s=0.2 + ramp_s, release_s=0.05),
        disturbances=(
            DisturbanceConfig(0.2, ramp_s, (0.0, 0.0, -pull), (torque, 0.0, 0.0), "ramp"),
        ),
        fingertip=SKIN,
    )
    begin = config.sequence.settle_s + 0.6 + 0.8 + 0.2
    onset = record_episode(config).onset_s(SlipState.GROSS)
    normal, shear = taxel_stiffness(SKIN, config.gripper.pad_half_size_m[1:])
    model = BrushPatch(SKIN.taxels, 0.02, SKIN.curvature_radius_m, normal, friction, shear)
    predicted = next(
        share
        for share in np.linspace(0, 1, 401)
        if not model.update(
            grip,
            np.array([0.0, (weight + share * pull) / 2]),
            torsion_n_m=share * torque / 2,
        )
    )
    measured = None if onset is None else (onset - begin) / ramp_s
    return {
        "lever_mm": lever_m * 1e3,
        "predicted_ramp_share": float(predicted),
        "measured_ramp_share": measured,
        "predicted_load_n": weight + float(predicted) * pull,
        "measured_load_n": None if measured is None else weight + measured * pull,
        "measured_over_predicted": None
        if measured is None
        else (weight + measured * pull) / (weight + float(predicted) * pull),
    }


def _check(name: str, quantity: str, values: list[float], low: float, high: float) -> Row:
    return {
        "check": name,
        "quantity": quantity,
        "smallest": min(values),
        "largest": max(values),
        "low": low,
        "high": high,
        "passed": all(low <= v <= high for v in values),
    }


def evaluate(limits: list[Row], carries: list[Row], slides: list[Row]) -> list[Row]:
    nan = float("nan")
    plain: list[float] = []
    turning: list[float] = []
    for row in limits:
        found = row["measured_over_predicted"]
        ratio = nan if found is None else found
        if row["lever_mm"] < 0.1 and row["expected_ratio_for_1mm"]:
            plain.append(ratio / row["expected_ratio_for_1mm"])
        else:
            turning.append(ratio)
    tested = [r for r in carries if r["pads"] == "taxels" and r["bias_corrected"]]
    fast = [r for r in tested if r["timestep_ms"] == 1.0]
    fine = {r["motion"]: r["displacement_um"] for r in tested if r["timestep_ms"] == 0.5}
    ripple = [
        r["normal_over_command_std"]
        for r in slides
        if r["pads"] == "taxels" and r["speed_high_mm_s"] <= 100
    ]
    return [
        _check("A1", "limit over prediction for 1 mm", plain, 0.93, 1.07),
        _check("A2", "off-centre limit over brush model", turning, 0.90, 1.10),
        _check("A3", "displacement (um)", [r["displacement_um"] for r in fast], 0, 100),
        _check("A3", "drift after the motion (um/s)", [r["drift_um_s"] for r in fast], 0, 10),
        _check("A4", "force residual", [r["force_residual_share"] for r in fast], 0, 0.01),
        _check("A5", "taxel sum, held still", [r["sensor_error_held"] for r in fast], 0, 0.01),
        _check("A5", "taxel sum, moving", [r["sensor_error_moving"] for r in fast], 0, 0.02),
        _check("A6", "force ripple while sliding", ripple, 0, 0.05),
        _check(
            "A7",
            "displacement, 0.5 against 1 ms (um)",
            [abs(r["displacement_um"] - fine[r["motion"]]) for r in fast if r["motion"] in fine],
            0,
            20,
        ),
        _check("A8", "solver warnings", [r["warnings"] for r in tested], 0, 0),
        _check("A8", "non-finite", [float(not r["finite"]) for r in tested], 0, 0),
    ]


CARRY_MOTIONS = (
    "along closing axis 0.24 m in 0.8 s",
    "across 0.12 m in 0.6 s",
    "pitch 45 deg in 0.8 s",
    "roll 45 deg in 0.8 s",
    "turn 50 deg in 0.8 s",
)
SLIDES = ((6.0, 3.5, 0.3), (6.0, 8.0, 0.3), (12.0, 10.0, 0.5))


def check_design(
    skin: FingertipConfig, limits: list[Row], workers: int | None = None
) -> list[Row]:
    """A1 to A8 for another fingertip, given its limits. No comparison with rigid pads."""
    cases = [CarryCase(n, skin=skin) for n in CARRY_MOTIONS]
    cases += [CarryCase(n, timestep_s=0.0005, skin=skin) for n in CARRY_MOTIONS[:3]]
    carries = parallel_map(carry, cases, workers)
    pulls = [(True, *case) for case in SLIDES]
    found = parallel_map(functools.partial(slide, skin=skin), pulls, workers)
    return evaluate(limits, carries, [row for rows in found for row in rows])


def run(output: Path, workers: int | None = None) -> None:
    limits = parallel_map(measure_limit, tactile_limit_cases(), workers)
    write_csv(output / "arm_tactile_limits.csv", limits)
    names = CARRY_MOTIONS
    cases = [CarryCase(n) for n in names]
    cases += [CarryCase(n, timestep_s=0.0005) for n in names[:3]]
    cases += [CarryCase(n, correct=False) for n in names]
    cases += [CarryCase(n, compliant=False) for n in names]
    carries = parallel_map(carry, cases, workers)
    write_csv(output / "arm_tactile_carry.csv", carries)
    pulls = [
        (compliant, force, pull, mass)
        for compliant in (True, False)
        for force, pull, mass in SLIDES
    ]
    slides = [row for rows in parallel_map(slide, pulls, workers) for row in rows]
    write_csv(output / "arm_tactile_sliding.csv", slides)
    objects = parallel_map(handle, [(n, c) for n in LIBRARY for c in (True, False)], workers)
    write_csv(output / "arm_tactile_objects.csv", objects)
    moments = parallel_map(slow_moment, [0.0, 0.003, 0.006, 0.010, 0.014], workers)
    write_csv(output / "slow_moment.csv", moments)
    checks = evaluate(limits, carries, slides)
    write_csv(output / "arm_tactile_checks.csv", checks)
    write_summary(
        output / "arm_tactile_summary.json",
        {"checks": len(checks), "passed": all(c["passed"] for c in checks)},
    )
