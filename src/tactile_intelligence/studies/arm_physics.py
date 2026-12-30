"""Physics validation on the full arm, static and dynamic.

Every limit is found by bisection on the commanded force of C0 with an ideal drive, as
in Phase 01, and compared with a prediction that uses only the motion and the friction
model, never the simulator's contact forces.
"""

from __future__ import annotations

import csv
import dataclasses
import functools
import itertools
import math
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from tactile_intelligence.analysis.friction import (
    minimum_grip_force,
    object_load,
    off_centre_grip_force,
    slip_limited_grip_force,
)
from tactile_intelligence.analysis.partial_slip import BrushPatch
from tactile_intelligence.config import (
    ControllerConfig,
    DisturbanceConfig,
    ExperimentConfig,
    FingertipConfig,
    GripperConfig,
    IntegratorScheme,
    ManipulationConfig,
    MotionConfig,
    ObjectConfig,
    SequenceConfig,
    SolverConfig,
    TaskConfig,
)
from tactile_intelligence.experiments.batch import parallel_map
from tactile_intelligence.experiments.episode import run_episode
from tactile_intelligence.experiments.manipulation import CARRY, Stage, run_manipulation
from tactile_intelligence.experiments.metrics import SLIP_DISPLACEMENT_M, kept_in_place
from tactile_intelligence.experiments.sequence import Phase
from tactile_intelligence.experiments.trace import Trace
from tactile_intelligence.interfaces import FloatArray
from tactile_intelligence.simulation.library import LIBRARY
from tactile_intelligence.simulation.objects import mass_properties
from tactile_intelligence.simulation.taxels import taxel_stiffness
from tactile_intelligence.studies.output import Row, write_csv, write_summary
from tactile_intelligence.studies.physics import SIZES

GRAVITY = 9.81
FIRM_N = 40.0
BISECTIONS = 5
BRACKET = (0.75, 1.25)
SHORT_HOLD = MotionConfig("hold", 0.2)
# The lift of Phase 01, and one that ends in the middle of the workspace.
BENCH_LIFT = MotionConfig("lift", 0.6, (0.0, 0.0, 0.10))
CENTRE_LIFT = MotionConfig("lift", 1.0, (0.0, 0.10, 0.25))
GENTLE_LIFT = MotionConfig("lift", 1.8, (0.0, 0.10, 0.25))
GRIPPER = GripperConfig(max_opening_m=0.08, friction_loss_n=0.0)


def _config(
    obj: ObjectConfig,
    motions: tuple[MotionConfig, ...],
    force_n: float,
    *,
    offset: tuple[float, float] = (0.0, 0.0),
    solver: SolverConfig | None = None,
    controller: ControllerConfig | None = None,
    gripper: GripperConfig = GRIPPER,
    disturbances: tuple[DisturbanceConfig, ...] = (),
    integrator: IntegratorScheme = "euler_explicit",
    correct: bool = True,
    fingertip: FingertipConfig | None = None,
) -> ManipulationConfig:
    return ManipulationConfig(
        ExperimentConfig(
            solver=solver or SolverConfig(),
            object=obj,
            gripper=gripper,
            controller=controller or ControllerConfig(target_force_n=force_n),
            disturbances=disturbances,
            fingertip=fingertip,
        ),
        # Slow grips need 1.2 s to close, as in Phase 01.
        TaskConfig(
            grasp_offset_m=offset,
            motions=motions,
            grasp_s=1.2,
            start_at_grasp=True,
            release=False,
        ),
        integrator,
        correct,
    )


def _trace(config: ManipulationConfig) -> Trace:
    trace = run_manipulation(config).trace
    if trace is None:
        raise RuntimeError(f"the study's own motion was rejected: {config.task}")
    return trace


def _carry(trace: Trace) -> NDArray[np.bool_]:
    carry: NDArray[np.bool_] = np.isin(trace["phase"], CARRY)
    return carry


def _loads(trace: Trace, config: ManipulationConfig) -> FloatArray:
    """Predicted load on the pads over the carry, from the gripper's motion alone."""
    carry = _carry(trace)
    return object_load(
        config.episode.object.mass_kg,
        trace["robot/gripper_acceleration_m_s2"][carry],
        trace["robot/gripper_rotation"][carry].reshape(-1, 3, 3),
        config.episode.solver.gravity_m_s2,
    )


def _angular_acceleration(trace: Trace, timestep_s: float) -> FloatArray:
    """Angular acceleration of the gripper about its closing axis over the carry."""
    rotations = trace["robot/gripper_rotation"][_carry(trace)].reshape(-1, 3, 3)
    rates = np.gradient(rotations, timestep_s, axis=0)
    # R^T dR/dt is the cross-product matrix of the body rate; its (2, 1) entry is w_x.
    spin = np.einsum("nji,njk->nik", rotations, rates)[:, 2, 1]
    acceleration: FloatArray = np.gradient(spin, timestep_s)
    return acceleration


# --- Friction limits ---------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class LimitCase:
    study: str
    label: str
    obj: ObjectConfig
    motions: tuple[MotionConfig, ...]
    offset: tuple[float, float] = (0.0, 0.0)
    solver: SolverConfig = dataclasses.field(default_factory=SolverConfig)
    correct: bool = True
    fingertip: FingertipConfig | None = None


def patch_grip_force(
    tangential_n: float, lever_m: float, friction: float, brush: Callable[[], BrushPatch]
) -> float:
    """Smallest force per finger that carries an off-centre load on two compliant patches."""
    if tangential_n < 1e-9:
        return 0.0
    low = minimum_grip_force(tangential_n, friction)
    if lever_m < 1e-4:
        return low
    load, moment = np.array([0.0, tangential_n / 2]), tangential_n * lever_m / 2
    high = low
    while not brush().update(high, load, torsion_n_m=moment):
        low, high = high, 1.5 * high
    for _ in range(9):
        middle = 0.5 * (low + high)
        holds = brush().update(middle, load, torsion_n_m=moment)
        low, high = (low, middle) if holds else (middle, high)
    return high


def measure_limit(
    case: LimitCase, bracket: tuple[float, float] = BRACKET, bisections: int = BISECTIONS
) -> Row:
    """Bisect the force, as a multiple of the prediction, that keeps the object in place.

    The ratio is None if the bracket does not contain the limit.
    """

    def config(force: float) -> ManipulationConfig:
        return _config(
            case.obj,
            case.motions,
            force,
            offset=case.offset,
            solver=case.solver,
            correct=case.correct,
            fingertip=case.fingertip,
        )

    firm = config(FIRM_N)
    trace = _trace(firm)
    loads = _loads(trace, firm)
    tangential = np.linalg.norm(loads[:, 1:], axis=1)
    # Static moment of the load about the pads, plus the object's angular acceleration.
    arm = case.offset[0] - case.obj.centre_of_mass_shift_m[1]
    _, inertia = mass_properties(case.obj)
    spin_up = _angular_acceleration(trace, firm.episode.solver.timestep_s)
    moment = np.abs(arm * loads[:, 2]) + np.abs(inertia[0, 0] * spin_up)
    levers = moment / np.maximum(tangential, 1e-9)
    half = firm.episode.gripper.pad_half_size_m
    candidates = np.union1d(np.arange(0, tangential.size, 10), np.argmax(tangential))
    skin = case.fingertip
    if skin is None:
        forces = [
            off_centre_grip_force(
                float(tangential[i]),
                float(levers[i]),
                case.obj.friction,
                (half[1], half[2]),
                firm.episode.contact.torsional_friction_m,
            )
            for i in candidates
        ]
    else:
        normal, shear = taxel_stiffness(skin, (half[1], half[2]))
        brush = functools.partial(
            BrushPatch,
            skin.taxels,
            2 * half[1],
            skin.curvature_radius_m,
            normal,
            case.obj.friction,
            shear,
        )
        # The brush is slower than the closed form, and only the largest loads matter.
        severity = tangential[candidates] * (1 + levers[candidates] / 0.005)
        candidates = candidates[np.argsort(severity)[-12:]]
        forces = [
            patch_grip_force(float(tangential[i]), float(levers[i]), case.obj.friction, brush)
            for i in candidates
        ]
    worst = int(candidates[int(np.argmax(forces))])
    predicted = max(forces)

    # The same limit when 1 mm of slip has to accumulate. Only for loads through the pads'
    # centre: the block has no rotation.
    after_slip = None
    if levers[worst] < 1e-4:
        after_slip = (
            slip_limited_grip_force(
                loads[:, 1:],
                case.obj.mass_kg,
                case.obj.friction,
                case.solver.timestep_s,
                SLIP_DISPLACEMENT_M,
            )
            / predicted
        )

    def kept(ratio: float) -> bool:
        metrics = run_manipulation(config(ratio * predicted)).metrics
        return metrics is not None and kept_in_place(metrics)

    low, high = bracket
    bracketed = not kept(low) and kept(high)
    if bracketed:
        for _ in range(bisections):
            middle = 0.5 * (low + high)
            low, high = (low, middle) if kept(middle) else (middle, high)
    return {
        "study": case.study,
        "label": case.label,
        "shape": case.obj.shape,
        "mass_kg": case.obj.mass_kg,
        "friction": case.obj.friction,
        "timestep_ms": case.solver.timestep_s * 1e3,
        "bias_corrected": case.correct,
        "gravity_m_s2": case.solver.gravity_m_s2,
        "peak_tangential_load_n": float(tangential.max()),
        "peak_closing_load_n": float(np.abs(loads[:, 0]).max()),
        "lever_mm": float(levers[worst]) * 1e3,
        "critical_stage": Stage(int(trace["phase"][_carry(trace)][worst])).name.lower(),
        "centred_force_n": minimum_grip_force(float(tangential.max()), case.obj.friction),
        "predicted_force_n": predicted,
        "expected_ratio_for_1mm": after_slip,
        "measured_over_predicted": 0.5 * (low + high) if bracketed else None,
        "bracket_halfwidth": 0.5 * (high - low) if bracketed else None,
    }


def _part(mass: float = 0.3, friction: float = 0.5, **changes: Any) -> ObjectConfig:
    return ObjectConfig("cuboid", SIZES["cuboid"], mass, friction, **changes)


def _move(seconds: float, *shift: float, speed: Any = "minimum_jerk") -> MotionConfig:
    x, y, z = shift
    return MotionConfig("transport", seconds, (x, y, z), speed=speed)


def _turn(seconds: float, *degrees: float) -> MotionConfig:
    x, y, z = (math.radians(d) for d in degrees)
    return MotionConfig("rotate", seconds, rotation_rad=(x, y, z))


MOTIONS: dict[str, MotionConfig] = {
    "lift 0.10 m in 0.4 s": _move(0.4, 0.0, 0.0, 0.10),
    "along closing axis 0.24 m in 0.8 s": _move(0.8, 0.0, 0.24, 0.0),
    "along closing axis 0.24 m in 0.5 s": _move(0.5, 0.0, 0.24, 0.0),
    "along closing axis, trapezoidal": _move(0.6, 0.0, 0.24, 0.0, speed="trapezoidal"),
    "across 0.12 m in 0.6 s": _move(0.6, 0.12, 0.0, 0.0),
    "across 0.06 m in 0.4 s": _move(0.4, 0.06, 0.0, 0.0),
    "across, trapezoidal": _move(0.5, 0.08, 0.0, 0.0, speed="trapezoidal"),
    "pitch 45 deg in 0.8 s": _turn(0.8, 0, 45, 0),
    "roll 45 deg in 0.8 s": _turn(0.8, 45, 0, 0),
    "turn 50 deg in 0.8 s": _turn(0.8, 0, 0, 50),
}


def limit_cases() -> list[LimitCase]:
    cases = [
        LimitCase(
            "grid",
            f"{shape} {mass} kg {friction}",
            ObjectConfig(shape, size, mass, friction),
            (BENCH_LIFT, SHORT_HOLD),
        )
        for (shape, size), mass, friction in itertools.product(
            SIZES.items(), (0.1, 0.3, 0.8), (0.3, 0.5, 0.8)
        )
    ]
    # Under normal gravity the lift always carries the largest load, and at most a few
    # per cent of the pads' load comes from the arm's acceleration. Reduced gravity makes
    # the motion under test decisive.
    weak = SolverConfig(gravity_m_s2=1.0)
    cases += [
        LimitCase(
            "dynamic, 1 m/s^2 gravity",
            label,
            _part(0.8, 0.3),
            (GENTLE_LIFT, MOTIONS[label], SHORT_HOLD),
            solver=weak,
        )
        for label in MOTIONS
        if "deg" not in label
    ]
    cases += [
        LimitCase("dynamic", label, _part(0.5, 0.5), (GENTLE_LIFT, MOTIONS[label], SHORT_HOLD))
        for label in ("lift 0.10 m in 0.4 s", "across 0.12 m in 0.6 s", "roll 45 deg in 0.8 s")
    ]
    # A long bar resists being turned about the closing axis.
    bar = _part(0.5, 0.5, inertia_kg_m2=(0.012, 0.007, 0.007))
    cases += [
        LimitCase("rotational acceleration", label, bar, (GENTLE_LIFT, motion, SHORT_HOLD))
        for label, motion in (
            ("bar, pitch 45 deg in 0.8 s", _turn(0.8, 0, 45, 0)),
            ("bar, pitch 30 deg in 0.8 s", _turn(0.8, 0, 30, 0)),
        )
    ]
    cases += [
        LimitCase(
            "off-centre grasp",
            f"pads {y} mm beside the centre",
            _part(),
            (BENCH_LIFT, SHORT_HOLD),
            offset=(y / 1e3, 0.0),
        )
        for y in (3, 6, 10, 14)
    ]
    cases += [
        LimitCase(
            "off-centre grasp",
            f"pads {z} mm above the centre",
            _part(),
            (BENCH_LIFT, SHORT_HOLD),
            offset=(0.0, z / 1e3),
        )
        for z in (-15, 15)
    ]
    cases += [
        LimitCase(
            "asymmetric mass",
            f"centre of mass {y} mm off",
            _part(centre_of_mass_shift_m=(0.0, y / 1e3, 0.0)),
            (BENCH_LIFT, SHORT_HOLD),
        )
        for y in (6, 14)
    ]
    cases += [
        LimitCase(
            "timestep",
            f"{ms} ms",
            _part(0.5, 0.5),
            (BENCH_LIFT, SHORT_HOLD),
            offset=(0.006, 0.0),
            solver=SolverConfig(timestep_s=ms / 1e3),
        )
        for ms in (0.5, 1.0, 2.0)
    ]
    return cases


# --- Numerical motion of a firmly held object -----------------------------------------


@dataclasses.dataclass(frozen=True)
class DriftCase:
    label: str
    motion: MotionConfig
    integrator: IntegratorScheme = "euler_explicit"
    correct: bool = True
    timestep_s: float = 0.001


def measure_drift(case: DriftCase) -> Row:
    config = _config(
        _part(),
        (CENTRE_LIFT, case.motion, SHORT_HOLD),
        15.0,
        solver=SolverConfig(timestep_s=case.timestep_s),
        integrator=case.integrator,
        correct=case.correct,
    )
    result = run_manipulation(config)
    if result.trace is None or result.metrics is None:
        raise RuntimeError(result.detail)
    normal = result.trace["truth/pad_normal_n"][_carry(result.trace)].mean(axis=1)
    return {
        "motion": case.label,
        "integrator": case.integrator,
        "bias_corrected": case.correct,
        "timestep_ms": case.timestep_s * 1e3,
        "displacement_um": result.metrics.max_displacement_m * 1e6,
        "rotation_mrad": result.metrics.max_rotation_rad * 1e3,
        "max_utilisation": result.metrics.max_friction_utilisation,
        "normal_ripple_n": float(normal.std()),
    }


def drift_cases() -> list[DriftCase]:
    variants: list[tuple[IntegratorScheme, bool, float]] = [
        ("euler_explicit", True, 0.001),
        ("euler_explicit", False, 0.001),
    ]
    names = (
        "along closing axis 0.24 m in 0.8 s",
        "across 0.12 m in 0.6 s",
        "pitch 45 deg in 0.8 s",
        "roll 45 deg in 0.8 s",
        "turn 50 deg in 0.8 s",
    )
    cases = [DriftCase(n, MOTIONS[n], *v) for n in names for v in variants]
    reference = names[0]
    for scheme, correct, step in (
        ("euler", True, 0.001),
        ("implicitfast", True, 0.001),
        ("implicitfast", False, 0.001),
        ("euler_explicit", True, 0.0005),
        ("euler_explicit", True, 0.002),
        ("euler_explicit", False, 0.0005),
        ("euler_explicit", False, 0.002),
    ):
        integrator: Any = scheme
        cases.append(DriftCase(reference, MOTIONS[reference], integrator, correct, step))
    return cases


# --- Consistency of forces and sensors ------------------------------------------------


def measure_consistency(name: str) -> Row:
    """Newton-Euler residual on the object and load-cell error for one library object."""
    config = _config(
        LIBRARY[name],
        (
            CENTRE_LIFT,
            MotionConfig("transport", 0.7, (0.05, 0.15, 0.0), (0.4, 0.3, 0.5)),
            MotionConfig("hold", 0.4),
        ),
        30.0,
    )
    trace = _trace(config)
    free = _carry(trace) & (trace["truth/support_normal_n"] == 0)
    mass = config.episode.object.mass_kg
    forces = trace["truth/pad_force_n"][free]
    needed = mass * (trace["truth/object_acceleration_m_s2"][free] + [0.0, 0.0, GRAVITY])
    residual = np.linalg.norm(forces[:, :3] + forces[:, 3:] - needed, axis=1)
    observed = trace["obs/normal_n"][free]
    truth = trace["truth/pad_normal_n"][free]
    rotation = trace["robot/gripper_rotation"][free].reshape(-1, 3, 3)
    acceleration = trace["robot/gripper_acceleration_m_s2"][free]
    # Weight and inertia of the pad itself, along each pad's inward normal, relative to
    # the tare in the upright gripper.
    pad = config.episode.gripper.pad_mass_kg
    along = np.einsum("nij,ni->nj", rotation, acceleration + np.array([0, 0, GRAVITY]))[:, 0]
    predicted = pad * np.stack([along, -along], axis=1)
    centre, _ = mass_properties(config.episode.object)
    return {
        "object": name,
        # The recorded acceleration is that of the body's origin, so the balance is exact
        # only if the centre of mass is there.
        "force_residual_n": float(residual.max()) if np.linalg.norm(centre) < 1e-9 else None,
        "load_cell_error_n": float(np.abs(observed - truth).max()),
        "load_cell_error_after_pad_mass_n": float(np.abs(observed - truth - predicted).max()),
        "max_joint_torque_share": float(
            (np.abs(trace["robot/joint_torque"]) / [87, 87, 87, 87, 12, 12, 12]).max()
        ),
    }


# --- Normal force during slip ----------------------------------------------------------


def measure_slip_rise(case: tuple[str, float, float, float]) -> Row:
    """Normal force while an extra pull drags the object, on the bench and on the arm."""
    setup, force, pull, mass = case
    disturbance = DisturbanceConfig(0.1, 0.25, (0.0, 0.0, -pull), shape="step")
    obj = _part(mass)
    if setup == "bench":
        episode = ExperimentConfig(
            object=obj,
            gripper=dataclasses.replace(GRIPPER, max_opening_m=0.10),
            controller=ControllerConfig(target_force_n=force),
            sequence=SequenceConfig(hold_s=0.5),
            disturbances=(disturbance,),
        )
        trace = run_episode(episode).trace
        window = trace["phase"] == Phase.HOLD
    else:
        config = _config(
            obj,
            (BENCH_LIFT, MotionConfig("hold", 0.5)),
            force,
            disturbances=(disturbance,),
        )
        trace = _trace(config)
        window = trace["phase"] == Stage.HOLD
    index = np.flatnonzero(window)
    offset = trace["truth/object_in_gripper_m"][index, 2]
    normal = trace["truth/pad_normal_n"][index].mean(axis=1)
    speed = np.abs(np.gradient(offset, 0.001))
    # The object must slide and still cover the pad.
    sliding = (speed > 0.002) & (np.abs(offset - offset[0]) < 0.012)
    return {
        "setup": setup,
        "grip_force_n": force,
        "pull_n": pull,
        "mass_kg": mass,
        "sliding_steps": int(sliding.sum()),
        "peak_sliding_speed_m_s": float(speed[sliding].max()) if sliding.any() else 0.0,
        "normal_rise_mean": float(normal[sliding].mean() / force - 1) if sliding.any() else 0.0,
        "normal_rise_max": float(normal[sliding].max() / force - 1) if sliding.any() else 0.0,
        "normal_min_over_command": float(normal[sliding].min() / force) if sliding.any() else 1.0,
    }


# --- Drive saturation and long holds ----------------------------------------------------


def measure_saturation(case: tuple[str, float]) -> Row:
    """C1 asked for more force than a weak drive can deliver."""
    label, gain = case
    target = 58.0
    gripper = dataclasses.replace(GRIPPER, effort_gain=gain, friction_loss_n=0.3)
    config = _config(
        _part(0.5),
        (BENCH_LIFT, MotionConfig("hold", 0.5)),
        target,
        controller=ControllerConfig("c1_force", target),
        gripper=gripper,
    )
    result = run_manipulation(config)
    if result.trace is None or result.metrics is None:
        raise RuntimeError(result.detail)
    held = result.trace["phase"] == Stage.HOLD
    force = result.trace["truth/pad_normal_n"][held].mean(axis=1)
    return {
        "label": label,
        "target_n": target,
        "effort_gain": gain,
        "deliverable_n": 60.0 * gain,
        "final_force_n": float(force[-1]),
        "force_ripple_n": float(force.std()),
        "max_effort_n": float(result.trace["cmd/effort_n"].max()),
        "outcome": str(result.metrics.outcome),
    }


def run(output: Path, workers: int | None = None) -> None:
    limits = parallel_map(measure_limit, limit_cases(), workers)
    write_csv(output / "arm_friction_limit.csv", limits)
    drift = parallel_map(measure_drift, drift_cases(), workers)
    write_csv(output / "arm_drift.csv", drift)
    consistency = parallel_map(measure_consistency, list(LIBRARY), workers)
    write_csv(output / "arm_consistency.csv", consistency)
    slips = [
        (setup, force, pull, mass)
        for (force, pull, mass) in ((6.0, 3.5, 0.3), (6.0, 8.0, 0.3), (12.0, 10.0, 0.5))
        for setup in ("bench", "arm")
    ]
    rises = parallel_map(measure_slip_rise, slips, workers)
    write_csv(output / "slip_force_rise.csv", rises)
    saturation = parallel_map(
        measure_saturation, [("nominal drive", 1.0), ("weak drive", 0.8)], workers
    )
    write_csv(output / "drive_saturation.csv", saturation)

    def ratios(study: str) -> dict[str, Any]:
        rows = [r for r in limits if r["study"] == study]
        found = [r["measured_over_predicted"] for r in rows if r["measured_over_predicted"]]
        return {
            "cases": len(rows),
            "bracketed": len(found),
            "min": min(found, default=None),
            "max": max(found, default=None),
        }

    explained = [
        r["measured_over_predicted"] - r["expected_ratio_for_1mm"]
        for r in limits
        if r["measured_over_predicted"] and r["expected_ratio_for_1mm"]
    ]
    write_summary(
        output / "arm_physics_summary.json",
        {
            "measured_minus_expected_ratio": {"min": min(explained), "max": max(explained)},
            "bench_grid": _bench_grid(output.parent / "phase_01/friction_limit.csv"),
            "limits": {name: ratios(name) for name in dict.fromkeys(r["study"] for r in limits)},
            "drift_corrected_max_um": max(
                r["displacement_um"]
                for r in drift
                if r["bias_corrected"] and r["integrator"] == "euler_explicit"
            ),
            "drift_uncorrected_max_um": max(
                r["displacement_um"] for r in drift if not r["bias_corrected"]
            ),
            "max_force_residual_n": max(
                r["force_residual_n"] for r in consistency if r["force_residual_n"] is not None
            ),
        },
    )


def _bench_grid(path: Path) -> dict[str, float]:
    with path.open(newline="") as stream:
        rows = [r for r in csv.DictReader(stream) if r["label"] == "grid"]
    values = [float(r["measured_over_lift_limit"]) for r in rows]
    return {"cases": len(values), "min": min(values), "max": max(values)}
