"""Why the compliant fingertip failed the off-centre check of the arm (A2).

One factor at a time around the nominal failed case, on the bench and with a reference
that shares no code with MuJoCo; then the same grasps on the arm. ``split_requirement``
divides the missing grip force between its causes.
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

from tactile_intelligence.analysis.partial_slip import BrushPatch, winkler_contact
from tactile_intelligence.analysis.rotation import (
    HeldObject,
    LiftRecord,
    OffCentreLift,
    elastic_twist_stiffness,
    twist_at,
)
from tactile_intelligence.config import (
    ControllerConfig,
    ExperimentConfig,
    FingertipConfig,
    GripperConfig,
    ManipulationConfig,
    MotionConfig,
    ObjectConfig,
    SequenceConfig,
    SolverConfig,
)
from tactile_intelligence.environments.bench import GripperBench
from tactile_intelligence.experiments.batch import parallel_map
from tactile_intelligence.experiments.episode import run_episode
from tactile_intelligence.experiments.manipulation import run_manipulation
from tactile_intelligence.experiments.metrics import SLIP_DISPLACEMENT_M, SLIP_ROTATION_RAD
from tactile_intelligence.experiments.sequence import (
    Phase,
    minimum_jerk,
    peak_lift_acceleration,
)
from tactile_intelligence.experiments.trace import Trace
from tactile_intelligence.interfaces import FloatArray
from tactile_intelligence.simulation.objects import mass_properties
from tactile_intelligence.simulation.taxels import taxel_stiffness
from tactile_intelligence.studies.arm_physics import (
    BENCH_LIFT,
    GENTLE_LIFT,
    SHORT_HOLD,
    _angular_acceleration,
    _carry,
    _config,
    _loads,
    _part,
    _turn,
    patch_grip_force,
)
from tactile_intelligence.studies.output import Row, write_csv, write_summary
from tactile_intelligence.studies.rotation_rig import (
    TwistCase,
    brush_capacity,
    brush_history,
    follow_twist,
)

SKIN = FingertipConfig()
HALF_PAD = GripperConfig().pad_half_size_m[1:]
LIFT_M = 0.10
# The grip force at which the factors are compared: 1.2 times the old prediction.
NOMINAL_RATIO = 1.2


def scaled_skin(normal: float = 1.0, shear: float = 1.0, **changes: Any) -> FingertipConfig:
    """Other stiffnesses, with the added inertia in proportion, as Phase 03 requires."""
    return dataclasses.replace(
        SKIN,
        normal_stiffness_n_m3=normal * SKIN.normal_stiffness_n_m3,
        shear_stiffness_n_m3=shear * SKIN.shear_stiffness_n_m3,
        added_normal_inertia_kg=normal * SKIN.added_normal_inertia_kg,
        added_shear_inertia_kg=shear * SKIN.added_shear_inertia_kg,
        **changes,
    )


def brush_of(
    skin: FingertipConfig, friction: float, ball_radius_m: float | None = None
) -> BrushPatch:
    """The brush model of a fingertip on a flat face, or on a ball."""
    normal, shear = taxel_stiffness(skin, HALF_PAD)
    curvature = 1 / skin.curvature_radius_m + (1 / ball_radius_m if ball_radius_m else 0.0)
    return BrushPatch(skin.taxels, 2 * HALF_PAD[0], 1 / curvature, normal, friction, shear)


def taxel_damping(skin: FingertipConfig) -> float:
    """Damping (N s/m) of one taxel along the pad."""
    _, shear = taxel_stiffness(skin, HALF_PAD)
    mass = (skin.skin_mass_kg + skin.added_shear_inertia_kg) / skin.taxels**2
    return 2 * skin.damping_ratio * math.sqrt(shear * mass)


def turning(trace: Trace, name: str = "truth/object_rotation_in_gripper") -> FloatArray:
    """Angle (rad) about the closing axis at every step."""
    matrices = trace[name].reshape(-1, 3, 3)
    angle: FloatArray = np.arctan2(matrices[:, 2, 1], matrices[:, 1, 1])
    return angle


@dataclass(frozen=True)
class TurnCase:
    """One lift beside the centre of mass, on the bench."""

    factor: str = "nominal"
    level: str = ""
    lever_m: float = 0.006
    obj: ObjectConfig = dataclasses.field(default_factory=ObjectConfig)
    skin: FingertipConfig = SKIN
    # Newton. None: ``ratio`` times the static prediction for this very case.
    grip_n: float | None = None
    ratio: float = NOMINAL_RATIO
    lift_s: float = 0.6
    hold_s: float = 0.4
    solver: SolverConfig = dataclasses.field(default_factory=SolverConfig)
    # Changes of the compiled model that no configuration offers.
    taxel_torsion_m: float | None = None
    algorithm: str | None = None

    @property
    def held(self) -> ObjectConfig:
        return dataclasses.replace(self.obj, centre_of_mass_shift_m=(0.0, self.lever_m, 0.0))

    def brush(self) -> BrushPatch:
        ball = self.obj.size_m[0] / 2 if self.obj.shape == "sphere" else None
        return brush_of(self.skin, self.obj.friction, ball)

    def predicted_n(self) -> float:
        """What check A2 predicted: the patch just carries the peak load, seen as static."""
        peak = peak_lift_acceleration(SequenceConfig(lift_s=self.lift_s))
        load = self.obj.mass_kg * (self.solver.gravity_m_s2 + peak)
        return patch_grip_force(
            load,
            abs(self.lever_m),
            self.obj.friction,
            self.brush,
        )

    def force_n(self) -> float:
        return self.ratio * self.predicted_n() if self.grip_n is None else self.grip_n


def simulate(case: TurnCase) -> tuple[Trace, Any, int]:
    config = ExperimentConfig(
        solver=case.solver,
        object=case.held,
        gripper=GripperConfig(friction_loss_n=0.0),
        controller=ControllerConfig(target_force_n=case.force_n()),
        sequence=SequenceConfig(
            settle_s=0.05, grasp_s=0.7, lift_s=case.lift_s, hold_s=case.hold_s, release_s=0.02
        ),
        fingertip=case.skin,
    )
    bench = GripperBench(config)
    if case.taxel_torsion_m is not None:
        bench.model.pair_dim[:] = 4
        bench.model.pair_friction[:, 2] = case.taxel_torsion_m
    if case.algorithm is not None:
        bench.model.opt.solver = getattr(mujoco.mjtSolver, f"mjSOL_{case.algorithm}")
    result = run_episode(config, bench)
    return result.trace, result.metrics, int(sum(w.number for w in bench.data.warning))


def reference(case: TurnCase, timestep_s: float = 0.0005) -> LiftRecord:
    """The same lift by the independent dynamic reference."""
    obj = case.held
    _, inertia = mass_properties(obj)
    depth = obj.size_m[1] if obj.shape == "cuboid" else obj.size_m[0]
    height = {"cuboid": -1, "cylinder": -1}.get(obj.shape, 0)
    lift = OffCentreLift(
        HeldObject(
            obj.mass_kg,
            float(inertia[0, 0]),
            (case.lever_m, 0.0),
            half_depth_m=depth / 2,
            half_height_m=obj.size_m[height] / 2,
        ),
        case.brush(),
        case.force_n(),
        taxel_damping(case.skin),
        lambda t: LIFT_M * minimum_jerk(t / case.lift_s),
        timestep_s=timestep_s,
        gravity_m_s2=case.solver.gravity_m_s2,
    )
    return lift.run(case.lift_s + case.hold_s)


def slow_turn(case: TurnCase, grip_n: float | None = None, acceleration: float = 0.0) -> float:
    """Angle (rad) if the load arrived without any dynamics; infinite if it cannot be held."""
    brush = case.brush()
    grip = case.force_n() if grip_n is None else grip_n
    load = case.obj.mass_kg * (case.solver.gravity_m_s2 + acceleration) / 2
    for share in np.linspace(0, 1, 21).tolist():
        if not brush.update(
            grip, np.array([0.0, share * load]), torsion_n_m=share * load * case.lever_m
        ):
            return math.inf
    return abs(float(brush.shift[2]))


def measure(case: TurnCase) -> Row:
    trace, metrics, warnings = simulate(case)
    phase = trace["phase"]
    carry = np.flatnonzero((phase == Phase.LIFT) | (phase == Phase.HOLD))
    angle = turning(trace)[carry]
    angle = angle - angle[0]
    model = reference(case)
    grip = case.force_n()
    radius, _ = winkler_contact(
        grip, case.skin.curvature_radius_m, case.skin.normal_stiffness_n_m3
    )
    slow = slow_turn(case)
    largest = float(np.abs(angle).max())
    return {
        "factor": case.factor,
        "level": case.level,
        "grip_n": grip,
        "grip_over_static": grip / case.predicted_n(),
        "patch_radius_mm": radius * 1e3,
        "twist_stiffness_nm_rad": 2
        * elastic_twist_stiffness(radius, case.skin.shear_stiffness_n_m3),
        "largest_turn_mrad": largest * 1e3,
        "final_turn_mrad": float(np.abs(angle[-50:]).mean()) * 1e3,
        "other_axes_mrad": float(np.sqrt(max(0.0, metrics.max_rotation_rad**2 - largest**2)))
        * 1e3,
        "largest_shift_um": metrics.max_displacement_m * 1e6,
        "outcome": str(metrics.outcome),
        "reference_turn_mrad": model.largest_twist_rad * 1e3,
        "slow_turn_mrad": slow * 1e3,
        "reference_shift_um": model.largest_shift_m * 1e6,
        "simulated_over_reference": largest / model.largest_twist_rad
        # The reference knows flat faces and balls only.
        if model.largest_twist_rad > 1e-6 and case.obj.shape != "cylinder"
        else None,
        "warnings": warnings,
    }


def factor_cases() -> list[TurnCase]:
    """One factor at a time. The grip is that of the nominal case unless stated."""
    nominal = TurnCase()
    grip = nominal.force_n()
    base = dataclasses.replace(nominal, grip_n=grip)
    cases = [base]

    def add(factor: str, level: str, start: TurnCase = base, **changes: Any) -> None:
        cases.append(dataclasses.replace(start, factor=factor, level=level, **changes))

    for lever in (0.0, 3.0, 10.0, 14.0, 20.0):
        add("centre of mass beside the pads", f"{lever:g} mm", lever_m=lever / 1e3)
    for gravity in (2.0, 5.0, 8.0):
        add("moment of the weight", f"{gravity} m/s2", solver=SolverConfig(gravity_m_s2=gravity))
    _, inertia = mass_properties(base.obj)
    for scale in (0.25, 4.0, 16.0):
        x, y, z = (float(scale * v) for v in np.diag(inertia))
        add(
            "rotational inertia",
            f"x {scale:g}",
            obj=dataclasses.replace(base.obj, inertia_kg_m2=(x, y, z)),
        )
    for radius in (0.02, 0.08, 0.16):
        add(
            "patch geometry",
            f"tip radius {radius * 1e3:g} mm",
            skin=dataclasses.replace(SKIN, curvature_radius_m=radius),
        )
    x, y, z = (float(v) for v in np.diag(inertia))
    for shape, size in (("cylinder", (0.05, 0.08)), ("sphere", (0.05,))):
        add(
            "pressure distribution",
            shape,
            obj=ObjectConfig(
                shape,  # type: ignore[arg-type]
                size,
                inertia_kg_m2=(x, y, z),
            ),
        )
    for scale in (0.5, 2.0):
        add("normal stiffness", f"x {scale:g}", skin=scaled_skin(normal=scale))
    for scale in (1 / 3, 0.5, 2.0):
        add("shear stiffness", f"x {scale:.2g}", skin=scaled_skin(shear=scale))
    for ratio in (0.2, 0.35, 1.4):
        add(
            "damping of the skin",
            f"ratio {ratio:g}",
            skin=dataclasses.replace(SKIN, damping_ratio=ratio),
        )
    # What a 2.5 mm element could carry around its own centre: 2/3 of mu times its radius.
    add("torsional friction of a taxel", "0.42 mm", taxel_torsion_m=0.5 * 2 / 3 * 0.00125)
    for coupling in (0.25, 0.5):
        add(
            "taxel coupling",
            f"{coupling:g}",
            skin=dataclasses.replace(SKIN, coupling=coupling),
        )
    for count in (6, 12, 16):
        add(
            "taxel spacing",
            f"{20 / count:.3g} mm",
            skin=dataclasses.replace(SKIN, taxels=count),
        )
    for seconds in (0.3, 1.2, 2.4):
        add("lift acceleration", f"0.10 m in {seconds:g} s", lift_s=seconds)
    for step in (0.0005, 0.00025):
        add("timestep", f"{step * 1e3:g} ms", solver=SolverConfig(timestep_s=step))
    add("contact solver", "PGS", algorithm="PGS", solver=SolverConfig(iterations=400))
    add("contact solver", "CG", algorithm="CG")
    add("contact solver", "30 noslip iterations", solver=SolverConfig(noslip_iterations=30))
    add("contact solver", "impratio 1", solver=SolverConfig(impratio=1.0))
    add(
        "contact solver",
        "friction time constant 30 ms",
        skin=dataclasses.replace(SKIN, friction_time_constant_s=0.03),
    )
    for mass, friction in ((0.1, 0.5), (0.8, 0.5), (0.3, 0.3), (0.3, 0.8)):
        # Another load needs another grip: the same multiple of its own prediction.
        add(
            "mass and friction, same grip ratio",
            f"{mass} kg, {friction}",
            obj=ObjectConfig(mass_kg=mass, friction=friction),
            grip_n=None,
        )
    for ratio in (1.0, 1.1, 1.3, 1.5, 2.0):
        add("grip over static prediction", f"{ratio:g}", grip_n=None, ratio=ratio)
    return cases


# --- How much of the missing force belongs to which cause -----------------------------


def least_force(kept: Callable[[float], bool], start_n: float, steps: int = 7) -> float:
    """Smallest force (N) that satisfies ``kept``, to about 1 %."""
    low, high = 0.8 * start_n, 1.6 * start_n
    if kept(low):
        return float("nan")
    while not kept(high):
        low, high = high, 1.4 * high
        if high > 6 * start_n:
            return float("nan")
    for _ in range(steps):
        middle = (low + high) / 2
        low, high = (low, middle) if kept(middle) else (middle, high)
    return (low + high) / 2


def split_requirement(case: TurnCase) -> Row:
    """Grip force that keeps the object within 0.05 rad and 1 mm, by four predictions."""
    static = case.predicted_n()
    peak = peak_lift_acceleration(SequenceConfig(lift_s=case.lift_s))

    def held(grip: float, how: str) -> bool:
        trial = dataclasses.replace(case, grip_n=grip)
        if how == "slow":
            return slow_turn(trial, acceleration=peak) <= SLIP_ROTATION_RAD
        if how == "reference":
            record = reference(trial)
            return (
                record.largest_twist_rad <= SLIP_ROTATION_RAD
                and record.largest_shift_m <= SLIP_DISPLACEMENT_M
            )
        _, metrics, _ = simulate(trial)
        return bool(
            metrics.outcome == "held"
            and metrics.max_rotation_rad <= SLIP_ROTATION_RAD
            and metrics.max_displacement_m <= SLIP_DISPLACEMENT_M
        )

    found = {
        how: least_force(lambda grip, how=how: held(grip, how), static)  # type: ignore[misc]
        for how in ("slow", "reference", "bench")
    }
    return {
        "lever_mm": case.lever_m * 1e3,
        "mass_kg": case.obj.mass_kg,
        "friction": case.obj.friction,
        "lift_s": case.lift_s,
        "static_n": static,
        "slow_n": found["slow"],
        "reference_n": found["reference"],
        "bench_n": found["bench"],
        "bench_over_static": found["bench"] / static,
        "bench_over_reference": found["bench"] / found["reference"],
        "share_elastic": (found["slow"] - static) / (found["bench"] - static),
        "share_dynamic": (found["reference"] - found["slow"]) / (found["bench"] - static),
        "share_unexplained": (found["bench"] - found["reference"]) / (found["bench"] - static),
    }


def split_cases() -> list[TurnCase]:
    cases = [TurnCase(lever_m=lever / 1e3) for lever in (3, 6, 10, 14)]
    cases += [TurnCase(lift_s=seconds) for seconds in (0.3, 1.2, 2.4)]
    cases += [
        TurnCase(obj=ObjectConfig(mass_kg=mass, friction=friction))
        for mass, friction in ((0.1, 0.5), (0.8, 0.5), (0.3, 0.3), (0.3, 0.8))
    ]
    return cases


# --- The same grasps on the arm -------------------------------------------------------


@dataclass(frozen=True)
class ArmTurn:
    label: str
    obj: ObjectConfig = dataclasses.field(default_factory=_part)
    offset_m: tuple[float, float] = (0.0, 0.0)
    motions: tuple[MotionConfig, ...] = (BENCH_LIFT, SHORT_HOLD)
    skin: FingertipConfig | None = SKIN
    correct: bool = True
    solver: SolverConfig = dataclasses.field(default_factory=SolverConfig)
    grip_n: float = 10.0

    def config(self, grip_n: float | None = None) -> ManipulationConfig:
        return _config(
            self.obj,
            self.motions,
            self.grip_n if grip_n is None else grip_n,
            offset=self.offset_m,
            solver=self.solver,
            correct=self.correct,
            fingertip=self.skin,
        )

    @property
    def upright_lift(self) -> bool:
        return self.motions == (BENCH_LIFT, SHORT_HOLD)


def arm_reference(case: ArmTurn, grip_n: float, motion: Trace | None = None) -> LiftRecord:
    """The dynamic reference for a grasp on the arm.

    A straight lift starts on the table. For other motions the load is taken from the
    gripper's own motion in ``motion`` and grows over the first 50 ms; the lever's own
    centripetal force is left out.
    """
    skin = SKIN if case.skin is None else case.skin
    centre, inertia = mass_properties(case.obj)
    held = HeldObject(
        case.obj.mass_kg,
        float(inertia[0, 0]),
        (float(centre[1]), float(centre[2])),
        case.offset_m,
        half_depth_m=case.obj.size_m[1] / 2,
        half_height_m=case.obj.size_m[2] / 2,
    )
    patch, damping = brush_of(skin, case.obj.friction), taxel_damping(skin)
    if case.upright_lift:
        lift = OffCentreLift(
            held, patch, grip_n, damping, lambda t: LIFT_M * minimum_jerk(t / 0.6)
        )
        return lift.run(0.8)
    if motion is None:
        raise ValueError("this motion needs a trace of the gripper")
    config = case.config()
    step = case.solver.timestep_s
    loads, spin = _loads(motion, config), _angular_acceleration(motion, step)

    def wrench(time: float) -> tuple[float, float, float]:
        index = min(int(time / step), len(loads) - 1)
        grown = min(1.0, time / 0.05)
        _, y, z = loads[index].tolist()
        return -grown * y, -grown * z, -held.inertia_kg_m2 * float(spin[index])

    lift = OffCentreLift(held, patch, grip_n, damping, wrench=wrench, gravity_m_s2=0.0)
    return lift.run(len(loads) * step)


def arm_turn(case: ArmTurn) -> Row:
    result = run_manipulation(case.config())
    if result.trace is None or result.metrics is None:
        raise RuntimeError(result.detail)
    angle = turning(result.trace)[_carry(result.trace)]
    angle = angle - angle[0]
    row: dict[str, Any] = {
        "case": case.label,
        "pads": "rigid" if case.skin is None else "taxels",
        "bias_corrected": case.correct,
        "grip_n": case.grip_n,
        "largest_turn_mrad": float(np.abs(angle).max()) * 1e3,
        "final_turn_mrad": float(np.abs(angle[-50:]).mean()) * 1e3,
        "largest_shift_um": result.metrics.max_displacement_m * 1e6,
        "outcome": str(result.metrics.outcome),
        "reference_turn_mrad": None,
        "bench_turn_mrad": None,
    }
    if case.skin is not None:
        model = arm_reference(case, case.grip_n, result.trace)
        row["reference_turn_mrad"] = model.largest_twist_rad * 1e3
        if case.upright_lift and case.offset_m[1] == 0:
            centre, _ = mass_properties(case.obj)
            twin = TurnCase(
                lever_m=float(centre[1]) - case.offset_m[0],
                obj=dataclasses.replace(case.obj, centre_of_mass_shift_m=(0.0, 0.0, 0.0)),
                skin=case.skin,
                grip_n=case.grip_n,
                hold_s=0.2,
            )
            _, metrics, _ = simulate(twin)
            row["bench_turn_mrad"] = metrics.max_rotation_rad * 1e3
    return row


def arm_cases() -> list[ArmTurn]:
    cases = []
    for lever in (0.0, 3.0, 6.0, 10.0, 14.0):
        static = TurnCase(lever_m=lever / 1e3).predicted_n()
        for ratio in (1.2, 1.5):
            cases.append(
                ArmTurn(
                    f"pads {lever:g} mm beside, {ratio} x static",
                    offset_m=(lever / 1e3, 0.0),
                    grip_n=ratio * static,
                )
            )
    six = TurnCase().force_n()
    beside = {"offset_m": (0.006, 0.0), "grip_n": six}
    cases += [
        ArmTurn(
            "centre of mass 6 mm off",
            _part(centre_of_mass_shift_m=(0.0, 0.006, 0.0)),
            grip_n=six,
        ),
        ArmTurn("pads 6 mm beside, correction off", correct=False, **beside),  # type: ignore[arg-type]
        ArmTurn(
            "pads 6 mm beside, 0.5 ms",
            solver=SolverConfig(timestep_s=0.0005),
            **beside,  # type: ignore[arg-type]
        ),
        ArmTurn("pads 6 mm beside", skin=None, **beside),  # type: ignore[arg-type]
    ]
    # Orientation: the same grasp turned about the closing axis changes the lever.
    bar = _part(0.5, 0.5, inertia_kg_m2=(0.012, 0.007, 0.007))
    pitched = (GENTLE_LIFT, _turn(0.8, 0, 45, 0), SHORT_HOLD)
    rolled = (GENTLE_LIFT, _turn(0.8, 45, 0, 0), SHORT_HOLD)
    for label, obj, offset, motions in (
        ("pads 10 mm above, pitch 45 deg", _part(), (0.0, 0.010), pitched),
        ("pads 10 mm below, pitch 45 deg", _part(), (0.0, -0.010), pitched),
        ("pads 6 mm beside, roll 45 deg", _part(), (0.006, 0.0), rolled),
        ("bar, pitch 45 deg", bar, (0.0, 0.0), pitched),
    ):
        for correct in (True, False):
            cases.append(
                ArmTurn(label, obj, offset, motions, correct=correct, grip_n=1.2 * 19.15)
                if label.startswith("bar")
                else ArmTurn(label, obj, offset, motions, correct=correct, grip_n=10.0)
            )
    return cases


# --- Curves for the figures ------------------------------------------------------------


def timeline(case: TurnCase) -> list[Row]:
    """Angle and contact moment over time: simulated, by the reference, and with rigid pads."""
    trace, _, _ = simulate(case)
    rigid = run_episode(
        ExperimentConfig(
            object=case.held,
            gripper=GripperConfig(friction_loss_n=0.0),
            controller=ControllerConfig(target_force_n=case.force_n()),
            sequence=SequenceConfig(
                settle_s=0.05, grasp_s=0.7, lift_s=case.lift_s, hold_s=case.hold_s, release_s=0.02
            ),
        )
    ).trace
    model = reference(case)
    first = int(np.flatnonzero(trace["phase"] == Phase.LIFT)[0])
    angle, stiff = turning(trace), turning(rigid)
    step = 1e-3
    rows: list[Row] = []
    for index in range(0, round((case.lift_s + case.hold_s) / step), 4):
        other = min(2 * index, len(model.twist_rad) - 1)
        rows.append(
            {
                "level": case.level,
                "time_s": index * step,
                "turn_mrad": 1e3 * float(angle[first + index] - angle[first]),
                "reference_mrad": 1e3 * float(model.twist_rad[other]),
                "rigid_pads_mrad": 1e3 * float(stiff[first + index] - stiff[first]),
                "reference_moment_mnm": 2e3 * float(model.moment_n_m[other]),
                "static_moment_mnm": 1e3 * case.obj.mass_kg * 9.81 * case.lever_m,
                "slow_turn_mrad": 1e3 * slow_turn(case),
            }
        )
    return rows


def twist_curve(task: tuple[str, FingertipConfig]) -> list[Row]:
    """Moment against angle of one patch: closed form, brush model and rig, at 10 N."""
    name, skin = task
    case = TwistCase(skin, probe_inertia_kg_m2=2e-5)
    top = 1.05 * brush_capacity(case)
    ramp_s = 2.0
    found = follow_twist(
        case, lambda t: (case.normal_n, 0.0, top * min(1.0, t / ramp_s)), ramp_s, 0.02
    )
    brush, _ = brush_history(case, found["applied_n_m"])
    rows: list[Row] = []
    for time, moment, angle, model in zip(
        found["time_s"], found["applied_n_m"], found["twist_rad"], brush, strict=True
    ):
        if time < 0:
            continue
        closed = twist_at(
            float(moment),
            case.normal_n,
            case.friction,
            skin.curvature_radius_m,
            skin.normal_stiffness_n_m3,
            skin.shear_stiffness_n_m3,
        )
        rows.append(
            {
                "fingertip": name,
                "moment_mnm": 1e3 * float(moment),
                "rig_mrad": 1e3 * float(angle),
                "brush_mrad": 1e3 * float(model),
                "closed_form_mrad": 1e3 * closed,
            }
        )
    return rows


def run(output: Path, workers: int | None = None) -> None:
    factors = parallel_map(measure, factor_cases(), workers)
    write_csv(output / "offcentre_factors.csv", factors)
    split = parallel_map(split_requirement, split_cases(), workers)
    write_csv(output / "offcentre_split.csv", split)
    arm = parallel_map(arm_turn, arm_cases(), workers)
    write_csv(output / "offcentre_arm.csv", arm)
    shown = [
        TurnCase(level="centred, 1.2 x", lever_m=0.0, grip_n=TurnCase().force_n()),
        TurnCase(level="6 mm beside, 1.0 x", ratio=1.0),
        TurnCase(level="6 mm beside, 1.2 x"),
        TurnCase(level="6 mm beside, 1.5 x", ratio=1.5),
    ]
    lines = parallel_map(timeline, shown, workers)
    write_csv(output / "offcentre_timelines.csv", [r for rows in lines for r in rows])
    skins = [
        ("tip radius 40 mm", SKIN),
        ("tip radius 80 mm", dataclasses.replace(SKIN, curvature_radius_m=0.08)),
        ("tip radius 160 mm", dataclasses.replace(SKIN, curvature_radius_m=0.16)),
    ]
    curves = parallel_map(twist_curve, skins, workers)
    write_csv(output / "twist_curves.csv", [r for rows in curves for r in rows])
    agreement = [
        r["simulated_over_reference"]
        for r in factors
        if r["simulated_over_reference"]
        and r["reference_turn_mrad"] < 250
        and r["outcome"] in ("held", "slipped")
    ]
    write_summary(
        output / "offcentre_summary.json",
        {
            "cases": len(factors) + len(split) + len(arm),
            "simulated_over_reference_median": float(np.median(agreement)),
            "simulated_over_reference_range": [min(agreement), max(agreement)],
            "warnings": sum(r["warnings"] for r in factors),
        },
    )
