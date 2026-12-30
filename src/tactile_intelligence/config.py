"""Immutable, validated experiment configuration.

Units are SI throughout: metres, kilograms, seconds, newtons, radians. Grip force
always means the normal force *per finger*, not the sum over both fingers.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import tomllib
import types
import typing
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

ObjectShape = Literal["cuboid", "cylinder", "sphere", "compound"]
PartShape = Literal["cuboid", "cylinder", "sphere"]
DisturbanceShape = Literal["step", "half_sine", "ramp"]
ControllerKind = Literal["c0_fixed", "c1_force"]
MotionStage = Literal["lift", "hold", "transport", "rotate", "place"]
SpeedProfile = Literal["minimum_jerk", "trapezoidal"]
IntegratorScheme = Literal["euler_explicit", "euler", "implicitfast"]
FrictionCone = Literal["elliptic", "pyramidal"]

Vector3 = tuple[float, float, float]


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _require_positive(owner: object, *names: str) -> None:
    for name in names:
        value = getattr(owner, name)
        _require(math.isfinite(value) and value > 0, f"{name} must be positive, got {value}")


def _require_non_negative(owner: object, *names: str) -> None:
    for name in names:
        value = getattr(owner, name)
        _require(math.isfinite(value) and value >= 0, f"{name} must be >= 0, got {value}")


@dataclass(frozen=True)
class SolverConfig:
    """MuJoCo solver settings; see docs/physics_assumptions.md for the evidence."""

    timestep_s: float = 0.001
    cone: FrictionCone = "elliptic"
    impratio: float = 10.0
    noslip_iterations: int = 10
    iterations: int = 100
    gravity_m_s2: float = 9.81

    def __post_init__(self) -> None:
        _require_positive(self, "timestep_s", "impratio", "iterations")
        _require_non_negative(self, "noslip_iterations", "gravity_m_s2")
        _require(self.timestep_s <= 0.005, "timestep_s must be at most 0.005")


@dataclass(frozen=True)
class ContactConfig:
    """Pad-object contact compliance (MuJoCo ``solref`` and ``solimp``).

    The impedance rises from min to max over ``impedance_width_m`` of compression,
    so the pad stiffens as it is squeezed: 1.4 to 2.8 mm between 3 and 40 N. That is
    the right order for a soft fingertip but is not calibrated to a material.

    A stiffer pad is not a safer choice. MuJoCo couples sliding to separation, so a
    pad compressed by less than about ``2 * friction * speed * time_constant_s``
    chatters while the object slides.
    """

    time_constant_s: float = 0.01
    damping_ratio: float = 1.0
    impedance_min: float = 0.2
    impedance_max: float = 0.95
    impedance_width_m: float = 0.003
    torsional_friction_m: float = 0.005
    rolling_friction_m: float = 0.0001

    def __post_init__(self) -> None:
        _require_positive(self, "time_constant_s", "damping_ratio", "impedance_width_m")
        _require_non_negative(self, "torsional_friction_m", "rolling_friction_m")
        _require(
            0 < self.impedance_min <= self.impedance_max < 1,
            "impedances must satisfy 0 < impedance_min <= impedance_max < 1",
        )


@dataclass(frozen=True)
class FingertipConfig:
    """Compliant fingertip: a square array of taxels, each on three springs.

    Stiffness and inertia are given per area or per fingertip, so that changing
    ``taxels`` samples the same skin more finely. The taxels' tips lie on a sphere of
    ``curvature_radius_m``. ``added_*_inertia_kg`` resists only motion relative to the
    pad: it has no weight and exists for numerical stability.
    ``coupling`` joins neighbouring taxels with springs of this share of their own
    stiffness; zero leaves them independent. The values are assumptions, see
    docs/taxel_array_design.md.
    """

    taxels: int = 8
    curvature_radius_m: float = 0.04
    normal_stiffness_n_m3: float = 1.6e8
    shear_stiffness_n_m3: float = 1.6e8
    skin_mass_kg: float = 0.002
    added_normal_inertia_kg: float = 0.32
    added_shear_inertia_kg: float = 0.32
    damping_ratio: float = 0.7
    coupling: float = 0.0
    tip_radius_m: float = 0.0012
    # Part of the skin's normal compliance that lies in the contact. The springs supply the
    # rest, so that both in series have ``normal_stiffness_n_m3``.
    contact_share: float = 0.7
    contact_time_constant_s: float = 0.003
    # Regularisation of friction. Long: a sliding contact then hardly pushes the pads apart.
    friction_time_constant_s: float = 0.06

    def __post_init__(self) -> None:
        _require_positive(
            self,
            "taxels",
            "curvature_radius_m",
            "normal_stiffness_n_m3",
            "shear_stiffness_n_m3",
            "skin_mass_kg",
            "damping_ratio",
            "tip_radius_m",
            "contact_time_constant_s",
            "contact_share",
            "friction_time_constant_s",
        )
        _require_non_negative(
            self, "added_normal_inertia_kg", "added_shear_inertia_kg", "coupling"
        )
        _require(self.taxels >= 2, "a fingertip needs at least 2 x 2 taxels")
        _require(self.contact_share < 1, "contact_share must lie within (0, 1)")
        # At 1.0 the solver returned contacts that pull. Up to 0.5 none was seen.
        _require(self.coupling <= 0.5, "coupling above 0.5 gives invalid contact forces")


@dataclass(frozen=True)
class SensorErrorConfig:
    """Imperfections of a tactile sensor. The defaults are ideal.

    Forces are per element and axis. Standard deviations describe how elements differ;
    see docs/sensor_noise_model.md.
    """

    seed: int = 0
    period_s: float = 0.0  # 0 samples every physics step
    delay_s: float = 0.0
    gain_error: float = 0.0  # standard deviation of the relative gain
    crosstalk: float = 0.0  # share of the normal force that appears in each shear axis
    hysteresis_n: float = 0.0  # half width of the loop at large amplitude
    bias_n: float = 0.0  # standard deviation
    drift_n_s: float = 0.0  # standard deviation of the rate
    noise_n: float = 0.0  # standard deviation per sample
    saturation_normal_n: float = 1e6
    saturation_shear_n: float = 1e6
    resolution_n: float = 0.0
    dropout: float = 0.0  # probability per element and sample

    def __post_init__(self) -> None:
        _require_non_negative(
            self, "seed", "period_s", "delay_s", "gain_error", "crosstalk", "hysteresis_n"
        )
        _require_non_negative(self, "bias_n", "drift_n_s", "noise_n", "resolution_n", "dropout")
        _require_positive(self, "saturation_normal_n", "saturation_shear_n")
        _require(self.dropout < 1, "dropout must be below 1")


@dataclass(frozen=True)
class TactileConfig:
    """What the controller's tactile frames come from."""

    source: Literal["load_cell", "brush_model", "taxel_array"] = "taxel_array"
    errors: SensorErrorConfig = field(default_factory=SensorErrorConfig)
    # Brush model only: a guess, because no sensor here measures friction.
    assumed_friction: float = 0.5

    def __post_init__(self) -> None:
        _require_positive(self, "assumed_friction")


@dataclass(frozen=True)
class PartConfig:
    """One rigid primitive of a compound object, posed in the object frame.

    ``size_m`` follows ``ObjectConfig``. ``axis`` is the direction of a cylinder's
    height. ``mass_fraction`` is the part's share of the object's mass.
    """

    shape: PartShape
    size_m: tuple[float, ...]
    position_m: Vector3
    mass_fraction: float
    axis: Literal["x", "y", "z"] = "z"

    def __post_init__(self) -> None:
        expected = {"cuboid": 3, "cylinder": 2, "sphere": 1}[self.shape]
        _require(
            len(self.size_m) == expected, f"{self.shape} needs {expected} dimensions in size_m"
        )
        _require(
            all(math.isfinite(s) and s > 0 for s in self.size_m), "size_m must all be positive"
        )
        _require_non_negative(self, "mass_fraction")
        _require(self.axis == "z" or self.shape == "cylinder", "only cylinders take an axis")


@dataclass(frozen=True)
class ObjectConfig:
    """A rigid test object.

    ``size_m`` is (width along the closing axis, depth, height) for a cuboid,
    (diameter, height) for an upright cylinder and (diameter,) for a sphere.
    ``friction`` is the pad-object sliding coefficient; the object's value takes
    priority, so it is exactly the coefficient the contact uses.
    ``inertia_kg_m2`` overrides the uniform-density principal moments.

    A compound object is a rigid union of ``parts``; its ``size_m`` is the bounding
    box (closing axis, depth, height) centred on the object frame. The gripper closes
    on the frame's origin unless the task asks for an offset.
    ``centre_of_mass_shift_m`` moves the centre of mass, as ballast would, and
    leaves the moments about it unchanged.
    """

    shape: ObjectShape = "cuboid"
    size_m: tuple[float, ...] = (0.05, 0.05, 0.08)
    mass_kg: float = 0.3
    friction: float = 0.5
    inertia_kg_m2: Vector3 | None = None
    parts: tuple[PartConfig, ...] = ()
    centre_of_mass_shift_m: Vector3 = (0.0, 0.0, 0.0)

    def __post_init__(self) -> None:
        expected = {"cuboid": 3, "cylinder": 2, "sphere": 1, "compound": 3}[self.shape]
        _require(
            len(self.size_m) == expected, f"{self.shape} needs {expected} dimensions in size_m"
        )
        _require(
            all(math.isfinite(s) and s > 0 for s in self.size_m), "size_m must all be positive"
        )
        _require_positive(self, "mass_kg", "friction")
        _require(
            bool(self.parts) == (self.shape == "compound"),
            "a compound object needs parts, and only a compound object has them",
        )
        if self.parts:
            total = sum(part.mass_fraction for part in self.parts)
            _require(abs(total - 1) < 1e-9, f"mass fractions must sum to 1, got {total}")
        if self.inertia_kg_m2 is not None:
            a, b, c = sorted(self.inertia_kg_m2)
            _require(a > 0, "inertia_kg_m2 must be positive")
            _require(a + b >= c, "inertia_kg_m2 violates the triangle inequality")

    @property
    def grasp_width_m(self) -> float:
        return self.size_m[0]

    @property
    def height_m(self) -> float:
        return self.size_m[-1]


@dataclass(frozen=True)
class GripperConfig:
    """Parallel-jaw gripper on a vertical carriage.

    ``effort_gain`` scales the commanded effort into applied effort. It and
    ``friction_loss_n`` are the actuator errors that an open-loop force command
    cannot see and a closed force loop can correct.
    """

    max_force_n: float = 60.0
    max_opening_m: float = 0.10
    finger_mass_kg: float = 0.15
    pad_mass_kg: float = 0.02
    # Gap between each pad and the object before closing (a pre-shaped approach).
    approach_clearance_m: float = 0.005
    pad_half_size_m: Vector3 = (0.004, 0.01, 0.01)
    finger_damping_n_s_m: float = 80.0
    friction_loss_n: float = 0.3
    effort_gain: float = 1.0
    carriage_mass_kg: float = 1.0
    carriage_stiffness_n_m: float = 50000.0

    def __post_init__(self) -> None:
        _require_positive(
            self,
            "max_force_n",
            "max_opening_m",
            "finger_mass_kg",
            "pad_mass_kg",
            "approach_clearance_m",
            "finger_damping_n_s_m",
            "effort_gain",
            "carriage_mass_kg",
            "carriage_stiffness_n_m",
        )
        _require_non_negative(self, "friction_loss_n")
        _require(all(s > 0 for s in self.pad_half_size_m), "pad_half_size_m must be positive")


@dataclass(frozen=True)
class SequenceConfig:
    """Fixed-duration grasp, lift, hold and release schedule."""

    settle_s: float = 0.1
    grasp_s: float = 0.7
    lift_s: float = 0.6
    hold_s: float = 1.0
    release_s: float = 0.4
    lift_height_m: float = 0.10

    def __post_init__(self) -> None:
        _require_positive(self, "settle_s", "grasp_s", "lift_s", "hold_s", "release_s")
        _require_positive(self, "lift_height_m")

    @property
    def duration_s(self) -> float:
        return self.settle_s + self.grasp_s + self.lift_s + self.hold_s + self.release_s


@dataclass(frozen=True)
class DisturbanceConfig:
    """External wrench on the object's centre of mass, in world axes.

    ``start_s`` is measured from the beginning of the hold phase.
    """

    start_s: float = 0.2
    duration_s: float = 0.2
    force_n: Vector3 = (0.0, 0.0, 0.0)
    torque_n_m: Vector3 = (0.0, 0.0, 0.0)
    shape: DisturbanceShape = "step"

    def __post_init__(self) -> None:
        _require_non_negative(self, "start_s")
        _require_positive(self, "duration_s")


@dataclass(frozen=True)
class ControllerConfig:
    """Baseline controller choice and parameters; forces are per finger."""

    kind: ControllerKind = "c0_fixed"
    target_force_n: float = 10.0
    period_s: float = 0.002
    # C1 only. Gains selected by studies/tuning.py on the tuning split.
    kp: float = 0.2
    ki_per_s: float = 20.0
    approach_effort_n: float = 4.0
    contact_threshold_n: float = 0.5
    force_rate_n_s: float = 200.0
    setpoint_taper_s: float = 0.045

    def __post_init__(self) -> None:
        _require_positive(
            self, "target_force_n", "period_s", "approach_effort_n", "contact_threshold_n"
        )
        _require_positive(self, "force_rate_n_s", "setpoint_taper_s")
        _require_non_negative(self, "kp", "ki_per_s")


@dataclass(frozen=True)
class ExperimentConfig:
    """Everything that determines one episode."""

    name: str = "default"
    solver: SolverConfig = field(default_factory=SolverConfig)
    contact: ContactConfig = field(default_factory=ContactConfig)
    object: ObjectConfig = field(default_factory=ObjectConfig)
    gripper: GripperConfig = field(default_factory=GripperConfig)
    sequence: SequenceConfig = field(default_factory=SequenceConfig)
    controller: ControllerConfig = field(default_factory=ControllerConfig)
    disturbances: tuple[DisturbanceConfig, ...] = ()
    # None keeps the validated rigid pads.
    fingertip: FingertipConfig | None = None
    # None gives ideal taxel readings with a compliant fingertip and none without.
    tactile: TactileConfig | None = None

    def __post_init__(self) -> None:
        dt = self.solver.timestep_s
        _require(
            self.tactile is None
            or self.tactile.source != "taxel_array"
            or self.fingertip is not None,
            "a taxel array needs a compliant fingertip",
        )
        _require(
            self.fingertip is None or self.fingertip.contact_time_constant_s >= 2 * dt - 1e-12,
            "fingertip contact_time_constant_s must be at least twice the timestep",
        )
        _require(
            self.fingertip is None or self.solver.cone == "elliptic",
            "a compliant fingertip needs the elliptic cone",
        )
        _require(
            self.contact.time_constant_s >= 2 * dt - 1e-12,
            "contact time_constant_s must be at least twice the timestep",
        )
        ratio = self.controller.period_s / dt
        _require(
            ratio >= 1 - 1e-9 and abs(ratio - round(ratio)) < 1e-6,
            "controller period_s must be a whole multiple of the timestep",
        )
        _require(
            self.object.grasp_width_m + 2 * self.gripper.approach_clearance_m
            <= self.gripper.max_opening_m + 1e-12,
            "object is too wide for the gripper opening",
        )
        _require(
            self.object.height_m / 2 >= self.gripper.pad_half_size_m[2] + 0.002,
            "object is too low: the pads would touch the support",
        )
        _require(
            self.controller.target_force_n <= self.gripper.max_force_n,
            "target_force_n exceeds the gripper's max_force_n",
        )

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    @property
    def digest(self) -> str:
        """SHA-256 of the canonical configuration, excluding its name.

        Fields added after Phase 01 count only when they are used, so the digests of
        existing configurations do not change.
        """
        content = self.to_dict()
        del content["name"]
        if not self.object.parts:
            del content["object"]["parts"]
        if self.object.centre_of_mass_shift_m == (0.0, 0.0, 0.0):
            del content["object"]["centre_of_mass_shift_m"]
        for unused in ("fingertip", "tactile"):
            if content[unused] is None:
                del content[unused]
        canonical = json.dumps(content, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode()).hexdigest()


@dataclass(frozen=True)
class MotionConfig:
    """One straight-line motion of the gripper while it holds the object.

    ``translation_m`` and ``rotation_rad`` (axis times angle) are in world axes and
    relative to where the previous motion ended. A hold has neither.
    """

    stage: MotionStage
    duration_s: float
    translation_m: Vector3 = (0.0, 0.0, 0.0)
    rotation_rad: Vector3 = (0.0, 0.0, 0.0)
    speed: SpeedProfile = "minimum_jerk"

    def __post_init__(self) -> None:
        _require_positive(self, "duration_s")
        moves = any((*self.translation_m, *self.rotation_rad))
        _require(moves != (self.stage == "hold"), "only a hold, and every hold, stands still")


@dataclass(frozen=True)
class RigConfig:
    """Push by the disturbance rig, timed from the start of the first hold.

    The rod first has to cross the gap to the object, which takes about 0.3 s.
    """

    force_n: float
    start_s: float = 0.2
    duration_s: float = 0.8

    def __post_init__(self) -> None:
        _require_positive(self, "force_n", "duration_s")
        _require_non_negative(self, "start_s")
        _require(self.force_n <= 40, "the rig delivers at most 40 N")


@dataclass(frozen=True)
class TaskConfig:
    """What the arm does with the object.

    ``pick_xy_m`` and ``pick_yaw_rad`` place the object on the presentation tray; the
    gripper takes the same yaw. ``grasp_offset_m`` moves the pads away from the object's
    origin along the gripper's y and z axes. With ``start_at_grasp`` the arm begins with
    open fingers around the object, which leaves out the approach. ``release`` ends the
    task by opening the gripper and returning home.
    """

    pick_xy_m: tuple[float, float] = (0.5, -0.22)
    pick_yaw_rad: float = 0.0
    grasp_offset_m: tuple[float, float] = (0.0, 0.0)
    motions: tuple[MotionConfig, ...] = (MotionConfig("lift", 0.6, (0.0, 0.0, 0.10)),)
    grasp_s: float = 0.7
    approach_height_m: float = 0.12
    approach_s: float = 0.8
    start_at_grasp: bool = False
    release: bool = True
    max_attempts: int = 2
    rig: RigConfig | None = None

    def __post_init__(self) -> None:
        _require_positive(self, "grasp_s", "approach_height_m", "approach_s", "max_attempts")
        _require(
            bool(self.motions) and self.motions[0].stage == "lift", "a task begins with a lift"
        )
        _require(
            self.rig is None or any(m.stage == "hold" for m in self.motions),
            "the rig pushes during a hold",
        )


@dataclass(frozen=True)
class ManipulationConfig:
    """Everything that determines one episode in the Panda cell.

    ``episode.sequence`` belongs to the bench and is not used here.
    """

    episode: ExperimentConfig = field(
        default_factory=lambda: ExperimentConfig(gripper=GripperConfig(max_opening_m=0.08))
    )
    task: TaskConfig = field(default_factory=TaskConfig)
    integrator: IntegratorScheme = "euler_explicit"
    # See simulation/contact_bias.py. Off only to measure the artefact it removes.
    correct_contact_bias: bool = True

    def __post_init__(self) -> None:
        _require(
            self.episode.gripper.max_opening_m <= 0.08 + 1e-12, "the Franka hand opens to 80 mm"
        )

    @property
    def digest(self) -> str:
        """SHA-256 of everything that affects the result."""
        content = {
            "episode": self.episode.digest,
            "task": dataclasses.asdict(self.task),
            "integrator": self.integrator,
            "correct_contact_bias": self.correct_contact_bias,
        }
        canonical = json.dumps(content, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode()).hexdigest()


def _convert(annotation: Any, value: Any, path: str) -> Any:
    if dataclasses.is_dataclass(annotation):
        if not isinstance(value, dict):
            raise ValueError(f"{path} must be a table")
        return _build(typing.cast(type, annotation), value, path)
    origin, args = typing.get_origin(annotation), typing.get_args(annotation)
    if origin is Literal:
        if value not in args:
            raise ValueError(f"{path} must be one of {args}, got {value!r}")
        return value
    if origin is types.UnionType:
        if value is None:
            return None
        return _convert(next(a for a in args if a is not type(None)), value, path)
    if origin is tuple:
        if not isinstance(value, list | tuple):
            raise ValueError(f"{path} must be an array")
        variadic = args[-1] is Ellipsis
        if not variadic and len(value) != len(args):
            raise ValueError(f"{path} must have {len(args)} elements")
        items = [args[0]] * len(value) if variadic else list(args)
        return tuple(
            _convert(a, v, f"{path}[{i}]")
            for i, (a, v) in enumerate(zip(items, value, strict=True))
        )
    if annotation is float and isinstance(value, int) and not isinstance(value, bool):
        return float(value)
    if not isinstance(value, annotation) or (isinstance(value, bool) and annotation is not bool):
        raise ValueError(f"{path} must be {annotation.__name__}, got {value!r}")
    return value


def _build[T](cls: type[T], values: dict[str, Any], path: str) -> T:
    hints = typing.get_type_hints(cls)
    unknown = values.keys() - hints.keys()
    if unknown:
        raise ValueError(f"unknown keys in {path}: {sorted(unknown)}")
    return cls(**{k: _convert(hints[k], v, f"{path}.{k}") for k, v in values.items()})


def config_from_dict(values: dict[str, Any]) -> ExperimentConfig:
    """Build a configuration, rejecting unknown keys and wrong types."""
    return _build(ExperimentConfig, values, "config")


def load_config(path: Path) -> ExperimentConfig:
    """Load a TOML experiment configuration."""
    with path.open("rb") as stream:
        return config_from_dict(tomllib.load(stream))


def load_manipulation(path: Path) -> ManipulationConfig:
    """Load a TOML configuration for the Panda cell."""
    with path.open("rb") as stream:
        return _build(ManipulationConfig, tomllib.load(stream), "config")
