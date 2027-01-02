"""Scenarios of Phase 05B: loads the robot causes, loads from outside, and both.

Accelerations stay within the published Cartesian limits of a Franka arm. Pulls and moments
from outside ask for 1.3 to 3 times the grip that holds the object at rest, as in Phase 05.
No controller or grip force enters. See docs/phase_05b_experimental_protocol.md.
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum

import numpy as np

from tactile_intelligence.config import (
    DisturbanceConfig,
    ExperimentConfig,
    FingertipConfig,
    GripperConfig,
    ObjectConfig,
    ObjectShape,
    SequenceConfig,
    TactileConfig,
)
from tactile_intelligence.experiments.adaptive_scenarios import (
    LARGEST_NEED_N,
    MODERATE_ERRORS,
    needed_grip,
)
from tactile_intelligence.experiments.motion_plan import STEP_S, MotionPlan, Pulse, move
from tactile_intelligence.experiments.scenarios import SHAPES
from tactile_intelligence.interfaces import FloatArray
from tactile_intelligence.simulation.disturbances import external_wrench
from tactile_intelligence.simulation.moving import WRIST_M
from tactile_intelligence.simulation.objects import principal_inertia

Uniform = Callable[[float, float], float]

_STREAM = 1505
_G = 9.81
SEQUENCE = SequenceConfig(
    settle_s=0.05, grasp_s=0.6, lift_s=0.5, hold_s=1.6, release_s=0.05, lift_height_m=0.08
)
HORIZON_S = SEQUENCE.lift_s + SEQUENCE.hold_s
# Seconds before the lift at which the nest lets the object go.
NEST_OFF_S = 0.15
# Franka Research 3, Cartesian limits: 3 m/s, 9 m/s^2, 2.5 rad/s, 17 rad/s^2.
LARGEST_ACCELERATION, LARGEST_TWIST, LARGEST_RATE = 9.0, 17.0, 2.5
NEED_STEP_S = 0.01


class MotionSet(StrEnum):
    PILOT = "motion-pilot"
    TUNE = "motion-tune"
    DEVELOP = "motion-develop"


MOTION_SIZE = {MotionSet.PILOT: 54, MotionSet.TUNE: 108, MotionSet.DEVELOP: 324}


class Kind(StrEnum):
    REST = "undisturbed"
    UP = "vertical lift"
    ACCELERATE = "horizontal acceleration"
    BRAKE = "horizontal deceleration"
    STOP = "abrupt stop"
    CYCLES = "acceleration cycles"
    TILT = "orientation change"
    TWIST = "rotational acceleration"
    OFF_CENTRE = "off-centre lift"
    COMBINED = "translation and rotation"
    PULL = "external pull"
    TORQUE = "external moment"
    MIXED = "motion and external load"


FAMILY = {
    Kind.REST: "undisturbed",
    **dict.fromkeys(
        (
            Kind.UP,
            Kind.ACCELERATE,
            Kind.BRAKE,
            Kind.STOP,
            Kind.CYCLES,
            Kind.TILT,
            Kind.TWIST,
            Kind.OFF_CENTRE,
            Kind.COMBINED,
        ),
        "predictable",
    ),
    Kind.PULL: "unpredictable",
    Kind.TORQUE: "unpredictable",
    Kind.MIXED: "mixed",
}
# 18 places: half predictable, two ninths unpredictable, one sixth mixed, one ninth at rest.
_CYCLE = (
    Kind.UP, Kind.PULL, Kind.ACCELERATE, Kind.MIXED, Kind.BRAKE, Kind.TORQUE,
    Kind.STOP, Kind.REST, Kind.CYCLES, Kind.PULL, Kind.TILT, Kind.MIXED,
    Kind.TWIST, Kind.TORQUE, Kind.OFF_CENTRE, Kind.REST, Kind.COMBINED, Kind.MIXED,
)  # fmt: skip


@dataclass(frozen=True)
class MotionScenario:
    config: ExperimentConfig
    kind: Kind
    pulses: tuple[Pulse, ...]

    @property
    def family(self) -> str:
        return FAMILY[self.kind]

    @property
    def plan(self) -> MotionPlan:
        return MotionPlan(self.config.sequence, self.pulses, WRIST_M)


def pad_wrench(config: ExperimentConfig, plan: MotionPlan) -> tuple[FloatArray, FloatArray]:
    """Time since the lift, and (force y, force z, moment x) that both pads must supply.

    From the path of the centre of mass, differentiated numerically, and Newton and Euler. In
    world axes and about the pads' centre. Uses the commanded motion. Privileged.
    """
    obj = config.object
    time = plan.time_s
    angle = plan.position[:, 2]
    shift_y, shift_z = obj.centre_of_mass_shift_m[1:]
    sine, cosine = np.sin(angle), np.cos(angle)
    arm = np.column_stack([cosine * shift_y - sine * shift_z, sine * shift_y + cosine * shift_z])
    path = plan.pads + arm
    acceleration = np.zeros_like(path)
    acceleration[1:-1] = (path[2:] - 2 * path[1:-1] + path[:-2]) / STEP_S**2
    every = round(NEED_STEP_S / STEP_S)
    rows = slice(0, round(plan.duration_s / STEP_S), every)
    time = time[rows]
    outside = np.array(
        [external_wrench(config.disturbances, t - config.sequence.lift_s) for t in time.tolist()]
    )
    force = obj.mass_kg * (acceleration[rows] + np.array([0.0, _G])) - outside[:, 1:3]
    turning = principal_inertia(obj)[0] * plan.acceleration[rows, 2] - outside[:, 3]
    lever = arm[rows]
    moment = turning + lever[:, 0] * force[:, 1] - lever[:, 1] * force[:, 0]
    return time, np.column_stack([force, moment])


def motion_need(config: ExperimentConfig, plan: MotionPlan) -> tuple[FloatArray, FloatArray]:
    """Time since the lift and the static grip per finger needed then. Privileged."""
    skin = config.fingertip
    assert skin is not None
    time, wrench = pad_wrench(config, plan)
    needed = [needed_grip(skin, config.object, math.hypot(y, z), m) for y, z, m in wrench.tolist()]
    return time, np.array(needed)


def sample_motion(which: MotionSet, index: int) -> MotionScenario:
    """Draws again, at most 200 times, while a scenario asks for more than 30 N."""
    if not 0 <= index < MOTION_SIZE[which]:
        raise ValueError(f"{which} has {MOTION_SIZE[which]} scenarios, got index {index}")
    rng = np.random.default_rng([_STREAM, list(MotionSet).index(which), index])
    for _ in range(200):
        made = _draw(rng, which, index)
        _, needed = motion_need(made.config, made.plan)
        if needed.max() <= LARGEST_NEED_N:
            return made
    raise RuntimeError(f"{which} {index}: no scenario below {LARGEST_NEED_N} N")


def _draw(rng: np.random.Generator, which: MotionSet, index: int) -> MotionScenario:
    def uniform(low: float, high: float) -> float:
        return float(rng.uniform(low, high))

    def sign() -> int:
        return 1 if rng.integers(2) == 0 else -1

    kind = _CYCLE[index % len(_CYCLE)]
    shape: ObjectShape = SHAPES[index // len(_CYCLE) % len(SHAPES)]
    width, height = uniform(0.04, 0.07), uniform(0.06, 0.10)
    size = {"cuboid": (width, 0.05, height), "cylinder": (width, height), "sphere": (width,)}
    # Nobody grips an object exactly at its centre of mass.
    lever, along = uniform(0, 0.002), uniform(0, 0.010 if shape != "sphere" else 0.004)
    if kind is Kind.OFF_CENTRE:
        lever = uniform(0.004, 0.012) if shape != "sphere" else uniform(0.002, 0.004)
    obj = ObjectConfig(
        shape,
        size[shape],
        uniform(0.15, 0.5),
        uniform(0.3, 0.7),
        centre_of_mass_shift_m=(0.0, sign() * lever, sign() * along),
    )
    skin = FingertipConfig()
    pulses = _in_time(_motion(kind, uniform, sign))
    pushes: tuple[DisturbanceConfig, ...] = ()
    if kind in (Kind.PULL, Kind.TORQUE, Kind.MIXED):
        turning = kind is Kind.TORQUE or (kind is Kind.MIXED and bool(rng.integers(2)))
        pushes = (_push(obj, skin, turning, uniform, sign, rng),)
    config = ExperimentConfig(
        name=f"{which}-{index:03d}",
        object=obj,
        gripper=GripperConfig(
            effort_gain=float(np.clip(rng.normal(1.0, 0.1), 0.75, 1.25)),
            friction_loss_n=uniform(0.0, 1.0),
        ),
        sequence=SEQUENCE,
        disturbances=pushes,
        fingertip=skin,
        tactile=TactileConfig(
            errors=dataclasses.replace(MODERATE_ERRORS, seed=int(rng.integers(1 << 31)))
        ),
    )
    return MotionScenario(config, kind, pulses)


def _motion(kind: Kind, uniform: Uniform, sign: Callable[[], int]) -> tuple[Pulse, ...]:
    """Planned motion after the lift. Hard accelerations are 55 to 100 % of the limit."""

    def hard(limit: float) -> float:
        return limit * uniform(0.55, 1.0)

    begin, speed = uniform(0.7, 1.0), uniform(0.8, 1.4)
    if kind is Kind.MIXED:
        kind = (Kind.UP, Kind.ACCELERATE, Kind.BRAKE, Kind.TILT, Kind.TWIST)[int(uniform(0, 5))]
    a, slow = hard(LARGEST_ACCELERATION), uniform(2.5, 3.5)
    way = sign()
    if kind is Kind.UP:
        return move("lift", begin, 0.6 * speed, a, slow, 0.05)
    if kind is Kind.ACCELERATE:
        return move("side", begin, way * speed, a, slow, 0.05)
    if kind is Kind.BRAKE:
        return move("side", begin, way * speed, slow, a, 0.05)
    if kind is Kind.STOP:
        # The shortest ramp here; the acceleration itself stays within the limit.
        return move("side", begin, way * speed, slow, LARGEST_ACCELERATION, 0.05, ramp_s=0.005)
    if kind is Kind.CYCLES:
        made: list[Pulse] = []
        length = uniform(0.12, 0.2)
        for k in range(3):
            size = way * a * (-1) ** k
            start = begin + 2 * k * length
            made += [
                Pulse("side", start, length, size),
                Pulse("side", start + length, length, -size),
            ]
        return tuple(made)
    if kind is Kind.TILT:
        rate = uniform(1.5, LARGEST_RATE)
        angle = uniform(math.radians(45), math.radians(90))
        return move("turn", begin, way * rate, 8.0, 8.0, max(angle / rate - rate / 8.0, 0.0))
    if kind is Kind.TWIST:
        rate, twist = uniform(1.5, LARGEST_RATE), hard(LARGEST_TWIST)
        there = move("turn", begin, way * rate, twist, twist, 0.05)
        back = there[1].start_s + there[1].duration_s + 0.05
        return (*there, *move("turn", back, -way * rate, twist, twist, 0.05))
    if kind is Kind.OFF_CENTRE:
        return move("lift", begin, 0.5 * speed, uniform(3.0, 6.0), 3.0, 0.05)
    if kind is Kind.COMBINED:
        rate = uniform(1.0, 2.0)
        axis = ("side", "lift")[int(uniform(0, 2))]
        size = speed if axis == "side" else 0.6 * speed
        return (
            *move(axis, begin, (way if axis == "side" else 1) * size, a, slow, 0.05),  # type: ignore[arg-type]
            *move("turn", begin + uniform(0.0, 0.1), sign() * rate, hard(LARGEST_TWIST), 8.0, 0.2),
        )
    return ()


def _in_time(pulses: tuple[Pulse, ...]) -> tuple[Pulse, ...]:
    """Starts a long motion earlier, so that it ends 50 ms before the episode does."""
    late = max((p.start_s + p.duration_s for p in pulses), default=0.0) - (HORIZON_S - 0.05)
    if late <= 0:
        return pulses
    return tuple(dataclasses.replace(p, start_s=p.start_s - late) for p in pulses)


def _push(
    obj: ObjectConfig,
    skin: FingertipConfig,
    turning: bool,
    uniform: Uniform,
    sign: Callable[[], int],
    rng: np.random.Generator,
) -> DisturbanceConfig:
    """A load from outside, sized by the grip it needs with the weight, as in Phase 05."""
    weight = obj.mass_kg * _G
    still = needed_grip(skin, obj, weight, weight * obj.centre_of_mass_shift_m[1])
    need = min(uniform(1.3, 3.0) * still, LARGEST_NEED_N)
    shape = ("step", "half_sine", "ramp")[int(rng.integers(3))]
    start = uniform(0.2, 0.6)
    length = uniform(0.4, 0.9) if shape == "ramp" else uniform(0.1, 0.35)
    angle, way = uniform(0.0, math.pi), sign()

    def wrench(size: float) -> tuple[float, float, float]:
        if turning:
            return 0.0, 0.0, way * size
        return size * math.cos(angle), -size * math.sin(angle), 0.0

    def asks(size: float) -> float:
        y, z, moment = wrench(size)
        down = z - weight
        return needed_grip(
            skin, obj, math.hypot(y, down), moment + obj.centre_of_mass_shift_m[1] * down
        )

    low, high = 0.0, 0.5 if turning else 100.0
    for _ in range(50):
        middle = (low + high) / 2
        low, high = (middle, high) if asks(middle) < need else (low, middle)
    y, z, moment = wrench(high)
    return DisturbanceConfig(start, length, (0.0, y, z), (moment, 0.0, 0.0), shape)  # type: ignore[arg-type]
