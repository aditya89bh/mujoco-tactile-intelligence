"""Scenarios for the comparison of adaptive grip controllers, on their own random streams.

The size of a disturbance follows from the object alone: it asks for 1.3 to 3 times the grip
that holds the undisturbed object. No controller or grip force enters. Loadings and shapes
come in equal parts. See docs/phase_05_experimental_protocol.md.
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum

import numpy as np

from tactile_intelligence.analysis.partial_slip import winkler_contact
from tactile_intelligence.config import (
    DisturbanceConfig,
    DisturbanceShape,
    ExperimentConfig,
    FingertipConfig,
    GripperConfig,
    ObjectConfig,
    ObjectShape,
    SensorErrorConfig,
    SequenceConfig,
    TactileConfig,
)
from tactile_intelligence.experiments.scenarios import SHAPES
from tactile_intelligence.experiments.sequence import peak_lift_acceleration
from tactile_intelligence.experiments.turn_scenarios import effective_radius
from tactile_intelligence.interfaces import FloatArray
from tactile_intelligence.simulation.disturbances import external_wrench

_STREAM = 505
_G = 9.81
SEQUENCE = SequenceConfig(settle_s=0.05, grasp_s=0.6, lift_s=0.6, hold_s=1.3, release_s=0.05)
HORIZON_S = SEQUENCE.lift_s + SEQUENCE.hold_s
LARGEST_NEED_N = 30.0
# As in Phase 04B: a ball with a larger lever rolls away before it is grasped.
LARGEST_LEVER_M = {"cuboid": 0.012, "cylinder": 0.012, "sphere": 0.004}
# The moderate errors of Phases 03 and 04; a test compares them.
MODERATE_ERRORS = SensorErrorConfig(
    noise_n=0.005,
    resolution_n=0.01,
    bias_n=0.01,
    gain_error=0.05,
    crosstalk=0.03,
    hysteresis_n=0.01,
    delay_s=0.01,
)


class AdaptiveSet(StrEnum):
    PILOT = "adapt-pilot"
    TUNE = "adapt-tune"
    DEVELOP = "adapt-develop"


ADAPTIVE_SIZE = {AdaptiveSet.PILOT: 90, AdaptiveSet.TUNE: 135, AdaptiveSet.DEVELOP: 270}


class Load(StrEnum):
    NONE = "undisturbed"
    SLOW_SHEAR = "slow shear"
    SUDDEN_SHEAR = "sudden shear"
    SLOW_MOMENT = "slow moment"
    SUDDEN_MOMENT = "sudden moment"
    OFF_CENTRE = "off-centre lift"
    COMBINED = "slow shear and moment"


FAMILY = {
    Load.NONE: "undisturbed",
    Load.SLOW_SHEAR: "slow",
    Load.SUDDEN_SHEAR: "sudden",
    Load.SLOW_MOMENT: "rotational",
    Load.SUDDEN_MOMENT: "rotational",
    Load.OFF_CENTRE: "rotational",
    Load.COMBINED: "rotational",
}
# One third undisturbed: unnecessary force shows only there.
_CYCLE = (
    Load.NONE,
    Load.SLOW_SHEAR,
    Load.SLOW_MOMENT,
    Load.NONE,
    Load.SUDDEN_SHEAR,
    Load.SUDDEN_MOMENT,
    Load.NONE,
    Load.OFF_CENTRE,
    Load.COMBINED,
)


@dataclass(frozen=True)
class AdaptiveScenario:
    config: ExperimentConfig
    load: Load

    @property
    def family(self) -> str:
        return FAMILY[self.load]


def _lever(grip_n: float, radius_m: float, skin: FingertipConfig) -> float:
    """Friction moment over friction force at the limit: ``8/15 a``."""
    contact, _ = winkler_contact(grip_n, radius_m, skin.normal_stiffness_n_m3)
    return 8 / 15 * min(contact, 0.011)


def needed_grip(
    skin: FingertipConfig, obj: ObjectConfig, force_n: float, moment_n_m: float
) -> float:
    """Force per finger that just carries a load of the whole grasp, without dynamics.

    Elliptic limit surface with true friction. Privileged.
    """
    shear, twist = force_n / (2 * obj.friction), abs(moment_n_m) / (2 * obj.friction)
    grip = max(shear, 1e-3)
    if twist == 0:
        return grip
    radius = effective_radius(skin, obj)
    # The patch grows with the grip, so this contracts quickly.
    for _ in range(40):
        grip = math.hypot(shear, twist / _lever(grip, radius, skin))
    return grip


def needed_over_time(config: ExperimentConfig) -> tuple[FloatArray, FloatArray]:
    """Time since the lift and the static grip needed then. Privileged."""
    skin, obj, sequence = config.fingertip, config.object, config.sequence
    assert skin is not None
    time = np.arange(0.0, sequence.lift_s + sequence.hold_s, 0.01)
    s = np.clip(time / sequence.lift_s, 0, 1)
    acceleration = sequence.lift_height_m / sequence.lift_s**2 * (60 * s - 180 * s**2 + 120 * s**3)
    lever = obj.centre_of_mass_shift_m[1]
    needed = []
    for t, a in zip(time.tolist(), acceleration.tolist(), strict=True):
        push = external_wrench(config.disturbances, t - sequence.lift_s)
        vertical = float(push[2]) - obj.mass_kg * (_G + a)
        moment = lever * vertical + float(push[3])
        needed.append(needed_grip(skin, obj, math.hypot(float(push[1]), vertical), moment))
    return time, np.array(needed)


def oracle_schedule(
    config: ExperimentConfig, safety: float, ahead_s: float = 0.2
) -> Callable[[float], float]:
    """Set-point of the oracle: the largest need between now and ``ahead_s``, times safety."""
    time, needed = needed_over_time(config)
    window = round(ahead_s / 0.01) + 1
    padded = np.concatenate([needed, np.full(window, needed[-1])])
    coming = np.array([padded[i : i + window].max() for i in range(len(needed))])

    def schedule(since_lift_s: float) -> float:
        return safety * float(coming[min(int(since_lift_s / 0.01), len(time) - 1)])

    return schedule


def sample_adaptive(which: AdaptiveSet, index: int) -> AdaptiveScenario:
    if not 0 <= index < ADAPTIVE_SIZE[which]:
        raise ValueError(f"{which} has {ADAPTIVE_SIZE[which]} scenarios, got index {index}")
    seed = list(AdaptiveSet).index(which) * 1000 + index
    rng = np.random.default_rng([_STREAM, seed])

    def uniform(low: float, high: float) -> float:
        return float(rng.uniform(low, high))

    load = _CYCLE[index % len(_CYCLE)]
    shape: ObjectShape = SHAPES[index // len(_CYCLE) % len(SHAPES)]
    width, height = uniform(0.04, 0.07), uniform(0.06, 0.10)
    size = {"cuboid": (width, 0.05, height), "cylinder": (width, height), "sphere": (width,)}
    obj = ObjectConfig(shape, size[shape], uniform(0.15, 0.5), uniform(0.3, 0.7))
    skin = FingertipConfig()

    weight = obj.mass_kg * _G
    lifted = obj.mass_kg * (_G + peak_lift_acceleration(SEQUENCE))
    # Grip that the disturbance will need. An undisturbed object needs the first factor only.
    need = min(uniform(1.3, 3.0) * lifted / (2 * obj.friction), LARGEST_NEED_N)
    lever = _lever(need, effective_radius(skin, obj), skin)
    limit = 2 * obj.friction * need
    gain = float(np.clip(rng.normal(1.0, 0.1), 0.75, 1.25))
    loss = uniform(0.0, 1.0)
    start, sense, angle = uniform(0.1, 0.3), (-1) ** int(rng.integers(2)), uniform(0.0, math.pi)
    other, slow, brief = bool(rng.integers(3) == 0), uniform(0.4, 0.95), uniform(0.1, 0.35)
    tilt = uniform(0.3, 1.2)
    sensor_seed = int(rng.integers(1 << 31))

    def push(level: float, turning: float, shape_: DisturbanceShape) -> DisturbanceConfig:
        """Load of ``level`` N in total on the pads, weight included, and a moment."""
        along = weight * math.sin(angle)
        pull = max(0.0, -along + math.sqrt(max(0.0, along**2 - weight**2 + level**2)))
        return DisturbanceConfig(
            start,
            slow if shape_ == "ramp" else brief,
            (0.0, pull * math.cos(angle), -pull * math.sin(angle)),
            (sense * turning, 0.0, 0.0),
            shape_,
        )

    alone = lever * math.sqrt(max(0.0, limit**2 - weight**2))
    pushes: tuple[DisturbanceConfig, ...] = ()
    if load is Load.OFF_CENTRE:
        beside = lever * math.sqrt(max(0.0, limit**2 - lifted**2)) / lifted
        beside = min(beside, LARGEST_LEVER_M[shape])
        obj = dataclasses.replace(obj, centre_of_mass_shift_m=(0.0, sense * beside, 0.0))
    elif load is not Load.NONE:
        level, turning = {
            Load.SLOW_SHEAR: (limit, 0.0),
            Load.SUDDEN_SHEAR: (limit, 0.0),
            Load.SLOW_MOMENT: (0.0, alone),
            Load.SUDDEN_MOMENT: (0.0, alone),
            Load.COMBINED: (
                max(limit * math.cos(tilt), weight),
                lever * math.sqrt(max(0.0, limit**2 - max(limit * math.cos(tilt), weight) ** 2)),
            ),
        }[load]
        if load in (Load.SUDDEN_SHEAR, Load.SUDDEN_MOMENT):
            pushes = (push(level, turning, "half_sine" if other else "step"),)
        elif other:
            first = push(level, turning, "half_sine")
            pushes = tuple(
                dataclasses.replace(first, start_s=start + k * 0.45, duration_s=0.35)
                for k in range(2)
            )
        else:
            pushes = (push(level, turning, "ramp"),)
    config = ExperimentConfig(
        name=f"{which}-{index:03d}",
        object=obj,
        gripper=GripperConfig(effort_gain=gain, friction_loss_n=loss),
        sequence=SEQUENCE,
        disturbances=pushes,
        fingertip=skin,
        tactile=TactileConfig(errors=dataclasses.replace(MODERATE_ERRORS, seed=sensor_seed)),
    )
    return AdaptiveScenario(config, load)
