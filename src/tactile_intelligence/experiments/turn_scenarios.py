"""Seeded scenarios in which objects turn between the pads, split before recording.

Own random stream, separate from the slip scenarios of Phase 04A and from the controller
splits. Nine loadings and three shapes in equal parts in every set.
"""

from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass
from enum import StrEnum

import numpy as np

from tactile_intelligence.analysis.partial_slip import BrushPatch, winkler_contact
from tactile_intelligence.analysis.rotation import moment_capacity
from tactile_intelligence.config import (
    ControllerConfig,
    DisturbanceConfig,
    ExperimentConfig,
    FingertipConfig,
    GripperConfig,
    ObjectConfig,
    ObjectShape,
    SequenceConfig,
)
from tactile_intelligence.experiments.scenarios import SHAPES
from tactile_intelligence.experiments.sequence import peak_lift_acceleration
from tactile_intelligence.simulation.taxels import taxel_stiffness

_STREAM = 405
_SEQUENCE = SequenceConfig(settle_s=0.05, grasp_s=0.6, lift_s=0.6, hold_s=1.3, release_s=0.05)
_G = 9.81
_MAX_GRIP_N = 55.0


class TurnSet(StrEnum):
    TRAIN = "turn-train"
    TUNE = "turn-tune"
    VALIDATE = "turn-validate"
    FLATTER = "turn-flatter"  # fingertip design 8, never seen by any detector


TURN_SIZE = {TurnSet.TRAIN: 162, TurnSet.TUNE: 108, TurnSet.VALIDATE: 216, TurnSet.FLATTER: 108}


class Turning(StrEnum):
    CENTRED = "centred"  # firm grip, no disturbance
    OFF_CENTRE = "off-centre"  # beside the centre of mass, firm grip
    OFF_CENTRE_WEAK = "off-centre weak"  # the same with too little force
    SLOW = "slow moment"
    SUDDEN = "sudden moment"
    SHORT = "short moment"
    CYCLIC = "cyclic moment"
    COMBINED = "slow moment and shear"
    SHEAR = "slow shear"


@dataclass(frozen=True)
class TurnScenario:
    config: ExperimentConfig
    loading: Turning


def effective_radius(skin: FingertipConfig, obj: ObjectConfig) -> float:
    """Radius of the sphere on a flat face whose patch has about the same area."""
    tip = 1 / skin.curvature_radius_m
    bent = {"sphere": 2, "cylinder": 1}.get(obj.shape, 0)
    if not bent:
        return skin.curvature_radius_m
    curved = tip + 2 / obj.size_m[0]
    return 1 / curved if bent == 2 else 1 / math.sqrt(tip * curved)


def static_grip(skin: FingertipConfig, obj: ObjectConfig, load_n: float, lever_m: float) -> float:
    """Force per finger at which two brush patches just carry an off-centre load."""
    half = GripperConfig().pad_half_size_m[1:]
    normal, shear = taxel_stiffness(skin, half)
    low = load_n / (2 * obj.friction)
    if lever_m == 0:
        return low

    def carries(grip: float) -> bool:
        brush = BrushPatch(
            skin.taxels, 2 * half[0], effective_radius(skin, obj), normal, obj.friction, shear
        )
        return brush.carries(grip, np.array([0.0, load_n / 2]), load_n * lever_m / 2)

    high = low
    while not carries(high):
        low, high = high, 1.4 * high
    for _ in range(7):
        middle = (low + high) / 2
        low, high = (low, middle) if carries(middle) else (middle, high)
    return high


def sample_turn_scenario(which: TurnSet, index: int) -> TurnScenario:
    if not 0 <= index < TURN_SIZE[which]:
        raise ValueError(f"{which} has {TURN_SIZE[which]} scenarios, got index {index}")
    seed = list(TurnSet).index(which) * 1000 + index
    rng = np.random.default_rng([_STREAM, seed])

    def uniform(low: float, high: float) -> float:
        return float(rng.uniform(low, high))

    loading = list(Turning)[index % len(Turning)]
    shape: ObjectShape = SHAPES[index // len(Turning) % len(SHAPES)]
    width, height = uniform(0.04, 0.07), uniform(0.06, 0.10)
    size = {"cuboid": (width, 0.05, height), "cylinder": (width, height), "sphere": (width,)}
    mass, friction = uniform(0.15, 0.5), uniform(0.3, 0.7)
    skin = FingertipConfig()
    if which is TurnSet.FLATTER:
        skin = dataclasses.replace(skin, curvature_radius_m=0.16)

    beside = loading in (Turning.OFF_CENTRE, Turning.OFF_CENTRE_WEAK)
    # A ball has a small patch and rolls off the tips: only small levers can be held at all.
    lever = uniform(0.001, 0.004) if shape == "sphere" else uniform(0.002, 0.012)
    lever *= (-1) ** int(rng.integers(2)) if beside else 0
    obj = ObjectConfig(
        shape, size[shape], mass, friction, centre_of_mass_shift_m=(0.0, lever, 0.0)
    )
    lifted = mass * (_G + peak_lift_acceleration(_SEQUENCE))
    margin = uniform(0.75, 1.1) if loading is Turning.OFF_CENTRE_WEAK else uniform(1.5, 2.6)
    force = min(margin * static_grip(skin, obj, lifted, abs(lever)), _MAX_GRIP_N)

    normal = skin.normal_stiffness_n_m3
    radius, _ = winkler_contact(force, effective_radius(skin, obj), normal)
    capacity = 2 * moment_capacity(force, friction, min(radius, 0.011))
    limit, weight = 2 * friction * force, mass * _G
    start, sense = uniform(0.1, 0.3), (-1) ** int(rng.integers(2))
    angle = uniform(0.0, math.pi)
    pushes: tuple[DisturbanceConfig, ...] = ()

    def push(
        begin: float, duration: float, moment: float, shape_: str, pull: float = 0.0
    ) -> DisturbanceConfig:
        return DisturbanceConfig(
            begin,
            duration,
            (0.0, pull * math.cos(angle), -pull * math.sin(angle)),
            (sense * moment, 0.0, 0.0),
            shape_,  # type: ignore[arg-type]
        )

    if loading is Turning.SLOW:
        pushes = (push(start, uniform(0.4, 0.95), uniform(0.6, 1.5) * capacity, "ramp"),)
    elif loading is Turning.SUDDEN:
        pushes = (push(start, uniform(0.1, 0.3), uniform(0.9, 1.5) * capacity, "step"),)
    elif loading is Turning.SHORT:
        pushes = (push(start, uniform(0.08, 0.4), uniform(0.5, 2.0) * capacity, "half_sine"),)
    elif loading is Turning.CYCLIC:
        first, second = uniform(0.2, 0.35), uniform(0.2, 0.35)
        top = uniform(0.5, 0.92) * capacity
        pushes = (
            push(start, first, top, "half_sine"),
            push(start + first + 0.1, second, top, "half_sine"),
        )
    elif loading in (Turning.COMBINED, Turning.SHEAR):
        level = uniform(0.7, 1.4)
        # Share of the elliptic limit that is used by the force; the rest by the moment.
        tilt = uniform(0.3, 1.2) if loading is Turning.COMBINED else 0.0
        wanted = level * limit * math.cos(tilt)
        along = weight * math.sin(angle)
        pull = max(0.0, -along + math.sqrt(max(0.0, along**2 - weight**2 + wanted**2)))
        moment = level * capacity * math.sin(tilt)
        pushes = (push(start, uniform(0.4, 0.95), moment, "ramp", pull),)
    config = ExperimentConfig(
        name=f"{which}-{index:03d}",
        object=obj,
        gripper=GripperConfig(friction_loss_n=0.0),
        controller=ControllerConfig(target_force_n=force),
        sequence=_SEQUENCE,
        disturbances=pushes,
        fingertip=skin,
    )
    return TurnScenario(config, loading)


def turn_scenarios(which: TurnSet) -> list[TurnScenario]:
    return [sample_turn_scenario(which, index) for index in range(TURN_SIZE[which])]
