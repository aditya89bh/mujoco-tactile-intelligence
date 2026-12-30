"""Seeded scenarios for slip detection, split before anything is recorded.

The random streams are separate from the controller splits in ``scenarios.py``. Every set
holds the nine loading cases and three shapes in equal parts. A case says how the object is
loaded; whether it slips is decided by the simulation.
"""

from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass
from enum import StrEnum

import numpy as np

from tactile_intelligence.config import (
    ControllerConfig,
    DisturbanceConfig,
    ExperimentConfig,
    FingertipConfig,
    GripperConfig,
    ObjectConfig,
    ObjectShape,
    SequenceConfig,
    Vector3,
)
from tactile_intelligence.experiments.scenarios import SHAPES
from tactile_intelligence.experiments.sequence import peak_lift_acceleration

_STREAM = 404
_SEQUENCE = SequenceConfig(settle_s=0.05, grasp_s=0.6, lift_s=0.6, hold_s=1.3, release_s=0.05)
_G = 9.81

Range = tuple[float, float]


class SlipSet(StrEnum):
    TRAIN = "train"
    TUNE = "tune"
    VALIDATE = "validate"
    SLIPPERY = "shift-slippery"
    ROUGH = "shift-rough"
    HEAVY = "shift-heavy"
    SOFT = "shift-soft"
    STIFF = "shift-stiff"
    CURVED = "shift-curved"
    BLUNT = "shift-blunt"
    SMALL = "shift-small"
    SHAKING = "shift-shaking"
    TWISTING = "shift-twisting"
    PATCHY = "shift-patchy"


SET_SIZE = {
    SlipSet.TRAIN: 162,
    SlipSet.TUNE: 108,
    SlipSet.VALIDATE: 216,
    **{s: 54 for s in SlipSet if s.startswith("shift-")},
}


class Loading(StrEnum):
    STABLE = "stable"
    PARTIAL = "partial"  # slow ramp that stays below the limit, then sudden release
    MARGINAL = "marginal"  # slow ramp to about the limit
    OVERLOAD = "overload"  # slow ramp beyond it
    PULSE = "pulse"  # short push below the limit
    SHOCK = "shock"  # short push beyond it
    STEP = "step"  # sudden load beyond it
    CYCLE = "cycle"  # loaded and unloaded twice, below the limit
    WEAK = "weak"  # grip too low for the weight


@dataclass(frozen=True)
class SlipScenario:
    config: ExperimentConfig
    loading: Loading
    # Relative half range of the friction coefficient over the taxels.
    friction_spread: float = 0.0
    seed: int = 0


@dataclass(frozen=True)
class _Ranges:
    friction: Range = (0.3, 0.7)
    mass_kg: Range = (0.15, 0.5)
    width_m: Range = (0.04, 0.07)


_RANGES = {
    SlipSet.SLIPPERY: _Ranges(friction=(0.2, 0.28)),
    SlipSet.ROUGH: _Ranges(friction=(0.75, 1.0)),
    SlipSet.HEAVY: _Ranges(mass_kg=(0.6, 0.9)),
    SlipSet.SMALL: _Ranges(width_m=(0.025, 0.035)),
}


def _skin(which: SlipSet) -> FingertipConfig:
    base = FingertipConfig()
    # Added inertia in proportion to the stiffness, as validated in Phase 03.
    scale = {SlipSet.SOFT: 0.25, SlipSet.STIFF: 4.0}.get(which, 1.0)
    radius = {SlipSet.CURVED: 0.02, SlipSet.BLUNT: 0.08}.get(which, base.curvature_radius_m)
    return dataclasses.replace(
        base,
        curvature_radius_m=radius,
        normal_stiffness_n_m3=scale * base.normal_stiffness_n_m3,
        shear_stiffness_n_m3=scale * base.shear_stiffness_n_m3,
        added_normal_inertia_kg=scale * base.added_normal_inertia_kg,
        added_shear_inertia_kg=scale * base.added_shear_inertia_kg,
    )


def _pull(weight: float, limit: float, angle: float, level: float) -> float:
    """Force at ``angle`` in the lower half of the pad plane that brings the resultant of
    weight and pull to ``level`` of the friction limit."""
    along = weight * math.sin(angle)
    return max(0.0, -along + math.sqrt(max(0.0, along**2 - weight**2 + (level * limit) ** 2)))


def sample_slip_scenario(which: SlipSet, index: int) -> SlipScenario:
    if not 0 <= index < SET_SIZE[which]:
        raise ValueError(f"{which} has {SET_SIZE[which]} scenarios, got index {index}")
    seed = list(SlipSet).index(which) * 1000 + index
    rng = np.random.default_rng([_STREAM, seed])

    def uniform(low: float, high: float) -> float:
        return float(rng.uniform(low, high))

    loading = list(Loading)[index % len(Loading)]
    shape: ObjectShape = SHAPES[index // len(Loading) % len(SHAPES)]
    ranges = _RANGES.get(which, _Ranges())
    width, height = uniform(*ranges.width_m), uniform(0.06, 0.10)
    size = {"cuboid": (width, 0.05, height), "cylinder": (width, height), "sphere": (width,)}
    friction, mass = uniform(*ranges.friction), uniform(*ranges.mass_kg)
    weight = mass * _G

    margin = uniform(0.8, 0.95) if loading is Loading.WEAK else uniform(1.3, 2.5)
    # A strong grip is needed for the lift, a weak one is judged by the weight alone.
    extra = 0.0 if loading is Loading.WEAK else mass * peak_lift_acceleration(_SEQUENCE)
    force = min(margin * (weight + extra) / (2 * friction), 55.0)
    limit = 2 * friction * force
    angle, start = uniform(0.0, math.pi), uniform(0.1, 0.3)
    level_of = {
        Loading.PARTIAL: (0.6, 0.92),
        Loading.MARGINAL: (0.92, 1.1),
        Loading.OVERLOAD: (1.1, 1.5),
        Loading.PULSE: (0.5, 0.92),
        Loading.SHOCK: (1.2, 2.0),
        Loading.STEP: (1.05, 1.5),
        Loading.CYCLE: (0.5, 0.92),
    }
    pushes: tuple[DisturbanceConfig, ...] = ()
    if loading in level_of:
        pull = _pull(weight, limit, angle, uniform(*level_of[loading]))
        push: Vector3 = (0.0, pull * math.cos(angle), -pull * math.sin(angle))
        turn: Vector3 = (0.0, 0.0, 0.0)
        if which is SlipSet.TWISTING:
            # About the closing axis; 6 mm stands for the reach of the contact patch.
            push, turn = turn, (0.006 * limit * uniform(*level_of[loading]), 0.0, 0.0)
        if loading in (Loading.PARTIAL, Loading.MARGINAL, Loading.OVERLOAD):
            pushes = (DisturbanceConfig(start, uniform(0.4, 0.95), push, turn, "ramp"),)
        elif loading is Loading.STEP:
            pushes = (DisturbanceConfig(start, uniform(0.1, 0.3), push, turn, "step"),)
        elif loading is Loading.CYCLE:
            first, second = uniform(0.2, 0.35), uniform(0.2, 0.35)
            pushes = (
                DisturbanceConfig(start, first, push, turn, "half_sine"),
                DisturbanceConfig(start + first + 0.1, second, push, turn, "half_sine"),
            )
        else:
            pushes = (DisturbanceConfig(start, uniform(0.08, 0.4), push, turn, "half_sine"),)
    if which is SlipSet.SHAKING:
        # A train of 20 ms knocks, up and down, each a tenth of the friction limit.
        knocks = tuple(
            DisturbanceConfig(
                0.02 * i, 0.02, (0.0, 0.0, (-1) ** i * 0.1 * limit), shape="half_sine"
            )
            for i in range(60)
        )
        pushes = (*pushes, *knocks)
    config = ExperimentConfig(
        name=f"{which}-{index:03d}",
        object=ObjectConfig(shape, size[shape], mass, friction),
        gripper=GripperConfig(friction_loss_n=0.0),
        controller=ControllerConfig(target_force_n=force),
        sequence=_SEQUENCE,
        disturbances=pushes,
        fingertip=_skin(which),
    )
    return SlipScenario(config, loading, 0.25 if which is SlipSet.PATCHY else 0.0, seed)


def scenarios(which: SlipSet) -> list[SlipScenario]:
    return [sample_slip_scenario(which, index) for index in range(SET_SIZE[which])]
