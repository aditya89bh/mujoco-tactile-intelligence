"""Seeded scenario sampling with disjoint development, tuning and held-out splits.

A scenario fixes the object, actuator errors and disturbance. Controllers compared
on the same seed face exactly the same scenario, which makes comparisons paired.
"""

from __future__ import annotations

import dataclasses
from enum import StrEnum

import numpy as np

from tactile_intelligence.config import (
    ControllerConfig,
    DisturbanceConfig,
    ExperimentConfig,
    GripperConfig,
    ObjectConfig,
    ObjectShape,
)

SHAPES: tuple[ObjectShape, ...] = ("cuboid", "cylinder", "sphere")
SPLIT_SIZE = 10_000


class Split(StrEnum):
    DEVELOPMENT = "development"
    TUNING = "tuning"
    HELD_OUT = "held_out"


def split_seed(split: Split, index: int, *, allow_held_out: bool = False) -> int:
    """Map a split-local index to a global seed; the splits never overlap."""
    if not 0 <= index < SPLIT_SIZE:
        raise ValueError(f"index must be in [0, {SPLIT_SIZE}), got {index}")
    if split is Split.HELD_OUT and not allow_held_out:
        raise PermissionError("held-out scenarios are reserved for the final evaluation")
    return list(Split).index(split) * SPLIT_SIZE + index


def sample_scenario(seed: int, *, calibrated: bool) -> ExperimentConfig:
    """Draw a scenario.

    ``calibrated`` only sets the drive's effort gain to exactly 1. Every other
    property is drawn identically, so both conditions share their scenarios.
    """
    rng = np.random.default_rng(seed)
    shape = SHAPES[int(rng.integers(len(SHAPES)))]
    width = float(rng.uniform(0.04, 0.07))
    height = float(rng.uniform(0.06, 0.10))
    size = {"cuboid": (width, 0.05, height), "cylinder": (width, height), "sphere": (width,)}
    obj = ObjectConfig(
        shape,
        size[shape],
        mass_kg=float(rng.uniform(0.1, 0.8)),
        friction=float(rng.uniform(0.3, 0.9)),
    )
    gain = float(np.clip(rng.normal(1.0, 0.1), 0.75, 1.25))
    loss = float(rng.uniform(0.0, 1.0))
    # Pull anywhere in the lower half of the pad plane.
    angle, pull = float(rng.uniform(0, np.pi)), float(rng.uniform(0.0, 4.0))
    disturbance = DisturbanceConfig(
        start_s=0.3,
        duration_s=float(rng.uniform(0.1, 0.4)),
        force_n=(0.0, pull * float(np.cos(angle)), -pull * float(np.sin(angle))),
        shape="half_sine",
    )
    return ExperimentConfig(
        name=f"scenario-{seed}",
        object=obj,
        gripper=GripperConfig(effort_gain=1.0 if calibrated else gain, friction_loss_n=loss),
        disturbances=(disturbance,),
    )


def with_controller(scenario: ExperimentConfig, controller: ControllerConfig) -> ExperimentConfig:
    return dataclasses.replace(scenario, controller=controller)
