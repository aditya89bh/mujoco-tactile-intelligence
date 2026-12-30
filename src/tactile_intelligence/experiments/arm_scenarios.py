"""Seeded scenarios for the arm benchmark; see docs/baseline_evaluation_protocol.md."""

from __future__ import annotations

import dataclasses
import math
from typing import Literal, get_args

import numpy as np

from tactile_intelligence.config import (
    ControllerConfig,
    DisturbanceConfig,
    ExperimentConfig,
    GripperConfig,
    ManipulationConfig,
    MotionConfig,
    ObjectConfig,
    SpeedProfile,
    TaskConfig,
)
from tactile_intelligence.experiments.scenarios import SHAPES, Split, split_seed

Family = Literal[
    "static", "transport", "profile", "orientation", "off_centre", "disturbance", "combined"
]
FAMILIES: tuple[Family, ...] = get_args(Family)
# Seeds per family within a split. ``profile`` reuses the seeds of ``transport``.
BLOCK = 100

# Ends in the middle of the workspace, 0.12 m short of the robot's centre plane.
LIFT = MotionConfig("lift", 1.0, (0.0, 0.10, 0.25))
HOLD_S = 0.4
DISTURBED_HOLD_S = 0.8


def scenario_seed(split: Split, family: Family, index: int) -> int:
    """Seed of one scenario; the held-out split is refused."""
    if not 0 <= index < BLOCK:
        raise ValueError(f"index must be in [0, {BLOCK}), got {index}")
    block = FAMILIES.index("transport" if family == "profile" else family)
    return split_seed(split, block * BLOCK + index)


def sample_arm_scenario(seed: int, family: Family) -> ManipulationConfig:
    """Draw object, drive errors, motion and disturbance.

    Every family draws all quantities in the same order and then uses what it needs, so
    ``transport`` and ``profile`` differ only in the speed profile.
    """
    rng = np.random.default_rng(seed)
    cuboids_only = family in ("off_centre", "combined")
    drawn = SHAPES[int(rng.integers(len(SHAPES)))]
    shape = "cuboid" if cuboids_only else drawn
    width, height = float(rng.uniform(0.04, 0.065)), float(rng.uniform(0.06, 0.10))
    size = {"cuboid": (width, 0.05, height), "cylinder": (width, height), "sphere": (width,)}
    obj = ObjectConfig(
        shape,
        size[shape],
        mass_kg=float(rng.uniform(0.2, 1.0)),
        friction=float(rng.uniform(0.2, 0.7)),
    )
    gripper = GripperConfig(
        max_opening_m=0.08,
        effort_gain=float(np.clip(rng.normal(1.0, 0.1), 0.75, 1.25)),
        friction_loss_n=float(rng.uniform(0.0, 1.0)),
    )

    along, across = float(rng.uniform(0.10, 0.20)), float(rng.uniform(-0.05, 0.05))
    trapezoidal = bool(rng.integers(2))
    speed: SpeedProfile = "minimum_jerk"
    if family == "profile" or (family == "combined" and trapezoidal):
        speed = "trapezoidal"
    move = MotionConfig(
        "transport", float(rng.uniform(0.5, 0.9)), (across, along, 0.0), speed=speed
    )
    angle = math.radians(float(rng.uniform(15, 40))) * float(rng.choice([-1, 1]))
    # About world x the closing axis tilts; about world y the pads turn in their plane.
    axis = (angle, 0.0, 0.0) if rng.integers(2) else (0.0, angle, 0.0)
    turn = MotionConfig("rotate", 0.8, rotation_rad=axis)
    offset = float(rng.uniform(-0.012, 0.012))
    direction, pull = float(rng.uniform(0, math.pi)), float(rng.uniform(2.0, 8.0))
    push = DisturbanceConfig(
        start_s=0.3,
        duration_s=float(rng.uniform(0.1, 0.4)),
        # The pad plane is the world's xz plane until the gripper turns.
        force_n=(pull * math.cos(direction), 0.0, -pull * math.sin(direction)),
        shape="half_sine",
    )

    hold, long_hold = MotionConfig("hold", HOLD_S), MotionConfig("hold", DISTURBED_HOLD_S)
    motions: dict[Family, tuple[MotionConfig, ...]] = {
        "static": (LIFT, hold),
        "transport": (LIFT, move, hold),
        "profile": (LIFT, move, hold),
        "orientation": (LIFT, turn, hold),
        "off_centre": (LIFT, hold),
        "disturbance": (LIFT, long_hold),
        "combined": (LIFT, move, long_hold, turn, hold),
    }
    return ManipulationConfig(
        ExperimentConfig(
            name=f"{family}-{seed}",
            object=obj,
            gripper=gripper,
            disturbances=(push,) if family in ("disturbance", "combined") else (),
        ),
        TaskConfig(
            grasp_offset_m=(offset if cuboids_only else 0.0, 0.0),
            motions=motions[family],
            grasp_s=1.2,
            start_at_grasp=True,
            release=False,
        ),
    )


def with_arm_controller(
    scenario: ManipulationConfig, controller: ControllerConfig
) -> ManipulationConfig:
    episode = dataclasses.replace(scenario.episode, controller=controller)
    return dataclasses.replace(scenario, episode=episode)
