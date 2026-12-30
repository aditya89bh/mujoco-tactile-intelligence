"""Shared configurations and stepping helpers."""

from __future__ import annotations

import dataclasses
from collections.abc import Iterator
from typing import Any

import numpy as np

from tactile_intelligence.config import ExperimentConfig, ObjectConfig
from tactile_intelligence.environments.base import EnvironmentCommand, GroundTruth
from tactile_intelligence.environments.bench import GripperBench
from tactile_intelligence.interfaces import FloatArray

GRAVITY = 9.81
SHAPES = {
    "cuboid": ObjectConfig("cuboid", (0.05, 0.05, 0.08)),
    "cylinder": ObjectConfig("cylinder", (0.05, 0.09)),
    "sphere": ObjectConfig("sphere", (0.05,)),
}


def config_for(shape: str, **changes: Any) -> ExperimentConfig:
    obj = dataclasses.replace(SHAPES[shape], **changes.pop("object", {}))
    return ExperimentConfig(object=obj, **changes)


def grasp_and_lift(
    config: ExperimentConfig,
    effort_n: float,
    steps: int = 1600,
    wrench: FloatArray | None = None,
    lift_m: float = 0.06,
) -> Iterator[tuple[GripperBench, GroundTruth]]:
    """Close at constant effort, lift at constant speed, then apply a wrench."""
    bench = GripperBench(config)
    load = np.zeros(6) if wrench is None else wrench
    dt = bench.timestep_s
    for _ in range(steps):
        t = bench.time_s
        lift = lift_m * min(1.0, max(0.0, (t - 0.6) / 0.4))
        active = load if t > 1.2 else np.zeros(6)
        bench.step(EnvironmentCommand(effort_n, lift), active)
        yield bench, bench.ground_truth()
    assert abs(bench.time_s - steps * dt) < 1e-9


def total(vectors: list[FloatArray]) -> FloatArray:
    return np.sum(vectors, axis=0) if vectors else np.zeros(3)
