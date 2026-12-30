from __future__ import annotations

import dataclasses
import json
from pathlib import Path
from typing import Any

import pytest

from tactile_intelligence.config import (
    ControllerConfig,
    ExperimentConfig,
    ObjectConfig,
    SolverConfig,
    config_from_dict,
    load_config,
)

CONFIGS = sorted((Path(__file__).parents[1] / "configs").glob("*.toml"))


def test_dictionary_round_trip_preserves_the_digest() -> None:
    config = ExperimentConfig(
        object=ObjectConfig("sphere", (0.06,), inertia_kg_m2=(1.0, 1.0, 1.0))
    )
    loaded = config_from_dict(json.loads(json.dumps(config.to_dict())))
    assert loaded == config
    assert loaded.digest == config.digest


def test_digest_ignores_the_name_but_not_the_physics() -> None:
    base = ExperimentConfig()
    assert dataclasses.replace(base, name="other").digest == base.digest
    changed = dataclasses.replace(base, solver=SolverConfig(impratio=1.0))
    assert changed.digest != base.digest


@pytest.mark.parametrize(
    ("values", "message"),
    [
        ({"objekt": {}}, "unknown keys"),
        ({"object": {"shape": "cone"}}, "must be one of"),
        ({"object": {"mass_kg": "heavy"}}, "must be float"),
        ({"object": {"mass_kg": True}}, "must be float"),
        ({"object": {"mass_kg": -1.0}}, "must be positive"),
        ({"object": {"mass_kg": float("nan")}}, "must be positive"),
        ({"object": {"shape": "sphere"}}, "needs 1 dimensions"),
        ({"object": {"inertia_kg_m2": [1.0, 1.0, 3.0]}}, "triangle inequality"),
        ({"object": {"size_m": [0.2, 0.05, 0.08]}}, "too wide"),
        ({"object": {"size_m": [0.05, 0.05, 0.02]}}, "too low"),
        ({"solver": {"noslip_iterations": 1.5}}, "must be int"),
        ({"contact": {"time_constant_s": 0.0015}}, "twice the timestep"),
        ({"controller": {"period_s": 0.0015}}, "whole multiple"),
        ({"controller": {"target_force_n": 100}}, "exceeds"),
        ({"disturbances": [{"force_n": [1.0]}]}, "must have 3 elements"),
        ({"disturbances": {}}, "must be an array"),
        ({"solver": 3}, "must be a table"),
    ],
)
def test_invalid_configurations_are_rejected(values: dict[str, Any], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        config_from_dict(values)


def test_integers_are_accepted_for_floats() -> None:
    config = config_from_dict({"controller": {"target_force_n": 12}})
    assert config.controller == ControllerConfig(target_force_n=12.0)
    assert isinstance(config.controller.target_force_n, float)


@pytest.mark.parametrize("path", CONFIGS, ids=lambda p: p.stem)
def test_committed_configurations_load(path: Path) -> None:
    assert load_config(path).name == path.stem
