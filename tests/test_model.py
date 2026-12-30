from __future__ import annotations

import dataclasses

import numpy as np
import pytest
from helpers import config_for

from tactile_intelligence.config import (
    ContactConfig,
    ExperimentConfig,
    GripperConfig,
    ObjectConfig,
    SolverConfig,
)
from tactile_intelligence.environments.base import EnvironmentCommand
from tactile_intelligence.environments.bench import GripperBench
from tactile_intelligence.simulation.model import OBJECT, build_model
from tactile_intelligence.simulation.objects import principal_inertia


@pytest.mark.parametrize(
    ("config", "expected"),
    [
        (ObjectConfig("cuboid", (0.02, 0.04, 0.06), 1.2), (5.2e-4, 4.0e-4, 2.0e-4)),
        (ObjectConfig("cylinder", (0.04, 0.06), 1.2), (4.8e-4, 4.8e-4, 2.4e-4)),
        (ObjectConfig("sphere", (0.05,), 1.0), (2.5e-4, 2.5e-4, 2.5e-4)),
        (ObjectConfig("sphere", (0.05,), inertia_kg_m2=(1.0, 2.0, 2.5)), (1.0, 2.0, 2.5)),
    ],
)
def test_principal_inertia(config: ObjectConfig, expected: tuple[float, ...]) -> None:
    assert principal_inertia(config) == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize("shape", ["cuboid", "cylinder", "sphere"])
def test_object_properties_reach_the_compiled_model(shape: str) -> None:
    config = config_for(shape, object={"mass_kg": 0.42, "friction": 0.37})
    model = build_model(config)
    assert model.body(OBJECT).mass[0] == pytest.approx(0.42)
    assert sorted(model.body(OBJECT).inertia) == pytest.approx(
        sorted(principal_inertia(config.object))
    )
    assert model.geom(OBJECT).friction[0] == pytest.approx(0.37)


def test_centres_of_mass_coincide_with_the_geometry() -> None:
    """Regression: an unset MjSpec ipos put the object's mass above its geometry."""
    model = build_model(ExperimentConfig())
    for name in (OBJECT, "carriage", "left_finger", "right_finger"):
        assert model.body(name).ipos == pytest.approx([0, 0, 0], abs=1e-12)
    for name in ("left_pad", "right_pad"):
        assert model.body(name).ipos == pytest.approx(model.geom(name).pos)


def test_solver_settings_reach_the_compiled_model() -> None:
    config = ExperimentConfig(
        solver=SolverConfig(
            timestep_s=0.002, cone="pyramidal", impratio=3.0, noslip_iterations=4, gravity_m_s2=1.6
        ),
        contact=ContactConfig(time_constant_s=0.01),
    )
    model = build_model(config)
    assert model.opt.timestep == 0.002
    assert model.opt.cone == 0
    assert model.opt.impratio == 3.0
    assert model.opt.noslip_iterations == 4
    assert model.opt.gravity[2] == -1.6
    assert model.geom(OBJECT).solref[0] == 0.01


def test_object_rests_undisturbed_while_the_gripper_is_open() -> None:
    bench = GripperBench(ExperimentConfig())
    start = bench.ground_truth().object_position_m
    for _ in range(500):
        bench.step(EnvironmentCommand(-2.0, 0.0), np.zeros(6))
    truth = bench.ground_truth()
    assert truth.object_position_m == pytest.approx(start, abs=1e-4)
    assert truth.pad_contacts == ((), ())
    assert sum(c.normal_force_n for c in truth.support_contacts) == pytest.approx(
        0.3 * 9.81, rel=1e-3
    )


def test_fingers_stay_symmetric_and_opening_is_reported() -> None:
    bench = GripperBench(ExperimentConfig())
    for _ in range(700):
        bench.step(EnvironmentCommand(10.0, 0.0), np.zeros(6))
    left, right = (bench.data.joint(f"{side}_finger").qpos[0] for side in ("left", "right"))
    assert left == pytest.approx(right, abs=1e-5)
    # At 10 N each compliant pad is compressed by about 1.5 mm.
    assert bench.observe().opening_m == pytest.approx(0.05 - 2 * 0.0015, abs=2e-4)


@pytest.mark.parametrize("gain", [0.8, 1.0, 1.2])
def test_effort_gain_and_friction_loss_bound_the_contact_force(gain: float) -> None:
    config = dataclasses.replace(ExperimentConfig(), gripper=GripperConfig(effort_gain=gain))
    bench = GripperBench(config)
    for _ in range(700):
        bench.step(EnvironmentCommand(10.0, 0.0), np.zeros(6))
    truth = bench.ground_truth()
    assert truth.grip_actuator_force_n == pytest.approx(10 * gain)
    for contacts in truth.pad_contacts:
        force = sum(c.normal_force_n for c in contacts)
        assert abs(force - 10 * gain) <= config.gripper.friction_loss_n + 0.01


def test_carriage_tracks_the_lift_reference() -> None:
    bench = GripperBench(ExperimentConfig())
    for _ in range(500):
        bench.step(EnvironmentCommand(-2.0, 0.05), np.zeros(6))
    assert bench.data.joint("lift").qpos[0] == pytest.approx(0.05, abs=5e-4)
    # The servo carries 1.34 kg of carriage, fingers and pads.
    assert bench.ground_truth().lift_actuator_force_n == pytest.approx(1.34 * 9.81, rel=1e-3)
