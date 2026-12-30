"""The simulated grasp must reproduce the rigid-body Coulomb model.

Each test brackets an analytical limit: just inside it the grasp holds, just
outside it fails. docs/phase_01_report.md has the finer measurements.
"""

from __future__ import annotations

import dataclasses
import math

import numpy as np
import pytest
from helpers import GRAVITY, SHAPES

from tactile_intelligence.analysis.friction import (
    minimum_grip_force,
    sliding_acceleration,
    tangential_load,
    torsional_capacity,
)
from tactile_intelligence.config import (
    ControllerConfig,
    DisturbanceConfig,
    ExperimentConfig,
    GripperConfig,
    ObjectConfig,
    SolverConfig,
)
from tactile_intelligence.experiments.episode import EpisodeResult, run_episode
from tactile_intelligence.experiments.metrics import Outcome
from tactile_intelligence.experiments.sequence import peak_lift_acceleration

pytestmark = pytest.mark.physics


def grasp(
    obj: ObjectConfig,
    force_n: float,
    disturbances: tuple[DisturbanceConfig, ...] = (),
    solver: SolverConfig | None = None,
) -> EpisodeResult:
    """Run C0 with a frictionless drive, so effort equals contact force."""
    return run_episode(
        ExperimentConfig(
            solver=solver or SolverConfig(),
            object=obj,
            gripper=GripperConfig(friction_loss_n=0.0),
            controller=ControllerConfig(target_force_n=force_n),
            disturbances=disturbances,
        )
    )


def test_analytical_helpers() -> None:
    assert tangential_load(0.5, 10.0, 2.0) == pytest.approx(6.0)
    assert tangential_load(0.4, 10.0, 0.0, (99.0, 3.0, 0.0)) == pytest.approx(5.0)
    assert minimum_grip_force(6.0, 0.5) == pytest.approx(6.0)
    assert sliding_acceleration(0.5, 10.0, 0.5, 2.0) == pytest.approx(6.0)
    assert sliding_acceleration(0.5, 10.0, 0.5, 50.0) == 0.0
    assert torsional_capacity(10.0, 0.005) == pytest.approx(0.1)


@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize(("mass", "friction"), [(0.1, 0.3), (0.3, 0.5), (0.6, 0.8)])
def test_minimum_lifting_force(shape: str, mass: float, friction: float) -> None:
    obj = dataclasses.replace(SHAPES[shape], mass_kg=mass, friction=friction)
    peak = peak_lift_acceleration(ExperimentConfig().sequence)
    needed = minimum_grip_force(tangential_load(mass, GRAVITY, peak), friction)
    assert grasp(obj, 1.03 * needed).metrics.outcome is Outcome.HELD
    # Below the static requirement the object must fall, not creep.
    static = minimum_grip_force(tangential_load(mass, GRAVITY), friction)
    assert grasp(obj, 0.97 * static).metrics.outcome is Outcome.DROPPED


@pytest.mark.parametrize(
    "direction", [(0.0, 1.0, 0.0), (0.0, 0.0, -1.0), (0.0, 0.6, -0.8), (0.0, 0.0, 1.0)]
)
def test_disturbance_limit_depends_on_direction(direction: tuple[float, float, float]) -> None:
    """A sideways pull adds to gravity as a vector, a downward one as a scalar."""
    obj, grip = SHAPES["cuboid"], 8.0
    capacity, weight = 2 * obj.friction * grip, obj.mass_kg * GRAVITY
    _, y, z = direction
    # Solve |weight + f * direction| = capacity for f.
    limit = weight * z + math.sqrt((weight * z) ** 2 + capacity**2 - weight**2)
    outcomes = []
    for scale in (0.95, 1.10):
        pull = scale * limit
        disturbance = DisturbanceConfig(0.2, 0.3, (0.0, pull * y, pull * z))
        outcomes.append(grasp(obj, grip, (disturbance,)).metrics.outcome)
    assert outcomes[0] is Outcome.HELD
    assert outcomes[1] is not Outcome.HELD


def test_closing_axis_force_shifts_load_between_the_fingers() -> None:
    result = grasp(SHAPES["cuboid"], 10.0, (DisturbanceConfig(0.2, 0.5, (4.0, 0.0, 0.0)),))
    left, right = result.trace["truth/pad_normal_n"][1800]
    assert right - left == pytest.approx(4.0, abs=0.05)
    assert left + right == pytest.approx(20.0, abs=0.05)
    assert result.metrics.outcome is Outcome.HELD


@pytest.mark.parametrize(
    ("pull_n", "grip_n", "normal_rise"),
    [
        (2.0, 4.7, 0.08),  # 5 % overload: slow slip
        # A violent slip pushes the damped fingers apart and raises the normal
        # force by over a third. This is a known artefact of the contact model.
        (8.0, 6.0, 0.45),
    ],
)
def test_sliding_object_accelerates_as_coulomb_friction_predicts(
    pull_n: float, grip_n: float, normal_rise: float
) -> None:
    """Slide clear of the support, using the measured normal force."""
    obj = SHAPES["cuboid"]
    result = grasp(obj, grip_n, (DisturbanceConfig(0.2, 0.5, (0.0, 0.0, -pull_n)),))
    trace = result.trace
    offset = trace["truth/object_in_gripper_m"][:, 2]
    sliding = (np.abs(offset - offset[1500]) > 5e-4) & (np.abs(offset - offset[1500]) < 8e-3)
    sliding &= trace["truth/external_wrench"][:, 2] < 0
    assert sliding.sum() > 15
    normal = float(trace["truth/pad_normal_n"][sliding].mean())
    effective_gravity = GRAVITY + pull_n / obj.mass_kg
    expected = sliding_acceleration(obj.mass_kg, effective_gravity, obj.friction, normal)
    measured = -float(trace["truth/object_acceleration_m_s2"][sliding, 2].mean())
    assert measured == pytest.approx(expected, rel=0.02, abs=0.02)
    assert grip_n <= normal <= grip_n * (1 + normal_rise)
    # Contact is never interrupted while sliding: the pad does not chatter.
    assert (trace["truth/pad_normal_n"][sliding] > 0.9 * grip_n).all()


def test_torsional_limit_of_a_point_contact() -> None:
    """Twisting a sphere about the closing axis fails at the friction ellipse."""
    obj, grip = SHAPES["sphere"], 15.0
    shear = tangential_load(obj.mass_kg, GRAVITY) / (2 * obj.friction * grip)
    limit = torsional_capacity(grip, 0.005) * math.sqrt(1 - shear**2)
    rotations = []
    for scale in (0.9, 1.15):
        twist = DisturbanceConfig(0.2, 0.2, torque_n_m=(scale * limit, 0.0, 0.0))
        rotations.append(grasp(obj, grip, (twist,)).metrics.max_rotation_rad)
    assert rotations[0] < 0.01
    assert rotations[1] > 0.1


@pytest.mark.parametrize("timestep", [0.0005, 0.001, 0.002])
def test_friction_limit_is_insensitive_to_the_timestep(timestep: float) -> None:
    solver = SolverConfig(timestep_s=timestep)
    obj = SHAPES["cuboid"]
    peak = peak_lift_acceleration(ExperimentConfig().sequence)
    needed = minimum_grip_force(tangential_load(obj.mass_kg, GRAVITY, peak), obj.friction)
    static = minimum_grip_force(tangential_load(obj.mass_kg, GRAVITY), obj.friction)
    assert grasp(obj, 1.03 * needed, solver=solver).metrics.outcome is Outcome.HELD
    assert grasp(obj, 0.97 * static, solver=solver).metrics.outcome is Outcome.DROPPED


def test_noslip_solver_is_what_prevents_creep() -> None:
    """Without it a grasp 50 % above the friction limit creeps measurably."""
    obj = SHAPES["cuboid"]
    force = 1.5 * minimum_grip_force(tangential_load(obj.mass_kg, GRAVITY), obj.friction)
    creep = {
        iterations: grasp(
            obj, force, solver=SolverConfig(noslip_iterations=iterations)
        ).metrics.max_displacement_m
        for iterations in (0, 10)
    }
    assert creep[10] < 1e-5
    assert creep[0] > 20 * creep[10]


def test_lifting_does_not_move_the_object_in_the_hand() -> None:
    """Regression: implicit integration of the carriage servo's damping made the
    object lag the gripper by one timestep of travel, 0.3 mm at 0.3 m/s."""
    assert grasp(SHAPES["cuboid"], 10.0).metrics.max_displacement_m < 1e-5
