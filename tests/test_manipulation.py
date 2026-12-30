"""Whole tasks in the Panda cell: sequence, sensors, failures and determinism."""

from __future__ import annotations

import dataclasses
from typing import Any

import numpy as np
import pytest

from tactile_intelligence.config import (
    ControllerConfig,
    ExperimentConfig,
    GripperConfig,
    ManipulationConfig,
    MotionConfig,
    RigConfig,
    TaskConfig,
    Vector3,
)
from tactile_intelligence.environments.base import ArmReference, EnvironmentCommand
from tactile_intelligence.environments.panda_cell import PandaCell
from tactile_intelligence.experiments.manipulation import (
    CARRY,
    ManipulationResult,
    Stage,
    Status,
    run_manipulation,
)
from tactile_intelligence.experiments.metrics import Outcome
from tactile_intelligence.robot.panda import ARM_ACTUATORS, ARM_JOINTS, HOME
from tactile_intelligence.simulation.library import LIBRARY

PICK_AND_PLACE = (
    MotionConfig("lift", 0.8, (0.0, 0.0, 0.20)),
    MotionConfig("transport", 1.0, (0.0, 0.44, 0.0)),
    MotionConfig("hold", 0.3),
    MotionConfig("place", 0.8, (0.0, 0.0, -0.198)),
)


def manipulation(
    name: str = "cuboid", target_n: float = 15.0, episode: Any = None, **task: Any
) -> ManipulationConfig:
    task.setdefault("motions", PICK_AND_PLACE)
    return ManipulationConfig(
        ExperimentConfig(
            object=LIBRARY[name],
            gripper=GripperConfig(max_opening_m=0.08),
            controller=ControllerConfig("c1_force", target_n),
            **(episode or {}),
        ),
        TaskConfig(**task),
    )


def hold_task(*motions: MotionConfig, **changes: Any) -> dict[str, Any]:
    lift = MotionConfig("lift", 0.8, (0.0, 0.15, 0.20))
    return {"motions": (lift, *motions), "start_at_grasp": True, "release": False, **changes}


@pytest.fixture(scope="module")
def nominal() -> ManipulationResult:
    return run_manipulation(manipulation())


def test_pick_and_place_runs_through_every_stage(nominal: ManipulationResult) -> None:
    assert nominal.status is Status.COMPLETED
    assert nominal.returned_home
    assert nominal.trace is not None
    assert nominal.metrics is not None
    trace = nominal.trace
    stages = trace["phase"][np.flatnonzero(np.diff(trace["phase"], prepend=-1))]
    assert [Stage(int(s)) for s in stages] == [
        Stage.SETTLE,
        Stage.APPROACH,
        Stage.GRASP,
        Stage.LIFT,
        Stage.TRANSPORT,
        Stage.HOLD,
        Stage.PLACE,
        Stage.RELEASE,
        Stage.RETREAT,
        Stage.HOME,
    ]
    assert nominal.metrics.outcome is Outcome.HELD
    assert trace["truth/object_position_m"][-1] == pytest.approx([0.5, 0.22, 0.09], abs=3e-3)
    assert trace["robot/joint_position"][-1] == pytest.approx(HOME, abs=2e-3)


def test_arm_tracks_its_reference_within_limits(nominal: ManipulationResult) -> None:
    trace = nominal.trace
    assert trace is not None
    error = np.abs(trace["robot/joint_position"] - trace["robot/joint_reference"])
    assert error.max() < 5e-3
    assert (np.abs(trace["robot/joint_torque"]) < [87, 87, 87, 87, 12, 12, 12]).all()
    assert not trace["robot/other_contacts"].any()


@pytest.mark.parametrize("name", [n for n in LIBRARY if n != "cuboid"])
def test_every_library_object_can_be_moved(name: str) -> None:
    result = run_manipulation(manipulation(name, 25.0))
    assert result.status is Status.COMPLETED
    # Neither the palm nor a finger plate touches the object.
    assert result.trace is not None
    assert not result.trace["robot/other_contacts"].any()
    assert result.metrics is not None
    assert result.metrics.outcome is Outcome.HELD


def test_a_weak_grip_drops_the_object_and_the_arm_recovers() -> None:
    result = run_manipulation(manipulation(target_n=2.0))
    assert result.status is Status.DROPPED
    assert result.returned_home
    assert result.trace is not None
    assert Stage(int(result.trace["phase"][-1])) is Stage.HOME
    assert not np.isin(result.trace["phase"], (Stage.TRANSPORT,)).any()


def test_a_missed_grasp_is_retried_a_bounded_number_of_times() -> None:
    # The pads close 60 mm beside the object's centre, where there is nothing.
    result = run_manipulation(manipulation(grasp_offset_m=(0.06, 0.0), max_attempts=2))
    assert result.status is Status.NOT_GRASPED
    assert result.attempts == 2
    assert result.metrics is None
    assert result.returned_home


def test_an_unreachable_goal_is_rejected_before_any_motion() -> None:
    far = (*PICK_AND_PLACE[:1], MotionConfig("transport", 2.0, (0.6, 0.0, 0.0)))
    result = run_manipulation(manipulation(motions=far))
    assert result.status is Status.UNREACHABLE
    assert result.trace is None
    assert "no solution" in result.detail or "limit" in result.detail


def test_an_arm_that_cannot_follow_is_stopped() -> None:
    config = manipulation()
    cell = PandaCell(config)
    # The shoulder motor turns too weak to carry the arm.
    cell.model.actuator(ARM_ACTUATORS[1]).forcerange = [-5, 5]
    result = run_manipulation(config, cell)
    assert result.status is Status.ARM_FAULT
    assert "joint" in result.detail
    assert not result.returned_home


def test_an_invalid_state_is_a_fault() -> None:
    config = manipulation()
    cell = PandaCell(config)
    shoulder = int(cell.model.joint(ARM_JOINTS[0]).qposadr[0])
    steps = iter(range(10**6))

    def corrupt() -> bool:
        if next(steps) == 200:
            cell.data.qpos[shoulder] = np.nan
        return True

    result = run_manipulation(config, cell, corrupt)
    assert result.status is Status.ARM_FAULT


def test_repeated_tasks_are_bitwise_identical(nominal: ManipulationResult) -> None:
    cell = PandaCell(nominal.config)
    first, second = (run_manipulation(nominal.config, cell) for _ in range(2))
    assert nominal.trace is not None
    assert first.trace is not None
    assert second.trace is not None
    assert first.trace.digest == second.trace.digest == nominal.trace.digest


def test_disturbance_rig_pushes_the_object_through_contact() -> None:
    task = hold_task(MotionConfig("hold", 1.2), rig=RigConfig(6.0))
    # Lift to the rig's axis, in front of its retracted tip.
    task["motions"] = (MotionConfig("lift", 1.0, (0.05, 0.22, 0.21)), task["motions"][1])
    result = run_manipulation(manipulation(target_n=20.0, **task))
    assert result.trace is not None
    assert result.metrics is not None
    force = result.trace["truth/support_normal_n"][result.trace["phase"] == Stage.HOLD]
    assert force.max() > 5.5
    assert result.metrics.outcome is Outcome.HELD


@pytest.mark.physics
@pytest.mark.parametrize(
    "motion",
    [
        MotionConfig("transport", 0.7, (0.0, 0.25, 0.0)),
        MotionConfig("transport", 0.7, (0.12, 0.0, 0.0)),
        MotionConfig("rotate", 0.8, rotation_rad=(0.0, 0.7, 0.0)),
        MotionConfig("rotate", 0.8, rotation_rad=(0.0, 0.0, 1.0)),
    ],
    ids=["along closing axis", "across", "tilt", "turn"],
)
def test_a_firmly_held_object_does_not_move_in_the_hand(motion: MotionConfig) -> None:
    config = manipulation(**hold_task(motion))
    held = run_manipulation(config)
    assert held.metrics is not None
    assert held.metrics.max_displacement_m < 1e-5
    # Without the correction MuJoCo's contacts creep, although friction is ample.
    raw = run_manipulation(dataclasses.replace(config, correct_contact_bias=False))
    assert raw.metrics is not None
    assert raw.metrics.max_friction_utilisation < 0.3
    assert raw.metrics.max_displacement_m > 20 * held.metrics.max_displacement_m


@pytest.mark.physics
def test_forces_balance_the_objects_motion() -> None:
    """Newton's law for the object during an accelerated, tilted transport."""
    config = manipulation(
        **hold_task(MotionConfig("transport", 0.7, (0.0, 0.2, 0.0), (0.3, 0.0, 0.4)))
    )
    trace = run_manipulation(config).trace
    assert trace is not None
    carry = np.isin(trace["phase"], CARRY) & (trace["truth/support_normal_n"] == 0)
    forces = trace["truth/pad_force_n"][carry]
    weight = np.array([0.0, 0.0, -9.81 * config.episode.object.mass_kg])
    expected = config.episode.object.mass_kg * trace["truth/object_acceleration_m_s2"][carry]
    assert forces[:, :3] + forces[:, 3:] + weight == pytest.approx(expected, abs=1e-6)


@pytest.mark.physics
def test_load_cells_match_the_contacts_in_a_tilted_gripper() -> None:
    """Sensor-frame check: pad axes follow the gripper, and only the pads' weight remains.

    After a turn of the gripper the tare no longer matches the direction of gravity, so
    an error of up to twice the pad's weight (0.4 N) is expected, as on a real cell.
    """
    tilt = (0.6, 0.0, 0.0)
    config = manipulation(
        **hold_task(MotionConfig("rotate", 0.8, rotation_rad=tilt), MotionConfig("hold", 0.4))
    )
    trace = run_manipulation(config).trace
    assert trace is not None
    rotation = trace["robot/gripper_rotation"][-1].reshape(3, 3)
    pad_weight = config.episode.gripper.pad_mass_kg * 9.81
    for finger, sign in ((0, 1.0), (1, -1.0)):
        axes = rotation @ np.diag([sign, sign, 1.0])
        force = axes.T @ trace["truth/pad_force_n"][-1, 3 * finger : 3 * finger + 3]
        # Finger on pad = pad on object - pad weight; the tare removed the upright weight.
        weight = axes.T @ np.array([0, 0, pad_weight]) - np.array([0, 0, pad_weight])
        reading = np.array(
            [
                trace["obs/normal_n"][-1, finger],
                *trace["obs/shear_n"][-1, 2 * finger : 2 * finger + 2],
            ]
        )
        assert reading == pytest.approx(force + weight, abs=5e-3)
        assert np.linalg.norm(weight) > 0.05


def test_visual_geometry_does_not_change_the_physics() -> None:
    config = manipulation(**hold_task(MotionConfig("transport", 0.7, (0.0, 0.2, 0.0))))
    plain = run_manipulation(config)
    decorated = run_manipulation(config, PandaCell(config, visuals=True))
    assert plain.trace is not None
    assert decorated.trace is not None
    assert plain.trace.digest == decorated.trace.digest


def test_the_cell_reports_robot_collisions() -> None:
    cell = PandaCell(manipulation())
    assert cell.robot_contacts() == []
    bent = np.array(HOME)
    bent[1] = 1.2  # upper arm forward and down: the hand meets the bench
    cell.reset(bent)
    command = EnvironmentCommand(0.0, arm=ArmReference(bent, np.zeros(7), np.zeros(7)))
    cell.step(command, np.zeros(6))
    assert cell.robot_contacts()


def test_the_cell_needs_an_arm_reference() -> None:
    with pytest.raises(ValueError, match="arm reference"):
        PandaCell(manipulation()).step(EnvironmentCommand(0.0, 0.0), np.zeros(6))


@pytest.mark.parametrize(
    "changes",
    [
        {"motions": ()},
        {"motions": (MotionConfig("hold", 0.1),)},
        {"rig": RigConfig(5.0), "motions": (MotionConfig("lift", 0.5, (0.0, 0.0, 0.1)),)},
    ],
)
def test_inconsistent_tasks_are_rejected(changes: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        TaskConfig(**changes)


def test_a_moving_hold_is_rejected() -> None:
    shift: Vector3 = (0.0, 0.1, 0.0)
    with pytest.raises(ValueError, match="hold"):
        MotionConfig("hold", 0.5, shift)
