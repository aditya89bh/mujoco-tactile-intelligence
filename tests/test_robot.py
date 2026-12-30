"""Kinematics, trajectories and limits of the Panda, without contacts."""

from __future__ import annotations

import itertools

import numpy as np
import pytest

from tactile_intelligence.config import ManipulationConfig, SpeedProfile
from tactile_intelligence.environments.panda_cell import PandaCell
from tactile_intelligence.interfaces import FloatArray
from tactile_intelligence.robot.kinematics import (
    PandaKinematics,
    Pose,
    UnreachableError,
    rotation_matrix,
    rotation_vector,
)
from tactile_intelligence.robot.panda import (
    ACCELERATION_LIMITS,
    ARM_ACTUATORS,
    ARM_JOINTS,
    GRIPPER_IN_HAND,
    HAND,
    HOME,
    LINKS,
    TCP_OFFSET_M,
    VELOCITY_LIMITS,
    downward_grasp,
)
from tactile_intelligence.robot.trajectory import (
    LimitError,
    cartesian_move,
    check_limits,
    joint_move,
    profile,
    stop_from,
)

DT = 0.001


@pytest.fixture(scope="module")
def cell() -> PandaCell:
    return PandaCell(ManipulationConfig())


@pytest.fixture(scope="module")
def kinematics(cell: PandaCell) -> PandaKinematics:
    return cell.kinematics


def _urdf_forward(joints: FloatArray) -> tuple[FloatArray, FloatArray]:
    """Gripper pose from the joint origins in Franka's URDF, written out by hand.

    Source: franka_description/robots/common/franka_arm.xacro (franka_ros, develop) and
    the hand's mounting angle of -45 degrees about the flange.
    """
    quarter = np.pi / 2
    origins = [
        ((0.0, 0.0, 0.333), 0.0),
        ((0.0, 0.0, 0.0), -quarter),
        ((0.0, -0.316, 0.0), quarter),
        ((0.0825, 0.0, 0.0), quarter),
        ((-0.0825, 0.384, 0.0), -quarter),
        ((0.0, 0.0, 0.0), quarter),
        ((0.088, 0.0, 0.0), quarter),
    ]
    position, rotation = np.zeros(3), np.eye(3)
    for (xyz, roll), angle in zip(origins, joints, strict=True):
        position = position + rotation @ np.array(xyz)
        rotation = rotation @ rotation_matrix(np.array([roll, 0, 0]))
        rotation = rotation @ rotation_matrix(np.array([0, 0, angle]))
    position = position + rotation @ np.array([0, 0, 0.107])
    rotation = rotation @ rotation_matrix(np.array([0, 0, -np.pi / 4]))
    return position + rotation @ np.array([0, 0, TCP_OFFSET_M]), rotation @ GRIPPER_IN_HAND


def test_forward_kinematics_agrees_with_frankas_urdf(kinematics: PandaKinematics) -> None:
    rng = np.random.default_rng(1)
    for joints in rng.uniform(kinematics.lower, kinematics.upper, size=(50, 7)):
        pose = kinematics.forward(joints)
        position, rotation = _urdf_forward(joints)
        assert pose.position_m == pytest.approx(position, abs=1e-6)
        assert pose.rotation == pytest.approx(rotation, abs=1e-6)


def test_model_limits_are_frankas(cell: PandaCell, kinematics: PandaKinematics) -> None:
    lower = [-2.8973, -1.7628, -2.8973, -3.0718, -2.8973, -0.0175, -2.8973]
    upper = [2.8973, 1.7628, 2.8973, -0.0698, 2.8973, 3.7525, 2.8973]
    assert kinematics.lower == pytest.approx(lower)
    assert kinematics.upper == pytest.approx(upper)
    effort = [cell.model.actuator(n).forcerange.tolist() for n in ARM_ACTUATORS]
    assert effort == [[-e, e] for e in (87.0, 87.0, 87.0, 87.0, 12.0, 12.0, 12.0)]


def test_arm_keeps_menageries_masses_and_the_gripper_has_no_stray_armature(
    cell: PandaCell,
) -> None:
    masses = [cell.model.body(n).mass[0] for n in (*LINKS, HAND)]
    published = [0.629769, 4.970684, 0.646926, 3.228604, 3.587895, 1.225946, 1.666555]
    assert masses == pytest.approx([*published, 0.735522, 0.73])
    for name in ("left_finger", "right_finger"):
        assert cell.model.dof_armature[cell.model.joint(name).dofadr[0]] == 0
    for name in ARM_JOINTS:
        assert cell.model.dof_armature[cell.model.joint(name).dofadr[0]] == pytest.approx(0.1)


def test_home_points_the_gripper_down(kinematics: PandaKinematics) -> None:
    pose = kinematics.forward(HOME)
    assert pose.rotation == pytest.approx(downward_grasp(), abs=1e-6)
    assert pose.position_m[:2] == pytest.approx([0.3069, 0.0], abs=1e-4)


def test_jacobian_matches_finite_differences(kinematics: PandaKinematics) -> None:
    joints = HOME + 0.2
    jacobian, step = kinematics.jacobian(joints), 1e-6
    for index in range(7):
        change = np.zeros(7)
        change[index] = step
        ahead, behind = kinematics.forward(joints + change), kinematics.forward(joints - change)
        linear = (ahead.position_m - behind.position_m) / (2 * step)
        angular = rotation_vector(ahead.rotation @ behind.rotation.T) / (2 * step)
        assert jacobian[:, index] == pytest.approx([*linear, *angular], abs=1e-6)


def test_inverse_kinematics_reaches_the_workspace(kinematics: PandaKinematics) -> None:
    grid = itertools.product((0.38, 0.5, 0.62), (-0.33, 0.0, 0.33), (0.07, 0.35), (-0.6, 0.0, 0.6))
    for x, y, z, yaw in grid:
        target = Pose(np.array([x, y, z]), downward_grasp(yaw))
        solution = kinematics.inverse(target, HOME)
        pose = kinematics.forward(solution)
        assert pose.position_m == pytest.approx(target.position_m, abs=2e-6)
        assert np.linalg.norm(rotation_vector(target.rotation @ pose.rotation.T)) < 2e-6
        assert (solution > kinematics.lower).all()
        assert (solution < kinematics.upper).all()


def test_inverse_kinematics_does_not_depend_on_a_nearby_seed(kinematics: PandaKinematics) -> None:
    target = Pose(np.array([0.5, -0.2, 0.1]), downward_grasp())
    first = kinematics.inverse(target, HOME)
    second = kinematics.inverse(target, first + 0.1)
    assert first == pytest.approx(second, abs=1e-3)


@pytest.mark.parametrize("position", [(1.2, 0.0, 0.3), (0.5, 0.0, 1.5), (0.05, 0.0, 0.02)])
def test_unreachable_poses_are_reported(
    kinematics: PandaKinematics, position: tuple[float, float, float]
) -> None:
    with pytest.raises(UnreachableError):
        kinematics.inverse(Pose(np.array(position), downward_grasp()), HOME)


@pytest.mark.parametrize("vector", [(0.0, 0.0, 0.0), (0.3, -0.2, 0.9), (0.0, 3.1, 0.0)])
def test_rotation_vectors_round_trip(vector: tuple[float, float, float]) -> None:
    assert rotation_vector(rotation_matrix(np.array(vector))) == pytest.approx(vector, abs=1e-9)


@pytest.mark.parametrize("speed", ["minimum_jerk", "trapezoidal"])
def test_profiles_are_consistent(speed: SpeedProfile) -> None:
    s = np.linspace(0, 1, 20001)
    value, first, second = profile(speed, s)
    assert value[[0, -1]] == pytest.approx([0, 1])
    assert first[[0, -1]] == pytest.approx([0, 0], abs=1e-12)
    assert np.gradient(value, s)[1:-1] == pytest.approx(first[1:-1], abs=1e-3)
    assert np.trapezoid(second, s) == pytest.approx(0, abs=1e-3)


@pytest.mark.parametrize("speed", ["minimum_jerk", "trapezoidal"])
def test_cartesian_path_is_straight_consistent_and_ends_at_rest(
    kinematics: PandaKinematics, speed: SpeedProfile
) -> None:
    start = kinematics.inverse(Pose(np.array([0.5, -0.22, 0.2]), downward_grasp()), HOME)
    shift, turn = np.array([0.05, 0.4, 0.1]), np.array([0.0, 0.0, 0.5])
    path = cartesian_move(kinematics, start, shift, turn, 1.2, DT, speed)
    origin = kinematics.forward(start).position_m
    direction = shift / np.linalg.norm(shift)
    for joints in path.position[::50]:
        offset = kinematics.forward(joints).position_m - origin
        assert np.linalg.norm(offset - (offset @ direction) * direction) < 2e-5
    end = kinematics.forward(path.position[-1])
    assert end.position_m == pytest.approx(origin + shift, abs=2e-6)
    assert end.rotation == pytest.approx(rotation_matrix(turn) @ downward_grasp(), abs=1e-5)
    assert path.velocity[-1] == pytest.approx(np.zeros(7), abs=1e-9)
    numeric = np.gradient(path.position, DT, axis=0)
    assert path.velocity[1:-1] == pytest.approx(numeric[1:-1], abs=2e-3)
    numeric = np.gradient(path.velocity, DT, axis=0)
    assert np.abs(path.acceleration[1:-1] - numeric[1:-1]).max() < 0.5


def test_automatic_joint_moves_respect_the_limits(kinematics: PandaKinematics) -> None:
    path = joint_move(HOME, HOME + np.array([1.2, 0.5, -0.4, -0.3, 0.2, 0.6, -1.0]), DT)
    check_limits(path, kinematics)
    assert np.abs(path.velocity / VELOCITY_LIMITS).max() <= 0.4 + 1e-6
    assert np.abs(path.acceleration / ACCELERATION_LIMITS).max() <= 0.4 + 1e-6


@pytest.mark.parametrize(
    ("change", "duration", "name"),
    [
        ((0, 0, 0, 3.0, 0, 0, 0), 5.0, "joint4 would exceed its position"),
        ((1.0, 0, 0, 0, 0, 0, 0), 0.7, "joint1 would exceed its velocity"),
        ((0, 0.3, 0, 0, 0, 0, 0), 0.4, "joint2 would exceed its acceleration"),
    ],
)
def test_limit_violations_are_named(
    kinematics: PandaKinematics, change: tuple[float, ...], duration: float, name: str
) -> None:
    path = joint_move(HOME, HOME + np.array(change), DT, duration)
    with pytest.raises(LimitError, match=name):
        check_limits(path, kinematics)


def test_a_stop_ends_at_rest(kinematics: PandaKinematics) -> None:
    path = stop_from(HOME, np.full(7, 0.5), DT)
    assert path.velocity[-1] == pytest.approx(np.zeros(7), abs=1e-12)
    assert path.position[-1] == pytest.approx(HOME + 0.5 * 0.25 / 2)
    check_limits(path, kinematics)
