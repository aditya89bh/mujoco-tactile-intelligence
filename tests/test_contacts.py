"""Checks of force conventions, units and frames against Newton's laws."""

from __future__ import annotations

import mujoco
import numpy as np
import pytest
from helpers import GRAVITY, SHAPES, config_for, grasp_and_lift, total

from tactile_intelligence.environments.bench import GripperBench
from tactile_intelligence.simulation.objects import principal_inertia

pytestmark = pytest.mark.physics
WRENCH = np.array([1.0, 1.5, -2.0, 0.0, 0.0, 0.01])


@pytest.mark.parametrize("shape", SHAPES)
def test_contact_forces_satisfy_newton_and_euler(shape: str) -> None:
    """Forces on the object explain its acceleration at every step.

    Covers rest, impact, grasp, lift and a disturbed hold. A wrong sign, unit,
    contact position or geom order breaks one of the two balances.
    """
    config = config_for(shape)
    mass, inertia = config.object.mass_kg, np.array(principal_inertia(config.object))
    orders = set()
    worst_force = worst_moment = 0.0
    for bench, truth in grasp_and_lift(config, 12.0, wrench=WRENCH):
        contacts = [*truth.pad_contacts[0], *truth.pad_contacts[1], *truth.support_contacts]
        orders |= {bool(c.geom1 == bench.model.geom("object").id) for c in bench.data.contact[:]}
        force = total([c.force_n for c in contacts]) + truth.external_wrench[:3]
        force = force + np.array([0, 0, -mass * GRAVITY])
        worst_force = max(
            worst_force, float(np.abs(force - mass * truth.object_acceleration_m_s2).max())
        )

        moment = truth.external_wrench[3:] + total(
            [
                np.cross(c.position_m - truth.object_position_m, c.force_n)
                + c.torsional_moment_n_m * c.frame[0]
                for c in contacts
            ]
        )
        rotation = bench.data.body("object").xmat.reshape(3, 3)
        velocity = np.zeros(6)
        body = bench.model.body("object").id
        mujoco.mj_objectVelocity(
            bench.model, bench.data, mujoco.mjtObj.mjOBJ_BODY, body, velocity, 1
        )
        dof = bench.model.body("object").dofadr[0]
        omega, alpha = velocity[:3], bench.data.qacc[dof + 3 : dof + 6]
        euler = inertia * alpha + np.cross(omega, inertia * omega)
        worst_moment = max(worst_moment, float(np.abs(rotation.T @ moment - euler).max()))
    assert orders, "no contact was exercised"
    assert worst_force < 1e-6
    assert worst_moment < 1e-6


def test_both_geom_orders_are_exercised() -> None:
    """MuJoCo may list the object first or second; the tests must see both."""
    orders = set()
    for shape in SHAPES:
        for bench, _ in grasp_and_lift(config_for(shape), 12.0, steps=600):
            geom = bench.model.geom("object").id
            orders |= {bool(c.geom1 == geom) for c in bench.data.contact[:]}
    assert orders == {True, False}


@pytest.mark.parametrize("shape", SHAPES)
def test_contact_frames_are_right_handed_with_normals_into_the_object(shape: str) -> None:
    *_, (_, truth) = grasp_and_lift(config_for(shape), 12.0, steps=1100)
    left, right = truth.pad_contacts
    assert left
    assert right
    for contacts, inward in ((left, 1.0), (right, -1.0)):
        for contact in contacts:
            assert contact.frame @ contact.frame.T == pytest.approx(np.eye(3), abs=1e-9)
            assert np.linalg.det(contact.frame) == pytest.approx(1.0)
            assert contact.frame[0] == pytest.approx([inward, 0, 0], abs=1e-2)
            assert contact.normal_force_n > 0
            assert contact.tangential_force_n @ contact.frame[0] == pytest.approx(0, abs=1e-9)
            assert contact.friction_utilisation <= 1 + 1e-6
            assert abs(contact.position_m[0]) == pytest.approx(0.025, abs=1e-3)


@pytest.mark.parametrize("shape", SHAPES)
def test_sliding_velocity_matches_an_imposed_motion(shape: str) -> None:
    """With known body velocities the contact-point velocity follows from kinematics."""
    *_, (bench, _) = grasp_and_lift(config_for(shape), 12.0, steps=1100)
    data = bench.data
    data.qvel[:] = 0
    data.joint("lift").qvel[0] = 0.02
    dof = bench.model.body("object").dofadr[0]
    data.qvel[dof : dof + 3] = [0.0, 0.01, -0.03]
    data.qvel[dof + 3 : dof + 6] = [0.5, 0.0, 0.0]
    mujoco.mj_forward(bench.model, data)
    truth = bench.ground_truth()
    spin = truth.object_rotation_in_gripper @ np.array([0.5, 0.0, 0.0])
    contacts = [*truth.pad_contacts[0], *truth.pad_contacts[1]]
    assert contacts
    for contact in contacts:
        arm = contact.position_m - truth.object_position_m
        expected = np.array([0.0, 0.01, -0.05]) + np.cross(spin, arm)
        normal = contact.frame[0]
        assert contact.normal_velocity_m_s == pytest.approx(expected @ normal, abs=1e-9)
        assert contact.sliding_velocity_m_s == pytest.approx(
            expected - (expected @ normal) * normal, abs=1e-9
        )


def test_object_pose_is_expressed_in_the_gripper_frame() -> None:
    bench = GripperBench(config_for("cuboid"))
    bench.data.joint("lift").qpos[0] = 0.05
    half_turn = np.sqrt(0.5)
    bench.data.qpos[:7] = [0.01, 0.02, 0.10, half_turn, 0, 0, half_turn]
    mujoco.mj_forward(bench.model, bench.data)
    truth = bench.ground_truth()
    # The gripper starts at the object's centre height (0.04 m).
    assert truth.object_in_gripper_m == pytest.approx([0.01, 0.02, 0.01])
    assert truth.object_rotation_in_gripper @ [1, 0, 0] == pytest.approx([0, 1, 0], abs=1e-9)
