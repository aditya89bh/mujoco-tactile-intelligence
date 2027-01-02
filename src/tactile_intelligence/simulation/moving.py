"""The bench with a gripper that really moves: up, sideways and about its wrist.

Two driven axes join the vertical carriage: travel along y, and a turn about the closing axis
through a wrist above the pads. Both lie in the plane of the pads, where only friction holds
the object. Fingers, pads, skin, object and contact settings come unchanged from ``model``.

A nest holds the object until shortly before the lift, so that one with an eccentric centre of
mass cannot roll away before the fingers arrive. It is a weld to the world that is switched
off, not a surface: after that nothing but the grasp and the support touches the object.
"""

from __future__ import annotations

import mujoco

from tactile_intelligence.config import ExperimentConfig
from tactile_intelligence.simulation.model import (
    CARRIAGE,
    OBJECT,
    build_spec,
)

SIDE_JOINT, TURN_JOINT = "side", "turn"
SIDE_ACTUATOR, TURN_ACTUATOR = "side_servo", "turn_servo"
NEST = "nest"
# Wrist above the pads, as between the flange and the fingertips of a Franka hand.
WRIST_M = 0.1034
# Inertia of geared drives as their joints feel it. Without it the gripper below the wrist
# couples both axes almost rigidly and their servos fight.
SIDE_DRIVE_KG, TURN_DRIVE_KG_M2 = 2.0, 0.05


def build_moving_model(config: ExperimentConfig) -> mujoco.MjModel:
    spec = build_spec(config)
    grip = config.gripper
    carriage = spec.body(CARRIAGE)
    carriage.add_joint(
        name=SIDE_JOINT,
        type=mujoco.mjtJoint.mjJNT_SLIDE,
        axis=[0, 1, 0],
        armature=SIDE_DRIVE_KG,
    )
    # After both slides, so that the wrist travels with them and turns nothing but the gripper.
    carriage.add_joint(
        name=TURN_JOINT,
        type=mujoco.mjtJoint.mjJNT_HINGE,
        axis=[1, 0, 0],
        pos=[0, 0, WRIST_M],
        armature=TURN_DRIVE_KG_M2,
    )
    fingers = 2 * (grip.finger_mass_kg + grip.pad_mass_kg)
    mass = grip.carriage_mass_kg + fingers
    # The same bandwidth on every axis as the servo of the lift: it trails by about 10 ms.
    share = grip.carriage_stiffness_n_m / mass
    inertia = mass * WRIST_M**2 + TURN_DRIVE_KG_M2
    for name, joint, moving in (
        (SIDE_ACTUATOR, SIDE_JOINT, mass + SIDE_DRIVE_KG),
        (TURN_ACTUATOR, TURN_JOINT, inertia),
    ):
        servo = spec.add_actuator(name=name, target=joint, trntype=mujoco.mjtTrn.mjTRN_JOINT)
        servo.biastype = mujoco.mjtBias.mjBIAS_AFFINE
        servo.gainprm[0] = share * moving
        servo.biasprm[:3] = [0, -share * moving, -2 * share**0.5 * moving]
    nest = spec.add_equality(
        name=NEST,
        type=mujoco.mjtEq.mjEQ_WELD,
        name1=OBJECT,
        name2="world",
        objtype=mujoco.mjtObj.mjOBJ_BODY,
    )
    # Zero relative quaternion: MuJoCo then takes the pose of the initial configuration.
    nest.data[:] = 0.0
    nest.data[10] = 1.0  # torques count like forces
    return spec.compile()
