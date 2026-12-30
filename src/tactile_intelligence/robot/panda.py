"""Franka Panda with the bench's instrumented parallel jaw.

The arm comes unmodified from MuJoCo Menagerie. Two things change in code:

* The stock fingers are replaced by the instrumented fingers of the bench, mounted on
  the Franka hand. The hand's mass and geometry stay.
* The arm's position servos become torque motors with the same torque limits. A real
  Panda is commanded in joint torque at 1 kHz. The servos would also lag a moving
  reference by a tenth of its speed.

Gripper frame, identical to the bench: x along the closing axis, z opposite to the
approach direction, origin midway between the pad centres. Relative to the hand frame
(z forward, y along the finger travel) it is ``TCP_OFFSET_M`` ahead.
"""

from __future__ import annotations

import mujoco
import numpy as np

from tactile_intelligence.assets import PANDA
from tactile_intelligence.config import ExperimentConfig, Vector3
from tactile_intelligence.interfaces import Finger, FloatArray
from tactile_intelligence.simulation.model import (
    CARRIAGE,
    add_finger,
    add_grip_drive,
    finger_direction,
    pad_name,
)

# Joint and link names are those of Franka's URDF, for ROS 2.
PREFIX = "panda_"
ARM_JOINTS = tuple(f"{PREFIX}joint{i}" for i in range(1, 8))
ARM_ACTUATORS = tuple(f"{PREFIX}actuator{i}" for i in range(1, 8))
LINKS = tuple(f"{PREFIX}link{i}" for i in range(8))
HAND = f"{PREFIX}hand"

# Franka's "ready" posture. Menagerie's home turns the last joint a quarter turn away.
HOME = np.array([0.0, -0.25, 0.0, -0.75, 0.0, 0.5, 0.25]) * np.pi
# franka_description/robots/panda/joint_limits.yaml
VELOCITY_LIMITS = np.array([2.175, 2.175, 2.175, 2.175, 2.61, 2.61, 2.61])
# Franka Control Interface documentation, "Limits for Panda".
ACCELERATION_LIMITS = np.array([15.0, 7.5, 10.0, 12.5, 15.0, 20.0, 20.0])

# Custom fingers are 27 mm longer than Franka's (pad centre at 103 mm), so that tall
# objects clear the palm.
TCP_OFFSET_M = 0.13
_PALM_M = 0.0584
# Columns: gripper x, y, z axes in the hand frame.
GRIPPER_IN_HAND = np.array([[0.0, -1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, -1.0]])

_FINGER_COLOUR = (0.30, 0.32, 0.35, 1.0)
VISUAL_GROUP, COLLISION_GROUP = 2, 3


def add_panda(spec: mujoco.MjSpec, config: ExperimentConfig, *, visuals: bool) -> None:
    """Attach the arm at the world origin and mount the instrumented gripper.

    ``visuals=False`` drops the visual meshes. They have no mass and no contacts, so
    the physics is the same and the model compiles much faster.
    """
    arm = mujoco.MjSpec.from_file(str(PANDA / "panda_nohand.xml"))
    hand = mujoco.MjSpec.from_file(str(PANDA / "hand.xml"))
    for item in (*hand.actuators, *hand.equalities, *hand.tendons, *hand.excludes):
        hand.delete(item)
    for finger in ("left_finger", "right_finger"):
        hand.delete(hand.body(finger))
    if not visuals:
        for part in (arm, hand):
            _drop_visuals(part)
    for actuator, joint in zip(arm.actuators, arm.joints, strict=True):
        limit = float(actuator.forcerange[1])
        actuator.biastype = mujoco.mjtBias.mjBIAS_NONE
        actuator.gainprm = [1.0] + [0.0] * (mujoco.mjNGAIN - 1)
        actuator.biasprm = [0.0] * mujoco.mjNBIAS
        actuator.ctrlrange = [-limit, limit]
        assert actuator.target == joint.name
    for key in arm.keys:
        arm.delete(key)
    for part in (arm, hand):
        # The scene decides the solver settings.
        part.option.integrator = spec.option.integrator
        part.option.impratio = spec.option.impratio
    spec.worldbody.add_frame().attach_body(arm.body("link0"), PREFIX, "")
    # A second prefix, because both files define the same materials and classes.
    mount = spec.body(f"{PREFIX}attachment").add_frame()
    mount.attach_body(hand.body("hand"), "hand/", "").name = HAND
    _add_gripper(spec, config)


def _drop_visuals(spec: mujoco.MjSpec) -> None:
    used = set()
    for geom in spec.geoms:
        # The class of a visual geom is "visual" or "panda/visual".
        if geom.classname.name.endswith("visual"):
            spec.delete(geom)
        else:
            used.add(geom.meshname)
    for mesh in spec.meshes:
        if mesh.name not in used:
            spec.delete(mesh)


def _add_gripper(spec: mujoco.MjSpec, config: ExperimentConfig) -> None:
    quaternion = np.zeros(4)
    mujoco.mju_mat2Quat(quaternion, GRIPPER_IN_HAND.ravel())
    # Massless: the hand's inertia already covers it.
    gripper = spec.body(HAND).add_body(
        name=CARRIAGE, pos=[0, 0, TCP_OFFSET_M], quat=quaternion.tolist()
    )
    for finger in Finger:
        body = add_finger(gripper, finger, config)
        body.gravcomp = 0.0
        _add_finger_shape(body, finger, config)
        spec.add_exclude(bodyname1=HAND, bodyname2=body.name)
        spec.add_exclude(bodyname1=HAND, bodyname2=pad_name(finger))
        # Fingertips must not pass through the work surfaces.
        spec.geom(pad_name(finger)).contype = 2
    add_grip_drive(spec, config)


def _add_finger_shape(body: mujoco.MjsBody, finger: Finger, config: ExperimentConfig) -> None:
    """Plate behind the pad and a carriage at the palm; plates also collide."""
    half_x, half_y, half_z = config.gripper.pad_half_size_m
    outward = -finger_direction(finger)
    top = TCP_OFFSET_M - _PALM_M - 0.001
    plate_centre: Vector3 = (outward * (2 * half_x + 0.005), 0.0, (top - half_z) / 2)
    plate = [0.005, half_y, (top + half_z) / 2]
    for group, contype, conaffinity in ((VISUAL_GROUP, 0, 0), (COLLISION_GROUP, 2, 1)):
        body.add_geom(
            type=mujoco.mjtGeom.mjGEOM_BOX,
            size=plate,
            pos=plate_centre,
            rgba=_FINGER_COLOUR,
            contype=contype,
            conaffinity=conaffinity,
            group=group,
        )
    body.add_geom(
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[0.010, half_y, 0.007],
        pos=[outward * (2 * half_x + 0.006), 0, top - 0.007],
        rgba=_FINGER_COLOUR,
        contype=0,
        conaffinity=0,
        group=VISUAL_GROUP,
    )


def downward_grasp(yaw_rad: float = 0.0) -> FloatArray:
    """Gripper orientation (world from gripper) for a vertical approach.

    At zero yaw the fingers close along world y, across the robot's reach.
    """
    c, s = float(np.cos(yaw_rad)), float(np.sin(yaw_rad))
    base = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    rotation: FloatArray = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]) @ base
    return rotation
