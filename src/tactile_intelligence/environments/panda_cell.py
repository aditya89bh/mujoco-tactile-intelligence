"""Franka Panda with the instrumented gripper in the tactile laboratory."""

from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np

from tactile_intelligence.config import ManipulationConfig
from tactile_intelligence.environments.base import EnvironmentCommand, GroundTruth
from tactile_intelligence.environments.probe import GraspProbe
from tactile_intelligence.interfaces import Finger, FloatArray, Observation
from tactile_intelligence.robot.control import ComputedTorque
from tactile_intelligence.robot.kinematics import PandaKinematics
from tactile_intelligence.robot.panda import ARM_ACTUATORS, ARM_JOINTS, HAND, HOME, LINKS
from tactile_intelligence.simulation.contact_bias import ContactBiasCorrection
from tactile_intelligence.simulation.laboratory import RIG_ACTUATOR, build_cell_spec
from tactile_intelligence.simulation.model import CARRIAGE, finger_name, pad_name


@dataclass(frozen=True)
class RobotState:
    """What the arm itself reports: joint encoders and commanded torques."""

    joint_position: FloatArray
    joint_velocity: FloatArray
    # Commanded, before the actuators clip it.
    joint_torque: FloatArray


class PandaCell:
    """Implements ``GraspEnvironment``. ``model`` and ``data`` are for viewers and tests."""

    def __init__(self, config: ManipulationConfig, *, visuals: bool = False) -> None:
        self.model = build_cell_spec(config, visuals=visuals).compile()
        self.data = mujoco.MjData(self.model)
        self.kinematics = PandaKinematics(self.model)
        self.control = ComputedTorque(self.model)
        self._probe = GraspProbe(self.model, config.episode)
        model = self.model
        self._qpos = np.array([int(model.joint(n).qposadr[0]) for n in ARM_JOINTS])
        self._dofs = np.array([int(model.joint(n).dofadr[0]) for n in ARM_JOINTS])
        self._arm = np.array([int(model.actuator(n).id) for n in ARM_ACTUATORS])
        self._rig = int(model.actuator(RIG_ACTUATOR).id)
        self._gripper = int(model.body(CARRIAGE).id)
        names = [*LINKS, HAND, *(finger_name(f) for f in Finger), *(pad_name(f) for f in Finger)]
        robot = [int(model.body(n).id) for n in names]
        self._object = self._probe.object_body
        # Lookup tables indexed by geom id.
        self._is_robot = np.isin(model.geom_bodyid, robot)
        self._is_object = np.isin(model.geom_bodyid, [self._object])
        self._is_pad = np.isin(np.arange(model.ngeom), list(self._probe.pad_geoms))
        self._bias = (
            ContactBiasCorrection(model, self._probe.object_geoms)
            if config.correct_contact_bias
            else None
        )
        self._torque = np.zeros(7)
        self.reset()

    @property
    def timestep_s(self) -> float:
        return float(self.model.opt.timestep)

    @property
    def time_s(self) -> float:
        return float(self.data.time)

    def reset(self, joints: FloatArray | None = None) -> None:
        """Object on the presentation tray, fingers open, arm at rest."""
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[self._qpos] = HOME if joints is None else joints
        self._probe.reset()
        self._torque = np.zeros(7)
        mujoco.mj_forward(self.model, self.data)

    def tare_sensors(self) -> None:
        self._probe.tare(self.data)

    def step(self, command: EnvironmentCommand, external_wrench: FloatArray) -> None:
        if command.arm is None:
            raise ValueError("the Panda cell needs an arm reference")
        reference = command.arm
        mujoco.mj_step1(self.model, self.data)
        if self._bias is not None:
            self._bias.apply(self.data)
        self._torque = self.control.torque(
            self.data, reference.position, reference.velocity, reference.acceleration
        )
        self.data.ctrl[self._arm] = self._torque
        self.data.ctrl[self._rig] = command.rig_force_n
        self.data.ctrl[self._probe.grip_actuator] = command.grip_effort_n
        self.data.xfrc_applied[self._object] = external_wrench
        mujoco.mj_step2(self.model, self.data)
        self._probe.advance(self.data)

    def observe(self) -> Observation:
        return self._probe.observe(self.data)

    def robot_state(self) -> RobotState:
        return RobotState(
            np.array(self.data.qpos[self._qpos]),
            np.array(self.data.qvel[self._dofs]),
            self._torque,
        )

    def ground_truth(self) -> GroundTruth:
        acceleration = np.zeros(6)
        mujoco.mj_objectAcceleration(
            self.model, self.data, mujoco.mjtObj.mjOBJ_XBODY, self._gripper, acceleration, 0
        )
        # MuJoCo reports proper acceleration, which includes the reaction to gravity.
        return self._probe.ground_truth(
            self.data, acceleration[3:] + self.model.opt.gravity, float("nan")
        )

    def gripper_pose(self) -> tuple[FloatArray, FloatArray]:
        """True position and rotation of the gripper frame at the last force computation."""
        return (
            np.array(self.data.xpos[self._gripper]),
            np.array(self.data.xmat[self._gripper]).reshape(3, 3),
        )

    def robot_contacts(self) -> list[tuple[str, str]]:
        """Body pairs of robot contacts other than a pad on the object."""
        geoms = np.array(self.data.contact.geom[: self.data.ncon]).reshape(-1, 2)
        expected = self._is_pad[geoms].any(axis=1) & self._is_object[geoms].any(axis=1)
        other = geoms[self._is_robot[geoms].any(axis=1) & ~expected]
        body = self.model.geom_bodyid
        return [
            (self.model.body(int(body[a])).name, self.model.body(int(body[b])).name)
            for a, b in other.tolist()
        ]
