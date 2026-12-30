"""Headless parallel-jaw gripper bench."""

from __future__ import annotations

import mujoco
import numpy as np

from tactile_intelligence.config import ExperimentConfig
from tactile_intelligence.environments.base import EnvironmentCommand, GroundTruth
from tactile_intelligence.interfaces import Finger, FloatArray, Observation
from tactile_intelligence.sensors.load_cell import FingertipLoadCell
from tactile_intelligence.simulation.contacts import object_contacts
from tactile_intelligence.simulation.model import (
    CARRIAGE,
    GRIP_ACTUATOR,
    LIFT_ACTUATOR,
    LIFT_JOINT,
    OBJECT,
    build_model,
    finger_name,
    pad_name,
)


class GripperBench:
    """The test rig. ``model`` and ``data`` are public for viewers and tests only."""

    def __init__(self, config: ExperimentConfig) -> None:
        self.model = build_model(config)
        self.data = mujoco.MjData(self.model)
        self._initial_opening_m = (
            config.object.grasp_width_m + 2 * config.gripper.approach_clearance_m
        )
        model = self.model
        self._object_body = int(model.body(OBJECT).id)
        self._object_geom = int(model.geom(OBJECT).id)
        self._carriage = int(model.body(CARRIAGE).id)
        self._pads = tuple(int(model.geom(pad_name(f)).id) for f in Finger)
        self._grip = int(model.actuator(GRIP_ACTUATOR).id)
        self._lift = int(model.actuator(LIFT_ACTUATOR).id)
        self._lift_dof = int(model.joint(LIFT_JOINT).dofadr[0])
        self._finger_qpos = [int(model.joint(finger_name(f)).qposadr[0]) for f in Finger]
        self._finger_dofs = [int(model.joint(finger_name(f)).dofadr[0]) for f in Finger]
        self._object_dof = int(model.body(OBJECT).dofadr[0])
        self._cells = tuple(FingertipLoadCell(model, f) for f in Finger)
        self.reset()

    @property
    def timestep_s(self) -> float:
        return float(self.model.opt.timestep)

    @property
    def time_s(self) -> float:
        return float(self.data.time)

    def reset(self) -> None:
        mujoco.mj_resetData(self.model, self.data)
        for cell in self._cells:
            cell.reset()
        mujoco.mj_forward(self.model, self.data)

    def tare_sensors(self) -> None:
        for cell in self._cells:
            cell.tare(self.data)

    def step(self, command: EnvironmentCommand, external_wrench: FloatArray) -> None:
        self.data.ctrl[self._grip] = command.grip_effort_n
        self.data.ctrl[self._lift] = command.lift_m
        self.data.xfrc_applied[self._object_body] = external_wrench
        mujoco.mj_step(self.model, self.data)

    def observe(self) -> Observation:
        left, right = (cell.read(self.data) for cell in self._cells)
        return Observation(
            time_s=self.time_s,
            opening_m=self._initial_opening_m - float(self.data.qpos[self._finger_qpos].sum()),
            closing_speed_m_s=float(self.data.qvel[self._finger_dofs].sum()),
            left=left,
            right=right,
        )

    def ground_truth(self) -> GroundTruth:
        """Privileged state at the last force computation.

        Positions, contacts and forces all come from MuJoCo's derived quantities,
        so they are mutually consistent; after a step they are one timestep older
        than ``time_s``.
        """
        data = self.data
        contacts = object_contacts(self.model, data, self._object_geom)
        left, right = (tuple(c for c in contacts if c.other_geom == pad) for pad in self._pads)
        position = np.array(data.xpos[self._object_body])
        carriage = np.array(data.xmat[self._carriage]).reshape(3, 3)
        velocity = np.zeros(6)
        mujoco.mj_objectVelocity(
            self.model, data, mujoco.mjtObj.mjOBJ_BODY, self._object_body, velocity, 0
        )
        dof = self._object_dof
        return GroundTruth(
            time_s=self.time_s,
            object_position_m=position,
            object_quaternion=np.array(data.xquat[self._object_body]),
            object_velocity_m_s=velocity[3:],
            object_acceleration_m_s2=np.array(data.qacc[dof : dof + 3]),
            object_in_gripper_m=carriage.T @ (position - data.xpos[self._carriage]),
            object_rotation_in_gripper=carriage.T
            @ np.array(data.xmat[self._object_body]).reshape(3, 3),
            gripper_acceleration_m_s2=np.array([0.0, 0.0, data.qacc[self._lift_dof]]),
            pad_contacts=(left, right),
            support_contacts=tuple(c for c in contacts if c.other_geom not in self._pads),
            grip_actuator_force_n=float(data.actuator_force[self._grip]),
            lift_actuator_force_n=float(data.actuator_force[self._lift]),
            external_wrench=np.array(data.xfrc_applied[self._object_body]),
        )
