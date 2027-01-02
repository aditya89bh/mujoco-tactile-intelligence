"""The gripper bench with real horizontal travel, lift and turn of the gripper."""

from __future__ import annotations

import mujoco
import numpy as np

from tactile_intelligence.config import ExperimentConfig
from tactile_intelligence.environments.base import EnvironmentCommand, GroundTruth
from tactile_intelligence.environments.probe import GraspProbe
from tactile_intelligence.interfaces import FloatArray, Observation
from tactile_intelligence.simulation.contact_bias import TurningGripperBias
from tactile_intelligence.simulation.model import CARRIAGE, LIFT_ACTUATOR, LIFT_JOINT
from tactile_intelligence.simulation.moving import (
    NEST,
    SIDE_ACTUATOR,
    SIDE_JOINT,
    TURN_ACTUATOR,
    TURN_JOINT,
    build_moving_model,
)


class MovingBench:
    """``model`` and ``data`` are public for viewers, recorders and tests only."""

    def __init__(self, config: ExperimentConfig) -> None:
        self.model = build_moving_model(config)
        self.data = mujoco.MjData(self.model)
        self._probe = GraspProbe(self.model, config)
        # Turning joints need the term that MuJoCo leaves out, as on the arm.
        slides, hinge = (
            [int(self.model.joint(n).id) for n in names]
            for names in ((SIDE_JOINT, LIFT_JOINT), (TURN_JOINT,))
        )
        gripper = int(self.model.body(CARRIAGE).id)
        self._bias = TurningGripperBias(
            self.model, self._probe.object_body, gripper, slides, hinge[0]
        )
        names = (SIDE_ACTUATOR, LIFT_ACTUATOR, TURN_ACTUATOR)
        self._axes = np.array([int(self.model.actuator(n).id) for n in names])
        self._nest = int(self.model.equality(NEST).id)
        self._carriage = gripper
        self.reset()

    @property
    def timestep_s(self) -> float:
        return float(self.model.opt.timestep)

    @property
    def time_s(self) -> float:
        return float(self.data.time)

    @property
    def nested(self) -> bool:
        return bool(self.data.eq_active[self._nest])

    def reset(self) -> None:
        """Gripper open around the object, which its nest holds."""
        mujoco.mj_resetData(self.model, self.data)
        self._probe.reset()
        mujoco.mj_forward(self.model, self.data)

    def release_nest(self) -> None:
        self.data.eq_active[self._nest] = 0

    def tare_sensors(self) -> None:
        self._probe.tare(self.data)

    def step(self, command: EnvironmentCommand, external_wrench: FloatArray) -> None:
        mujoco.mj_step1(self.model, self.data)
        self._bias.apply(self.data)
        self.data.ctrl[self._probe.grip_actuator] = command.grip_effort_n
        self.data.ctrl[self._axes] = command.side_m, command.lift_m, command.turn_rad
        self.data.xfrc_applied[self._probe.object_body] = external_wrench
        mujoco.mj_step2(self.model, self.data)
        self._probe.advance(self.data)

    def observe(self) -> Observation:
        return self._probe.observe(self.data)

    def ground_truth(self) -> GroundTruth:
        acceleration = np.zeros(6)
        mujoco.mj_objectAcceleration(
            self.model, self.data, mujoco.mjtObj.mjOBJ_XBODY, self._carriage, acceleration, 0
        )
        return self._probe.ground_truth(
            self.data,
            # MuJoCo includes the reaction to gravity.
            acceleration[3:] + self.model.opt.gravity,
            float(self.data.actuator_force[self._axes[1]]),
        )
