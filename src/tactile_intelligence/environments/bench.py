"""Headless parallel-jaw gripper bench."""

from __future__ import annotations

import mujoco
import numpy as np

from tactile_intelligence.config import ExperimentConfig
from tactile_intelligence.environments.base import EnvironmentCommand, GroundTruth
from tactile_intelligence.environments.probe import GraspProbe
from tactile_intelligence.interfaces import FloatArray, Observation
from tactile_intelligence.simulation.model import LIFT_ACTUATOR, LIFT_JOINT, build_model


class GripperBench:
    """The test rig. ``model`` and ``data`` are public for viewers and tests only."""

    def __init__(self, config: ExperimentConfig) -> None:
        self.model = build_model(config)
        self.data = mujoco.MjData(self.model)
        self._probe = GraspProbe(self.model, config)
        self._lift = int(self.model.actuator(LIFT_ACTUATOR).id)
        self._lift_dof = int(self.model.joint(LIFT_JOINT).dofadr[0])
        self.reset()

    @property
    def timestep_s(self) -> float:
        return float(self.model.opt.timestep)

    @property
    def time_s(self) -> float:
        return float(self.data.time)

    def reset(self) -> None:
        mujoco.mj_resetData(self.model, self.data)
        self._probe.reset()
        mujoco.mj_forward(self.model, self.data)

    def tare_sensors(self) -> None:
        self._probe.tare(self.data)

    def step(self, command: EnvironmentCommand, external_wrench: FloatArray) -> None:
        self.data.ctrl[self._probe.grip_actuator] = command.grip_effort_n
        self.data.ctrl[self._lift] = command.lift_m
        self.data.xfrc_applied[self._probe.object_body] = external_wrench
        mujoco.mj_step(self.model, self.data)
        self._probe.advance(self.data)

    def observe(self) -> Observation:
        return self._probe.observe(self.data)

    def ground_truth(self) -> GroundTruth:
        return self._probe.ground_truth(
            self.data,
            np.array([0.0, 0.0, self.data.qacc[self._lift_dof]]),
            float(self.data.actuator_force[self._lift]),
        )
