"""Computed-torque joint control of the arm.

The controller knows the robot's own model, including the gripper, as the Panda's
firmware does. It does not know the payload, so a grasped object makes the arm sag
slightly and disturbs its tracking, as on the real robot.
"""

from __future__ import annotations

import mujoco
import numpy as np

from tactile_intelligence.interfaces import FloatArray
from tactile_intelligence.robot.panda import ARM_ACTUATORS, ARM_JOINTS

NATURAL_FREQUENCY_RAD_S = 60.0


class ComputedTorque:
    """tau = M(q) (a_ref + 2 w (v_ref - v) + w^2 (q_ref - q)) + bias(q, v) - passive."""

    def __init__(self, model: mujoco.MjModel) -> None:
        joints = [model.joint(name) for name in ARM_JOINTS]
        self._model = model
        self._qpos = np.array([int(j.qposadr[0]) for j in joints])
        self._dofs = np.array([int(j.dofadr[0]) for j in joints])
        limits = [model.actuator(name).forcerange[1] for name in ARM_ACTUATORS]
        self.torque_limits = np.array(limits, dtype=np.float64)
        self._inertia = np.zeros((model.nv, model.nv))

    def torque(
        self,
        data: mujoco.MjData,
        position: FloatArray,
        velocity: FloatArray,
        acceleration: FloatArray,
    ) -> FloatArray:
        """Commanded torque. The actuators clip it to their limits."""
        mujoco.mj_fullM(self._model, data, self._inertia)
        w = NATURAL_FREQUENCY_RAD_S
        demanded = (
            acceleration
            + 2 * w * (velocity - data.qvel[self._dofs])
            + w**2 * (position - data.qpos[self._qpos])
        )
        inertia = self._inertia[np.ix_(self._dofs, self._dofs)]
        # Joint-space bias and passive forces depend only on the robot's own state:
        # the grasped object is a separate body that touches it through contacts.
        own = data.qfrc_bias[self._dofs] - data.qfrc_passive[self._dofs]
        torque: FloatArray = inertia @ demanded + own
        return torque
