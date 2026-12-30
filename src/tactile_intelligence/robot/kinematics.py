"""Forward and inverse kinematics of the gripper frame."""

from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np

from tactile_intelligence.interfaces import FloatArray
from tactile_intelligence.robot.panda import ARM_JOINTS, HOME
from tactile_intelligence.simulation.model import CARRIAGE

POSITION_TOLERANCE_M = 1e-6
ROTATION_TOLERANCE_RAD = 1e-6
MAX_ITERATIONS = 200
MAX_STEP_RAD = 0.2
# Larger damping leaks the posture bias into the gripper pose (1.6 um at 1e-3).
DAMPING = 1e-4
NULLSPACE_GAIN = 0.3
POSTURE_TOLERANCE_RAD = 1e-5
# Keep planned motions this far away from the mechanical limits.
LIMIT_MARGIN_RAD = 0.02


class UnreachableError(ValueError):
    """No joint configuration inside the limits reaches the requested pose."""


@dataclass(frozen=True)
class Pose:
    """Gripper pose: position and rotation matrix, world from gripper."""

    position_m: FloatArray
    rotation: FloatArray


class PandaKinematics:
    """Works on its own ``MjData``; the simulation state is never touched."""

    def __init__(self, model: mujoco.MjModel) -> None:
        self._model = model
        self._data = mujoco.MjData(model)
        joints = [model.joint(name) for name in ARM_JOINTS]
        self._qpos = np.array([int(j.qposadr[0]) for j in joints])
        self._dofs = np.array([int(j.dofadr[0]) for j in joints])
        limits = np.array([j.range for j in joints])
        self.lower = limits[:, 0]
        self.upper = limits[:, 1]
        self._body = int(model.body(CARRIAGE).id)
        self._jacp = np.zeros((3, model.nv))
        self._jacr = np.zeros((3, model.nv))

    def forward(self, joints: FloatArray) -> Pose:
        self._update(joints)
        return self._pose()

    def jacobian(self, joints: FloatArray) -> FloatArray:
        """6x7 Jacobian: linear then angular velocity of the gripper, world axes."""
        self._update(joints)
        return self._jacobian()

    def inverse(
        self, target: Pose, seed: FloatArray, *, settle_posture: bool = True
    ) -> FloatArray:
        """Damped least squares from ``seed``. Raises ``UnreachableError`` on failure.

        ``settle_posture`` uses the redundant joint to come as close to the home posture
        as the pose allows, which makes the solution independent of the seed's branch.
        Without it the solution is the one nearest to the seed, as a path needs.
        """
        lower, upper = self.lower + LIMIT_MARGIN_RAD, self.upper - LIMIT_MARGIN_RAD
        joints: FloatArray = np.clip(seed, lower, upper)
        for _ in range(MAX_ITERATIONS):
            self._update(joints)
            pose = self._pose()
            error = np.concatenate(
                [
                    target.position_m - pose.position_m,
                    rotation_vector(target.rotation @ pose.rotation.T),
                ]
            )
            jacobian = self._jacobian()
            inverse = jacobian.T @ np.linalg.inv(jacobian @ jacobian.T + DAMPING**2 * np.eye(6))
            posture = np.zeros(7)
            if settle_posture:
                posture = NULLSPACE_GAIN * (np.eye(7) - inverse @ jacobian) @ (HOME - joints)
            if (
                np.linalg.norm(error[:3]) < POSITION_TOLERANCE_M
                and np.linalg.norm(error[3:]) < ROTATION_TOLERANCE_RAD
                and np.abs(posture).max() < POSTURE_TOLERANCE_RAD
            ):
                return joints
            step = inverse @ error + posture
            step *= min(1.0, MAX_STEP_RAD / max(float(np.abs(step).max()), 1e-12))
            joints = np.clip(joints + step, lower, upper)
        x, y, z = target.position_m
        raise UnreachableError(f"no solution for a gripper pose at ({x:.3f}, {y:.3f}, {z:.3f}) m")

    def _update(self, joints: FloatArray) -> None:
        self._data.qpos[self._qpos] = joints
        mujoco.mj_kinematics(self._model, self._data)
        mujoco.mj_comPos(self._model, self._data)

    def _pose(self) -> Pose:
        return Pose(
            np.array(self._data.xpos[self._body]),
            np.array(self._data.xmat[self._body]).reshape(3, 3),
        )

    def _jacobian(self) -> FloatArray:
        mujoco.mj_jacBody(self._model, self._data, self._jacp, self._jacr, self._body)
        return np.vstack([self._jacp[:, self._dofs], self._jacr[:, self._dofs]])


def rotation_vector(rotation: FloatArray) -> FloatArray:
    """Axis times angle of a rotation matrix, for angles in [0, pi]."""
    quaternion, vector = np.zeros(4), np.zeros(3)
    mujoco.mju_mat2Quat(quaternion, np.ascontiguousarray(rotation).ravel())
    mujoco.mju_quat2Vel(vector, quaternion, 1.0)
    return vector


def rotation_matrix(vector: FloatArray) -> FloatArray:
    """Inverse of ``rotation_vector``."""
    angle = float(np.linalg.norm(vector))
    if angle < 1e-12:
        return np.eye(3)
    quaternion, matrix = np.zeros(4), np.zeros(9)
    mujoco.mju_axisAngle2Quat(quaternion, np.asarray(vector, dtype=np.float64) / angle, angle)
    mujoco.mju_quat2Mat(matrix, quaternion)
    return matrix.reshape(3, 3)
