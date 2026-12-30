"""Restores the velocity-product term that MuJoCo leaves out of contact constraints.

A sticking contact needs zero relative acceleration of the two material points,
``J qacc + Jdot qvel = 0`` once its velocity is zero. MuJoCo's reference acceleration
omits ``Jdot qvel``. On sliding joints the term is zero, so the bench is unaffected. On
a revolute arm it is the centripetal acceleration ``a``, and the contact damping ``b``
balances it with a sliding speed of ``a / b``: several millimetres per second at
ordinary transport speeds, at any friction coefficient and any timestep.

The correction subtracts the term from the reference acceleration of the object's
contacts. Over one step the pad moves on an arc and the object on a straight line, so a
contact that sticks in position still shows a relative velocity of ``dt / 2`` times the
term. The factor ``1 - b dt / 2`` keeps the contact damping from acting on it.

This adds no force and no attachment: forces still come from the solver and obey the
same friction cone.
"""

from __future__ import annotations

from collections.abc import Collection

import mujoco
import numpy as np

from tactile_intelligence.interfaces import FloatArray


class ContactBiasCorrection:
    """Apply between ``mj_step1`` and ``mj_step2``."""

    def __init__(self, model: mujoco.MjModel, object_geoms: Collection[int]) -> None:
        self._model = model
        self._is_object = np.isin(np.arange(model.ngeom), list(object_geoms))
        self._jacp = np.zeros((3, model.nv))
        self._jacr = np.zeros((3, model.nv))

    def apply(self, data: mujoco.MjData) -> None:
        count = data.ncon
        geoms = np.array(data.contact.geom[:count]).reshape(-1, 2)
        addresses = np.array(data.contact.efc_address[:count])
        rows = np.flatnonzero((addresses >= 0) & self._is_object[geoms].any(axis=1))
        if not rows.size:
            return
        points = np.array(data.contact.pos[:count])[rows]
        frames = np.array(data.contact.frame[:count]).reshape(-1, 3, 3)[rows]
        bodies = self._model.geom_bodyid[geoms[rows]]
        linear, angular = np.zeros((rows.size, 3)), np.zeros((rows.size, 3))
        for body in np.unique(bodies).tolist():
            # The bias acts on geom2 relative to geom1, like MuJoCo's contact velocity.
            sign = (bodies[:, 1] == body).astype(float) - (bodies[:, 0] == body)
            at_points, rotational = self._bias(data, body, points)
            linear += sign[:, None] * at_points
            angular += sign[:, None] * rotational
        # Row order for an elliptic cone: normal, two tangents, torsion, two rolling.
        bias = np.concatenate(
            [np.einsum("nij,nj->ni", frames, v) for v in (linear, angular)], axis=1
        )
        dims = np.array(data.contact.dim[:count])[rows]
        half_step = 0.5 * self._model.opt.timestep
        for start, dim, values in zip(addresses[rows].tolist(), dims.tolist(), bias, strict=True):
            damping = np.array(data.efc_KBIP[start : start + dim, 1])
            data.efc_aref[start : start + dim] -= (1 - half_step * damping) * values[:dim]

    def _bias(
        self, data: mujoco.MjData, body: int, points: FloatArray
    ) -> tuple[FloatArray, FloatArray]:
        """``Jdot qvel`` of one body: linear at each point, and angular."""
        origin = np.array(data.xpos[body])
        mujoco.mj_jacDot(self._model, data, self._jacp, self._jacr, origin, body)
        linear, angular = self._jacp @ data.qvel, self._jacr @ data.qvel
        velocity = np.zeros(6)
        mujoco.mj_objectVelocity(self._model, data, mujoco.mjtObj.mjOBJ_XBODY, body, velocity, 0)
        # a(p) = a(o) + alpha x r + w x (w x r), as one matrix acting on r = p - o.
        spin = _cross_matrix(velocity[:3])
        carry = _cross_matrix(angular) + spin @ spin
        return linear + (points - origin) @ carry.T, angular


def _cross_matrix(vector: FloatArray) -> FloatArray:
    x, y, z = vector.tolist()
    return np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])
