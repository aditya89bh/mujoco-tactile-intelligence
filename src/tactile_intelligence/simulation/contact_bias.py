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


class TurningGripperBias:
    """The same correction for a gripper on slides and one hinge, for all contacts at once.

    There the term has a closed form: centripetal and Coriolis acceleration about the hinge
    for the skin, centripetal acceleration for the object. Contacts must be elliptic and
    between the object and something else. A test compares it with the general form.
    """

    def __init__(
        self, model: mujoco.MjModel, object_body: int, gripper: int, slides: list[int], hinge: int
    ) -> None:
        self._model = model
        self._object, self._gripper, self._hinge = object_body, gripper, hinge
        self._slides = np.array([int(model.jnt_dofadr[j]) for j in slides])
        self._slide_ids, self._hinge_dof = np.array(slides), int(model.jnt_dofadr[hinge])
        self._moves = model.body_rootid == model.body_rootid[gripper]

    def apply(self, data: mujoco.MjData) -> None:
        count = data.ncon
        addresses = np.array(data.contact.efc_address[:count])
        bodies = self._model.geom_bodyid[np.array(data.contact.geom[:count]).reshape(-1, 2)]
        rows = np.flatnonzero((addresses >= 0) & (bodies == self._object).any(axis=1))
        if not rows.size:
            return
        points, bodies = np.array(data.contact.pos[:count])[rows], bodies[rows]
        frames = np.array(data.contact.frame[:count]).reshape(-1, 3, 3)[rows]
        other = np.where(bodies[:, 0] == self._object, bodies[:, 1], bodies[:, 0])
        # The object: w x (w x r) about its own origin, which a free joint moves in a line.
        spin = np.array(data.cvel[self._object, :3])
        arm = points - data.xpos[self._object]
        on_object = _cross(spin, _cross(spin, arm))
        # The gripper and everything on it.
        turn = data.xaxis[self._hinge] * data.qvel[self._hinge_dof]
        arm = points - data.xanchor[self._hinge]
        carried = _cross(turn, arm)
        slides = data.qvel[self._slides] @ data.xaxis[self._slide_ids]
        twist = np.array(data.cvel)[other]
        root = np.array(data.subtree_com)[self._model.body_rootid[other]]
        speed = twist[:, 3:] + _cross(twist[:, :3], points - root)
        on_other = _cross(turn, carried) + 2 * _cross(turn, speed - slides - carried)
        on_other = np.where(self._moves[other][:, None], on_other, 0.0)
        # Of geom2 relative to geom1, as above.
        sign = np.where(bodies[:, 1] == self._object, 1.0, -1.0)
        bias = np.einsum("nij,nj->ni", frames, sign[:, None] * (on_object - on_other))
        at = addresses[rows][:, None] + np.arange(3)
        half_step = 0.5 * self._model.opt.timestep
        damping = np.array(data.efc_KBIP[:, 1])[at]
        reference = np.array(data.efc_aref)
        reference[at] -= (1 - half_step * damping) * bias
        data.efc_aref[:] = reference


def _cross(a: FloatArray, b: FloatArray) -> FloatArray:
    """``np.cross`` along the last axis, without its overhead on small arrays."""
    return np.stack(
        [
            a[..., 1] * b[..., 2] - a[..., 2] * b[..., 1],
            a[..., 2] * b[..., 0] - a[..., 0] * b[..., 2],
            a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0],
        ],
        axis=-1,
    )


def _cross_matrix(vector: FloatArray) -> FloatArray:
    x, y, z = vector.tolist()
    return np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])
