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


class ContactBiasCorrection:
    """Apply between ``mj_step1`` and ``mj_step2``."""

    def __init__(self, model: mujoco.MjModel, object_geoms: Collection[int]) -> None:
        self._model = model
        self._geoms = frozenset(object_geoms)
        self._jacp = np.zeros((3, model.nv))
        self._jacr = np.zeros((3, model.nv))

    def apply(self, data: mujoco.MjData) -> None:
        for index in range(data.ncon):
            contact = data.contact[index]
            address = int(contact.efc_address)
            first, second = int(contact.geom1), int(contact.geom2)
            if address < 0 or not (first in self._geoms or second in self._geoms):
                continue
            frame = np.array(contact.frame).reshape(3, 3)
            point = np.array(contact.pos)
            linear_1, angular_1 = self._bias(data, point, first)
            linear_2, angular_2 = self._bias(data, point, second)
            # Row order for an elliptic cone: normal, two tangents, torsion, two rolling.
            bias = np.concatenate([frame @ (linear_2 - linear_1), frame @ (angular_2 - angular_1)])
            rows = int(contact.dim)
            damping = np.array(data.efc_KBIP[address : address + rows, 1])
            keep = 1 - 0.5 * self._model.opt.timestep * damping
            data.efc_aref[address : address + rows] -= keep * bias[:rows]

    def _bias(
        self, data: mujoco.MjData, point: np.ndarray, geom: int
    ) -> tuple[np.ndarray, np.ndarray]:
        body = int(self._model.geom_bodyid[geom])
        mujoco.mj_jacDot(self._model, data, self._jacp, self._jacr, point, body)
        return self._jacp @ data.qvel, self._jacr @ data.qvel
