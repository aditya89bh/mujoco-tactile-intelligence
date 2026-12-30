"""Privileged contact measurements read from the MuJoCo solver.

Conventions, checked by tests/test_contacts.py:

* All vectors are in world axes and SI units.
* Forces are those acting **on the object**, whichever geom MuJoCo lists first.
* The contact normal points **into the object**.
* Velocities are object relative to pad at the contact point; the tangential part
  is the sliding velocity.

Controllers must never receive these values.
"""

from __future__ import annotations

from collections.abc import Collection
from dataclasses import dataclass

import mujoco
import numpy as np

from tactile_intelligence.interfaces import FloatArray


@dataclass(frozen=True)
class ContactSample:
    """One solver contact acting on the object."""

    other_geom: int
    position_m: FloatArray
    # Rows: normal (into the object), then two tangents; right-handed.
    frame: FloatArray
    normal_force_n: float
    tangential_force_n: FloatArray
    torsional_moment_n_m: float
    sliding_velocity_m_s: FloatArray
    normal_velocity_m_s: float
    penetration_m: float
    friction: float

    @property
    def force_n(self) -> FloatArray:
        force: FloatArray = self.frame[0] * self.normal_force_n + self.tangential_force_n
        return force

    @property
    def friction_utilisation(self) -> float:
        """Tangential force over the Coulomb limit; 1 means the contact is sliding."""
        limit = self.friction * self.normal_force_n
        return float(np.linalg.norm(self.tangential_force_n)) / limit if limit > 1e-9 else 0.0


def object_contacts(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    object_geoms: Collection[int],
    ignored_geoms: Collection[int] = (),
) -> list[ContactSample]:
    """Return every active contact on the object, which may have several geoms.

    Contacts with ``ignored_geoms`` are left out.

    Values belong to the last force computation. After ``mj_step`` that is the
    state before integration, one timestep behind ``data.time``.
    """
    samples = []
    wrench = np.zeros(6)
    velocities: dict[int, list[float]] = {}
    pairs = data.contact.geom[: data.ncon].tolist()
    for index, (first, second) in enumerate(pairs):
        if first not in object_geoms and second not in object_geoms:
            continue
        if first in ignored_geoms or second in ignored_geoms:
            continue
        contact = data.contact[index]
        if contact.efc_address < 0:
            continue
        mujoco.mj_contactForce(model, data, index, wrench)
        frame = np.array(contact.frame, dtype=np.float64).reshape(3, 3)
        # MuJoCo's normal points from geom1 to geom2 and the reported force acts
        # on geom2. If the object is geom1, use the reaction and turn the frame
        # by half a turn about its second tangent so that it stays right-handed.
        # Components along the normal and first tangent then keep their values.
        if first in object_geoms:
            tangential = -(frame[1] * wrench[1] + frame[2] * wrench[2])
            frame = frame * np.array([[-1.0], [-1.0], [1.0]])
            own, other = first, second
        else:
            tangential = frame[1] * wrench[1] + frame[2] * wrench[2]
            own, other = second, first
        position = np.array(contact.pos, dtype=np.float64)
        for geom in (own, other):
            if geom not in velocities:
                velocities[geom] = _spatial_velocity(model, data, geom)
        relative = _point_velocity(data, own, velocities[own], position) - _point_velocity(
            data, other, velocities[other], position
        )
        normal_velocity = float(relative @ frame[0])
        samples.append(
            ContactSample(
                other_geom=other,
                position_m=position,
                frame=frame,
                normal_force_n=float(wrench[0]),
                tangential_force_n=tangential,
                # A moment about the normal: reaction and flipped axis cancel.
                torsional_moment_n_m=float(wrench[3]),
                sliding_velocity_m_s=relative - normal_velocity * frame[0],
                normal_velocity_m_s=normal_velocity,
                penetration_m=max(0.0, -float(contact.dist)),
                friction=float(contact.friction[0]),
            )
        )
    return samples


def _spatial_velocity(model: mujoco.MjModel, data: mujoco.MjData, geom: int) -> list[float]:
    spatial = np.zeros(6)
    mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_GEOM, geom, spatial, 0)
    values: list[float] = spatial.tolist()
    return values


def _point_velocity(
    data: mujoco.MjData, geom: int, spatial: list[float], point: FloatArray
) -> FloatArray:
    """World velocity of the material point of ``geom`` at ``point``."""
    wx, wy, wz, vx, vy, vz = spatial
    x, y, z = (point - data.geom_xpos[geom]).tolist()
    # v + w x r, written out: np.cross dominated the episode's run time.
    return np.array([vx + wy * z - wz * y, vy + wz * x - wx * z, vz + wx * y - wy * x])
