"""Rigid-body Coulomb model of a symmetric two-finger grasp.

Assumes flat parallel pads, contact normals along the closing axis, a load through
the grasp centre (no net moment) and one coefficient for static and sliding
friction, as MuJoCo uses. Compliance and creep are ignored.
"""

from __future__ import annotations

import math

import numpy as np

from tactile_intelligence.config import Vector3
from tactile_intelligence.interfaces import FloatArray


def tangential_load(
    mass_kg: float,
    gravity_m_s2: float,
    upward_acceleration_m_s2: float = 0.0,
    external_force_n: Vector3 = (0.0, 0.0, 0.0),
) -> float:
    """Load in the pad plane (N) that friction must carry.

    A force along the closing axis is carried by the pads' normals. It shifts load
    from one finger to the other without changing the summed normal force, so it
    does not enter while both fingers stay loaded.
    """
    _, y, z = external_force_n
    return math.hypot(y, z - mass_kg * (gravity_m_s2 + upward_acceleration_m_s2))


def minimum_grip_force(tangential_load_n: float, friction: float) -> float:
    """Smallest normal force per finger (N) that holds the load: load / (2 mu)."""
    return tangential_load_n / (2 * friction)


def sliding_acceleration(
    mass_kg: float, gravity_m_s2: float, friction: float, grip_force_n: float
) -> float:
    """Downward acceleration (m/s^2) of an object sliding between held pads."""
    return max(0.0, gravity_m_s2 - 2 * friction * grip_force_n / mass_kg)


def torsional_capacity(grip_force_n: float, torsional_friction_m: float) -> float:
    """Moment (N m) about the closing axis that two point contacts can carry."""
    return float(2 * np.float64(torsional_friction_m) * grip_force_n)


def object_load(
    mass_kg: float, acceleration_m_s2: FloatArray, gripper_rotation: FloatArray, gravity: float
) -> FloatArray:
    """Force (N) the pads must supply, in gripper axes, for each row of a motion.

    ``acceleration_m_s2`` has shape (n, 3) in world axes and ``gripper_rotation``
    (n, 3, 3). Column 0 is the closing axis; columns 1 and 2 need friction.
    """
    needed = mass_kg * (acceleration_m_s2 + np.array([0.0, 0.0, gravity]))
    load: FloatArray = np.einsum("nij,ni->nj", gripper_rotation, needed)
    return load


def off_centre_grip_force(
    load_n: float,
    offset_m: float,
    friction: float,
    pad_half_size_m: tuple[float, float],
    torsional_friction_m: float,
) -> float:
    """Smallest force per finger that carries a load applied beside the pads' centre.

    ``offset_m`` is the distance between the pad centre and the load's line of action.
    Upper-bound limit analysis: each pad touches at its four corners with a quarter of
    the grip force, and the object may slide with any velocity in the pad plane. The
    contact cone couples sliding and spinning friction, so the power dissipated in a
    corner is ``N sqrt(mu^2 v^2 + mu_t^2 w^2)``. The critical load is the smallest ratio
    of dissipated to supplied power over all motions, which is a convex problem.
    """
    a, b = pad_half_size_m
    corners = np.array([[a, b], [a, -b], [-a, b], [-a, -b]])

    def critical_ratio(spin: FloatArray) -> FloatArray:
        # Motion normalised so that the load's point of application drops at unit speed.
        # The corners are symmetric, so sideways motion can only add dissipation.
        down = 1 - spin * offset_m
        x = spin[..., None] * corners[:, 1]
        z = down[..., None] + spin[..., None] * corners[:, 0]
        torsion = torsional_friction_m * spin[..., None]
        power: FloatArray = np.sqrt(friction**2 * (x**2 + z**2) + torsion**2).mean(axis=-1)
        return 2 * power  # two pads

    centre, width = 0.0, 2 / min(a, b)
    best = float("inf")
    for _ in range(40):
        spin = np.linspace(centre - width, centre + width, 201)
        ratio = critical_ratio(spin)
        index = int(np.argmin(ratio))
        best, centre, width = float(ratio[index]), float(spin[index]), width / 5
    return load_n / best


def coulomb_slip(
    load_n: FloatArray, mass_kg: float, friction: float, grip_force_n: float, timestep_s: float
) -> float:
    """Largest distance (m) a rigid block slides between two pads under a varying load.

    ``load_n`` has shape (n, 2): the force needed in the pad plane to follow the gripper.
    Friction supplies all of it while it can; the shortfall accelerates the block. A
    load that exceeds the limit briefly therefore moves the block only a little.
    """
    capacity = 2 * friction * grip_force_n
    vx = vz = x = z = furthest = 0.0
    for fx, fz in load_n.tolist():
        # Friction that would stop all relative motion within this step.
        wx, wz = fx - mass_kg * vx / timestep_s, fz - mass_kg * vz / timestep_s
        wanted = math.hypot(wx, wz)
        scale = min(1.0, capacity / wanted) if wanted > 0 else 0.0
        vx += (scale * wx - fx) / mass_kg * timestep_s
        vz += (scale * wz - fz) / mass_kg * timestep_s
        x += vx * timestep_s
        z += vz * timestep_s
        furthest = max(furthest, math.hypot(x, z))
    return furthest


def slip_limited_grip_force(
    load_n: FloatArray, mass_kg: float, friction: float, timestep_s: float, slip_m: float
) -> float:
    """Force per finger (N) at which ``coulomb_slip`` reaches ``slip_m``."""
    high = float(np.linalg.norm(load_n, axis=1).max()) / (2 * friction)
    low = 0.0
    for _ in range(25):
        middle = 0.5 * (low + high)
        if coulomb_slip(load_n, mass_kg, friction, middle, timestep_s) > slip_m:
            low = middle
        else:
            high = middle
    return high
