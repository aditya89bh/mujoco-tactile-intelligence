"""Rigid-body Coulomb model of a symmetric two-finger grasp.

Assumes flat parallel pads, contact normals along the closing axis, a load through
the grasp centre (no net moment) and one coefficient for static and sliding
friction, as MuJoCo uses. Compliance and creep are ignored.
"""

from __future__ import annotations

import math

import numpy as np

from tactile_intelligence.config import Vector3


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
