"""Mass properties of the test objects."""

from __future__ import annotations

import numpy as np

from tactile_intelligence.config import ObjectConfig, ObjectShape, Vector3
from tactile_intelligence.interfaces import FloatArray

_AXIS_ORDER = {"x": [2, 0, 1], "y": [0, 2, 1], "z": [0, 1, 2]}


def principal_inertia(config: ObjectConfig) -> Vector3:
    """Principal moments about the centre of mass (kg m^2), uniform density by default."""
    if config.inertia_kg_m2 is not None:
        return config.inertia_kg_m2
    if config.shape == "compound":
        raise ValueError("a compound object has a full inertia; use mass_properties")
    return _uniform_moments(config.shape, config.size_m, config.mass_kg)


def _uniform_moments(shape: ObjectShape, size: tuple[float, ...], m: float) -> Vector3:
    if shape == "cuboid":
        x, y, z = size
        return (m * (y * y + z * z) / 12, m * (x * x + z * z) / 12, m * (x * x + y * y) / 12)
    radius = size[0] / 2
    if shape == "cylinder":
        height = size[1]
        transverse = m * (3 * radius**2 + height**2) / 12
        return (transverse, transverse, m * radius**2 / 2)
    sphere = 0.4 * m * radius**2
    return (sphere, sphere, sphere)


def mass_properties(config: ObjectConfig) -> tuple[FloatArray, FloatArray]:
    """Centre of mass in the object frame and the 3x3 inertia about it.

    Parts have uniform density. The parallel-axis theorem combines them.
    """
    shift = np.array(config.centre_of_mass_shift_m)
    if not config.parts:
        return shift, np.diag(principal_inertia(config))
    masses = np.array([part.mass_fraction * config.mass_kg for part in config.parts])
    centres = np.array([part.position_m for part in config.parts])
    centre = masses @ centres / masses.sum()
    if config.inertia_kg_m2 is not None:
        return centre + shift, np.diag(config.inertia_kg_m2)
    inertia = np.zeros((3, 3))
    for part, mass, position in zip(config.parts, masses, centres - centre, strict=True):
        moments = _uniform_moments(part.shape, part.size_m, float(mass))
        inertia += np.diag([moments[i] for i in _AXIS_ORDER[part.axis]])
        inertia += mass * (position @ position * np.eye(3) - np.outer(position, position))
    return centre + shift, inertia
