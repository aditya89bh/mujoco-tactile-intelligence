"""Mass properties of the test objects."""

from __future__ import annotations

from tactile_intelligence.config import ObjectConfig, Vector3


def principal_inertia(config: ObjectConfig) -> Vector3:
    """Principal moments about the centre of mass (kg m^2), uniform density by default."""
    if config.inertia_kg_m2 is not None:
        return config.inertia_kg_m2
    m = config.mass_kg
    if config.shape == "cuboid":
        x, y, z = config.size_m
        return (m * (y * y + z * z) / 12, m * (x * x + z * z) / 12, m * (x * x + y * y) / 12)
    radius = config.size_m[0] / 2
    if config.shape == "cylinder":
        height = config.size_m[1]
        transverse = m * (3 * radius**2 + height**2) / 12
        return (transverse, transverse, m * radius**2 / 2)
    sphere = 0.4 * m * radius**2
    return (sphere, sphere, sphere)
