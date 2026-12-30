"""Compliant fingertip: a square array of taxels on springs.

Pad axes: x points at the object, y and z span the pad. Every taxel is a small sphere on
three sliding joints with linear springs. The object touches the taxels only; the plate
behind them carries the springs. Friction acts between each taxel and the object, so the
lightly loaded edge can slide while the centre sticks.
"""

from __future__ import annotations

from collections.abc import Collection, Sequence
from dataclasses import dataclass

import mujoco
import numpy as np
from numpy.typing import NDArray

from tactile_intelligence.config import FingertipConfig
from tactile_intelligence.interfaces import FloatArray, TactileFrame, TactileSource

AXES = "xyz"
_COLOUR = (0.13, 0.52, 0.56, 1.0)
# MuJoCo clips impedances to 0.0001-0.9999. Below 0.3 the contact is overdamped per step.
MIN_IMPEDANCE, MAX_IMPEDANCE = 0.3, 0.999


def taxel_name(pad: str, index: int) -> str:
    return f"{pad}_taxel_{index}"


def taxel_grid(taxels: int, half_size_m: tuple[float, float]) -> FloatArray:
    """Rest positions (y, z) of the taxels, one row each."""
    share = (2 * np.arange(taxels) + 1) / taxels - 1
    y, z = np.meshgrid(share * half_size_m[0], share * half_size_m[1], indexing="ij")
    return np.column_stack([y.ravel(), z.ravel()])


def surface_drop(positions_m: FloatArray, curvature_radius_m: float) -> FloatArray:
    """How far the curved surface lies behind its tip."""
    drop: FloatArray = (positions_m**2).sum(axis=1) / (2 * curvature_radius_m)
    return drop


def taxel_stiffness(
    fingertip: FingertipConfig, half_size_m: tuple[float, float]
) -> tuple[float, float]:
    """Normal and shear stiffness (N/m) of the skin that one taxel stands for."""
    area = 4 * half_size_m[0] * half_size_m[1] / fingertip.taxels**2
    return fingertip.normal_stiffness_n_m3 * area, fingertip.shear_stiffness_n_m3 * area


def spring_constants(
    fingertip: FingertipConfig, half_size_m: tuple[float, float]
) -> tuple[float, float]:
    """Normal and shear spring constant (N/m) of one taxel.

    The contact yields too, so the normal spring is stiffer than the skin. In shear a
    sticking contact is rigid.
    """
    normal, shear = taxel_stiffness(fingertip, half_size_m)
    return normal / (1 - fingertip.contact_share), shear


def add_taxels(
    pad: mujoco.MjsBody, name: str, fingertip: FingertipConfig, half_size_m: tuple[float, float]
) -> None:
    """Add the array to a pad body whose origin is the tip of the fingertip."""
    positions = taxel_grid(fingertip.taxels, half_size_m)
    drops = surface_drop(positions, fingertip.curvature_radius_m)
    normal, shear = spring_constants(fingertip, half_size_m)
    count = fingertip.taxels**2
    mass = fingertip.skin_mass_kg / count
    radius = fingertip.tip_radius_m
    springs = (
        (normal, fingertip.added_normal_inertia_kg / count),
        (shear, fingertip.added_shear_inertia_kg / count),
        (shear, fingertip.added_shear_inertia_kg / count),
    )
    for index, ((y, z), drop) in enumerate(zip(positions.tolist(), drops.tolist(), strict=True)):
        body = pad.add_body(name=taxel_name(name, index), pos=[-drop - radius, y, z])
        body.explicitinertial = True
        body.mass, body.inertia = mass, (1e-9, 1e-9, 1e-9)
        body.ipos, body.iquat = (0.0, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0)
        for axis, (stiffness, armature) in enumerate(springs):
            damping = 2 * fingertip.damping_ratio * (stiffness * (mass + armature)) ** 0.5
            body.add_joint(
                name=f"{taxel_name(name, index)}_{AXES[axis]}",
                type=mujoco.mjtJoint.mjJNT_SLIDE,
                axis=np.eye(3)[axis].tolist(),
                stiffness=[stiffness, 0, 0],
                damping=[damping, 0, 0],
                armature=armature,
                frictionloss=0.0,
                limited=False,
            )
        body.add_geom(
            name=taxel_name(name, index),
            type=mujoco.mjtGeom.mjGEOM_SPHERE,
            size=[radius, 0, 0],
            rgba=_COLOUR,
            # Taxels touch the object through explicit pairs only.
            contype=0,
            conaffinity=0,
        )


def add_coupling(
    spec: mujoco.MjSpec, name: str, fingertip: FingertipConfig, half_size_m: tuple[float, float]
) -> None:
    """Springs between neighbours, on the difference of their deflections."""
    n = fingertip.taxels
    normal, shear = taxel_stiffness(fingertip, half_size_m)
    index = np.arange(n * n).reshape(n, n)
    pairs = [
        *zip(index[:-1].ravel().tolist(), index[1:].ravel().tolist(), strict=True),
        *zip(index[:, :-1].ravel().tolist(), index[:, 1:].ravel().tolist(), strict=True),
    ]
    for first, second in pairs:
        for axis, stiffness in zip(AXES, (normal, shear, shear), strict=True):
            tendon = spec.add_tendon(
                name=f"{name}_link_{first}_{second}_{axis}",
                stiffness=[fingertip.coupling * stiffness, 0, 0],
            )
            tendon.wrap_joint(f"{taxel_name(name, first)}_{axis}", 1.0)
            tendon.wrap_joint(f"{taxel_name(name, second)}_{axis}", -1.0)


def contact_impedance(
    fingertip: FingertipConfig, half_size_m: tuple[float, float], object_mass_kg: float
) -> float:
    """Constraint impedance that gives the contact its share of the compliance.

    A resting contact of impedance d deflects by ``(1 - d) A T^2`` per newton. A is the
    inverse inertia at the contact, T its time constant. See docs/taxel_array_design.md.
    """
    count = fingertip.taxels**2
    normal = fingertip.skin_mass_kg + fingertip.added_normal_inertia_kg
    shear = fingertip.skin_mass_kg + fingertip.added_shear_inertia_kg
    # MuJoCo averages the inverse inertia over the three directions.
    inverse = count * (1 / normal + 2 / shear) / 3 + 1 / object_mass_kg
    stiffness, _ = taxel_stiffness(fingertip, half_size_m)
    softness = fingertip.contact_share / stiffness
    impedance = 1 - softness / (inverse * fingertip.contact_time_constant_s**2)
    if not MIN_IMPEDANCE <= impedance <= MAX_IMPEDANCE:
        raise ValueError(
            f"contact impedance {impedance:.3f} is outside [{MIN_IMPEDANCE}, {MAX_IMPEDANCE}]: "
            "change contact_share, contact_time_constant_s or the added inertia"
        )
    return impedance


def set_fingertip_options(spec: mujoco.MjSpec) -> None:
    """Solver options that every model with compliant fingertips needs."""
    # Explicit joint damping, which the Panda cell uses too. See laboratory.py.
    spec.option.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_EULERDAMP)
    # At its default tolerance the friction refinement stops before it has converged, and
    # sticking taxels creep.
    spec.option.noslip_tolerance = 0.0


def add_contacts(
    spec: mujoco.MjSpec,
    pad: str,
    fingertip: FingertipConfig,
    half_size_m: tuple[float, float],
    object_geoms: Sequence[str],
    friction: float,
    object_mass_kg: float,
) -> None:
    """Let every taxel touch the object, without torsional friction of its own.

    Explicit pairs, because only they accept a separate regularisation of friction.
    """
    impedance = contact_impedance(fingertip, half_size_m, object_mass_kg)
    for index in range(fingertip.taxels**2):
        for geom in object_geoms:
            pair = spec.add_pair(geomname1=taxel_name(pad, index), geomname2=geom, condim=3)
            pair.friction = [friction, friction, 0.005, 0.0001, 0.0001]
            pair.solref = [fingertip.contact_time_constant_s, 1]
            pair.solreffriction = [fingertip.friction_time_constant_s, 1]
            pair.solimp = [impedance, impedance, 0.001, 0.5, 2]


class TaxelArray:
    """Reads the taxels as a sensor would: spring deflection times stiffness.

    This is the elastic force. Damping and the taxels' inertia are left out, so it lags the
    contact force slightly while the load changes.
    """

    def __init__(
        self,
        model: mujoco.MjModel,
        pad: str,
        fingertip: FingertipConfig,
        half_size_m: tuple[float, float],
    ) -> None:
        count = fingertip.taxels**2
        self.positions_m = taxel_grid(fingertip.taxels, half_size_m)
        self._area = 4 * half_size_m[0] * half_size_m[1] / count
        normal, shear = spring_constants(fingertip, half_size_m)
        # Deflection along +x moves a taxel towards the object, which unloads it.
        self._stiffness = np.array([normal, shear, shear])
        self._qpos = np.array(
            [
                [int(model.joint(f"{taxel_name(pad, i)}_{a}").qposadr[0]) for a in AXES]
                for i in range(count)
            ]
        )

    def read(self, data: mujoco.MjData) -> TactileFrame:
        # The pad pushes the object with the force that deflects the taxel, reversed.
        force = -self._stiffness * np.array(data.qpos)[self._qpos]
        return TactileFrame(
            time_s=float(data.time),
            source=TactileSource.TAXEL_ARRAY,
            positions_m=self.positions_m,
            element_area_m2=self._area,
            normal_n=force[:, 0],
            shear_n=force[:, 1:],
            valid=np.ones(len(force), dtype=np.bool_),
        )


@dataclass(frozen=True)
class PatchTruth:
    """Privileged contact state of every taxel, in pad axes. Never a sensor signal.

    ``slip_m`` is the tangential path the object has travelled over each taxel since the
    two met. It comes from positions and velocities only, not from forces or deflections.
    """

    normal_n: FloatArray  # (n,), force on the object
    shear_n: FloatArray  # (n, 2)
    normal_velocity_m_s: FloatArray  # (n,)
    slip_velocity_m_s: FloatArray  # (n, 2), object relative to taxel
    slip_m: FloatArray  # (n, 2)
    friction_limit_n: FloatArray  # (n,)
    centre_m: FloatArray  # (3,), force-weighted, world axes; NaN without contact
    pad_rotation: FloatArray  # (3, 3), world from pad
    penetration_m: float

    @property
    def loaded(self) -> NDArray[np.bool_]:
        loaded: NDArray[np.bool_] = self.normal_n > 1e-6
        return loaded


class TaxelTruth:
    """Extracts ``PatchTruth`` from the solver and integrates the local slip."""

    def __init__(
        self, model: mujoco.MjModel, pad: str, taxels: int, object_geoms: Collection[int]
    ) -> None:
        self._model = model
        self._count = taxels**2
        self._pad = int(model.body(pad).id)
        self._taxel_of = np.full(model.ngeom, -1)
        for index in range(self._count):
            self._taxel_of[int(model.geom(taxel_name(pad, index)).id)] = index
        self._is_object = np.isin(np.arange(model.ngeom), list(object_geoms))
        self.reset()

    def reset(self) -> None:
        self._slip = np.zeros((self._count, 2))
        self._time = -1.0

    def read(self, data: mujoco.MjData) -> PatchTruth:
        """State at the last force computation. Call once per physics step."""
        count, n = self._count, data.ncon
        geoms = np.array(data.contact.geom[:n]).reshape(-1, 2)
        address = np.array(data.contact.efc_address[:n])
        first = self._is_object[geoms[:, 0]]
        other = np.where(first, geoms[:, 1], geoms[:, 0])
        taxel = np.where(first | self._is_object[geoms[:, 1]], self._taxel_of[other], -1)
        rows = np.flatnonzero((taxel >= 0) & (address >= 0))
        taxel, first, geoms, address = taxel[rows], first[rows], geoms[rows], address[rows]
        rotation = np.array(data.xmat[self._pad]).reshape(3, 3)
        points = np.array(data.contact.pos[:n]).reshape(-1, 3)[rows]
        frames = np.array(data.contact.frame[:n]).reshape(-1, 3, 3)[rows]
        # Force on geom2 in contact axes; reversed where the object is geom1.
        sign = np.where(first, -1.0, 1.0)
        local = np.array(data.efc_force)[address[:, None] + np.arange(3)].reshape(-1, 3)
        world = sign[:, None] * np.einsum("nji,nj->ni", frames, local)
        bodies = self._model.geom_bodyid[geoms]
        relative = self._point_velocity(data, bodies[:, 1], points) - self._point_velocity(
            data, bodies[:, 0], points
        )
        relative *= sign[:, None]
        normals = frames[:, 0] * sign[:, None]
        approach = np.einsum("ni,ni->n", relative, normals)
        sliding = (relative - approach[:, None] * normals) @ rotation

        force = np.zeros((count, 3))
        np.add.at(force, taxel, world @ rotation)
        limit = np.zeros(count)
        np.add.at(limit, taxel, np.array(data.contact.friction[:n])[rows, 0] * local[:, 0])
        velocity, normal_velocity = np.zeros((count, 2)), np.zeros(count)
        velocity[taxel], normal_velocity[taxel] = sliding[:, 1:], approach
        self._integrate(float(data.time), force[:, 0] > 1e-6, velocity)
        total = force[:, 0].sum()
        centre = np.full(3, np.nan)
        if total > 0:
            centre = np.average(points, axis=0, weights=np.maximum(local[:, 0], 0))
        return PatchTruth(
            normal_n=force[:, 0],
            shear_n=force[:, 1:],
            normal_velocity_m_s=normal_velocity,
            slip_velocity_m_s=velocity,
            slip_m=self._slip.copy(),
            friction_limit_n=limit,
            centre_m=centre,
            pad_rotation=rotation,
            penetration_m=max(0.0, -float(np.array(data.contact.dist[:n])[rows].min(initial=0))),
        )

    def _integrate(self, time_s: float, loaded: NDArray[np.bool_], velocity: FloatArray) -> None:
        if time_s != self._time:
            self._slip = np.where(
                loaded[:, None], self._slip + velocity * self._model.opt.timestep, 0.0
            )
            self._time = time_s

    def _point_velocity(
        self, data: mujoco.MjData, bodies: NDArray[np.intp], points: FloatArray
    ) -> FloatArray:
        spatial = np.array(data.cvel)[bodies]
        origin = np.array(data.subtree_com)[self._model.body_rootid[bodies]]
        velocity: FloatArray = spatial[:, 3:] + np.cross(spatial[:, :3], points - origin)
        return velocity
