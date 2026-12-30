"""Analytical partial slip of a curved contact, and a quasi-static brush contact patch.

``q`` is the tangential load as a share of the friction limit. Partial (incipient) slip
is the state 0 < q < 1: the edge of the patch slides while its centre still sticks.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from tactile_intelligence.interfaces import FloatArray


def winkler_slip_fraction(q: float) -> float:
    """Sliding share of the area for independent springs under a parabolic pressure.

    Every spring sees the same shear displacement, and those with little pressure slide
    first. Integrating gives ``q = 1 - (1 - s)^2`` for the sliding share ``s``.
    """
    return float(1 - (1 - min(1.0, q)) ** 0.5)


def mindlin_slip_fraction(q: float) -> float:
    """Cattaneo-Mindlin result for a sphere on an elastic half-space."""
    return float(1 - (1 - min(1.0, q)) ** (2 / 3))


def winkler_shift(q: float, friction: float, peak_pressure_pa: float, shear_n_m3: float) -> float:
    """Rigid shift (m) of independent springs under a parabolic pressure at load ``q``.

    The patch slides as a whole when its shift has overcome the peak pressure's limit.
    """
    return winkler_slip_fraction(q) * friction * peak_pressure_pa / shear_n_m3


def winkler_contact(
    normal_n: float, curvature_radius_m: float, normal_n_m3: float
) -> tuple[float, float]:
    """Contact radius (m) and peak pressure (Pa) of a curved pad on independent springs.

    Pressure is ``k (d - r^2 / 2R)``, so the force is ``pi k R d^2`` at compression ``d``.
    """
    depth = (normal_n / (np.pi * normal_n_m3 * curvature_radius_m)) ** 0.5
    return float((2 * curvature_radius_m * depth) ** 0.5), float(normal_n_m3 * depth)


class BrushPatch:
    """Independent spring bristles, driven by the total load of an ordinary contact.

    This adds no dynamics: it distributes a known normal force, its centre, a tangential
    force and a moment about the normal over the patch, and tracks which bristles slide.
    Bristles keep their shear between updates, so loading and unloading differ.

    The result is what this model says happens inside the contact. It is a reference, not
    an observation of a physical truth.
    """

    def __init__(
        self,
        taxels: int,
        width_m: float,
        curvature_radius_m: float,
        normal_stiffness_n_m: float,
        friction: float,
        shear_stiffness_n_m: float | None = None,
    ) -> None:
        axis = (np.arange(taxels) - (taxels - 1) / 2) * width_m / taxels
        y, z = np.meshgrid(axis, axis, indexing="ij")
        self.positions_m = np.column_stack([y.ravel(), z.ravel()])
        self._drop = (self.positions_m**2).sum(axis=1) / (2 * curvature_radius_m)
        self._kn, self._mu = normal_stiffness_n_m, friction
        # Without a moment only ratios of shear matter, so any equal stiffness will do.
        self._ks = normal_stiffness_n_m if shear_stiffness_n_m is None else shear_stiffness_n_m
        # Force gradient of (sideways, sideways, twist) for every bristle.
        lever = np.column_stack([-self.positions_m[:, 1], self.positions_m[:, 0]])
        self._modes = np.concatenate(
            [np.tile(np.eye(2), (len(lever), 1, 1)), lever[:, :, None]], 2
        )
        self._planes = np.column_stack([np.ones(len(lever)), self.positions_m])
        self.reset()

    def reset(self) -> None:
        count = len(self.positions_m)
        self.normal_n = np.zeros(count)
        self.shear_n = np.zeros((count, 2))
        # Path the object has slid over each bristle since the two met.
        self.slip_m = np.zeros((count, 2))
        # Shift along the pad and twist (rad) of the object since it was first loaded.
        self.shift = np.zeros(3)

    @property
    def sliding(self) -> NDArray[np.bool_]:
        """Loaded bristles at their friction limit."""
        limit = self._mu * self.normal_n
        at_limit: NDArray[np.bool_] = (self.normal_n > 0) & (
            np.linalg.norm(self.shear_n, axis=1) >= limit * (1 - 1e-9)
        )
        return at_limit

    @property
    def slip_fraction(self) -> float:
        """Share of the loaded bristles that are at their friction limit."""
        loaded = int((self.normal_n > 0).sum())
        return int(self.sliding.sum()) / loaded if loaded else 0.0

    @property
    def centre_m(self) -> FloatArray:
        """Centre of pressure; NaN without load."""
        total = self.normal_n.sum()
        if total <= 0:
            return np.full(2, np.nan)
        centre: FloatArray = self.normal_n @ self.positions_m / total
        return centre

    def update(
        self,
        normal_n: float,
        tangential_n: FloatArray,
        centre_m: tuple[float, float] = (0.0, 0.0),
        torsion_n_m: float = 0.0,
    ) -> bool:
        """Move to a new total load. Returns False if the patch slides as a whole."""
        if normal_n <= 0:
            self.reset()
            return False
        self.normal_n = self._pressure(normal_n, centre_m)
        limit = self._mu * self.normal_n
        target = np.array([*tangential_n, torsion_n_m])
        length = float(np.abs(self.positions_m).max())
        # No bristle can store more shift than this, so a larger one means gross slip.
        furthest = 4 * float(limit.max()) / self._ks
        scale = np.array([1.0, 1.0, 1 / length])
        move, before = np.zeros(3), self.shear_n
        shear = self._clip(before, limit)
        for _ in range(60):
            residual = target - np.einsum("nij,ni->j", self._modes, shear)
            if np.abs(residual * scale).max() < 1e-10 * max(1.0, normal_n):
                return self._accept(move, shear, before)
            trial = before + self._ks * self._modes @ move
            tangent = self._tangent(trial, limit)
            step = np.linalg.solve(tangent + 1e-9 * self._ks * np.diag(1 / scale**2), residual)
            size = float(np.abs(step / scale).max())
            move = move + step * min(1.0, 0.5 * furthest / size if size > 0 else 1.0)
            shear = self._clip(before + self._ks * self._modes @ move, limit)
            if np.abs(move / scale).max() > furthest:
                break
        self._accept(move, shear, before)
        # Beyond the limit every bristle slides along the load.
        if abs(torsion_n_m) < 1e-12 and np.linalg.norm(tangential_n) > 0:
            self.shear_n = np.outer(limit, tangential_n / np.linalg.norm(tangential_n))
        return False

    def carries(self, normal_n: float, tangential_n: FloatArray, torsion_n_m: float) -> bool:
        """Whether a fresh patch can hold a load. Approaches it in steps, because one large
        step to a load just below the limit may not converge."""
        self.reset()
        shares = (0.7, 0.9, 0.95, 0.975, 0.99, 1.0)
        return all(
            self.update(normal_n, share * tangential_n, torsion_n_m=share * torsion_n_m)
            for share in shares
        )

    def _accept(self, move: FloatArray, shear: FloatArray, before: FloatArray) -> bool:
        self.shift = self.shift + move
        travelled = self._modes @ move - (shear - before) / self._ks
        self.slip_m = np.where(self.normal_n[:, None] > 0, self.slip_m + travelled, 0.0)
        self.shear_n = shear
        return True

    def _pressure(self, normal_n: float, centre_m: tuple[float, float]) -> FloatArray:
        """Bristle forces of a tilted plane that match the force and its centre."""
        drop = np.sort(self._drop)
        # Compression such that the springs in contact add up to the normal force.
        counts = np.arange(1, drop.size + 1)
        depths = (normal_n / self._kn + np.cumsum(drop)) / counts
        plane = np.array([float(depths[np.flatnonzero(depths >= drop)[-1]]), 0.0, 0.0])
        target = normal_n * np.array([1.0, *centre_m])
        force: FloatArray = self._kn * np.maximum(0.0, self._planes @ plane - self._drop)
        if centre_m == (0.0, 0.0):
            return force
        for _ in range(60):
            residual = target - self._planes.T @ force
            if np.abs(residual).max() < 1e-12 * max(1.0, normal_n):
                return force
            active = self._planes[force > 0]
            step = np.linalg.lstsq(self._kn * active.T @ active, residual, rcond=None)[0]
            # Halve the step until the error falls: the set of loaded bristles may change.
            error = np.linalg.norm(residual / [1.0, 0.01, 0.01])
            for _ in range(20):
                force = self._kn * np.maximum(0.0, self._planes @ (plane + step) - self._drop)
                missing = target - self._planes.T @ force
                if np.linalg.norm(missing / [1.0, 0.01, 0.01]) < error:
                    break
                step = step / 2
            plane = plane + step
        raise ValueError(f"no pressure on this pad has its centre at {centre_m}")

    def _tangent(self, trial: FloatArray, limit: FloatArray) -> FloatArray:
        size = np.linalg.norm(trial, axis=1)
        sliding = size > limit
        share = np.where(sliding, limit / np.maximum(size, 1e-300), 1.0)
        along = trial / np.maximum(size, 1e-300)[:, None]
        # A sliding bristle keeps the size of its force and can only turn it.
        kept = np.eye(2) - sliding[:, None, None] * along[:, :, None] * along[:, None]
        local = share[:, None, None] * kept
        tangent: FloatArray = self._ks * np.einsum(
            "nai,nab,nbj->ij", self._modes, local, self._modes
        )
        return tangent

    @staticmethod
    def _clip(shear: FloatArray, limit: FloatArray) -> FloatArray:
        size = np.linalg.norm(shear, axis=1)
        scale = np.where(size > limit, limit / np.maximum(size, 1e-300), 1.0)
        clipped: FloatArray = shear * scale[:, None]
        return clipped
