"""Analytical partial slip of a curved contact, and a quasi-static brush patch.

``q`` is the tangential load as a share of the friction limit. Partial (incipient) slip
is the state 0 < q < 1: the edge of the patch slides while its centre still sticks.
"""

from __future__ import annotations

import numpy as np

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


class BrushPatch:
    """Taxels as springs, driven by the total force of an ordinary rigid contact.

    This adds no dynamics: it distributes a known normal and tangential force over the
    patch and tracks which taxels slide. The pressure follows from the pad's curvature.
    All shear springs are equal, so their stiffness cancels out.
    """

    def __init__(
        self,
        taxels: int,
        width_m: float,
        curvature_radius_m: float,
        normal_stiffness_n_m: float,
        friction: float,
    ) -> None:
        axis = (np.arange(taxels) - (taxels - 1) / 2) * width_m / taxels
        x, y = np.meshgrid(axis, axis, indexing="ij")
        self._drop = ((x**2 + y**2) / (2 * curvature_radius_m)).ravel()
        self._kn, self._mu = normal_stiffness_n_m, friction
        self.normal_n = np.zeros(self._drop.size)
        self.shear_n = np.zeros((self._drop.size, 2))

    @property
    def slip_fraction(self) -> float:
        """Share of the loaded taxels that are at their friction limit."""
        loaded = self.normal_n > 0
        if not loaded.any():
            return 0.0
        limit = self._mu * self.normal_n[loaded]
        sliding = np.linalg.norm(self.shear_n[loaded], axis=1) >= limit * (1 - 1e-9)
        return float(sliding.mean())

    def update(self, normal_n: float, tangential_n: FloatArray) -> bool:
        """Move to a new total force. Returns False if the patch slides as a whole."""
        drop = np.sort(self._drop)
        # Compression such that the springs in contact add up to the normal force.
        counts = np.arange(1, drop.size + 1)
        depths = (normal_n / self._kn + np.cumsum(drop)) / counts
        depth = float(depths[np.flatnonzero(depths >= drop)[-1]])
        self.normal_n = self._kn * np.maximum(0.0, depth - self._drop)
        limit = self._mu * self.normal_n
        if np.linalg.norm(tangential_n) >= limit.sum():
            direction = tangential_n / np.linalg.norm(tangential_n)
            self.shear_n = np.outer(limit, direction)
            return False
        shear = self._clip(self.shear_n, limit)
        for _ in range(100):
            missing = tangential_n - shear.sum(axis=0)
            if np.linalg.norm(missing) < 1e-9 * max(1.0, normal_n):
                break
            sticking = np.linalg.norm(shear, axis=1) < limit * (1 - 1e-12)
            move = missing / max(1, int(sticking.sum()))
            shear = self._clip(shear + move, limit)
        self.shear_n = shear
        return True

    @staticmethod
    def _clip(shear: FloatArray, limit: FloatArray) -> FloatArray:
        size = np.linalg.norm(shear, axis=1)
        scale = np.where(size > limit, limit / np.maximum(size, 1e-300), 1.0)
        clipped: FloatArray = shear * scale[:, None]
        return clipped
