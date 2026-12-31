"""A force and torque cell behind each pad, with errors of its own.

Phase 05 compares two uses of the *same* taxels. This is the other question: what if the
totals came from a separate instrument? The cell is modelled on the true taxel forces, whose
sums are the wrench on the pad. Its errors are added as patterns that change the sums and
nothing else, so a controller that reads totals needs no change.

**The magnitudes are assumptions of a sensible order. They describe no product**, and results
with them say nothing about commercial sensors.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass

import numpy as np

from tactile_intelligence.interfaces import FloatArray, Observation, TactileFrame


@dataclass(frozen=True)
class WrenchErrors:
    """Standard deviations; forces in N, torque about the closing axis in N m."""

    gain: float = 0.02
    crosstalk: float = 0.01  # share of the normal force in each shear axis
    force_bias_n: float = 0.02
    force_noise_n: float = 0.02
    torque_bias_n_m: float = 5e-5
    torque_noise_n_m: float = 1e-4


class WrenchCell:
    """Maps observations with ideal taxels to what two such cells would report."""

    def __init__(self, errors: WrenchErrors, seed: int) -> None:
        self._errors = errors
        self._random = np.random.default_rng([seed, 6])
        self._gain = 1 + errors.gain * self._random.standard_normal((2, 3))
        self._bias = errors.force_bias_n * self._random.standard_normal((2, 3))
        self._torque_bias = errors.torque_bias_n_m * self._random.standard_normal(2)

    def __call__(self, seen: Observation) -> Observation:
        if seen.tactile is None:
            return seen
        left, right = (self._reading(i, frame) for i, frame in enumerate(seen.tactile))
        return dataclasses.replace(seen, tactile=(left, right))

    def _reading(self, finger: int, frame: TactileFrame) -> TactileFrame:
        errors, count = self._errors, len(frame.normal_n)
        values: FloatArray = np.column_stack([frame.normal_n, frame.shear_n]) * self._gain[finger]
        values[:, 1:] += errors.crosstalk * values[:, :1]
        noise = errors.force_noise_n * self._random.standard_normal(3)
        values = values + (self._bias[finger] + noise) / count
        # A pattern with this moment about the centre and no resulting force.
        torque = self._torque_bias[finger] + errors.torque_noise_n_m * self._random.normal()
        y, z = (frame.positions_m - frame.positions_m.mean(axis=0)).T
        values[:, 1:] += torque * np.column_stack([-z, y]) / float((y**2 + z**2).sum())
        return dataclasses.replace(frame, normal_n=values[:, 0], shear_n=values[:, 1:])
