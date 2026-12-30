"""Scheduled external wrenches on the object."""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np

from tactile_intelligence.config import DisturbanceConfig
from tactile_intelligence.interfaces import FloatArray


def external_wrench(disturbances: Sequence[DisturbanceConfig], hold_time_s: float) -> FloatArray:
    """Sum of active wrenches (force, torque) at a time after the hold phase began."""
    total = np.zeros(6)
    for disturbance in disturbances:
        elapsed = hold_time_s - disturbance.start_s
        if not 0 <= elapsed < disturbance.duration_s:
            continue
        scale = 1.0
        if disturbance.shape == "half_sine":
            scale = math.sin(math.pi * elapsed / disturbance.duration_s)
        elif disturbance.shape == "ramp":
            scale = elapsed / disturbance.duration_s
        total += scale * np.array([*disturbance.force_n, *disturbance.torque_n_m])
    return total
