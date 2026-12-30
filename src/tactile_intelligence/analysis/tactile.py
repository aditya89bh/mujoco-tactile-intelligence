"""Estimates derived from a tactile frame. None of these is a direct measurement."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from tactile_intelligence.interfaces import FloatArray, TactileFrame


@dataclass(frozen=True)
class ContactEstimate:
    """``pressure_pa`` assumes that every element's force is spread evenly over
    ``element_area_m2``, its cell of the grid. A smaller true contact inside a cell has a
    higher pressure than this says."""

    pressure_pa: FloatArray  # (n,)
    contact_area_m2: float  # whole cells, so its resolution is one cell
    centre_m: FloatArray  # (2,), pad y and z; NaN without contact


def estimate_contact(frame: TactileFrame, threshold_n: float = 0.01) -> ContactEstimate:
    """Elements below ``threshold_n`` count as unloaded, and so do invalid ones."""
    loaded = frame.valid & (frame.normal_n > threshold_n)
    force = np.where(loaded, frame.normal_n, 0.0)
    total = force.sum()
    centre = force @ frame.positions_m / total if total > 0 else np.full(2, np.nan)
    return ContactEstimate(
        pressure_pa=force / frame.element_area_m2,
        contact_area_m2=float(loaded.sum()) * frame.element_area_m2,
        centre_m=centre,
    )


def shear_utilisation(frame: TactileFrame) -> FloatArray:
    """Shear over normal force of every loaded element; NaN elsewhere."""
    size = np.linalg.norm(frame.shear_n, axis=1)
    ratio: FloatArray = np.full(size.shape, np.nan)
    loaded = frame.valid & (frame.normal_n > 0)
    ratio[loaded] = size[loaded] / frame.normal_n[loaded]
    return ratio
