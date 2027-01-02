"""How much of the available friction a grasp uses, from tactile frames alone.

``u = D / (mu N)`` with the friction force in use ``D``. It is 1 at gross slip whatever the
direction of the load, for either way to obtain ``D`` and ``mu``:

- totals of the array: force and moment on an elliptic limit surface, friction assumed;
- pattern of the array: shear of every taxel, friction read off the sliding edge.

Both see the same frames through the same smoothing. See
docs/phase_05_experimental_protocol.md for the definitions.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from tactile_intelligence.detection.features import (
    LOWEST_FRICTION,
    PATCH_RADIUS_AT_1N,
    quantile,
    remove_curvature,
)
from tactile_intelligence.detection.filters import Exponential, NoiseFloor
from tactile_intelligence.interfaces import FloatArray, TactileFrame

SMOOTHING_SAMPLES = 5
HIGHEST_FRICTION = 1.2
# An element that has delivered nothing for this long is left out.
STALE_SAMPLES = 10
_TINY = 1e-9


@dataclass(frozen=True)
class SignalChoice:
    """Which part of the utilisation comes from the pattern instead of the totals."""

    demand_from_pattern: bool = False
    friction_from_pattern: bool = False


AGGREGATE = SignalChoice()
DISTRIBUTED = SignalChoice(demand_from_pattern=True, friction_from_pattern=True)


@dataclass(frozen=True)
class GraspLoad:
    """Means over both fingers; forces per finger."""

    normal_n: float
    demand_n: float
    friction: float
    # What both pads together do to the object, in gripper axes: force along y and z, and
    # the moment about the closing axis through the pads' centre.
    wrench: tuple[float, float, float] = (0.0, 0.0, 0.0)

    @property
    def utilisation(self) -> float:
        return self.demand_n / max(self.friction * self.normal_n, _TINY)

    @property
    def needed_n(self) -> float:
        """Normal force at which the present demand would use all friction: ``u N``."""
        return self.demand_n / self.friction


def aggregate_demand(values: FloatArray, positions_m: FloatArray) -> FloatArray:
    """Friction force in use, (fingers,), from the totals of ``values`` (fingers, taxels, 3)."""
    normal = np.maximum(values[..., 0].sum(axis=-1), _TINY)
    shear = values[..., 1:]
    centre = (values[..., 0] @ positions_m) / normal[..., None]
    arm = positions_m - np.clip(centre, positions_m.min(axis=0), positions_m.max(axis=0))[:, None]
    moment = (arm[..., 0] * shear[..., 1] - arm[..., 1] * shear[..., 0]).sum(axis=-1)
    lever = 8 / 15 * PATCH_RADIUS_AT_1N * normal**0.25
    return np.asarray(np.hypot(np.linalg.norm(shear.sum(axis=-2), axis=-1), moment / lever))


def grasp_wrench(values: FloatArray, positions_m: FloatArray) -> tuple[float, float, float]:
    """Sum over (left, right). The right pad faces the other way: its y and x are reversed."""
    shear = values[..., 1:]
    force = shear.sum(axis=-2)
    moment = (positions_m[:, 0] * shear[..., 1] - positions_m[:, 1] * shear[..., 0]).sum(axis=-1)
    return (
        float(force[0, 0] - force[1, 0]),
        float(force[0, 1] + force[1, 1]),
        float(moment[0] - moment[1]),
    )


def pattern_demand(
    values: FloatArray, positions_m: FloatArray, noise_n: FloatArray
) -> tuple[FloatArray, FloatArray]:
    """Friction force in use and the highest local ratio, (fingers,) each, from the pattern.

    ``noise_n`` is the deviation of one element, (fingers,). Its share of the length of the
    shear vectors is taken out: many small random vectors have a mean length too.
    """
    normal = values[..., 0]
    top = normal.max(axis=-1)
    loaded = normal > np.maximum(np.maximum(0.05 * top, 3 * noise_n), 1e-3)[:, None]
    pressing = np.where(loaded, normal, 0.0)
    ratio = np.where(loaded[..., None], values[..., 1:], 0.0) / np.maximum(normal, 1e-3)[..., None]
    ratio = np.where(loaded[..., None], remove_curvature(ratio, pressing, positions_m), 0.0)
    noise = 2 * (noise_n[:, None] / np.maximum(normal, 1e-3)) ** 2
    size = np.sqrt(np.maximum((ratio**2).sum(axis=-1) - noise, 0.0))
    demand = (pressing * size).sum(axis=-1)
    well = loaded & (normal > 0.15 * top[:, None])
    edge = quantile(size, well, 0.9)
    # Too few taxels, or hardly any shear: the pattern says nothing about friction.
    known = (loaded.sum(axis=-1) >= 5) & (demand > 0.05 * pressing.sum(axis=-1))
    return demand, np.where(known, edge, 0.0)


class LoadEstimator:
    """Call ``observe`` before the lift and ``update`` from then on, once per period."""

    def __init__(self, choice: SignalChoice, smoothing_samples: float = SMOOTHING_SAMPLES) -> None:
        self._choice = choice
        self._smoothing = smoothing_samples
        # What smoothing leaves of white noise.
        gain = 1 - np.exp(-1 / smoothing_samples)
        self._noise_share = float(np.sqrt(gain / (2 - gain)))
        self.reset()

    def reset(self) -> None:
        self._filter = Exponential(self._smoothing)
        self._floor = NoiseFloor()
        self._noise: FloatArray = np.zeros(2)
        self._friction: FloatArray = np.full(2, LOWEST_FRICTION)
        self._age: NDArray[np.int64] | None = None
        self._last: FloatArray | None = None

    def observe(
        self, frames: tuple[TactileFrame, TactileFrame], *, unloaded: bool = False
    ) -> None:
        values, usable = self._read(frames)
        if usable is not None:
            self._filter.update(values)
            if unloaded:
                self._noise = self._floor.update(values).max(axis=(-1, -2)) * self._noise_share

    def update(self, frames: tuple[TactileFrame, TactileFrame]) -> GraspLoad | None:
        """None when a fingertip delivers too little to act on."""
        values, usable = self._read(frames)
        if usable is None:
            return None
        smooth = np.where(usable[..., None], self._filter.update(values), 0.0)
        normal = smooth[..., 0].sum(axis=-1)
        if not (normal > 0.05).all():
            return None
        positions = frames[0].positions_m
        demand = aggregate_demand(smooth, positions)
        friction = np.full(2, LOWEST_FRICTION)
        if self._choice != AGGREGATE:
            local, edge = pattern_demand(smooth, positions, self._noise)
            self._friction = np.clip(edge, self._friction, HIGHEST_FRICTION)
            if self._choice.demand_from_pattern:
                demand = local
            if self._choice.friction_from_pattern:
                friction = self._friction
        return GraspLoad(
            float(normal.mean()),
            float(demand.mean()),
            float(demand.sum() / max(float((demand / friction).sum()), _TINY))
            if demand.sum() > 0
            else float(friction.mean()),
            grasp_wrench(smooth, positions),
        )

    def _read(
        self, frames: tuple[TactileFrame, TactileFrame]
    ) -> tuple[FloatArray, NDArray[np.bool_] | None]:
        """Latest known values, and which elements may be used; None if too few."""
        values = np.stack([np.column_stack([f.normal_n, f.shear_n]) for f in frames])
        good = np.stack([f.valid for f in frames]) & np.isfinite(values).all(axis=-1)
        if self._age is None or self._last is None:
            # Until its first reading an element counts as lost.
            self._age = np.full(good.shape, STALE_SAMPLES + 1)
            self._last = np.zeros_like(values)
        self._age = np.where(good, 0, self._age + 1)
        self._last = np.where(good[..., None], values, self._last)
        usable = self._age <= STALE_SAMPLES
        enough = bool((usable.mean(axis=-1) >= 0.5).all())
        return self._last, usable if enough else None
