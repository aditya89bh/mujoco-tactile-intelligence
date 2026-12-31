"""Slip features from tactile frames, one sample at a time.

Input is what a gripper with two taxel arrays reports: normal and shear force and a
validity flag per element. All features are ratios, so grip force, object size and skin
area cancel to first order. No friction coefficient, object shape or simulator state enters.

Arrays may hold many grasps side by side: ``values`` is (grasps, fingers, taxels, 3) with
normal force first and the two shear components after it.
"""

from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np
from numpy.typing import NDArray

from tactile_intelligence.detection.filters import (
    Exponential,
    Filter,
    NoiseFloor,
    RollingDeviation,
    SavitzkyGolay,
    Unfiltered,
)
from tactile_intelligence.interfaces import FloatArray

BoolArray = NDArray[np.bool_]

# Available from any three-axis load cell behind the pad.
AGGREGATE = ("ratio", "ratio_rate", "ratio_shake")
# Need the distribution over the taxels, at one instant.
SPATIAL = (
    "limit_use",
    "uniformity",
    "progress",
    "evenness",
    "edge_activity",
    "ratio_scatter",
    "ratio_asymmetry",
    "moment_ratio",
    "active_change",
    "centre_shift",
)
# Need the distribution and its change.
SPATIOTEMPORAL = (
    "limit_use_rate",
    "uniformity_rate",
    "progress_rate",
    "centre_speed",
    "redistribution",
)
# The solver raises the normal force slightly during sliding. Only the control uses these.
NORMAL_ONLY = ("normal_change", "normal_rate", "normal_shake")
FEATURES = (*AGGREGATE, *SPATIAL, *SPATIOTEMPORAL, *NORMAL_ONLY)
# Added in Phase 04B and computed on request. They do not depend on the direction of the shear,
# so they see an object that turns between the pads.
ROTATIONAL = (
    "mobilised",
    "moment_use",
    "spin_share",
    "even_use",
    "mobilised_rate",
    "moment_use_rate",
    "even_use_rate",
)
# What a six-axis load cell behind the pad can tell about moments, without any taxel.
CELL = ("cell_moment", "cell_wrench", "cell_moment_rate", "cell_wrench_rate")
ALL_FEATURES = (*FEATURES, *ROTATIONAL, *CELL)

RATE_SAMPLES = 10
SHAKE_SAMPLES = 20
_TINY = 1e-9
# Assumed lower bound of the friction coefficient. Until the edge has slid there is no
# better estimate, and without a bound the first moments of a lift look like slip.
LOWEST_FRICTION = 0.2
# Radius (m) of the skin's own contact patch on a flat face at 1 N. It grows with the fourth
# root of the force. Property of the fingertip, not of the object.
PATCH_RADIUS_AT_1N = 0.004224


def slip_progress(normal: FloatArray, shear: FloatArray, loaded: BoolArray) -> FloatArray:
    """Share of the shear that is distributed like the normal force, over the last axis.

    While everything sticks, all taxels move together and carry equal shear, whatever
    their normal force: 0. Where the skin slides, shear is proportional to the normal force.
    When all of it slides: 1. The friction coefficient cancels. A curved object adds
    opposite errors on the two sides of the contact, which mostly cancel in the fit.

    It holds for a load that only rises. After unloading, the skin keeps the pattern of the
    earlier peak and this reads high although the grasp is safe.
    """
    count = np.maximum(loaded.sum(axis=-1), 1)
    n, s = np.where(loaded, normal, 0.0), np.where(loaded, shear, 0.0)
    mean_n, mean_s = n.sum(axis=-1) / count, s.sum(axis=-1) / count
    from_mean = np.where(loaded, normal - mean_n[..., None], 0.0)
    variance = (from_mean**2).sum(axis=-1)
    slope = (from_mean * s).sum(axis=-1) / np.maximum(variance, _TINY)
    share = slope * mean_n / np.maximum(np.abs(mean_s), _TINY) * np.sign(mean_s)
    # Equal normal forces carry no information about the distribution.
    known = (count >= 4) & (variance > 1e-4 * count * mean_n**2)
    return np.asarray(np.where(known, np.clip(share, 0.0, 1.2), 0.0))


def remove_tilt(ratio: FloatArray, normal: FloatArray, positions_m: FloatArray) -> FloatArray:
    """Local shear per normal force without its linear change over the pad.

    A curved object tilts the contact normals against the pad's, in proportion to the
    distance from the centre. That turns part of the normal force into apparent shear of
    opposite sign on opposite sides. ``normal`` weights the fit.
    """
    share = normal / np.maximum(normal.sum(axis=-1), _TINY)[..., None]
    deviation = ratio - (share * ratio).sum(axis=-1)[..., None]
    arm = positions_m - (share @ positions_m)[..., None, :]
    y, z = arm[..., 0], arm[..., 1]
    yy, zz, yz = ((share * a * b).sum(axis=-1) for a, b in ((y, y), (z, z), (y, z)))
    ry, rz = ((share * deviation * a).sum(axis=-1) for a in (y, z))
    # A line of taxels has no slope across it, hence the small addition to the diagonal.
    yy, zz = yy + 1e-10, zz + 1e-10
    determinant = yy * zz - yz**2
    slope_y = (ry * zz - rz * yz) / determinant
    slope_z = (rz * yy - ry * yz) / determinant
    return np.asarray(ratio - slope_y[..., None] * y - slope_z[..., None] * z)


def remove_curvature(ratio: FloatArray, normal: FloatArray, positions_m: FloatArray) -> FloatArray:
    """Local shear vector per normal force without the tilt caused by a curved object.

    ``ratio`` is (..., taxels, 2). A smooth surface tilts the contact normals by a field that
    is linear in the position, with the symmetric matrix of its curvature: a sphere, a
    cylinder in any direction, a saddle. An object that turns produces the antisymmetric
    part. Only the symmetric part of the linear fit is removed, so turning stays visible.
    """
    share = normal / np.maximum(normal.sum(axis=-1), _TINY)[..., None]
    arm = positions_m - (share @ positions_m)[..., None, :]
    deviation = ratio - np.einsum("...t,...tk->...k", share, ratio)[..., None, :]
    spread = np.einsum("...t,...ta,...tb->...ab", share, arm, arm) + 1e-10 * np.eye(2)
    slope = np.einsum("...t,...tk,...ta->...ka", share, deviation, arm) @ np.linalg.inv(spread)
    symmetric = (slope + np.swapaxes(slope, -1, -2)) / 2
    return np.asarray(ratio - np.einsum("...ka,...ta->...tk", symmetric, arm))


def slip_uniformity(level: FloatArray, normal: FloatArray) -> FloatArray:
    """1 when every taxel carries the same shear per normal force; 0 when they differ widely.

    In gross slip all taxels are at the same limit. While the centre sticks the edge has a
    higher ratio, and after unloading a lower one, so both read low. In between, on the way
    down, the pattern passes through uniform, and then this is wrong.
    ``level`` is the local ratio without tilt; ``normal`` weights the taxels.
    """
    share = normal / np.maximum(normal.sum(axis=-1), _TINY)[..., None]
    mean = (share * level).sum(axis=-1)
    scatter = np.sqrt((share * (level - mean[..., None]) ** 2).sum(axis=-1))
    return np.asarray(np.clip(1 - scatter / np.maximum(np.abs(mean), _TINY), 0.0, 1.0))


def _quantile(values: FloatArray, among: BoolArray, share: float) -> FloatArray:
    """Quantile (nearest entry) of the marked entries on the last axis; 0 without any."""
    ordered = np.sort(np.where(among, values, np.inf), axis=-1)
    last = np.maximum(among.sum(axis=-1) - 1, 0)
    index = np.rint(share * last).astype(np.intp)[..., None]
    found = np.take_along_axis(ordered, index, axis=-1)[..., 0]
    return np.asarray(np.where(np.isfinite(found), found, 0.0))


class FeatureExtractor:
    """Call ``observe`` until the lift, ``start`` at the lift and ``update`` from then on."""

    def __init__(
        self,
        positions_m: FloatArray,
        make_filter: Callable[[], Filter] = Unfiltered,
        sample_s: float = 0.002,
        *,
        rotational: bool = False,
    ) -> None:
        self._positions = positions_m
        self._rotational = rotational
        self._peak_vector: FloatArray = np.full((1, 1), LOWEST_FRICTION)
        self._turning_rates = {
            name: SavitzkyGolay(RATE_SAMPLES, 1, 1)
            for name in ("mobilised", "moment_use", "even_use", "cell_moment", "cell_wrench")
        }
        self._pitch = math.sqrt(
            float(np.prod(np.ptp(positions_m, axis=0))) / max(1, len(positions_m) - 1)
        )
        self._filter = make_filter()
        self._sample_s = sample_s
        self._taxel_floor, self._total_floor = NoiseFloor(), NoiseFloor()
        self._noise: tuple[FloatArray, FloatArray] | None = None
        self._latest: tuple[FloatArray, BoolArray] | None = None
        self._reference: dict[str, FloatArray] | None = None
        self._rates = {
            name: SavitzkyGolay(RATE_SAMPLES, 1, 1)
            for name in ("ratio", "limit_use", "uniformity", "progress", "centre", "normal")
        }
        self._slow = {name: Exponential(SHAKE_SAMPLES) for name in ("ratio", "normal")}
        self._shake = {name: RollingDeviation(SHAKE_SAMPLES) for name in ("ratio", "normal")}
        self._peak: FloatArray = np.full((1, 1), LOWEST_FRICTION)
        # Share of the estimated limit that every taxel uses: where the skin slides, about 1.
        self.local_limit_use: FloatArray | None = None
        self._increment = SavitzkyGolay(2 * RATE_SAMPLES, 1, 1)

    def observe(self, values: FloatArray, valid: BoolArray, *, unloaded: bool = False) -> None:
        """Take a sample before the lift. ``unloaded`` samples measure the noise floor."""
        self._latest = self._filter.update(np.where(valid[..., None], values, 0.0)), valid
        if unloaded:
            noise = self._taxel_floor.update(values).max(axis=(-1, -2))
            total = np.where(valid[..., None], values, 0.0).sum(axis=-2)
            self._noise = noise, self._total_floor.update(total).max(axis=-1)

    def start(self) -> None:
        """The grasp is complete. Later changes are measured from here."""
        if self._latest is None:
            raise RuntimeError("observe the grasp before starting")
        values, valid = self._latest
        loaded, total = self._loaded(values, valid)
        self._reference = {
            "count": np.maximum(loaded.sum(axis=-1), 1),
            "centre": self._centre(values, loaded),
            "normal": np.maximum(total[..., 0], _TINY),
        }

    def _loaded(self, values: FloatArray, valid: BoolArray) -> tuple[BoolArray, FloatArray]:
        normal = np.where(valid, values[..., 0], 0.0)
        floor = 0.05 * np.maximum(normal.max(axis=-1), 0.0)
        if self._noise is not None:
            floor = np.maximum(floor, 3 * self._noise[0])
        loaded = normal > np.maximum(floor, 1e-3)[..., None]
        return loaded, np.where(loaded[..., None], values, 0.0).sum(axis=-2)

    def _centre(self, values: FloatArray, loaded: BoolArray) -> FloatArray:
        normal = np.where(loaded, values[..., 0], 0.0)
        total = np.maximum(normal.sum(axis=-1), _TINY)
        return np.asarray((normal @ self._positions) / total[..., None])

    def update(self, values: FloatArray, valid: BoolArray) -> FloatArray:
        """Features of the newest sample, (grasps, features), in the order of ``FEATURES``.

        With ``rotational`` they continue in the order of ``ALL_FEATURES``.
        """
        if self._reference is None:
            raise RuntimeError("start the extractor at the lift")
        # A lost element is reported with its last value, but a dead one never had one.
        kept = np.where(valid[..., None], values, 0.0)
        smooth = self._filter.update(kept)
        loaded, total = self._loaded(smooth, valid)
        normal, shear = np.where(loaded, smooth[..., 0], 0.0), smooth[..., 1:]
        pressing = np.maximum(total[..., 0], _TINY)
        pulling = np.linalg.norm(total[..., 1:], axis=-1)
        direction = total[..., 1:] / np.maximum(pulling, _TINY)[..., None]
        along = np.where(loaded, np.einsum("...td,...d->...t", shear, direction), 0.0)
        # With hardly any shear its distribution is noise.
        enough = pulling > 0.05 * pressing
        if self._noise is not None:
            enough &= pulling > 6 * self._noise[1]
        in_contact = total[..., 0] > 0.05 * self._reference["normal"]
        enough &= in_contact

        ratio = np.where(in_contact, pulling / pressing, 0.0)
        progress = np.where(enough, slip_progress(normal, along, loaded), 0.0)
        local = np.where(loaded, along / np.maximum(normal, _TINY), 0.0)
        level = np.where(loaded, remove_tilt(local, normal, self._positions), 0.0)
        several = loaded.sum(axis=-1) >= 5
        uniformity = np.where(enough & several, slip_uniformity(level, normal), 0.0)
        well = loaded & (normal > 0.15 * normal.max(axis=-1, keepdims=True))
        low, high = (_quantile(np.maximum(local, 0), well, q) for q in (0.1, 0.9))
        # Where the edge slides, its ratio is the friction coefficient. The largest one so
        # far is therefore an estimate of the limit, from below until something slides.
        highest = np.where(enough, _quantile(level, well, 0.9), 0.0)
        self._peak = np.maximum(self._peak, highest)
        limit_use = np.where(enough, pulling / pressing / self._peak, 0.0)
        self.local_limit_use = np.where(enough[..., None], level / self._peak[..., None], 0.0)
        mean = pulling / pressing
        scatter = np.sqrt((normal * (local - mean[..., None]) ** 2).sum(axis=-1) / pressing)

        centre = self._centre(smooth, loaded)
        radius = np.sqrt(self._reference["count"] / math.pi) * self._pitch
        arm = self._positions - centre[..., None, :]
        distance = np.linalg.norm(arm, axis=-1)
        typical = (normal * distance).sum(axis=-1) / pressing
        outer = loaded & (distance > typical[..., None])
        inner = loaded & ~outer
        edge_ratio = self._share(along, outer) / np.maximum(self._share(normal, outer), _TINY)
        centre_ratio = self._share(along, inner) / np.maximum(self._share(normal, inner), _TINY)
        edge = np.clip(edge_ratio / np.maximum(centre_ratio, _TINY), 0.0, 3.0)
        leading = np.einsum("...td,...d->...t", arm, direction) > 0
        ahead = self._share(along, loaded & leading) / np.maximum(
            self._share(normal, loaded & leading), _TINY
        )
        behind = self._share(along, loaded & ~leading) / np.maximum(
            self._share(normal, loaded & ~leading), _TINY
        )
        moment = np.where(
            loaded, arm[..., 0] * shear[..., 1] - arm[..., 1] * shear[..., 0], 0.0
        ).sum(axis=-1)

        rate = 1 / self._sample_s
        shift = centre - self._reference["centre"]
        # Who takes the latest increase of the shear: the centre (1) or in proportion (0)?
        change = self._increment.update(along) * rate
        growing = np.abs(change.sum(axis=-1)) > 0.2 * pressing
        by_edge = np.where(outer, change, 0.0).sum(axis=-1) / np.where(
            growing, change.sum(axis=-1), 1.0
        )
        due = self._share(normal, outer) / pressing
        moved = np.clip(1 - by_edge / np.maximum(due, _TINY), -2.0, 2.0)

        relative = total[..., 0] / self._reference["normal"]
        features = {
            "ratio": ratio,
            "ratio_rate": self._rates["ratio"].update(ratio) * rate,
            "ratio_shake": self._wobble("ratio", ratio),
            "limit_use": np.minimum(limit_use, 1.5),
            "uniformity": uniformity,
            "progress": progress,
            "evenness": np.where(enough, np.clip(low / np.maximum(high, _TINY), 0, 1), 0.0),
            "edge_activity": np.where(enough, edge, 0.0),
            "ratio_scatter": np.where(enough, np.minimum(scatter / (mean + _TINY), 3.0), 0.0),
            "ratio_asymmetry": np.where(
                enough, np.clip((ahead - behind) / (mean + _TINY), -3, 3), 0.0
            ),
            "moment_ratio": np.where(in_contact, np.abs(moment) / (pressing * radius), 0.0),
            "active_change": loaded.sum(axis=-1) / self._reference["count"] - 1,
            "centre_shift": np.linalg.norm(shift, axis=-1) / radius,
            "limit_use_rate": self._rates["limit_use"].update(np.minimum(limit_use, 1.5)) * rate,
            "uniformity_rate": self._rates["uniformity"].update(uniformity) * rate,
            "progress_rate": self._rates["progress"].update(progress) * rate,
            "centre_speed": np.linalg.norm(self._rates["centre"].update(shift), axis=-1)
            * rate
            / radius,
            "redistribution": np.where(enough & growing, moved, 0.0),
            "normal_change": relative - 1,
            "normal_rate": self._rates["normal"].update(relative) * rate,
            "normal_shake": self._wobble("normal", relative),
        }
        names: tuple[str, ...] = FEATURES
        if self._rotational:
            features |= self._turning(normal, shear, loaded, arm, moment, ratio, in_contact)
            names = ALL_FEATURES
        # Both pads hold the same object, so their mean describes the grasp.
        return np.stack([features[name].mean(axis=-1) for name in names], axis=-1)

    def _turning(
        self,
        normal: FloatArray,
        shear: FloatArray,
        loaded: BoolArray,
        arm: FloatArray,
        moment: FloatArray,
        ratio: FloatArray,
        in_contact: BoolArray,
    ) -> dict[str, FloatArray]:
        """Features that treat shear as vectors around the centre of pressure."""
        pressing = np.maximum(normal.sum(axis=-1), _TINY)
        vectors = np.where(loaded[..., None], shear / np.maximum(normal, _TINY)[..., None], 0.0)
        vectors = remove_curvature(vectors, normal, self._positions)
        size = np.where(loaded, np.linalg.norm(vectors, axis=-1), 0.0)
        mean = (normal * size).sum(axis=-1) / pressing
        # Many small random vectors have a mean length too.
        floor = 0.0 if self._noise is None else 1.3 * self._noise[0] * loaded.sum(-1) / pressing
        enough = in_contact & (mean > 0.05 + floor) & (loaded.sum(axis=-1) >= 5)
        well = loaded & (normal > 0.15 * normal.max(axis=-1, keepdims=True))
        highest = np.where(enough, _quantile(size, well, 0.9), 0.0)
        self._peak_vector = np.maximum(self._peak_vector, highest)
        limit = self._peak_vector

        distance = np.linalg.norm(arm, axis=-1)
        corrected = normal * (arm[..., 0] * vectors[..., 1] - arm[..., 1] * vectors[..., 0])
        turning = np.abs(corrected.sum(axis=-1))
        lever = (normal * distance).sum(axis=-1)
        scatter = np.sqrt((normal * (size - mean[..., None]) ** 2).sum(axis=-1) / pressing)
        even = np.clip(1 - scatter / np.maximum(mean, _TINY), 0.0, 1.0)

        # 8/15 of the patch radius is the lever of the largest friction moment.
        radius = PATCH_RADIUS_AT_1N * pressing**0.25
        cell = np.where(in_contact, np.abs(moment) / (pressing * radius * 8 / 15), 0.0)
        found = {
            "mobilised": np.where(enough, np.minimum(mean / limit, 1.5), 0.0),
            "moment_use": np.where(
                enough, np.minimum(turning / np.maximum(limit * lever, _TINY), 1.5), 0.0
            ),
            "spin_share": np.where(
                enough, turning / np.maximum((normal * size * distance).sum(axis=-1), _TINY), 0.0
            ),
            "even_use": np.where(enough, even, 0.0),
            "cell_moment": cell,
            "cell_wrench": np.hypot(ratio, cell),
        }
        rate = 1 / self._sample_s
        for name, derivative in self._turning_rates.items():
            found[f"{name}_rate"] = derivative.update(found[name]) * rate
        return found

    def _wobble(self, name: str, value: FloatArray) -> FloatArray:
        """Deviation of what remains when slow changes are taken out."""
        return self._shake[name].update(value - self._slow[name].update(value))

    @staticmethod
    def _share(values: FloatArray, where: BoolArray) -> FloatArray:
        return np.asarray(np.where(where, values, 0.0).sum(axis=-1))
