"""One fingertip under a moment about its normal, on the calibration rig.

Separates the contact patch from everything around it: no gravity, no lift, no arm. Used
by the investigation of off-centre grasps and by the rotational gates.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np

from tactile_intelligence.analysis.partial_slip import winkler_contact
from tactile_intelligence.analysis.rotation import (
    elastic_twist_stiffness,
    moment_capacity,
    twist_at,
)
from tactile_intelligence.config import FingertipConfig, SolverConfig
from tactile_intelligence.environments.fingertip_rig import (
    TURNING_INERTIA_KG_M2,
    FingertipRig,
    RigConfig,
)
from tactile_intelligence.interfaces import FloatArray
from tactile_intelligence.studies.rig_experiments import AT_LIMIT, SETTLE_S, matching_brush

# (normal force, shear along pad y, moment) at a time after settling.
Load = Callable[[float], tuple[float, float, float]]


@dataclass(frozen=True)
class TwistCase:
    fingertip: FingertipConfig = dataclasses.field(default_factory=FingertipConfig)
    normal_n: float = 10.0
    friction: float = 0.5
    shear_share: float = 0.0  # constant shear, as a share of the friction limit
    timestep_s: float = 0.001
    probe_inertia_kg_m2: float = TURNING_INERTIA_KG_M2

    @property
    def shear_n(self) -> float:
        return self.shear_share * self.friction * self.normal_n

    def rig(self) -> RigConfig:
        return RigConfig(
            self.fingertip,
            self.friction,
            SolverConfig(timestep_s=self.timestep_s),
            turns=True,
            turning_inertia_kg_m2=self.probe_inertia_kg_m2,
        )


def moment_about_centre(positions_m: FloatArray, shear_n: FloatArray) -> float:
    return float(positions_m[:, 0] @ shear_n[:, 1] - positions_m[:, 1] @ shear_n[:, 0])


def follow_twist(
    case: TwistCase, load: Load, duration_s: float, sample_s: float = 0.005
) -> dict[str, Any]:
    """Apply a load history and sample the fingertip. Returns named arrays."""
    config = case.rig()
    rig = FingertipRig(config)
    places = rig.frame().positions_m
    radius = np.linalg.norm(places, axis=1)
    every = max(1, round(sample_s / rig.timestep_s))
    rows: list[tuple[float, ...]] = []
    for step in range(round((SETTLE_S + duration_s) / rig.timestep_s)):
        time = step * rig.timestep_s - SETTLE_S
        normal, shear, torsion = load(max(0.0, time))
        rig.step(normal, (shear, 0.0), torsion)
        if step % every:
            continue
        truth, frame = rig.truth(), rig.frame()
        loaded = truth.loaded
        size = np.linalg.norm(truth.shear_n, axis=1)
        slides = loaded & (size > AT_LIMIT * truth.friction_limit_n)
        count = max(1, int(loaded.sum()))
        # The object's reaction: the pad pushes it with the opposite of the applied load.
        rows.append(
            (
                time,
                torsion,
                rig.probe_twist_rad,
                float(np.hypot(*rig.probe_position_m[1:])),
                slides.sum() / count,
                float(radius[slides].mean()) if slides.any() else np.nan,
                float(radius[loaded].mean()) if loaded.any() else np.nan,
                truth.normal_n.sum(),
                -moment_about_centre(places, truth.shear_n),
                -moment_about_centre(places, frame.shear_n),
                count,
            )
        )
        if abs(rig.probe_twist_rad) > 0.8 or not np.isfinite(rig.probe_twist_rad):
            break
    names = (
        "time_s",
        "applied_n_m",
        "twist_rad",
        "shift_m",
        "sliding",
        "sliding_radius_m",
        "loaded_radius_m",
        "normal_n",
        "contact_n_m",
        "reading_n_m",
        "loaded",
    )
    found: dict[str, Any] = dict(zip(names, np.array(rows).T, strict=True))
    found["warnings"] = int(sum(w.number for w in rig.data.warning))
    return found


def brush_capacity(case: TwistCase) -> float:
    """Largest moment that the brush model of the same grid carries beside the shear."""
    brush = matching_brush(case.rig())
    shear = np.array([case.shear_n, 0.0])

    def holds(moment: float) -> bool:
        brush.reset()
        if not brush.update(case.normal_n, shear):
            return False
        return all(
            brush.update(case.normal_n, shear, torsion_n_m=s * moment)
            for s in (0.5, 0.8, 0.9, 0.95, 0.975, 0.99, 1.0)
        )

    low, high = 0.0, 1.2 * case.friction * case.normal_n * 0.014
    for _ in range(14):
        middle = (low + high) / 2
        low, high = (middle, high) if holds(middle) else (low, middle)
    return low


def brush_history(case: TwistCase, moments_n_m: FloatArray) -> tuple[FloatArray, FloatArray]:
    """Twist (rad) and sliding share of the brush model along a history of moments."""
    brush = matching_brush(case.rig())
    shear = np.array([case.shear_n, 0.0])
    brush.update(case.normal_n, shear)
    twist, share = [], []
    for moment in moments_n_m.tolist():
        carried = brush.update(case.normal_n, shear, torsion_n_m=moment)
        twist.append(float(brush.shift[2]) if carried else np.nan)
        share.append(brush.slip_fraction if carried else 1.0)
    return np.array(twist), np.array(share)


def _ramp(case: TwistCase, top_n_m: float, ramp_s: float) -> Load:
    return lambda t: (case.normal_n, case.shear_n, top_n_m * min(1.0, max(0.0, t) / ramp_s))


def turns_away_at(case: TwistCase, reference_n_m: float) -> float:
    """Largest constant moment that holds, over a reference.

    It counts as held if the object turns by less than 2 mrad in the last 0.3 s.
    """

    def held(ratio: float) -> bool:
        found = follow_twist(case, _ramp(case, ratio * reference_n_m, 0.4), 1.0)
        time, twist = found["time_s"], found["twist_rad"]
        if time[-1] < 0.98:
            return False
        return bool(abs(twist[-1] - np.interp(0.7, time, twist)) < 2e-3)

    low, high = 0.85, 1.15
    if not held(low) or held(high):
        return float("nan")
    for _ in range(5):
        middle = (low + high) / 2
        low, high = (middle, high) if held(middle) else (low, middle)
    return (low + high) / 2


def measure_twist(case: TwistCase) -> dict[str, Any]:
    """A slow ramp past the capacity, against the closed forms and the brush model."""
    skin = case.fingertip
    grid = brush_capacity(case)
    radius, _ = winkler_contact(case.normal_n, skin.curvature_radius_m, skin.normal_stiffness_n_m3)
    closed = moment_capacity(case.normal_n, case.friction, radius)
    found = follow_twist(case, _ramp(case, 1.15 * grid, 1.6), 1.6)
    share, twist = found["applied_n_m"] / grid, found["twist_rad"]
    expected, sliding = brush_history(case, found["applied_n_m"])
    rising = (found["time_s"] > 0.05) & (share < 0.95)
    complete = np.flatnonzero((found["sliding"] > 0.999) & (found["time_s"] > 0))
    first = np.flatnonzero((found["sliding"] > sliding[1]) & (found["time_s"] > 0.05))
    at = {q: float(np.interp(q, share, twist)) for q in (0.2, 0.5, 0.8)}
    model = {q: float(np.interp(q, share[share < 0.99], expected[share < 0.99])) for q in at}
    theory = {
        q: twist_at(
            q * grid,
            case.normal_n,
            case.friction,
            skin.curvature_radius_m,
            skin.normal_stiffness_n_m3,
            skin.shear_stiffness_n_m3,
        )
        for q in at
    }
    moving = rising & (np.abs(found["contact_n_m"]) > 0.1 * grid)
    reading = np.abs(found["reading_n_m"] - found["contact_n_m"])[moving] / grid
    balance = np.abs(found["contact_n_m"] - found["applied_n_m"])[moving] / grid
    return {
        "taxels": skin.taxels,
        "curvature_mm": skin.curvature_radius_m * 1e3,
        "normal_stiffness": skin.normal_stiffness_n_m3,
        "shear_stiffness": skin.shear_stiffness_n_m3,
        "coupling": skin.coupling,
        "normal_n": case.normal_n,
        "friction": case.friction,
        "shear_share": case.shear_share,
        "timestep_ms": case.timestep_s * 1e3,
        "patch_radius_mm": radius * 1e3,
        "loaded_taxels": float(np.median(found["loaded"])),
        "capacity_closed_mnm": closed * 1e3,
        "capacity_brush_mnm": grid * 1e3,
        "turns_away_at": turns_away_at(case, grid),
        "all_slide_at": float(share[complete[0]]) if complete.size else float("nan"),
        "stiffness_theory_nm_rad": elastic_twist_stiffness(radius, skin.shear_stiffness_n_m3),
        "stiffness_nm_rad": 0.2 * grid / at[0.2],
        **{f"twist_{round(100 * q)}_mrad": 1e3 * v for q, v in at.items()},
        **{f"twist_{round(100 * q)}_brush_mrad": 1e3 * v for q, v in model.items()},
        **{f"twist_{round(100 * q)}_closed_mrad": 1e3 * v for q, v in theory.items()},
        "share_error": float(np.abs(found["sliding"] - sliding)[rising].mean()),
        "largest_fall": float(
            (np.maximum.accumulate(found["sliding"][rising]) - found["sliding"][rising]).max()
        ),
        "first_slide_radius_over_mean": float(
            found["sliding_radius_m"][first[0]] / found["loaded_radius_m"][first[0]]
        )
        if first.size
        else float("nan"),
        "reading_error": float(reading.max()),
        "balance_error": float(balance.max()),
        "warnings": found["warnings"],
    }


def _path(case: TwistCase, points: list[tuple[float, float]]) -> Load:
    times, moments = np.array(points).T
    return lambda t: (case.normal_n, case.shear_n, float(np.interp(t, times, moments)))


def measure_twist_history(case: TwistCase) -> dict[str, Any]:
    """Creep, residual twist, energy over a closed loop, and ratcheting under load cycles."""
    grid = brush_capacity(case)
    top = 0.9 * grid
    hold = follow_twist(case, _path(case, [(0, 0), (0.6, top), (2.1, top)]), 2.1)
    late = hold["time_s"] > hold["time_s"][-1] - 1.0
    creep = abs(float(hold["twist_rad"][-1] - hold["twist_rad"][late][0]))

    points, corners, time = [(0.0, 0.0)], [], 0.0
    for share in (0.8, 0.0, -0.8, 0.8):
        time += 0.6
        points.append((time, share * grid))
        time += 0.5
        points.append((time, share * grid))
        corners.append(time)
    loop = follow_twist(case, _path(case, points), time + 0.01)
    index = [int(np.searchsorted(loop["time_s"], c - 1e-9)) for c in corners]
    span = slice(index[0], index[3] + 1)
    applied, twist = loop["applied_n_m"], loop["twist_rad"]
    work = float(np.sum((applied[span][1:] + applied[span][:-1]) / 2 * np.diff(twist[span])))
    expected, _ = brush_history(case, np.array([0.4, 0.6, 0.7, 0.8, 0.4, 0.0]) * grid)

    points, peaks, time = [(0.0, 0.0)], [], 0.0
    for _ in range(10):
        points += [(time + 0.2, 0.8 * grid), (time + 0.3, 0.8 * grid), (time + 0.5, 0.0)]
        peaks.append(time + 0.3)
        time += 0.6
        points.append((time, 0.0))
    cycles = follow_twist(case, _path(case, points), time)
    reached = np.interp(peaks, cycles["time_s"], cycles["twist_rad"])
    return {
        "coupling": case.fingertip.coupling,
        "curvature_mm": case.fingertip.curvature_radius_m * 1e3,
        "creep_mrad_s": creep * 1e3,
        "twist_at_peak_mrad": float(twist[index[0]]) * 1e3,
        "residual_mrad": float(twist[index[1]]) * 1e3,
        "residual_brush_mrad": float(expected[-1]) * 1e3,
        "loop_work_uj": work * 1e6,
        "stored_uj": 0.5 * float(applied[index[0]] * twist[index[0]]) * 1e6,
        "cycle_1_mrad": float(reached[0]) * 1e3,
        "cycle_3_mrad": float(reached[2]) * 1e3,
        "cycle_10_mrad": float(reached[9]) * 1e3,
        "warnings": hold["warnings"] + loop["warnings"] + cycles["warnings"],
    }
