"""Load histories on the fingertip rig, shared by the gates, sweeps and calibration."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import mujoco
import numpy as np

from tactile_intelligence.analysis.partial_slip import BrushPatch
from tactile_intelligence.config import GripperConfig
from tactile_intelligence.environments.fingertip_rig import FingertipRig, RigConfig
from tactile_intelligence.interfaces import FloatArray, TactileFrame
from tactile_intelligence.simulation.taxels import taxel_stiffness

SETTLE_S = 0.3
AT_LIMIT = 0.995
# The object has left the pad's reach: the experiment is over.
GONE_M = 0.006

Loads = Callable[[float], tuple[float, float]]


@dataclass
class RigRecord:
    """Samples of one load history. Rows are samples, taxel columns follow the grid."""

    time_s: list[float] = field(default_factory=list)
    normal_n: list[float] = field(default_factory=list)  # applied
    shear_n: list[float] = field(default_factory=list)  # applied along pad y
    shift_m: list[float] = field(default_factory=list)  # object along pad y
    press_m: list[float] = field(default_factory=list)  # object towards the pad
    sliding: list[float] = field(default_factory=list)  # share of loaded taxels at the limit
    slipped: list[float] = field(default_factory=list)  # share that has slid 1 um or more
    contact_n: list[FloatArray] = field(default_factory=list)  # normal, shear y, shear z
    frames: list[TactileFrame] = field(default_factory=list)
    loaded: list[int] = field(default_factory=list)
    warnings: int = 0

    def column(self, name: str) -> FloatArray:
        return np.array(getattr(self, name), dtype=np.float64)


def follow(
    config: RigConfig,
    loads: Loads,
    duration_s: float,
    sample_s: float = 0.005,
) -> RigRecord:
    """Apply ``loads(t) -> (normal, shear)`` and sample the fingertip."""
    rig = FingertipRig(config)
    record = RigRecord()
    every = max(1, round(sample_s / rig.timestep_s))
    for step in range(round(duration_s / rig.timestep_s)):
        time = step * rig.timestep_s
        normal, shear = loads(time)
        rig.step(normal, (shear, 0.0))
        truth = rig.truth()
        if step % every:
            continue
        position = rig.probe_position_m
        loaded = truth.loaded
        size = np.linalg.norm(truth.shear_n[loaded], axis=1)
        count = max(1, int(loaded.sum()))
        slid = np.linalg.norm(truth.slip_m[loaded], axis=1) > 1e-6
        record.time_s.append(time)
        record.normal_n.append(normal)
        record.shear_n.append(shear)
        record.shift_m.append(float(position[1]))
        record.press_m.append(-float(position[0]))
        record.sliding.append(
            float((size > AT_LIMIT * truth.friction_limit_n[loaded]).sum()) / count
        )
        record.slipped.append(float(slid.sum()) / count)
        record.contact_n.append(np.array([truth.normal_n.sum(), *truth.shear_n.sum(axis=0)]))
        record.frames.append(rig.frame())
        record.loaded.append(int(loaded.sum()))
        if not np.isfinite(position).all() or abs(position[1]) > GONE_M:
            break
    record.warnings = int(sum(w.number for w in rig.data.warning))
    return record


def ramp(
    config: RigConfig, normal_n: float, overload: float = 1.1, ramp_s: float = 1.0
) -> tuple[FloatArray, RigRecord]:
    """Press, then raise the shear past the friction limit. Returns the load shares too."""
    limit = config.friction * normal_n

    def loads(time: float) -> tuple[float, float]:
        return normal_n, limit * min(overload, max(0.0, (time - SETTLE_S) / ramp_s))

    record = follow(config, loads, SETTLE_S + overload * ramp_s)
    return record.column("shear_n") / limit, record


def path(points: Sequence[tuple[float, float]], normal_n: float) -> Loads:
    """Piecewise linear shear history through (time after settling, shear) points."""
    times, shears = np.array(points).T

    def loads(time: float) -> tuple[float, float]:
        return normal_n, float(np.interp(time - SETTLE_S, times, shears))

    return loads


def matching_brush(config: RigConfig) -> BrushPatch:
    """The brush model of the same fingertip on the same grid."""
    half = GripperConfig().pad_half_size_m[1:]
    normal, shear = taxel_stiffness(config.fingertip, half)
    return BrushPatch(
        config.fingertip.taxels,
        2 * half[0],
        config.fingertip.curvature_radius_m,
        normal,
        config.friction,
        shear,
    )


def disturbed_energy(config: RigConfig, duration_s: float = 0.2) -> tuple[float, float]:
    """Peak and final kinetic energy (J) of an untouched fingertip after a disturbance."""
    rig = FingertipRig(config)
    model, data = rig.model, rig.data
    model.opt.enableflags |= int(mujoco.mjtEnableBit.mjENBL_ENERGY)
    where = int(model.joint("probe_x").qposadr[0])
    data.qpos[where] = 0.05
    lock = int(model.joint("pad_lock").dofadr[0])
    taxels = np.setdiff1d(np.arange(model.nv), [lock, *(int(d) for d in rig._dofs)])
    data.qpos[taxels] = np.random.default_rng(0).uniform(-5e-4, 5e-4, taxels.size)
    energies = []
    for _ in range(round(duration_s / rig.timestep_s)):
        rig.step(0.0)
        energies.append(float(data.energy[1]))
    return float(max(energies)), float(energies[-1])
