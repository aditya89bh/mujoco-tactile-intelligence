"""Why partial and gross slip were hard to tell apart in Phase 03, one factor at a time.

The metric is that of ``slip_observability``: the probability that a random gross-slip
sample ranks above a random partial-slip sample taken above 80 % of the friction limit,
which is the area under the ROC curve. Same ramps, same labels, other features and factors.
"""

from __future__ import annotations

import dataclasses
import itertools
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np

from tactile_intelligence.analysis.slip_labels import SlipLabeller, SlipState
from tactile_intelligence.config import FingertipConfig, SensorErrorConfig
from tactile_intelligence.detection.features import (
    remove_tilt,
    slip_progress,
    slip_uniformity,
)
from tactile_intelligence.environments.fingertip_rig import FingertipRig, RigConfig
from tactile_intelligence.experiments.batch import parallel_map
from tactile_intelligence.interfaces import FloatArray, TactileFrame
from tactile_intelligence.sensors.errors import SensorErrors
from tactile_intelligence.studies.output import Row, write_csv, write_summary
from tactile_intelligence.studies.slip_observability import (
    FRICTIONS,
    NORMALS,
    OVERLOAD,
    RAMP_S,
    SETTLE_S,
    UNLOADED_S,
    evenness,
    separation,
)
from tactile_intelligence.studies.tactile_calibration import IMPERFECT

Probe = Literal["flat", "cylinder", "sphere"]
PROBES: tuple[Probe, ...] = ("flat", "cylinder", "sphere")
SAMPLE_STEPS = 5
ERROR_SEEDS = 4


@dataclass(frozen=True)
class Cell:
    """One contact: a probe and a fingertip, over all frictions and normal forces."""

    factor: str
    probe: Probe
    radius_m: float = 0.025
    taxels: int = 8
    skin: float = 1.0  # stiffness, with the added inertia in proportion
    curvature_m: float = 0.04

    @property
    def fingertip(self) -> FingertipConfig:
        base = FingertipConfig()
        return dataclasses.replace(
            base,
            taxels=self.taxels,
            curvature_radius_m=self.curvature_m,
            normal_stiffness_n_m3=self.skin * base.normal_stiffness_n_m3,
            shear_stiffness_n_m3=self.skin * base.shear_stiffness_n_m3,
            added_normal_inertia_kg=self.skin * base.added_normal_inertia_kg,
            added_shear_inertia_kg=self.skin * base.added_shear_inertia_kg,
        )


def cells() -> list[Cell]:
    found = [Cell("as in Phase 03", p) for p in PROBES]
    for probe in PROBES:
        found += [
            Cell("16 x 16 taxels", probe, taxels=16),
            Cell("skin 4 x softer", probe, skin=0.25),
            Cell("skin 4 x stiffer", probe, skin=4.0),
            Cell("fingertip radius 20 mm", probe, curvature_m=0.02),
            Cell("fingertip radius 80 mm", probe, curvature_m=0.08),
        ]
    for probe in PROBES[1:]:
        found += [Cell(f"object radius {r} mm", probe, radius_m=r / 1000) for r in (12, 50)]
    return found


@dataclass(frozen=True)
class RampSamples:
    """Sensor frames of a whole ramp and the truth of its loaded part."""

    frames: list[TactileFrame]
    first: int  # first frame with shear
    load: FloatArray
    state: FloatArray
    pressing: FloatArray  # (samples, taxels), normal to the true contact
    tangential: FloatArray


def run_ramp(task: tuple[Cell, float, float]) -> RampSamples:
    cell, friction, normal = task
    rig = FingertipRig(
        RigConfig(cell.fingertip, friction, probe=cell.probe, probe_m=cell.radius_m)
    )
    labeller = SlipLabeller()
    frames, load, state, pressing, tangential = [], [], [], [], []
    first = 0
    for step in range(round((SETTLE_S + OVERLOAD * RAMP_S) / rig.timestep_s)):
        now = max(0.0, (rig.time_s - SETTLE_S) / RAMP_S)
        rig.step(normal if rig.time_s > UNLOADED_S else 0.0, (now * friction * normal, 0.0))
        truth = rig.truth()
        keep = step % SAMPLE_STEPS == 0
        if keep:
            frames.append(rig.frame())
        if now <= 0:
            first = len(frames)
            continue
        label = labeller.update(truth, rig.timestep_s)
        if keep:
            true_normal = truth.friction_limit_n / friction
            whole = truth.normal_n**2 + (truth.shear_n**2).sum(axis=1)
            load.append(now)
            state.append(float(label.state))
            pressing.append(true_normal)
            tangential.append(np.sqrt(np.maximum(whole - true_normal**2, 0.0)))
    return RampSamples(
        frames, first, np.array(load), np.array(state), np.array(pressing), np.array(tangential)
    )


FEATURES_HERE = (
    "total ratio",
    "evenness",
    "evenness, true contact axes",
    "progress",
    "uniformity",
)


def _along(frame: TactileFrame) -> FloatArray:
    total = frame.shear_n.sum(axis=0)
    return np.asarray(frame.shear_n @ total / max(float(np.linalg.norm(total)), 1e-9))


def measure(frame: TactileFrame, pressing: FloatArray, tangential: FloatArray) -> dict[str, float]:
    """All features of one sample. The third uses privileged contact normals."""
    normal = np.maximum(frame.normal_n, 0.0)
    loaded = normal > max(0.05 * float(normal.max()), 1e-3)
    normal = np.where(loaded, normal, 0.0)
    along = np.where(loaded, _along(frame), 0.0)
    level = np.where(loaded, along / np.maximum(normal, 1e-9), 0.0)
    level = np.where(loaded, remove_tilt(level, normal, frame.positions_m), 0.0)
    true_frame = dataclasses.replace(
        frame, normal_n=pressing, shear_n=np.column_stack([tangential, 0 * tangential])
    )
    return {
        "total ratio": float(np.linalg.norm(frame.shear_n.sum(axis=0))) / max(normal.sum(), 1e-9),
        "evenness": evenness(frame),
        "evenness, true contact axes": evenness(true_frame),
        "progress": float(slip_progress(normal, along, loaded)),
        "uniformity": float(slip_uniformity(level, normal)),
    }


def separations(
    ramps: list[RampSamples], errors: SensorErrorConfig, seeds: int = 1
) -> dict[str, float]:
    partial: dict[str, list[float]] = {n: [] for n in FEATURES_HERE}
    gross: dict[str, list[float]] = {n: [] for n in FEATURES_HERE}
    for (index, ramp), seed in itertools.product(enumerate(ramps), range(seeds)):
        count = len(ramp.frames[0].normal_n)
        # A finer grid measures smaller forces; absolute errors shrink with the taxel.
        area = 64 / count
        scaled = dataclasses.replace(
            errors,
            seed=100 * seed + index,
            noise_n=area * errors.noise_n,
            bias_n=area * errors.bias_n,
            resolution_n=area * errors.resolution_n,
            hysteresis_n=area * errors.hysteresis_n,
        )
        sensor = SensorErrors(scaled, count, 0)
        zero = round(UNLOADED_S / (SAMPLE_STEPS * 0.001)) - 1
        for step, frame in enumerate(ramp.frames):
            sensor.advance(frame)
            if step == zero:
                sensor.tare()
            sample = step - ramp.first
            if sample < 0 or sample >= ramp.load.size:
                continue
            state, load = ramp.state[sample], ramp.load[sample]
            if state == SlipState.GROSS or (state == SlipState.PARTIAL and load >= 0.8):
                values = measure(
                    sensor.latest(frame), ramp.pressing[sample], ramp.tangential[sample]
                )
                for name, value in values.items():
                    (gross if state == SlipState.GROSS else partial)[name].append(value)
    return {n: separation(np.array(partial[n]), np.array(gross[n])) for n in FEATURES_HERE}


def _error_task(task: tuple[str, str, list[RampSamples], SensorErrorConfig, int]) -> Row:
    probe, label, ramps, errors, seeds = task
    return {"object": probe, "errors": label, **separations(ramps, errors, seeds)}


def _without(name: str) -> SensorErrorConfig:
    changes: dict[str, Any] = {name: 0.0}
    return dataclasses.replace(IMPERFECT, **changes)


def error_cases() -> list[tuple[str, SensorErrorConfig]]:
    """Everything, everything but one, and one at a time."""
    names = (
        "noise_n",
        "resolution_n",
        "bias_n",
        "gain_error",
        "crosstalk",
        "hysteresis_n",
        "delay_s",
    )
    found = [("none", SensorErrorConfig()), ("all (moderate)", IMPERFECT)]
    for name in names:
        value: Any = getattr(IMPERFECT, name)
        plain = name.rsplit("_", 1)[0] if name.endswith(("_n", "_s", "_error")) else name
        found.append((f"only {plain}", SensorErrorConfig(**{name: value})))
        found.append((f"all but {plain}", _without(name)))
    found += [
        (f"noise {1000 * n:g} mN", SensorErrorConfig(noise_n=n)) for n in (0.002, 0.01, 0.02)
    ]
    found += [
        (f"sampled at {round(1 / p)} Hz", SensorErrorConfig(period_s=p))
        for p in (0.01, 0.02, 0.05)
    ]
    return found


def run(output: Path, workers: int | None = None) -> None:
    grid = list(itertools.product(FRICTIONS, NORMALS))
    every = cells()
    ramps = parallel_map(run_ramp, [(c, *g) for c in every for g in grid], workers)
    grouped = [ramps[i * len(grid) : (i + 1) * len(grid)] for i in range(len(every))]
    rows: list[Row] = []
    tasks = [
        (c.probe, c.factor, part, errors, seeds)
        for c, part in zip(every, grouped, strict=True)
        for errors, seeds in ((SensorErrorConfig(), 1), (IMPERFECT, ERROR_SEEDS))
    ]
    results = parallel_map(_error_task, tasks, workers)
    for index, (cell, part) in enumerate(zip(every, grouped, strict=True)):
        settled = [r.frames[r.first] for r in part]
        loaded = [f.normal_n > 0.05 * f.normal_n.max() for f in settled]
        widest = max(
            float(np.abs(f.positions_m[k]).max()) for f, k in zip(settled, loaded, strict=True)
        )
        rows.append(
            {
                "object": cell.probe,
                "factor": cell.factor,
                "loaded_taxels": float(np.mean([k.sum() for k in loaded])),
                "contact_area_mm2": float(
                    np.mean(
                        [k.sum() * f.element_area_m2 for f, k in zip(settled, loaded, strict=True)]
                    )
                )
                * 1e6,
                "peak_pressure_kpa": float(
                    np.mean([f.normal_n.max() / f.element_area_m2 for f in settled])
                )
                / 1000,
                "largest_tilt": 0.0 if cell.probe == "flat" else widest / cell.radius_m,
                **{f"{n} | ideal": results[2 * index][n] for n in FEATURES_HERE},
                **{f"{n} | moderate": results[2 * index + 1][n] for n in FEATURES_HERE},
            }
        )
    write_csv(output / "diagnosis_contact.csv", rows)

    base = dict(zip(PROBES, grouped[: len(PROBES)], strict=True))
    errors_rows = parallel_map(
        _error_task,
        [
            (p, label, base[p], errors, ERROR_SEEDS)
            for p in ("flat", "sphere")
            for label, errors in error_cases()
        ],
        workers,
    )
    write_csv(output / "diagnosis_errors.csv", errors_rows)
    first = {r["object"]: r for r in rows[: len(PROBES)]}
    write_summary(
        output / "diagnosis_summary.json",
        {
            f"{p}: {n}": first[p][n]
            for p in PROBES
            for n in first[p]
            if n not in ("object", "factor")
        },
    )
