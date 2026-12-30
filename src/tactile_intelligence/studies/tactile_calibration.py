"""Calibration of the tactile fingertip on the rig, and every sensor error on its own.

The rig applies known forces. The calibration is run on the ideal sensor and on one with
all assumed errors at once, to show that the procedure recovers what was put in.
"""

from __future__ import annotations

import dataclasses
import itertools
from pathlib import Path

import numpy as np

from tactile_intelligence.analysis.tactile import estimate_contact
from tactile_intelligence.config import FingertipConfig, SensorErrorConfig
from tactile_intelligence.environments.fingertip_rig import RigConfig
from tactile_intelligence.experiments.batch import parallel_map
from tactile_intelligence.interfaces import FloatArray, TactileFrame
from tactile_intelligence.sensors.errors import SensorErrors
from tactile_intelligence.studies.output import Row, write_csv, write_summary
from tactile_intelligence.studies.rig_experiments import Loads, follow

# Assumed magnitudes. They are round numbers, not the data sheet of any product.
ASSUMED_ERRORS: dict[str, SensorErrorConfig] = {
    "noise": SensorErrorConfig(noise_n=0.005),
    "resolution": SensorErrorConfig(resolution_n=0.01),
    "sampling": SensorErrorConfig(period_s=0.01),
    "bias": SensorErrorConfig(bias_n=0.01),
    "gain": SensorErrorConfig(gain_error=0.05),
    "crosstalk": SensorErrorConfig(crosstalk=0.03),
    "hysteresis": SensorErrorConfig(hysteresis_n=0.01),
    "saturation": SensorErrorConfig(saturation_normal_n=0.4, saturation_shear_n=0.2),
    "delay": SensorErrorConfig(delay_s=0.01),
    "drift": SensorErrorConfig(drift_n_s=0.005),
    "dropout": SensorErrorConfig(dropout=0.02),
}
# Everything except saturation, which no calibration can undo.
IMPERFECT = SensorErrorConfig(
    noise_n=0.005,
    resolution_n=0.01,
    bias_n=0.01,
    gain_error=0.05,
    crosstalk=0.03,
    hysteresis_n=0.01,
    delay_s=0.01,
)
NORMALS = (2.0, 5.0, 10.0, 15.0, 20.0)
SHEARS = (-0.3, -0.15, 0.0, 0.15, 0.3)  # of the normal force
OFFSETS_M = (-0.004, 0.0, 0.004)
FRICTION = 0.8


def sensed(
    config: RigConfig, loads: Loads, duration_s: float, errors: SensorErrorConfig
) -> list[TactileFrame]:
    """Frames at every step of a load history, through the error pipeline."""
    record = follow(config, loads, duration_s, sample_s=config.solver.timestep_s)
    sensor = SensorErrors(errors, config.fingertip.taxels**2, 0)
    frames = []
    for frame in record.frames:
        sensor.advance(frame)
        frames.append(sensor.latest(frame))
    return frames


def _mean(frames: list[TactileFrame]) -> TactileFrame:
    """Average of consecutive frames, the usual way to suppress noise."""
    return dataclasses.replace(
        frames[-1],
        normal_n=np.mean([f.normal_n for f in frames], axis=0),
        shear_n=np.mean([f.shear_n for f in frames], axis=0),
        valid=np.logical_and.reduce([f.valid for f in frames]),
    )


def _staircase(levels: list[tuple[float, float]], dwell_s: float) -> Loads:
    """Ramps over a third of the dwell time, then waits."""
    normal = [levels[0][0]]
    shear = [levels[0][1]]
    times = [0.0]
    for index, (n, s) in enumerate(levels):
        times += [index * dwell_s + dwell_s / 3, (index + 1) * dwell_s]
        normal += [n, n]
        shear += [s, s]

    def loads(time: float) -> tuple[float, float]:
        return float(np.interp(time, times, normal)), float(np.interp(time, times, shear))

    return loads


def _plateaus(
    config: RigConfig, levels: list[tuple[float, float]], errors: SensorErrorConfig
) -> list[TactileFrame]:
    dwell = 0.3
    frames = sensed(config, _staircase(levels, dwell), dwell * len(levels), errors)
    per_level = round(dwell / config.solver.timestep_s)
    return [
        _mean(frames[(i + 1) * per_level - 60 : (i + 1) * per_level]) for i in range(len(levels))
    ]


def _fit(applied: FloatArray, read: FloatArray) -> tuple[float, float, float]:
    """Slope, intercept and RMS residual of a straight line."""
    slope, intercept = np.polyfit(applied, read, 1)
    residual = read - (slope * applied + intercept)
    return float(slope), float(intercept), float(np.sqrt(np.mean(residual**2)))


def calibrate(task: tuple[str, SensorErrorConfig]) -> tuple[Row, list[Row]]:
    """Total-force calibration of one sensor. Returns its metrics and the raw points."""
    label, errors = task
    config = RigConfig(FingertipConfig(), FRICTION)
    points: list[Row] = []

    # Zero: object lifted off by 1 mN, below every threshold.
    unloaded = _plateaus(config, [(1e-3, 0.0)], errors)[0]
    zero = np.array([unloaded.total.normal_n, *unloaded.total.shear_n])

    def reading(frame: TactileFrame) -> FloatArray:
        return np.array([frame.total.normal_n, *frame.total.shear_n]) - zero

    up_down = [*NORMALS, *NORMALS[-2::-1]]
    normal = np.array([reading(f) for f in _plateaus(config, [(n, 0.0) for n in up_down], errors)])
    half = len(NORMALS)
    applied = np.array(NORMALS)
    normal_slope, normal_offset, normal_rms = _fit(applied, normal[:half, 0])
    loop = np.abs(normal[: half - 1, 0] - normal[: half - 1 : -1, 0])
    crosstalk = float(np.polyfit(applied, normal[:half, 1], 1)[0])

    grid = [(10.0, 10.0 * s) for s in SHEARS]
    shear = np.array([reading(f) for f in _plateaus(config, grid, errors)])
    # The frame reports the pad's force on the object, which opposes the applied one.
    tangential = -np.array([s for _, s in grid])
    shear_slope, shear_offset, shear_rms = _fit(tangential, shear[:, 1])
    normal_from_shear = float(np.polyfit(tangential, shear[:, 0], 1)[0])
    for (n, s), row in zip([*((n, 0.0) for n in up_down), *grid], [*normal, *shear], strict=True):
        points.append(
            {
                "sensor": label,
                "applied_normal_n": n,
                "applied_shear_n": -s,  # as the pad carries it
                "read_normal_n": float(row[0]),
                "read_shear_n": float(row[1]),
            }
        )

    # The same press three times, unloaded in between.
    repeated = _plateaus(config, [(10.0, 0.0), (0.5, 0.0)] * 3, errors)[::2]
    spread = float(np.std([reading(f)[0] for f in repeated]))
    return {
        "sensor": label,
        "zero_normal_n": float(zero[0]),
        "zero_shear_n": float(np.abs(zero[1:]).max()),
        "normal_gain": normal_slope,
        "normal_offset_n": normal_offset,
        "normal_nonlinearity_n": normal_rms,
        "normal_loop_n": float(loop.max()),
        "shear_gain": shear_slope,
        "shear_offset_n": shear_offset,
        "shear_nonlinearity_n": shear_rms,
        "normal_into_shear": crosstalk,
        "shear_into_normal": normal_from_shear,
        "repeatability_n": spread,
        "latency_ms": _latency(errors) * 1e3,
    }, points


def _latency(errors: SensorErrorConfig) -> float:
    """Delay between an ideal and the reported response to a fast press, half way up."""
    config = RigConfig(FingertipConfig(), FRICTION)

    def press(time: float) -> tuple[float, float]:
        return float(np.interp(time, [0.2, 0.25], [2.0, 10.0])), 0.0

    crossings = []
    for case in (SensorErrorConfig(), errors):
        frames = sensed(config, press, 0.6, case)
        force = np.array([f.normal_n.sum() for f in frames])
        # Averages, because the skin still rings a little on both levels.
        middle = 0.5 * float(force[100:190].mean() + force[-200:].mean())
        late = 190 + int(np.flatnonzero(force[190:] >= middle)[0])
        share = (middle - force[late - 1]) / (force[late] - force[late - 1])
        crossings.append((late - 1 + share) * config.solver.timestep_s)
    return crossings[1] - crossings[0]


def locate(task: tuple[str, SensorErrorConfig, float, float, float]) -> Row:
    """Centre of pressure of a small ball pressed on at a known place."""
    label, errors, radius, y, z = task
    config = RigConfig(
        FingertipConfig(), FRICTION, probe="sphere", probe_m=radius, probe_offset_m=(y, z)
    )
    zero = _plateaus(config, [(1e-3, 0.0)], errors)[0]
    frame = _plateaus(config, [(5.0, 0.0)], errors)[0]
    frame = dataclasses.replace(
        frame, normal_n=frame.normal_n - zero.normal_n, shear_n=frame.shear_n - zero.shear_n
    )
    estimate = estimate_contact(frame, threshold_n=0.02)
    # The two spheres touch between their centres, closer to the pad's axis than the probe.
    curvature = config.fingertip.curvature_radius_m
    expected = np.array([y, z]) * curvature / (curvature + radius)
    return {
        "sensor": label,
        "probe_radius_mm": radius * 1e3,
        "probe_y_mm": y * 1e3,
        "probe_z_mm": z * 1e3,
        "expected_y_mm": float(expected[0]) * 1e3,
        "expected_z_mm": float(expected[1]) * 1e3,
        "read_y_mm": float(estimate.centre_m[0]) * 1e3,
        "read_z_mm": float(estimate.centre_m[1]) * 1e3,
        "error_mm": float(np.linalg.norm(estimate.centre_m - expected)) * 1e3,
        "area_mm2": estimate.contact_area_m2 * 1e6,
        "peak_pressure_kpa": float(estimate.pressure_pa.max()) * 1e-3,
    }


def characterise(errors: dict[str, SensorErrorConfig]) -> list[Row]:
    """Each error alone, on one recorded history: press, shear to 80 % and hold."""
    config = RigConfig(FingertipConfig(), 0.5)

    def loads(time: float) -> tuple[float, float]:
        return 10.0, float(np.interp(time, [0.3, 0.8, 1.2, 1.6], [0.0, 4.0, 4.0, 0.0]))

    record = follow(config, loads, 1.8, sample_s=config.solver.timestep_s)
    truth = record.frames
    rows: list[Row] = []
    for name, case in {"ideal": SensorErrorConfig(), **errors}.items():
        deviations = []
        # Errors that differ between sensors need several sensors.
        for seed in range(5):
            sensor = SensorErrors(dataclasses.replace(case, seed=seed), 64, 0)
            for index, frame in enumerate(truth):
                sensor.advance(frame)
                if index < 100 or index % 5:
                    continue
                read = sensor.latest(frame)
                centre = estimate_contact(read).centre_m - estimate_contact(frame).centre_m
                loaded = frame.normal_n > 0.05
                used = np.linalg.norm(frame.shear_n, axis=1)[loaded] / frame.normal_n[loaded]
                seen = np.linalg.norm(read.shear_n, axis=1)[loaded] / np.maximum(
                    read.normal_n[loaded], 1e-3
                )
                deviations.append(
                    [
                        np.mean((read.normal_n - frame.normal_n)[loaded] ** 2),
                        np.mean((read.shear_n - frame.shear_n)[loaded] ** 2),
                        (read.total.normal_n - frame.total.normal_n) ** 2,
                        (read.total.shear_n[0] - frame.total.shear_n[0]) ** 2,
                        centre @ centre,
                        np.median(np.abs(seen - used)) ** 2,
                    ]
                )
        rms = np.sqrt(np.mean(deviations, axis=0)).tolist()
        rows.append(
            {
                "error": name,
                "taxel_normal_n": rms[0],
                "taxel_shear_n": rms[1],
                "total_normal_n": rms[2],
                "total_shear_n": rms[3],
                "centre_mm": rms[4] * 1e3,
                "shear_ratio": rms[5],
            }
        )
    return rows


def run(output: Path, workers: int | None = None) -> None:
    sensors = {"ideal": SensorErrorConfig(), "assumed errors": IMPERFECT}
    results = parallel_map(calibrate, list(sensors.items()), workers)
    places = [
        (name, errors, radius, y, z)
        for (name, errors), radius, y, z in itertools.product(
            sensors.items(), (0.005, 0.015), OFFSETS_M, OFFSETS_M
        )
    ]
    located = parallel_map(locate, places, workers)
    write_csv(output / "calibration.csv", [metrics for metrics, _ in results])
    write_csv(output / "calibration_points.csv", [p for _, points in results for p in points])
    write_csv(output / "calibration_centre.csv", located)
    write_csv(output / "sensor_errors.csv", characterise(ASSUMED_ERRORS))
    summary: dict[str, object] = {}
    for (name, _), (metrics, _) in zip(sensors.items(), results, strict=True):
        errors_mm = [r["error_mm"] for r in located if r["sensor"] == name]
        summary[name] = {
            **{k: v for k, v in metrics.items() if k != "sensor"},
            "centre_rms_error_mm": float(np.sqrt(np.mean(np.square(errors_mm)))),
            "centre_worst_error_mm": max(errors_mm),
        }
    write_summary(output / "calibration_summary.json", summary)
