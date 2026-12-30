"""Can the sensors tell partial slip from gross slip? And do two routes to the truth agree?

This measures how well simple quantities separate the labelled states. It is not a
detector: there is no threshold, no timing and no decision. The value reported is the
probability that a random gross-slip sample ranks above a random partial-slip sample
(0.5: no information, 1: perfect separation), pooled over frictions and grip forces that
the quantity is not told.
"""

from __future__ import annotations

import dataclasses
import itertools
from pathlib import Path
from typing import Literal

import numpy as np

from tactile_intelligence.analysis.slip_labels import SlipCriteria, SlipLabeller, SlipState
from tactile_intelligence.config import FingertipConfig, SensorErrorConfig
from tactile_intelligence.environments.fingertip_rig import FingertipRig, RigConfig
from tactile_intelligence.experiments.batch import parallel_map
from tactile_intelligence.interfaces import FingertipForce, FloatArray, TactileFrame
from tactile_intelligence.sensors.errors import SensorErrors
from tactile_intelligence.sensors.tactile import BrushSensor
from tactile_intelligence.studies.output import Row, write_csv, write_summary
from tactile_intelligence.studies.tactile_calibration import IMPERFECT

FRICTIONS = (0.3, 0.45, 0.6, 0.8)
NORMALS = (3.0, 8.0, 15.0)
# The first part of the settling time is without contact, to zero the sensor.
UNLOADED_S, SETTLE_S, RAMP_S, OVERLOAD = 0.05, 0.35, 1.0, 1.08
# Elements with less than this share of the largest force say little about friction.
WORTH_READING = 0.15
THRESHOLDS_UM = (2.0, 5.0, 10.0, 20.0, 50.0)

Probe = Literal["flat", "sphere"]


def evenness(frame: TactileFrame) -> float:
    """Smallest over largest shear-to-normal ratio among the well-loaded elements.

    In gross slip every element is at the same limit, whatever the friction coefficient,
    so the ratio tends to one. While the centre sticks it carries less than its share.
    """
    loaded = frame.valid & (frame.normal_n > WORTH_READING * frame.normal_n.max(initial=0))
    if loaded.sum() < 2:
        return float("nan")
    ratio = np.linalg.norm(frame.shear_n, axis=1)[loaded] / frame.normal_n[loaded]
    return float(ratio.min() / max(ratio.max(), 1e-9))


def measure_ramp(task: tuple[Probe, float, float, int]) -> list[Row]:
    """Labels and measures along one ramp of the shear past the friction limit."""
    probe, friction, normal, seed = task
    fingertip = FingertipConfig()
    rig = FingertipRig(RigConfig(fingertip, friction, probe=probe, probe_m=0.025))
    labellers = {um: SlipLabeller(SlipCriteria(threshold_m=um * 1e-6)) for um in THRESHOLDS_UM}
    sensor = SensorErrors(dataclasses.replace(IMPERFECT, seed=seed), fingertip.taxels**2, 0)
    ideal = SensorErrors(SensorErrorConfig(), fingertip.taxels**2, 0)
    # The brush sees the total force only and assumes a friction coefficient.
    brush = BrushSensor(fingertip, 0.5, (0.01, 0.01))
    limit = friction * normal
    rows: list[Row] = []
    for step in range(round((SETTLE_S + OVERLOAD * RAMP_S) / rig.timestep_s)):
        load = max(0.0, (rig.time_s - SETTLE_S) / RAMP_S)
        rig.step(normal if rig.time_s > UNLOADED_S else 0.0, (load * limit, 0.0))
        truth, frame = rig.truth(), rig.frame()
        for each in (sensor, ideal):
            each.advance(frame)
        if step == round(UNLOADED_S / rig.timestep_s) - 1:
            sensor.tare()
        if load <= 0:
            continue
        labels = {um: item.update(truth, rig.timestep_s) for um, item in labellers.items()}
        if step % 5:
            continue
        reported = sensor.latest(frame)
        total = frame.total
        modelled = brush.read(FingertipForce(total.normal_n, total.shear_n), rig.time_s)
        # Tangential to the contact, which a ball tilts against the pad's axes.
        pressing = truth.friction_limit_n / friction
        whole = truth.normal_n**2 + (truth.shear_n**2).sum(axis=1)
        tangential = np.sqrt(np.maximum(whole - pressing**2, 0.0))
        slid = tangential >= 0.999 * truth.friction_limit_n
        moving = np.linalg.norm(truth.slip_velocity_m_s, axis=1) >= 0.05e-3
        rows.append(
            {
                "probe": probe,
                "friction": friction,
                "normal_n": normal,
                "load": load,
                **{f"state_{um:g}um": int(label.state) for um, label in labels.items()},
                "ratio_ideal": _ratio(frame),
                "ratio_assumed_errors": _ratio(reported),
                "evenness_ideal": evenness(frame),
                "evenness_assumed_errors": evenness(reported),
                "evenness_brush": evenness(modelled),
                "agree": float((slid == moving)[truth.loaded].mean()),
            }
        )
    return rows


def _ratio(frame: TactileFrame) -> float:
    total = frame.total
    return float(np.hypot(*total.shear_n)) / max(total.normal_n, 1e-9)


def separation(partial: FloatArray, gross: FloatArray) -> float:
    """Probability that a gross sample exceeds a partial one; ties count half."""
    partial = np.sort(partial[np.isfinite(partial)])
    gross = gross[np.isfinite(gross)]
    if not partial.size or not gross.size:
        return float("nan")
    below = np.searchsorted(partial, gross, side="left")
    up_to = np.searchsorted(partial, gross, side="right")
    return float((below + up_to).mean() / (2 * partial.size))


def run(output: Path, workers: int | None = None) -> None:
    probes: tuple[Probe, ...] = ("flat", "sphere")
    grid = list(itertools.product(probes, FRICTIONS, NORMALS))
    ramps = parallel_map(measure_ramp, [(*c, i) for i, c in enumerate(grid)], workers)
    samples = [row for ramp in ramps for row in ramp]
    write_csv(output / "slip_observability_samples.csv", samples[::4])

    def column(name: str, rows: list[Row]) -> FloatArray:
        return np.array([r[name] for r in rows], dtype=np.float64)

    results: list[Row] = []
    for probe, low in itertools.product(probes, (0.0, 0.8)):
        chosen_probe = [r for r in samples if r["probe"] == probe]
        partial = [
            r for r in chosen_probe if r["state_10um"] == SlipState.PARTIAL and r["load"] >= low
        ]
        gross = [r for r in chosen_probe if r["state_10um"] == SlipState.GROSS]
        for name in (
            "ratio_ideal",
            "ratio_assumed_errors",
            "evenness_ideal",
            "evenness_assumed_errors",
            "evenness_brush",
        ):
            results.append(
                {
                    "object": probe,
                    "partial_slip_above_load": low,
                    "measure": name,
                    "separation": separation(column(name, partial), column(name, gross)),
                    "partial_samples": len(partial),
                    "gross_samples": len(gross),
                }
            )
    write_csv(output / "slip_observability.csv", results)

    onsets: list[Row] = []
    for um in THRESHOLDS_UM:
        first = {state: [] for state in (SlipState.PARTIAL, SlipState.GROSS)}  # type: ignore[var-annotated]
        for ramp in ramps:
            states = column(f"state_{um:g}um", ramp)
            for state, loads in first.items():
                found = np.flatnonzero(states >= state)
                loads.append(ramp[int(found[0])]["load"] if found.size else np.nan)
        onsets.append(
            {
                "threshold_um": um,
                "partial_onset_load": float(np.nanmean(first[SlipState.PARTIAL])),
                "gross_onset_load": float(np.nanmean(first[SlipState.GROSS])),
                "gross_onset_earliest": float(np.nanmin(first[SlipState.GROSS])),
                "gross_onset_latest": float(np.nanmax(first[SlipState.GROSS])),
                "ramps_without_gross": int(np.isnan(first[SlipState.GROSS]).sum()),
            }
        )
    write_csv(output / "slip_label_threshold.csv", onsets)
    chosen = next(o for o in onsets if o["threshold_um"] == 10.0)
    write_summary(
        output / "slip_observability_summary.json",
        {
            "ramps": len(ramps),
            "taxels_where_motion_and_force_agree": float(column("agree", samples).mean()),
            "gross_onset_load": chosen["gross_onset_load"],
            **{
                f"{r['object']} {r['measure']}": r["separation"]
                for r in results
                if r["partial_slip_above_load"] > 0
            },
        },
    )
