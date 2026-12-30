"""How the tactile models depend on load, friction, skin, resolution, geometry and timestep.

Every rig row is one load history on one fingertip: press, then shear past the friction
limit. The gripper rows compare rigid pads, brush model and taxel array in whole episodes.
"""

from __future__ import annotations

import dataclasses
import time
from pathlib import Path
from typing import Any

import numpy as np

from tactile_intelligence.analysis.partial_slip import (
    BrushPatch,
    winkler_contact,
    winkler_shift,
    winkler_slip_fraction,
)
from tactile_intelligence.analysis.tactile import estimate_contact
from tactile_intelligence.config import (
    DisturbanceConfig,
    ExperimentConfig,
    FingertipConfig,
    ObjectShape,
    SequenceConfig,
    SolverConfig,
    TactileConfig,
)
from tactile_intelligence.environments.fingertip_rig import FingertipRig, RigConfig
from tactile_intelligence.experiments.batch import parallel_map
from tactile_intelligence.experiments.episode import run_episode
from tactile_intelligence.experiments.sequence import Phase
from tactile_intelligence.simulation.taxels import taxel_stiffness
from tactile_intelligence.studies.output import Row, write_csv, write_summary
from tactile_intelligence.studies.physics import SIZES
from tactile_intelligence.studies.rig_experiments import matching_brush, ramp
from tactile_intelligence.studies.tactile_gates import (
    BenchCase,
    bench_config,
    lift_limit,
    measure_limit,
)

BASE = RigConfig()
NORMAL_N = 10.0
RESOLUTIONS = (4, 8, 16)
HALF_WIDTH_M = 0.01


def _skin(**changes: Any) -> RigConfig:
    return dataclasses.replace(BASE, fingertip=dataclasses.replace(BASE.fingertip, **changes))


def rig_cases() -> list[tuple[str, Any, RigConfig, float]]:
    """(factor, level, rig, normal force), one factor at a time around the default."""
    skin = BASE.fingertip
    cases: list[tuple[str, Any, RigConfig, float]] = [("default", "", BASE, NORMAL_N)]
    cases += [("normal force (N)", n, BASE, n) for n in (1.0, 2.0, 5.0, 20.0)]
    cases += [
        ("friction", mu, dataclasses.replace(BASE, friction=mu), NORMAL_N)
        for mu in (0.2, 0.35, 0.8, 1.0)
    ]
    # Added inertia in proportion to the stiffness keeps every natural period.
    for scale in (0.125, 0.25, 0.5, 2.0, 4.0):
        cases.append(
            (
                "skin stiffness, inertia matched (x)",
                scale,
                _skin(
                    normal_stiffness_n_m3=scale * skin.normal_stiffness_n_m3,
                    shear_stiffness_n_m3=scale * skin.shear_stiffness_n_m3,
                    added_normal_inertia_kg=scale * skin.added_normal_inertia_kg,
                    added_shear_inertia_kg=scale * skin.added_shear_inertia_kg,
                ),
                NORMAL_N,
            )
        )
    for scale in (0.25, 0.5, 2.0):
        cases.append(
            (
                "skin stiffness alone (x)",
                scale,
                _skin(
                    normal_stiffness_n_m3=scale * skin.normal_stiffness_n_m3,
                    shear_stiffness_n_m3=scale * skin.shear_stiffness_n_m3,
                ),
                NORMAL_N,
            )
        )
        cases.append(
            (
                "shear stiffness (x)",
                scale,
                _skin(shear_stiffness_n_m3=scale * skin.shear_stiffness_n_m3),
                NORMAL_N,
            )
        )
    cases += [("taxels per side", n, _skin(taxels=n), NORMAL_N) for n in (4, 16)]
    cases += [("curvature (mm)", 1e3 * r, _skin(curvature_radius_m=r), 10.0) for r in (0.02, 0.08)]
    cases += [("coupling", c, _skin(coupling=c), NORMAL_N) for c in (0.1, 0.25, 0.5)]
    cases += [("damping ratio", z, _skin(damping_ratio=z), NORMAL_N) for z in (0.4, 0.9)]
    cases += [
        ("added inertia (x)", s, _skin(added_normal_inertia_kg=0.32 * s,
                                        added_shear_inertia_kg=0.32 * s), NORMAL_N)
        for s in (0.75, 1.5)
    ]  # fmt: skip
    cases += [
        ("timestep (ms)", 1e3 * dt, dataclasses.replace(BASE, solver=SolverConfig(dt)), NORMAL_N)
        for dt in (0.00025, 0.0005)
    ]
    ball = dataclasses.replace(BASE, probe="sphere", probe_m=0.025)
    cases.append(("probe", "sphere 25 mm", ball, NORMAL_N))
    rod = dataclasses.replace(BASE, probe="cylinder", probe_m=0.025)
    cases.append(("probe", "cylinder 25 mm", rod, NORMAL_N))
    cases += [
        ("offset sphere (mm)", 1e3 * y,
         dataclasses.replace(BASE, probe="sphere", probe_m=0.025, probe_offset_m=(y, 0.0)), 10.0)
        for y in (0.003, 0.006)
    ]  # fmt: skip
    return cases


def sweep_case(task: tuple[str, Any, RigConfig, float]) -> Row:
    factor, level, config, normal = task
    row: dict[str, Any] = {"factor": factor, "level": level}
    try:
        load, record = ramp(config, normal)
    except ValueError as reason:
        return {**row, **dict.fromkeys(_MEASURES), "note": str(reason).split(":")[0]}
    if record.warnings:
        return {**row, **dict.fromkeys(_MEASURES), "note": "unstable"}
    sliding, shift = record.column("sliding"), record.column("shift_m")
    inside = (load > 0.05) & (load < 0.95)
    flat = config.probe == "flat"
    skin = config.fingertip
    theory = brush = predicted = None
    if flat:
        theory = float(np.abs(sliding - [winkler_slip_fraction(q) for q in load])[inside].mean())
        model = matching_brush(config)
        model.update(normal, np.zeros(2))
        shares = []
        for shear in record.column("shear_n"):
            model.update(normal, np.array([shear, 0.0]))
            shares.append(model.slip_fraction)
        brush = float(np.abs(sliding - shares)[inside].mean())
        radius, peak = winkler_contact(normal, skin.curvature_radius_m, skin.normal_stiffness_n_m3)
        # The formula holds while the patch fits on the pad.
        if radius < HALF_WIDTH_M:
            predicted = 1e3 * winkler_shift(0.8, config.friction, peak, skin.shear_stiffness_n_m3)
    begins = np.flatnonzero((load > 0) & (sliding > 0))
    complete = np.flatnonzero(sliding > 0.999)
    supplied = np.abs(np.array(record.contact_n))
    away = (load > 1.02) & (shift > 1.2 * shift[load < 1.0].max())
    rise = float(supplied[away, 0].mean() / normal - 1) if away.any() else None
    settled = estimate_contact(record.frames[int(np.searchsorted(load, 0.02))])
    return {
        **row,
        "loaded_taxels": float(np.median(record.column("loaded"))),
        "peak_pressure_kpa": float(settled.pressure_pa.max()) * 1e-3,
        "share_error_brush": brush,
        "share_error_theory": theory,
        "first_slides_at": float(load[begins[0]]) if begins.size else None,
        "all_slide_at": float(load[complete[0]]) if complete.size else None,
        "shift_at_0.8_mm": float(np.interp(0.8, load, shift)) * 1e3,
        "theory_shift_at_0.8_mm": predicted,
        "normal_rise_sliding": rise,
        "note": "",
    }


_MEASURES = (
    "loaded_taxels",
    "peak_pressure_kpa",
    "share_error_brush",
    "share_error_theory",
    "first_slides_at",
    "all_slide_at",
    "shift_at_0.8_mm",
    "theory_shift_at_0.8_mm",
    "normal_rise_sliding",
)


def spatial_error(taxels: int) -> float:
    """Worst error (mm) of the centre of pressure as a 5 mm ball moves over one taxel."""
    pitch = 2 * HALF_WIDTH_M / taxels
    worst = 0.0
    for share in (0.0, 0.25, 0.5):
        offset = share * pitch
        config = dataclasses.replace(
            _skin(taxels=taxels), probe="sphere", probe_m=0.005, probe_offset_m=(offset, 0.0)
        )
        rig = FingertipRig(config)
        for _ in range(300):
            rig.step(5.0)
        curvature = config.fingertip.curvature_radius_m
        expected = offset * curvature / (curvature + 0.005)
        worst = max(worst, abs(float(estimate_contact(rig.frame()).centre_m[0]) - expected))
    return worst * 1e3


def step_cost(taxels: int, steps: int = 400) -> dict[str, float]:
    """Wall time per physics step and per brush update (us), single thread. Fastest of three."""
    config = _skin(taxels=taxels)
    normal, shear = taxel_stiffness(config.fingertip, (HALF_WIDTH_M, HALF_WIDTH_M))
    physics, brush_time = [], []
    for _ in range(3):
        rig = FingertipRig(config)
        for _ in range(100):
            rig.step(NORMAL_N)
        begin = time.perf_counter()
        for step in range(steps):
            rig.step(NORMAL_N, (4.0 * step / steps, 0.0))
        physics.append((time.perf_counter() - begin) / steps)
        brush = BrushPatch(taxels, 0.02, 0.04, normal, 0.5, shear)
        begin = time.perf_counter()
        for step in range(steps):
            brush.update(NORMAL_N, np.array([4.0 * step / steps, 0.0]))
        brush_time.append((time.perf_counter() - begin) / steps)
    return {"rig_step_us": min(physics) * 1e6, "brush_update_us": min(brush_time) * 1e6}


def resolutions() -> list[Row]:
    rows: list[Row] = []
    for taxels in RESOLUTIONS:
        case = sweep_case(("taxels per side", taxels, _skin(taxels=taxels), NORMAL_N))
        rows.append(
            {
                "taxels": taxels,
                "pitch_mm": 20.0 / taxels,
                **{k: case[k] for k in _MEASURES},
                "centre_error_mm": spatial_error(taxels),
                **step_cost(taxels),
            }
        )
    return rows


PADS = ("rigid", "rigid + brush", *(f"taxels {n}x{n}" for n in RESOLUTIONS))


def pulled_grasp(pad: str, shape: ObjectShape) -> tuple[BenchCase, ExperimentConfig]:
    """A grasp at 1.5 times the force the lift needs, and a pull while it is held."""
    fingertip = None
    if pad.startswith("taxels"):
        fingertip = FingertipConfig(taxels=int(pad.split("x")[-1]))
    case = BenchCase(fingertip, shape, 0.3, 0.5)
    force = 1.5 * lift_limit(case)
    config = bench_config(
        fingertip, shape, 0.3, 0.5, force, SequenceConfig(grasp_s=0.6, lift_s=0.8, hold_s=0.6)
    )
    if pad.endswith("brush"):
        config = dataclasses.replace(config, tactile=TactileConfig(source="brush_model"))
    # A pull in the pad plane that uses 90 % of the friction left at rest.
    spare = 0.9 * 2 * 0.5 * force - 0.3 * 9.81
    pull = DisturbanceConfig(0.2, 0.3, (0.0, 0.0, -spare), shape="half_sine")
    return case, dataclasses.replace(config, disturbances=(pull,))


def grasp_comparison(task: tuple[str, ObjectShape]) -> Row:
    """The same grasps with every kind of pad: friction limit, sag and disturbance."""
    pad, shape = task
    case, config = pulled_grasp(pad, shape)
    result = run_episode(config)
    trace, metrics = result.trace, result.metrics
    offset = trace["truth/object_in_gripper_m"][:, 2]
    lifted = int(np.flatnonzero(trace["phase"] == Phase.HOLD)[0])
    pulled = offset[lifted : lifted + 600]
    return {
        "pad": pad,
        "shape": shape,
        "friction_ratio": measure_limit(case),
        "outcome": metrics.outcome,
        "sag_in_pull_um": float(offset[lifted] - pulled.min()) * 1e6,
        "left_after_pull_um": float(abs(pulled[-1] - offset[lifted])) * 1e6,
    }


def episode_cost(pad: str) -> Row:
    """Wall time of a whole bench episode, one process. Faster of two."""
    _, config = pulled_grasp(pad, "cuboid")
    costs = []
    for _ in range(2):
        begin = time.perf_counter()
        trace = run_episode(config).trace
        costs.append((time.perf_counter() - begin) / float(trace["time_s"][-1]))
    return {"pad": pad, "wall_s_per_simulated_s": min(costs)}


def run(output: Path, workers: int | None = None) -> None:
    rows = parallel_map(sweep_case, rig_cases(), workers)
    write_csv(output / "tactile_sweep.csv", rows)
    tasks = [(pad, shape) for pad in PADS for shape in SIZES]
    grasps = parallel_map(grasp_comparison, tasks, workers)
    write_csv(output / "pad_comparison.csv", grasps)
    # Alone on the machine, because it measures time.
    resolution = resolutions()
    write_csv(output / "resolution.csv", resolution)
    write_csv(output / "episode_cost.csv", [episode_cost(pad) for pad in PADS])
    errors = [r["share_error_brush"] for r in rows if r["share_error_brush"] is not None]
    rises = [abs(r["normal_rise_sliding"]) for r in rows if r["normal_rise_sliding"] is not None]
    write_summary(
        output / "tactile_sweep_summary.json",
        {
            "cases": len(rows),
            "unstable_or_rejected": sum(r["note"] != "" for r in rows),
            "largest_share_error_brush": max(errors),
            "largest_normal_rise_while_sliding": max(rises),
        },
    )  # fmt: skip
