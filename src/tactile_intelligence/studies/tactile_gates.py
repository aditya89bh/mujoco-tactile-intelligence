"""Validation gates of the compliant fingertip.

The criteria are those of docs/tactile_physics_validation.md, committed before this file.
"""

from __future__ import annotations

import dataclasses
import itertools
from pathlib import Path
from typing import Any

import numpy as np

from tactile_intelligence.analysis.friction import minimum_grip_force, tangential_load
from tactile_intelligence.config import (
    ControllerConfig,
    ExperimentConfig,
    FingertipConfig,
    GripperConfig,
    ObjectConfig,
    ObjectShape,
    SequenceConfig,
    SolverConfig,
)
from tactile_intelligence.environments.fingertip_rig import RigConfig
from tactile_intelligence.experiments.batch import parallel_map
from tactile_intelligence.experiments.episode import run_episode
from tactile_intelligence.experiments.metrics import Outcome
from tactile_intelligence.experiments.sequence import Phase, peak_lift_acceleration
from tactile_intelligence.studies.output import Row, write_csv, write_summary
from tactile_intelligence.studies.physics import (
    BISECTIONS,
    CREEP_HOLD,
    GRASP_AND_HOLD,
    SIZES,
    SPEED_BINS_MM_S,
)
from tactile_intelligence.studies.rig_experiments import (
    SETTLE_S,
    RigRecord,
    disturbed_energy,
    follow,
    matching_brush,
    path,
    ramp,
)

GRAVITY = 9.81
# Designs 1 to 4 were built differently. Their gates are in rejected_designs.csv and the
# reasons in docs/tactile_physics_validation.md.
DESIGNS: dict[str, FingertipConfig] = {
    "5 converged friction": FingertipConfig(shear_stiffness_n_m3=1.12e8),
    "6 stiffer in shear": FingertipConfig(),
}
RIG_CASES = ((10.0, 0.5), (2.0, 0.5), (20.0, 0.5), (10.0, 0.3), (10.0, 0.8))


def bench_config(
    fingertip: FingertipConfig | None,
    shape: ObjectShape,
    mass_kg: float,
    friction: float,
    force_n: float,
    sequence: SequenceConfig = GRASP_AND_HOLD,
    timestep_s: float = 0.001,
) -> ExperimentConfig:
    """C0 with an ideal drive, as in Phase 01."""
    return ExperimentConfig(
        solver=SolverConfig(timestep_s=timestep_s),
        object=ObjectConfig(shape, SIZES[shape], mass_kg, friction),
        gripper=GripperConfig(friction_loss_n=0.0),
        controller=ControllerConfig(target_force_n=force_n),
        sequence=sequence,
        fingertip=fingertip,
    )


@dataclasses.dataclass(frozen=True)
class BenchCase:
    fingertip: FingertipConfig | None
    shape: ObjectShape
    mass_kg: float
    friction: float
    timestep_s: float = 0.001


def lift_limit(case: BenchCase) -> float:
    """Grip force the lift needs according to Coulomb's law."""
    acceleration = peak_lift_acceleration(SequenceConfig())
    load = tangential_load(case.mass_kg, GRAVITY, acceleration)
    return minimum_grip_force(load, case.friction)


def measure_limit(case: BenchCase) -> float:
    """Smallest holding force over the analytical one, by the bisection of Phase 01."""
    limit = lift_limit(case)

    def held(ratio: float) -> bool:
        config = bench_config(
            case.fingertip,
            case.shape,
            case.mass_kg,
            case.friction,
            ratio * limit,
            timestep_s=case.timestep_s,
        )
        return run_episode(config).metrics.outcome is Outcome.HELD

    low, high = 0.8, 1.2
    if held(low) or not held(high):
        return float("nan")
    for _ in range(BISECTIONS):
        middle = 0.5 * (low + high)
        low, high = (low, middle) if held(middle) else (middle, high)
    return 0.5 * (low + high)


def measure_hold(case: BenchCase) -> Row:
    """Drift and force balance at the end of a 2 s hold at 1.5 times the limit."""
    force = 1.5 * lift_limit(case)
    config = bench_config(
        case.fingertip, case.shape, case.mass_kg, case.friction, force, CREEP_HOLD
    )
    trace = run_episode(config).trace
    hold = np.flatnonzero(trace["phase"] == Phase.HOLD)
    offset = trace["truth/object_in_gripper_m"]
    second = round(1.0 / config.solver.timestep_s)
    drift = float(np.linalg.norm(offset[hold[-1], 1:] - offset[hold[-second], 1:]))
    end = hold[-1]
    left, right = trace["truth/pad_normal_n"][end].tolist()
    vertical = trace["truth/pad_force_n"][end, [2, 5]].sum()
    weight = case.mass_kg * GRAVITY
    return {
        "drift_um": drift * 1e6,
        "weight_error": abs(vertical - weight) / weight,
        "symmetry_error": abs(left - right) / force,
        "command_error": abs(0.5 * (left + right) - force) / force,
        "finite": bool(np.isfinite(trace["truth/object_position_m"]).all()),
    }


def measure_bench_case(case: BenchCase) -> Row:
    return {
        "shape": case.shape,
        "mass_kg": case.mass_kg,
        "friction": case.friction,
        "limit_ratio": measure_limit(case),
        **measure_hold(case),
    }


@dataclasses.dataclass(frozen=True)
class SlidingProtocol:
    """How sliding is provoked and which samples count."""

    name: str
    lift_s: float
    reach_m: float
    airborne_only: bool


# Phase 01 counted samples only after the object had left the table. Its rigid pads lift an
# object below the friction limit because sliding raises their grip force. These fingertips
# do not, so the object stands on the table while they slide over it, and that has to count.
# They are also curved: the speeds must be reached before the object is off the tip.
ON_THE_TIP = SlidingProtocol("on the tip", 0.5, 0.004, airborne_only=False)
PHASE_01 = SlidingProtocol("phase 01", 1.2, 0.012, airborne_only=True)


def measure_sliding(
    case: tuple[FingertipConfig | None, ObjectShape, float, SlidingProtocol],
) -> list[Row]:
    """Grip force against sliding speed, 5 % below the friction limit."""
    fingertip, shape, mass, protocol = case
    friction = 0.5
    force = 0.95 * minimum_grip_force(tangential_load(mass, GRAVITY), friction)
    # The progressive rigid pads need twice as long to close, as in Phase 01.
    grasp = 1.2 if fingertip is None else 0.6
    sequence = SequenceConfig(grasp_s=grasp, lift_s=protocol.lift_s, hold_s=0.1)
    config = bench_config(fingertip, shape, mass, friction, force, sequence)
    trace = run_episode(config).trace
    offset = trace["truth/object_in_gripper_m"][:, 2]
    start = int(np.flatnonzero(trace["phase"] == Phase.LIFT)[0])
    speed = np.abs(np.gradient(offset, config.solver.timestep_s)) * 1e3
    valid = (
        (trace["phase"] >= Phase.LIFT)
        & (trace["phase"] < Phase.RELEASE)
        & (np.abs(offset - offset[start]) < protocol.reach_m)
    )
    if protocol.airborne_only:
        valid &= trace["truth/support_normal_n"] == 0
    normal = trace["truth/pad_normal_n"].mean(axis=1) / force
    rows: list[Row] = []
    for low, high in itertools.pairwise(SPEED_BINS_MM_S):
        values = normal[valid & (speed >= low) & (speed < high)]
        if values.size < 5:
            continue
        rows.append(
            {
                "protocol": protocol.name,
                "pad": "rigid" if fingertip is None else "compliant",
                "shape": shape,
                "mass_kg": mass,
                "speed_low_mm_s": low,
                "speed_high_mm_s": high,
                "samples": int(values.size),
                "normal_over_command_mean": float(values.mean()),
                "normal_over_command_std": float(values.std()),
            }
        )
    return rows


def brush_shares(config: RigConfig, normal_n: float, loads_n: Any) -> Any:
    brush = matching_brush(config)
    brush.update(normal_n, np.zeros(2))
    shares = []
    for load in loads_n:
        brush.update(normal_n, np.array([load, 0.0]))
        shares.append(brush.slip_fraction)
    return np.array(shares)


def slides_away_at(config: RigConfig, normal_n: float) -> float:
    """Largest constant load that holds, over the friction limit.

    A load counts as held if the object moves by less than 0.1 mm in the last 0.3 s. A
    load 1 % too high moves it by 0.7 mm or more in that time.
    """
    limit = config.friction * normal_n

    def held(ratio: float) -> bool:
        record = follow(
            config, path([(0, 0), (0.3, ratio * limit), (1, ratio * limit)], normal_n), 1.0
        )
        shift, time = record.column("shift_m"), record.column("time_s")
        if time[-1] < 0.99:
            return False
        return bool(shift[-1] - np.interp(0.7, time, shift) < 1e-4)

    low, high = 0.9, 1.1
    if not held(low) or held(high):
        return float("nan")
    for _ in range(6):
        middle = 0.5 * (low + high)
        low, high = (middle, high) if held(middle) else (low, middle)
    return 0.5 * (low + high)


def measure_progression(case: tuple[FingertipConfig, float, float]) -> Row:
    """One ramp past the friction limit on the rig (gates G2, G9, G10)."""
    fingertip, normal, friction = case
    config = RigConfig(fingertip, friction)
    load, record = ramp(config, normal)
    sliding = record.column("sliding")
    inside = (load > 0.05) & (load < 0.95)
    expected = brush_shares(config, normal, record.column("shear_n"))
    complete = np.flatnonzero(sliding > 0.999)
    shift = record.column("shift_m")
    rising = (load > 0.05) & (load <= 1.0)
    # Resisting force once it slides, for the artefact and not for a gate.
    supplied = np.abs(np.array(record.contact_n))
    away = shift > 1.5 * shift[load <= 0.95].max()
    return {
        "normal_n": normal,
        "friction": friction,
        "slides_away_at": slides_away_at(config, normal),
        "normal_rise_while_sliding": float(supplied[away, 0].mean() / normal - 1)
        if away.any()
        else float("nan"),
        "all_slide_at": float(load[complete[0]]) if complete.size else float("nan"),
        "share_error": float(np.abs(sliding - expected)[inside].mean()),
        "largest_fall": float((np.maximum.accumulate(sliding[rising]) - sliding[rising]).max()),
        "shift_at_0.9_mm": float(np.interp(0.9, load, shift)) * 1e3,
        "loaded_taxels": float(np.median(record.column("loaded"))),
        "warnings": record.warnings,
    }


def _cycle(
    config: RigConfig, normal_n: float, shares: tuple[float, ...], leg_s: float = 0.6
) -> tuple[RigRecord, list[int]]:
    limit = config.friction * normal_n
    # Half a leg of rest at every turning point lets the damping fade.
    points, corners, time = [(0.0, 0.0)], [], 0.0
    for share in shares:
        time += leg_s
        points.append((time, share * limit))
        time += leg_s / 2
        points.append((time, share * limit))
        corners.append(time)
    record = follow(config, path(points, normal_n), SETTLE_S + time + 0.01)
    times = record.column("time_s")
    return record, [int(np.searchsorted(times, SETTLE_S + c - 1e-9)) for c in corners]


def measure_history(fingertip: FingertipConfig) -> Row:
    """Creep in partial slip, unloading, energy and force consistency (G5, G11-G13)."""
    normal, friction = 10.0, 0.5
    config = RigConfig(fingertip, friction)
    limit = normal * friction
    hold = follow(config, path([(0, 0), (0.6, 0.9 * limit), (2.1, 0.9 * limit)], normal), 2.4)
    shift = hold.column("shift_m")
    times = hold.column("time_s")
    late = int(np.searchsorted(times, times[-1] - 1.0))
    creep = abs(float(shift[-1] - shift[late])) / float(times[-1] - times[late])

    record, corners = _cycle(config, normal, (0.8, 0.0, -0.8, 0.8))
    frame, contact = record.frames[corners[0]], record.contact_n[corners[0]]
    residual = float(record.shift_m[corners[1]])
    brush = matching_brush(config)
    for share in (0.0, 0.8, 0.0):
        brush.update(normal, np.array([share * limit, 0.0]))
    # The brush reports the shift of the pad's force, which opposes the object's motion.
    expected = abs(float(brush.shift[0]))
    # The loop 0.8 -> 0 -> -0.8 -> 0.8 returns to the same load.
    loop = slice(corners[0], corners[3] + 1)
    force, moved = record.column("shear_n")[loop], record.column("shift_m")[loop]
    work = float(np.sum(0.5 * (force[1:] + force[:-1]) * np.diff(moved)))
    half_pad = matching_brush(config)
    stored = float((frame.shear_n**2).sum() / (2 * half_pad._ks)) + float(
        (frame.normal_n**2).sum() / (2 * half_pad._kn)
    )
    measured = frame.total
    return {
        "creep_um_s": creep * 1e6,
        "residual_shift_um": residual * 1e6,
        "brush_residual_shift_um": expected * 1e6,
        "residual_error": abs(residual - expected) / expected,
        "loop_work_uj": work * 1e6,
        "stored_uj": stored * 1e6,
        "normal_reading_error": abs(measured.normal_n - contact[0]) / contact[0],
        "shear_reading_error": abs(measured.shear_n[0] - contact[1]) / contact[0],
        "warnings": hold.warnings + record.warnings,
    }


def _rig_timestep(fingertip: FingertipConfig) -> float:
    """Mean difference of the sliding share between steps of 0.5 and 1 ms."""
    shares = []
    for timestep in (0.001, 0.0005):
        config = RigConfig(fingertip, solver=SolverConfig(timestep_s=timestep))
        load, record = ramp(config, 10.0)
        grid = np.linspace(0.05, 0.95, 181)
        shares.append(np.interp(grid, load, record.column("sliding")))
    difference = np.abs(np.subtract(*shares))
    return float(np.mean(difference))


def _gate(name: str, quantity: str, worst: float, low: float, high: float) -> Row:
    return {
        "gate": name,
        "quantity": quantity,
        "value": worst,
        "low": low,
        "high": high,
        "passed": bool(low <= worst <= high),
    }


def rig_gates(fingertip: FingertipConfig, workers: int | None) -> tuple[list[Row], list[Row]]:
    cases = [(fingertip, n, mu) for n, mu in RIG_CASES]
    progression = parallel_map(measure_progression, cases, workers)
    history = measure_history(fingertip)
    peak, final = disturbed_energy(RigConfig(fingertip))

    def furthest(name: str) -> float:
        """The value farthest from one."""
        values = np.nan_to_num([r[name] for r in progression])
        return float(values[np.abs(values - 1).argmax()])

    warnings = history["warnings"] + sum(r["warnings"] for r in progression)
    gates = [
        _gate("G2", "slides away at", furthest("slides_away_at"), 0.98, 1.02),
        _gate("G5", "creep at 90 % (um/s)", history["creep_um_s"], 0, 10),
        _gate("G7", "solver warnings, rig", warnings, 0, 0),
        _gate("G7", "kinetic energy left after 0.2 s", final / peak, 0, 0.01),
        _gate("G8", "sliding share, 0.5 against 1 ms", _rig_timestep(fingertip), 0, 0.03),
        _gate("G9", "share error", max(r["share_error"] for r in progression), 0, 0.05),
        _gate("G9", "largest fall", max(r["largest_fall"] for r in progression), 0, 0.05),
        _gate("G10", "all taxels slide at", furthest("all_slide_at"), 0.97, 1.02),
        _gate("G11", "normal reading error", history["normal_reading_error"], 0, 0.01),
        _gate("G11", "shear reading error", history["shear_reading_error"], 0, 0.01),
        _gate("G12", "shift left after unloading", history["residual_error"], 0, 0.15),
        _gate(
            "G13",
            "loop work over stored energy",
            history["loop_work_uj"] / history["stored_uj"],
            -0.01,
            float("inf"),
        ),
    ]
    return gates, [*progression, history]


def bench_gates(
    fingertip: FingertipConfig, workers: int | None
) -> tuple[list[Row], list[Row], list[Row]]:
    grid = [
        BenchCase(fingertip, shape, mass, friction)
        for shape, mass, friction in itertools.product(SIZES, (0.1, 0.3, 0.8), (0.3, 0.5, 0.8))
    ]
    cases = parallel_map(measure_bench_case, grid, workers)
    sliding = sliding_table(fingertip, workers)
    base = BenchCase(fingertip, "cuboid", 0.3, 0.5)
    fine, coarse = parallel_map(
        measure_limit, [dataclasses.replace(base, timestep_s=0.0005), base], workers
    )
    ratios = [r["limit_ratio"] for r in cases]
    balance = max(max(r["weight_error"], r["symmetry_error"], r["command_error"]) for r in cases)
    ripple = [
        r["normal_over_command_std"]
        for r in sliding
        if r["speed_high_mm_s"] <= 100
        and r["pad"] == "compliant"
        and r["protocol"] == ON_THE_TIP.name
    ]
    gates = [
        _gate("G1", "smallest friction ratio", float(np.min(ratios)), 0.93, 1.05),
        _gate("G1", "largest friction ratio", float(np.max(ratios)), 0.93, 1.05),
        _gate("G3", "largest force error", balance, 0, 0.01),
        _gate("G4", "largest drift (um/s)", max(r["drift_um"] for r in cases), 0, 10),
        _gate("G6", "largest force ripple", max(ripple), 0, 0.05),
        _gate("G7", "non-finite holds", sum(not r["finite"] for r in cases), 0, 0),
        _gate("G8", "friction ratio, 0.5 against 1 ms", abs(fine - coarse), 0, 0.02),
    ]
    return gates, cases, sliding


def sliding_table(fingertip: FingertipConfig, workers: int | None = None) -> list[Row]:
    """Both protocols for the fingertip, and rigid pads for comparison."""
    slides = [
        (pad, shape, mass, protocol)
        for protocol, pads in ((ON_THE_TIP, (fingertip, None)), (PHASE_01, (fingertip,)))
        for pad in pads
        for shape in SIZES
        for mass in (0.1, 0.3)
    ]
    return [row for rows in parallel_map(measure_sliding, slides, workers) for row in rows]


def run(output: Path, workers: int | None = None) -> None:
    """Run every design through every gate."""
    gates: list[Row] = []
    for name, fingertip in DESIGNS.items():
        found, _ = rig_gates(fingertip, workers)
        bench, cases, sliding = bench_gates(fingertip, workers)
        gates += [{"design": name, **g} for g in [*found, *bench]]
    # Details are kept for the last design.
    write_csv(output / "gates.csv", gates)
    write_csv(output / "gate_bench_cases.csv", cases)
    write_csv(output / "gate_sliding.csv", sliding)
    final = [g for g in gates if g["design"] == name]
    write_summary(
        output / "gates_summary.json",
        {"design": name, "gates": len(final), "passed": all(g["passed"] for g in final)},
    )
