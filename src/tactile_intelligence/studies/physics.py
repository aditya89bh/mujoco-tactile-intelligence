"""Physics validation: friction limits, creep and behaviour while sliding."""

from __future__ import annotations

import dataclasses
import itertools
from pathlib import Path

import numpy as np

from tactile_intelligence.analysis.friction import minimum_grip_force, tangential_load
from tactile_intelligence.config import (
    ContactConfig,
    ControllerConfig,
    ExperimentConfig,
    GripperConfig,
    ObjectConfig,
    ObjectShape,
    SequenceConfig,
    SolverConfig,
)
from tactile_intelligence.experiments.batch import parallel_map
from tactile_intelligence.experiments.episode import run_episode
from tactile_intelligence.experiments.metrics import Outcome
from tactile_intelligence.experiments.sequence import Phase, peak_lift_acceleration
from tactile_intelligence.studies.output import Row, write_csv, write_summary

SIZES: dict[ObjectShape, tuple[float, ...]] = {
    "cuboid": (0.05, 0.05, 0.08),
    "cylinder": (0.05, 0.09),
    "sphere": (0.05,),
}
STIFF_PAD = ContactConfig(
    time_constant_s=0.005, impedance_min=0.95, impedance_max=0.99, impedance_width_m=0.001
)
SPEED_BINS_MM_S = (3, 10, 30, 60, 100, 200)
BISECTIONS = 6
# Sub-newton grips close at about 1 cm/s, so allow more time than the default
# 0.7 s: an unfinished grasp would be mistaken for a higher friction limit.
GRASP_AND_HOLD = SequenceConfig(grasp_s=1.2, hold_s=0.2, release_s=0.01)
CREEP_HOLD = SequenceConfig(grasp_s=1.2, hold_s=2.0, release_s=0.01)


def _config(
    shape: ObjectShape,
    mass: float,
    friction: float,
    force: float,
    solver: SolverConfig | None = None,
    contact: ContactConfig | None = None,
    sequence: SequenceConfig | None = None,
) -> ExperimentConfig:
    """C0 with an ideal drive: the commanded effort is the static contact force."""
    return ExperimentConfig(
        solver=solver or SolverConfig(),
        contact=contact or ContactConfig(),
        object=ObjectConfig(shape, SIZES[shape], mass, friction),
        gripper=GripperConfig(friction_loss_n=0.0),
        controller=ControllerConfig(target_force_n=force),
        sequence=sequence or GRASP_AND_HOLD,
    )


@dataclasses.dataclass(frozen=True)
class LimitCase:
    label: str
    shape: ObjectShape
    mass: float
    friction: float
    solver: SolverConfig = dataclasses.field(default_factory=SolverConfig)
    contact: ContactConfig = dataclasses.field(default_factory=ContactConfig)


def measure_limit(case: LimitCase) -> Row:
    """Bisect the smallest effort that lifts and holds without 1 mm of slip."""
    acceleration = peak_lift_acceleration(SequenceConfig())
    gravity = case.solver.gravity_m_s2
    analytical = minimum_grip_force(
        tangential_load(case.mass, gravity, acceleration), case.friction
    )

    def outcome(ratio: float) -> Outcome:
        config = _config(
            case.shape, case.mass, case.friction, ratio * analytical, case.solver, case.contact
        )
        return run_episode(config).metrics.outcome

    low, high = 0.8, 1.2
    bracketed = outcome(low) is not Outcome.HELD and outcome(high) is Outcome.HELD
    if bracketed:
        for _ in range(BISECTIONS):
            middle = 0.5 * (low + high)
            if outcome(middle) is Outcome.HELD:
                high = middle
            else:
                low = middle
    static = minimum_grip_force(tangential_load(case.mass, gravity), case.friction)
    # Creep during a 2 s hold at 1.5 times the static requirement plus lift load.
    held = run_episode(
        _config(
            case.shape,
            case.mass,
            case.friction,
            1.5 * analytical,
            case.solver,
            case.contact,
            CREEP_HOLD,
        )
    ).metrics
    return {
        "label": case.label,
        "shape": case.shape,
        "mass_kg": case.mass,
        "friction": case.friction,
        "analytical_static_n": static,
        "analytical_lift_n": analytical,
        "measured_over_lift_limit": 0.5 * (low + high) if bracketed else None,
        "bracket_halfwidth": 0.5 * (high - low) if bracketed else None,
        "creep_um_at_1.5x": held.max_displacement_m * 1e6,
    }


def limit_cases() -> list[LimitCase]:
    grid: list[LimitCase] = [
        LimitCase("grid", shape, mass, friction)
        for shape, mass, friction in itertools.product(SIZES, (0.1, 0.3, 0.8), (0.3, 0.5, 0.8))
    ]
    base = LimitCase("default", "cuboid", 0.3, 0.5)
    solver = SolverConfig()
    changes: dict[str, SolverConfig] = {
        "timestep 0.5 ms": dataclasses.replace(solver, timestep_s=0.0005),
        "timestep 2 ms": dataclasses.replace(solver, timestep_s=0.002),
        "noslip off": dataclasses.replace(solver, noslip_iterations=0),
        "noslip off, impratio 1": dataclasses.replace(solver, noslip_iterations=0, impratio=1.0),
        "pyramidal cone": dataclasses.replace(solver, cone="pyramidal"),
    }
    sensitivity = [base]
    sensitivity += [
        dataclasses.replace(base, label=label, solver=changed)
        for label, changed in changes.items()
    ]
    sensitivity.append(dataclasses.replace(base, label="stiff pad", contact=STIFF_PAD))
    return grid + sensitivity


def measure_sliding(case: tuple[str, ContactConfig, ObjectShape, float]) -> list[Row]:
    """Normal-force ripple against sliding speed, 5 % below the friction limit."""
    label, contact, shape, mass = case
    friction = 0.5
    limit = minimum_grip_force(tangential_load(mass, 9.81), friction)
    force = 0.95 * limit
    config = _config(
        shape,
        mass,
        friction,
        force,
        contact=contact,
        sequence=SequenceConfig(grasp_s=0.6, lift_s=1.2, hold_s=0.1),
    )
    trace = run_episode(config).trace
    dt = config.solver.timestep_s
    offset = trace["truth/object_in_gripper_m"][:, 2]
    start = int(np.flatnonzero(trace["phase"] == Phase.LIFT)[0])
    speed = np.abs(np.gradient(offset, dt)) * 1e3
    # The object must hang free and still cover the whole pad.
    valid = (
        (trace["phase"] >= Phase.LIFT)
        & (trace["phase"] < Phase.RELEASE)
        & (trace["truth/support_normal_n"] == 0)
        & (np.abs(offset - offset[start]) < 0.012)
    )
    compression = float(trace["truth/max_penetration_m"][start])
    predicted = compression / (2 * friction * contact.time_constant_s) * 1e3
    normal = trace["truth/pad_normal_n"].mean(axis=1) / force
    rows: list[Row] = []
    for low, high in itertools.pairwise(SPEED_BINS_MM_S):
        values = normal[valid & (speed >= low) & (speed < high)]
        if values.size < 5:
            continue
        rows.append(
            {
                "pad": label,
                "shape": shape,
                "mass_kg": mass,
                "speed_low_mm_s": low,
                "speed_high_mm_s": high,
                "samples": int(values.size),
                "normal_over_command_mean": float(values.mean()),
                "normal_over_command_std": float(values.std()),
                "static_compression_mm": compression * 1e3,
                "predicted_smooth_limit_mm_s": predicted,
            }
        )
    return rows


def run(output: Path, workers: int | None = None) -> None:
    limits = parallel_map(measure_limit, limit_cases(), workers)
    write_csv(output / "friction_limit.csv", limits)
    pads = {
        "stiff": STIFF_PAD,
        "constant soft": ContactConfig(
            impedance_min=0.3, impedance_max=0.3, impedance_width_m=0.001
        ),
        "progressive": ContactConfig(),
    }
    cases = [
        (label, pad, shape, mass)
        for label, pad in pads.items()
        for shape in SIZES
        for mass in (0.1, 0.3)
    ]
    sliding = [row for rows in parallel_map(measure_sliding, cases, workers) for row in rows]
    write_csv(output / "sliding_ripple.csv", sliding)
    ratios = np.array([r["measured_over_lift_limit"] for r in limits if r["label"] == "grid"])
    write_summary(
        output / "physics_summary.json",
        {
            "grid_cases": int(ratios.size),
            "limit_ratio_mean": float(ratios.mean()),
            "limit_ratio_min": float(ratios.min()),
            "limit_ratio_max": float(ratios.max()),
            "max_creep_um": max(r["creep_um_at_1.5x"] for r in limits if r["label"] == "grid"),
        },
    )
