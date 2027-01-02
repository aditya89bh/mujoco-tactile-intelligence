"""Stability gates of the anticipatory controllers, and the time each part of the loop takes.

Gates G1 to G5 and G7 of Phase 05 with unchanged limits, on written-down cases that belong to no
scenario set. See docs/phase_05b_experimental_protocol.md.
"""

from __future__ import annotations

import dataclasses
import itertools
import math
from pathlib import Path
from typing import Any

import numpy as np

from tactile_intelligence.config import DisturbanceConfig, ExperimentConfig
from tactile_intelligence.controllers.adaptive import CEILING_N, LoadLaw
from tactile_intelligence.controllers.anticipation import AnticipatingController, AnticipationLaw
from tactile_intelligence.environments.moving_bench import MovingBench
from tactile_intelligence.experiments.adaptive_episodes import AdaptiveResult, ripple
from tactile_intelligence.experiments.batch import parallel_map
from tactile_intelligence.experiments.motion_episodes import C4, C5, C6, make, run_motion
from tactile_intelligence.experiments.motion_plan import Pulse, move
from tactile_intelligence.experiments.motion_scenarios import SEQUENCE, Kind, MotionScenario
from tactile_intelligence.interfaces import Observation
from tactile_intelligence.studies.adaptive_validation import (
    _EMPTY_FAULT,
    FAULTS,
    LIMITS,
    LOADS,
    _with_fault,
    case,
)
from tactile_intelligence.studies.output import Row, write_csv, write_summary

NAMES = (C4, C5, C6)
# The candidates of Phase 05, and two with a firm grip at the lift: see the amendments.
LAWS = (
    LoadLaw(6.0, 6.0),
    LoadLaw(6.0, 3.0),
    LoadLaw(10.0, 10.0),
    LoadLaw(10.0, 3.0),
    LoadLaw(15.0, 10.0),
    LoadLaw(15.0, 3.0),
)
TARGETS = (0.5, 1.0)
LEADS_S = (0.05, 0.10, 0.15)
DELAYS_S = (0.0, 0.01, 0.02)
MOVES: dict[str, tuple[Pulse, ...]] = {
    "still": (),
    "stop": move("side", 0.7, 1.2, 3.0, 9.0, 0.05, ramp_s=0.005),
    "twist": move("turn", 0.7, 2.0, 17.0, 17.0, 0.3),
}


def scenario(config: ExperimentConfig, motion: str) -> MotionScenario:
    obj = dataclasses.replace(config.object, centre_of_mass_shift_m=(0.0, 0.0015, 0.005))
    return MotionScenario(
        dataclasses.replace(config, sequence=SEQUENCE, object=obj), Kind.MIXED, MOVES[motion]
    )


def _response(task: tuple[str, float, int, float, str, str, float]) -> Row:
    """Ripple, growth and overshoot of the grip force in one episode."""
    name, target, law, lead, load, motion, delay = task
    made = scenario(case("cylinder", LOADS[load], delay_s=delay), motion)
    controller = make(name, target, made, LAWS[law], AnticipationLaw(lead_s=lead))
    result = run_motion(made, controller)
    return {
        "controller": name,
        "target": target,
        "base_n": LAWS[law].base_n,
        "floor_n": LAWS[law].floor_n,
        "lead_s": lead,
        "load": load,
        "motion": motion,
        "delay_ms": 1e3 * delay,
        **steadiness(result, load, motion),
    }


def steadiness(result: AdaptiveResult, load: str, motion: str) -> dict[str, Any]:
    """What gates G1, G2, G3 and G5 look at."""
    series = result.series
    time, force, setpoint = series["time_s"], series["force_n"], series["setpoint_n"]
    period = float(time[1] - time[0])
    parts, overshoot = [0.0, 0.0], 0.0
    if not result.outcome["dropped"]:
        settled = force[time >= 1.65]
        half = len(settled) // 2
        parts = [ripple(p, period) / float(p.mean()) for p in (settled[:half], settled[half:])]
        # Highest force over the highest set-point: a peak of the plan is no overshoot.
        top = float(setpoint.max())
        overshoot = float(force[time >= SEQUENCE.lift_s + 0.2].max()) / top - 1
        if load.startswith("step") and motion == "still":
            final = float(force[time >= time[-1] - 0.15].mean())
            before = float(force[time < SEQUENCE.lift_s + 0.2][-1])
            peak = float(force[time >= SEQUENCE.lift_s + 0.2].max())
            overshoot = peak / final - 1 if peak > 1.01 * before else 0.0
    return {
        "ripple": max(parts),
        "growth": parts[1] - parts[0],
        "overshoot": overshoot,
        "largest_setpoint_n": float(setpoint.max()),
        "setpoint_rate_n_s": float(np.abs(np.diff(setpoint)).max() / period),
        "kept": result.outcome["kept_0.05"],
        "dropped": result.outcome["dropped"],
        "warnings": result.outcome["warnings"],
    }


def _saturation(task: tuple[str, float, int, float]) -> Row:
    """A demand far above the ceiling ends at once. Does the grip follow with its time constant?"""
    name, target, law, pull = task
    begin, last = 0.1, 0.35
    config = case(
        "cuboid", (DisturbanceConfig(begin, last, (0.0, 0.0, -pull), shape="ramp"),), friction=0.9
    )
    made = scenario(config, "still")
    controller = make(name, target, made, LAWS[law], AnticipationLaw())
    assert isinstance(controller, AnticipatingController)
    wanted: list[float] = []
    lift = SEQUENCE.settle_s + SEQUENCE.grasp_s

    def listen(bench: MovingBench, seen: Observation, time_s: float) -> None:
        if time_s >= lift - 1e-9:
            wanted.append(controller.wanted_n)

    result = run_motion(made, controller, on_control=listen)
    time, setpoint = result.series["time_s"], result.series["setpoint_n"]
    end = SEQUENCE.lift_s + begin + last
    late = np.array(wanted[1:])[: len(time) - 1][time[1:] >= end + 0.1]
    rest = float(late.max()) if late.size else float("nan")
    later = setpoint[time >= end + 0.1 + LAWS[law].release_s]
    top = float(setpoint.max())
    reached = bool(top >= 0.999 * CEILING_N and not result.outcome["dropped"])
    allowed = rest + math.exp(-1) * (CEILING_N - rest)
    effort = float(result.series["effort_n"].max())
    return {
        "controller": name,
        "target": target,
        "base_n": LAWS[law].base_n,
        "floor_n": LAWS[law].floor_n,
        "pull_n": pull,
        "largest_setpoint_n": top,
        "largest_effort_n": effort,
        "reached_ceiling": reached,
        "setpoint_then_n": float(later[0]) if later.size else float("nan"),
        "allowed_n": allowed,
        "passed": bool(
            top <= CEILING_N + 1e-9
            and effort <= config.gripper.max_force_n
            and (not reached or later[0] <= allowed + 1.0)
        ),
    }


def _fault(task: tuple[str, str, str]) -> Row:
    """A sensor fault from the middle of the lift on, before the object is fully identified."""
    name, fault, motion = task
    made = scenario(case("cylinder", LOADS["ramp of shear"]), motion)
    controller = make(name, 1.0, made, LAWS[1], AnticipationLaw())
    since = SEQUENCE.settle_s + SEQUENCE.grasp_s + 0.3
    try:
        result = run_motion(made, controller, alter=_with_fault(fault, since))
    except (ValueError, RuntimeError, FloatingPointError) as problem:
        return {
            "controller": name,
            "fault": fault,
            "load": motion,
            "error": str(problem) or "error",
        }
    setpoint, time = result.series["setpoint_n"], result.series["time_s"]
    return {
        "controller": name,
        "fault": fault,
        "load": motion,
        "error": "",
        "setpoint_before_n": float(setpoint[time < 0.3][-1]),
        "lowest_after_n": float(setpoint[time >= 0.3].min()),
        "highest_after_n": float(setpoint[time >= 0.3].max()),
        "finite": bool(np.isfinite(setpoint).all()),
        "kept": result.outcome["kept_0.05"],
        "dropped": result.outcome["dropped"],
    }


def gates(responses: list[Row], saturated: list[Row], faults: list[Row]) -> dict[str, Any]:
    kept = [r for r in responses if not r["dropped"]]
    quiet = [r for r in kept if r["load"] == "none"]
    largest = {
        "G1 ripple": (max(r["ripple"] for r in quiet), LIMITS["ripple"]),
        "G2 overshoot": (max(r["overshoot"] for r in kept), LIMITS["overshoot"]),
        "G3 growth": (max(r["growth"] for r in quiet), LIMITS["growth"]),
        "G5 rate": (max(r["setpoint_rate_n_s"] for r in responses), LIMITS["rate_n_s"] * 1.0001),
    }
    found: dict[str, Any] = {
        k: {"value": value, "limit": limit, "passed": bool(value <= limit)}
        for k, (value, limit) in largest.items()
    }
    found["G4 saturation"] = {
        "cases": len(saturated),
        "reached_ceiling": sum(r["reached_ceiling"] for r in saturated),
        "passed": all(r["passed"] for r in saturated)
        and any(r["reached_ceiling"] for r in saturated),
    }
    lost = [r for r in faults if r["fault"] != "stuck"]
    blind = ("no tactile frames", "all invalid", "not a number", "one finger lost")
    found["G7 faults"] = {
        "cases": len(lost),
        "passed": all(not r["error"] and r["finite"] for r in lost)
        and all(
            r["lowest_after_n"] >= 0.98 * r["setpoint_before_n"]
            for r in lost
            if r["fault"] in blind
        ),
    }
    return dict(sorted(found.items())) | {"warnings": sum(r["warnings"] for r in responses)}


def run(output: Path, workers: int | None = None) -> None:
    laws = range(len(LAWS))
    cases = [
        (n, t, law, 0.1, load, "still", 0.01)
        for n, t, law, load in itertools.product(NAMES, TARGETS, laws, LOADS)
    ]
    cases += [
        (n, 1.0, 1, lead, load, motion, delay)
        for n, lead, load, motion, delay in itertools.product(
            NAMES, LEADS_S, ("none", "step of shear"), ("stop", "twist"), DELAYS_S
        )
    ]
    responses = parallel_map(_response, cases, workers)
    write_csv(output / "stability_responses.csv", responses)
    saturated = parallel_map(
        _saturation, list(itertools.product(NAMES, TARGETS, laws, (10.0, 18.0))), workers
    )
    write_csv(output / "stability_saturation.csv", saturated)
    faults = parallel_map(
        _fault, list(itertools.product(NAMES, FAULTS, ("still", "stop"))), workers
    )
    write_csv(output / "stability_faults.csv", [{**_EMPTY_FAULT, **r} for r in faults])
    write_summary(
        output / "stability_summary.json", {"gates": gates(responses, saturated, faults)}
    )
