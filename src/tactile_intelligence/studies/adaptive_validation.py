"""Is every adaptive controller stable and safe enough to be compared at all?

Gates G1 to G7 of docs/phase_05_experimental_protocol.md, on written-down cases that belong to
no scenario set. Also: the linearised loop, a sweep of the sensor delay, and the alarms of the
frozen detectors while the grip changes.
"""

from __future__ import annotations

import dataclasses
import itertools
import math
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from tactile_intelligence.config import (
    DisturbanceConfig,
    ExperimentConfig,
    FingertipConfig,
    GripperConfig,
    ObjectConfig,
    ObjectShape,
    TactileConfig,
)
from tactile_intelligence.controllers.adaptive import (
    CEILING_N,
    LoadController,
    LoadLaw,
    ScheduledForceController,
)
from tactile_intelligence.controllers.load import (
    AGGREGATE,
    DISTRIBUTED,
    SMOOTHING_SAMPLES,
    LoadEstimator,
)
from tactile_intelligence.detection.detectors import DetectorDesign, SlipDetector
from tactile_intelligence.environments.bench import GripperBench
from tactile_intelligence.experiments.adaptive_batch import (
    C1,
    C3_AGG,
    C3_DIST,
    INNER,
    Laws,
    build,
)
from tactile_intelligence.experiments.adaptive_episodes import ripple, run_adaptive
from tactile_intelligence.experiments.adaptive_scenarios import MODERATE_ERRORS, SEQUENCE
from tactile_intelligence.experiments.batch import parallel_map
from tactile_intelligence.experiments.tactile_episodes import SIZES
from tactile_intelligence.interfaces import (
    FloatArray,
    Observation,
    TactileFrame,
)
from tactile_intelligence.simulation.taxels import taxel_stiffness
from tactile_intelligence.studies.output import Row, write_csv, write_summary
from tactile_intelligence.studies.slip_detection import load_designs

PERIOD_S = 0.002
DELAYS_S = (0.0, 0.005, 0.01, 0.02, 0.03, 0.05)
SHAPES: tuple[ObjectShape, ...] = ("cuboid", "cylinder", "sphere")
# The candidates of the tuning study. Those with a lead were candidates too, until they broke
# the overshoot gate here; they are still measured, and reported apart.
CANDIDATES = [
    LoadLaw(base, base if stays else 3.0)
    for base, stays in itertools.product((6.0, 10.0), (True, False))
]
REJECTED = [dataclasses.replace(law, lead_s=0.05) for law in CANDIDATES]
TARGETS = {C1: (10.0,), C3_AGG: (0.5, 1.0), C3_DIST: (0.3, 0.6)}
DESIGNS = Path("results/phase_04b/turn_detector_designs.json")
LIMITS = {
    "ripple": 0.02,
    "overshoot": 0.25,
    "growth": 0.01,
    "rate_n_s": INNER.force_rate_n_s,
}


def frozen_detectors(path: Path = DESIGNS) -> dict[str, DetectorDesign]:
    """The detectors of Phase 04B for moderate errors at the strict threshold, unchanged."""
    return load_designs(path, "moderate", "strict")


def case(
    shape: ObjectShape,
    pushes: tuple[DisturbanceConfig, ...] = (),
    *,
    delay_s: float = 0.01,
    mass_kg: float = 0.25,
    friction: float = 0.5,
) -> ExperimentConfig:
    errors = dataclasses.replace(MODERATE_ERRORS, delay_s=delay_s, seed=7)
    return ExperimentConfig(
        name=f"validation-{shape}",
        object=ObjectConfig(shape, SIZES[shape], mass_kg, friction),
        gripper=GripperConfig(friction_loss_n=0.3),
        sequence=SEQUENCE,
        disturbances=pushes,
        fingertip=FingertipConfig(),
        tactile=TactileConfig(errors=errors),
    )


# Loads on the hold: (force along -z, moment) and shape. The step stays until the end.
LOADS: dict[str, tuple[DisturbanceConfig, ...]] = {
    "none": (),
    "step of shear": (DisturbanceConfig(0.2, 5.0, (0.0, 0.0, -2.5)),),
    "ramp of shear": (DisturbanceConfig(0.2, 1.1, (0.0, 0.0, -4.0), shape="ramp"),),
    "step of moment": (DisturbanceConfig(0.2, 5.0, torque_n_m=(0.012, 0.0, 0.0)),),
    "ramp of moment": (DisturbanceConfig(0.2, 1.1, torque_n_m=(0.02, 0.0, 0.0), shape="ramp"),),
}


def _response(task: tuple[str, float, LoadLaw, ObjectShape, str, float]) -> Row:
    """Ripple, growth and overshoot of the grip force in one episode."""
    name, target, law, shape, load, delay = task
    config = case(shape, LOADS[load], delay_s=delay)
    controller = build(name, target, config, Laws(load=law), {})
    result = run_adaptive(config, controller)
    time, force = result.series["time_s"], result.series["force_n"]
    setpoint = result.series["setpoint_n"]
    push = SEQUENCE.lift_s + 0.2
    rate = float(np.abs(np.diff(setpoint)).max()) / PERIOD_S
    final = float(force[time >= time[-1] - 0.15].mean())
    parts, overshoot = [0.0, 0.0], 0.0
    # An object that is lost leaves no settled hold to judge. It is reported as dropped.
    if not result.outcome["dropped"]:
        # Without a push only the settled hold counts: the lift itself is a transient.
        settled = force[time >= SEQUENCE.lift_s + (0.2 if load == "none" else 0.8)]
        half = len(settled) // 2
        parts = [ripple(p, PERIOD_S) / float(p.mean()) for p in (settled[:half], settled[half:])]
        if load.startswith("step"):
            top, before = float(force[time >= push].max()), float(force[time < push][-1])
            # A grip that is still relaxing from its base force has not overshot the step.
            overshoot = top / final - 1 if top > 1.01 * before else 0.0
    return {
        "controller": name,
        "target": target,
        **{k: v for k, v in dataclasses.asdict(law).items() if k != "release_s"},
        "shape": shape,
        "load": load,
        "delay_ms": 1e3 * delay,
        "ripple": max(parts),
        "growth": parts[1] - parts[0],
        "overshoot": overshoot,
        "final_n": final,
        "kept": result.outcome["kept_0.05"],
        "dropped": result.outcome["dropped"],
        "largest_setpoint_n": float(setpoint.max()),
        "setpoint_rate_n_s": rate,
        "warnings": result.outcome["warnings"],
    }


def _saturation(task: tuple[str, float, LoadLaw, float]) -> Row:
    """A load whose demand lies far above the ceiling ends at once. Does the grip follow?

    The set-point must fall with its time constant towards what the law wants by then. What it
    wants need not be little: shear stays locked in the skin after a squeeze under load.
    """
    name, target, law, pull = task
    begin, last = 0.1, 0.35
    push = DisturbanceConfig(begin, last, (0.0, 0.0, -pull), shape="ramp")
    config = case("cuboid", (push,), friction=0.9)
    controller = build(name, target, config, Laws(load=law), {})
    assert isinstance(controller, LoadController)
    wanted: list[float] = []
    lift = SEQUENCE.settle_s + SEQUENCE.grasp_s

    def listen(bench: GripperBench, seen: Observation, time_s: float) -> None:
        if time_s >= lift - 1e-9:
            wanted.append(controller.wanted_n)

    result = run_adaptive(config, controller, on_control=listen)
    time, setpoint = result.series["time_s"], result.series["setpoint_n"]
    end = SEQUENCE.lift_s + begin + last
    top = float(setpoint.max())
    asked = np.array(wanted[1:])[: len(time) - 1]
    # 0.1 s for delay, smoothing and settling of the sensor.
    late = asked[time[1:] >= end + 0.1]
    rest = float(late.max()) if late.size else float("nan")
    allowed = rest + math.exp(-1) * (CEILING_N - rest)
    later = setpoint[time >= end + 0.1 + law.release_s]
    reached = bool(top >= 0.999 * CEILING_N and not result.outcome["dropped"])
    return {
        "controller": name,
        "target": target,
        **dataclasses.asdict(law),
        "pull_n": pull,
        "largest_setpoint_n": top,
        "largest_effort_n": float(result.series["effort_n"].max()),
        "effort_limit_n": config.gripper.max_force_n,
        "reached_ceiling": reached,
        "wanted_after_release_n": rest,
        "setpoint_then_n": float(later[0]) if later.size else float("nan"),
        "allowed_n": allowed,
        "passed": bool(
            top <= CEILING_N + 1e-9
            and result.series["effort_n"].max() <= config.gripper.max_force_n
            and (not reached or later[0] <= allowed + 1.0)
        ),
    }


def _listening(
    config: ExperimentConfig, schedule: Callable[[float], float], base: float
) -> tuple[dict[str, FloatArray], dict[str, FloatArray], FloatArray]:
    """C1 on a schedule while both estimators listen. They do not act."""
    estimators = {C3_AGG: LoadEstimator(AGGREGATE), C3_DIST: LoadEstimator(DISTRIBUTED)}
    heard: dict[str, list[float]] = {name: [] for name in estimators}
    touching: list[float] = []
    lift = SEQUENCE.settle_s + SEQUENCE.grasp_s

    def listen(bench: GripperBench, seen: Observation, time_s: float) -> None:
        frames = seen.tactile
        assert frames is not None
        for name, estimator in estimators.items():
            if time_s < lift - 1e-9:
                estimator.observe(frames, unloaded=time_s < SEQUENCE.settle_s - 1e-9)
            else:
                load = estimator.update(frames)
                heard[name].append(float("nan") if load is None else load.utilisation)
        if time_s >= lift - 1e-9:
            touching.append(float(np.mean([(f.normal_n > 0.03).sum() for f in frames])))

    controller = ScheduledForceController(
        INNER, config.gripper.max_force_n, base, schedule, floor_n=1.0
    )
    series = run_adaptive(config, controller, on_control=listen).series
    return series, {k: np.array(v) for k, v in heard.items()}, np.array(touching)


def _more_grip(task: tuple[ObjectShape, str, float]) -> list[Row]:
    """G6: the grip rises by half while the load stays. Does the estimated use fall?"""
    shape, load, level = task
    base, rise_at = 6.0, SEQUENCE.lift_s + 0.7
    share = {"shear": (1.0, 0.0), "moment": (0.0, 1.0), "both": (0.7, 0.7)}[load]
    # Loads as shares of the limits at the base force: 2 mu N, and its lever of about 3 mm.
    limit = 2 * 0.5 * base
    weight = 0.15 * 9.81
    pull = max(level * share[0] * limit - weight, 0.0)
    lever = {"cuboid": 0.0034, "cylinder": 0.0025, "sphere": 0.0019}[shape]
    push = DisturbanceConfig(
        0.0, 5.0, (0.0, 0.0, -pull), (level * share[1] * limit * lever, 0.0, 0.0)
    )
    config = case(shape, (push,), mass_kg=0.15)
    series, use, touching = _listening(config, lambda t: base if t < rise_at else 1.5 * base, base)
    time = series["time_s"]
    if time[-1] < SEQUENCE.lift_s + SEQUENCE.hold_s - 0.01:
        return []  # lost: beyond what this grip can hold
    before = (time > rise_at - 0.1) & (time <= rise_at)
    after = time > time[-1] - 0.1
    rows: list[Row] = []
    for name, values in use.items():
        n0, n1 = (float(series["force_n"][w].mean()) for w in (before, after))
        u0, u1 = (float(values[w].mean()) for w in (before, after))
        rows.append(
            {
                "shape": shape,
                "load": load,
                "level": level,
                "signal": name,
                "force_before_n": n0,
                "force_after_n": n1,
                "mobilised_before": float(series["mobilised"][before].mean()),
                "mobilised_after": float(series["mobilised"][after].mean()),
                "use_before": u0,
                "use_after": u1,
                "taxels_before": float(touching[before].mean()),
                "taxels_after": float(touching[after].mean()),
                # How the set-point that the law wants reacts to the force, times its target.
                "loop_gain": (u1 * n1 - u0 * n0) / (n1 - n0),
                "slid": bool(series["mobilised"][before].max() > 0.95),
                "falls": bool(u1 < u0),
            }
        )
    return rows


FAULTS: dict[str, str] = {
    "no tactile frames": "observation.tactile is missing",
    "all invalid": "every element lost, last values held",
    "not a number": "every value NaN",
    "one finger lost": "all elements of the left finger lost",
    "30 % lost at random": "independent for every sample",
    "intermittent": "all lost for 40 ms in every 200 ms",
    "stuck": "values freeze but are reported as valid",
}


def _with_fault(fault: str, since: float) -> Callable[[Observation], Observation]:
    rng = np.random.default_rng(1)
    frozen: list[tuple[TactileFrame, TactileFrame]] = []

    def alter(seen: Observation) -> Observation:
        if seen.time_s < since or seen.tactile is None:
            return seen
        frames = list(seen.tactile)
        if fault == "no tactile frames":
            return dataclasses.replace(seen, tactile=None)
        if fault == "stuck":
            if not frozen:
                frozen.append((frames[0], frames[1]))
            return dataclasses.replace(seen, tactile=frozen[0])
        for finger, frame in enumerate(frames):
            valid = frame.valid
            if (
                fault == "all invalid"
                or (fault == "one finger lost" and finger == 0)
                or (fault == "intermittent" and (seen.time_s - since) % 0.2 < 0.04)
            ):
                valid = np.zeros_like(valid)
            elif fault.startswith("30 %"):
                valid = valid & (rng.random(len(valid)) >= 0.3)
            changed = dataclasses.replace(frame, valid=valid)
            if fault == "not a number":
                nothing = np.full_like(frame.normal_n, np.nan)
                changed = dataclasses.replace(
                    frame, normal_n=nothing, shear_n=np.full_like(frame.shear_n, np.nan)
                )
            frames[finger] = changed
        return dataclasses.replace(seen, tactile=(frames[0], frames[1]))

    return alter


def _fault(task: tuple[str, float, str, str]) -> Row:
    """A sensor fault from the middle of the lift on, while a load grows."""
    name, setting, fault, load = task
    config = case("cylinder", LOADS[load])
    laws = Laws(load=LoadLaw(6.0, 3.0))
    controller = build(name, setting, config, laws, frozen_detectors())
    since = SEQUENCE.settle_s + SEQUENCE.grasp_s + 0.3
    error = ""
    try:
        result = run_adaptive(config, controller, alter=_with_fault(fault, since))
    except (ValueError, RuntimeError, FloatingPointError) as problem:
        return {"controller": name, "fault": fault, "load": load, "error": str(problem)}
    setpoint, time = result.series["setpoint_n"], result.series["time_s"]
    before = float(setpoint[time < 0.3][-1])
    return {
        "controller": name,
        "fault": fault,
        "load": load,
        "error": error,
        "setpoint_before_n": before,
        "lowest_after_n": float(setpoint[time >= 0.3].min()),
        "highest_after_n": float(setpoint[time >= 0.3].max()),
        "finite": bool(np.isfinite(setpoint).all()),
        "kept": result.outcome["kept_0.05"],
        "dropped": result.outcome["dropped"],
    }


GRIPS: dict[str, Callable[[float], float]] = {
    "constant": lambda t: 1.0,
    "slow rise by half": lambda t: 1 + 0.5 * min(max(t - 0.6, 0) / 1.0, 1),
    "step up by a quarter": lambda t: 1.25 if t > 0.9 else 1.0,
    "steps up, 5 x 10 %": lambda t: 1 + 0.1 * min(max(int((t - 0.6) / 0.2), 0), 5),
    "slow fall by a third": lambda t: 1 - 0.33 * min(max(t - 0.6, 0) / 1.0, 1),
    "rise and fall, 2 Hz": lambda t: 1 + 0.15 * math.sin(4 * math.pi * max(t - 0.6, 0)),
}


def _alarms(task: tuple[ObjectShape, float, str]) -> list[Row]:
    """Alarms of the frozen detectors on an undisturbed object while the grip changes."""
    shape, margin, grip = task
    config = case(shape, mass_kg=0.3)
    base = margin * 0.3 * 9.81 / (2 * 0.5)
    designs = {k: frozen_detectors()[k] for k in ("R2 rotational", "forces and moment")}
    detectors = {k: SlipDetector(d) for k, d in designs.items()}
    count = dict.fromkeys(designs, 0)
    lift = SEQUENCE.settle_s + SEQUENCE.grasp_s

    def listen(bench: GripperBench, seen: Observation, time_s: float) -> None:
        for name, detector in detectors.items():
            found = detector.update(
                seen,
                unloaded=time_s < SEQUENCE.settle_s - 1e-9,
                carrying=time_s >= lift - 1e-9,
            )
            # The lift is a transient of its own.
            if found is not None and found.started and time_s >= lift + SEQUENCE.lift_s:
                count[name] += 1

    pattern = GRIPS[grip]
    controller = ScheduledForceController(
        INNER, 60.0, base, lambda t: base * pattern(t), floor_n=1.0
    )
    series = run_adaptive(config, controller, on_control=listen).series
    hold = series["time_s"] >= SEQUENCE.lift_s
    return [
        {
            "shape": shape,
            "margin": margin,
            "grip": grip,
            "detector": name,
            "alarms": count[name],
            "hold_s": float(hold.sum() * PERIOD_S),
            "largest_mobilised": float(series["mobilised"][hold].max()),
        }
        for name in designs
    ]


def inner_response(frequency_hz: FloatArray, grip_n: float) -> np.ndarray[Any, Any]:
    """Set-point of the outer law to smoothed, delayed taxel force: linear, at one grip force.

    Taper, PI loop with feed-forward around a damped finger on the skin, sampling and
    computing (one period), sensor delay and smoothing.
    """
    s = 2j * np.pi * frequency_hz
    gripper, skin = GripperConfig(), FingertipConfig()
    normal, _ = taxel_stiffness(skin, gripper.pad_half_size_m[1:])
    # Loaded share of the pad at this force: area 2 pi R d of a sphere on springs.
    depth = math.sqrt(grip_n / (math.pi * skin.curvature_radius_m * skin.normal_stiffness_n_m3))
    area = 2 * math.pi * skin.curvature_radius_m * depth
    stiffness = skin.normal_stiffness_n_m3 * area
    assert normal > 0
    mass = gripper.finger_mass_kg + gripper.pad_mass_kg + skin.skin_mass_kg
    plant = stiffness / (mass * s**2 + gripper.finger_damping_n_s_m * s + stiffness)
    late = np.exp(-s * PERIOD_S)
    control = INNER.kp + INNER.ki_per_s / s
    inner = plant * late * (1 + control) / (1 + plant * late * control)
    taper = 1 / (1 + INNER.setpoint_taper_s * s)
    smoothing = 1 / (1 + SMOOTHING_SAMPLES * PERIOD_S * s)
    return np.asarray(taper * inner * smoothing)


def linear_loop(gains: list[Row]) -> list[Row]:
    """Margins of ``setpoint = g N``, with ``g`` = measured loop gain over target.

    While |g| times the largest magnitude of the rest stays below 1, the loop is stable for
    every delay (small gain). Then no phase crosses at gain 1 and a phase margin is undefined.
    """
    frequency = np.geomspace(0.05, 200, 4000)
    rows: list[Row] = []
    for signal, slid in itertools.product((C3_AGG, C3_DIST), (False, True)):
        chosen = [r["loop_gain"] for r in gains if r["signal"] == signal and r["slid"] == slid]
        if not chosen:
            continue
        for target in TARGETS[signal]:
            for grip in (5.0, 15.0, 30.0):
                peak = float(np.abs(inner_response(frequency, grip)).max())
                worst = max(chosen, key=abs)
                g = worst / target
                rows.append(
                    {
                        "signal": signal,
                        "sliding": slid,
                        "target": target,
                        "grip_n": grip,
                        "loop_gain": worst,
                        "g": g,
                        "largest_magnitude": peak,
                        "gain_margin": 1 / (abs(g) * peak) if g else float("inf"),
                        "stable_for_any_delay": bool(abs(g) * peak < 1),
                    }
                )
    return rows


def run(output: Path, workers: int | None = None) -> None:
    c3 = [(n, t) for n in (C3_AGG, C3_DIST) for t in TARGETS[n]]
    sweep = [
        (n, t, LoadLaw(6.0, 3.0), shape, load, delay)
        for (n, t), shape, load, delay in itertools.product(
            [(C1, 10.0), *c3],
            SHAPES,
            ("none", "step of shear", "step of moment"),
            DELAYS_S,
        )
        if n != C1 or delay == 0.01
    ]
    shape_for_all: ObjectShape = "cylinder"
    every = [
        (n, t, law, shape_for_all, load, 0.01)
        for (n, t), law, load in itertools.product(c3, [*CANDIDATES, *REJECTED], tuple(LOADS))
    ]
    responses = parallel_map(_response, [*sweep, *every], workers)
    write_csv(output / "stability_responses.csv", responses)
    saturated = parallel_map(
        _saturation,
        [(n, t, law, p) for (n, t), law, p in itertools.product(c3, CANDIDATES, (10.0, 18.0))],
        workers,
    )
    write_csv(output / "stability_saturation.csv", saturated)
    grips = [
        row
        for rows in parallel_map(
            _more_grip,
            list(
                itertools.product(SHAPES, ("shear", "moment", "both"), (0.3, 0.5, 0.7, 0.9, 1.1))
            ),
            workers,
        )
        for row in rows
    ]
    write_csv(output / "stability_more_grip.csv", grips)
    write_csv(output / "stability_linear.csv", linear_loop(grips))
    names = [(C3_AGG, 1.0), (C3_DIST, 0.6), ("C2 distributed", 8.0), ("C2 aggregate", 8.0)]
    faults = parallel_map(
        _fault,
        [
            (n, t, f, load)
            for (n, t), f, load in itertools.product(names, FAULTS, ("none", "ramp of shear"))
        ],
        workers,
    )
    write_csv(output / "stability_faults.csv", [{**_EMPTY_FAULT, **r} for r in faults])
    alarms = [
        row
        for rows in parallel_map(
            _alarms, list(itertools.product(SHAPES, (1.5, 2.0, 3.0), GRIPS)), workers
        )
        for row in rows
    ]
    write_csv(output / "stability_alarms.csv", alarms)
    write_summary(
        output / "stability_summary.json",
        {"gates": gates(responses, saturated, grips, faults), "alarms": alarm_rates(alarms)},
    )


_EMPTY_FAULT: dict[str, Any] = {
    "controller": "",
    "fault": "",
    "load": "",
    "error": "",
    "setpoint_before_n": None,
    "lowest_after_n": None,
    "highest_after_n": None,
    "finite": None,
    "kept": None,
    "dropped": None,
}


def gates(
    responses: list[Row], saturated: list[Row], grips: list[Row], faults: list[Row]
) -> dict[str, Any]:
    adaptive = [r for r in responses if r["controller"] != C1 and r["lead_s"] == 0]
    rejected = [r for r in responses if r["lead_s"] > 0 and r["load"].startswith("step")]
    normal = [r for r in adaptive if r["delay_ms"] <= 20 and not r["dropped"]]
    quiet = [r for r in normal if r["load"] == "none"]
    steps = [r for r in normal if r["load"].startswith("step")]
    sticking = [r for r in grips if not r["slid"]]
    largest = {
        "G1 ripple": (max(r["ripple"] for r in quiet), LIMITS["ripple"]),
        "G2 overshoot": (max(r["overshoot"] for r in steps), LIMITS["overshoot"]),
        "G3 growth": (max(r["growth"] for r in quiet), LIMITS["growth"]),
        "G5 rate": (max(r["setpoint_rate_n_s"] for r in adaptive), LIMITS["rate_n_s"] * 1.0001),
    }
    found: dict[str, Any] = {
        k: {"value": value, "limit": limit, "passed": bool(value <= limit)}
        for k, (value, limit) in largest.items()
    }
    if rejected:
        found["rejected: lead of 50 ms"] = {
            "overshoot": max(r["overshoot"] for r in rejected),
            "limit": LIMITS["overshoot"],
        }
    found["G4 saturation"] = {
        "cases": len(saturated),
        "reached_ceiling": sum(r["reached_ceiling"] for r in saturated),
        "failed": sum(not r["passed"] for r in saturated),
        "passed": all(r["passed"] for r in saturated)
        and any(r["reached_ceiling"] for r in saturated),
    }
    found["G6 more grip lowers use"] = {
        "cases": len(sticking),
        "failed": sum(not r["falls"] for r in sticking),
        "passed": all(r["falls"] for r in sticking),
    }
    # A frozen but plausible reading cannot be recognised, so it is reported and not gated.
    lost = [r for r in faults if r["fault"] != "stuck"]
    blind = [
        r
        for r in lost
        if r["fault"] in ("no tactile frames", "all invalid", "not a number", "one finger lost")
    ]
    safe = all(not r["error"] and r["finite"] for r in lost) and all(
        r["lowest_after_n"] >= 0.98 * r["setpoint_before_n"] for r in blind
    )
    found["G7 faults"] = {"cases": len(lost), "passed": bool(safe)}
    return dict(sorted(found.items()))


def alarm_rates(rows: list[Row]) -> dict[str, dict[str, float]]:
    """Alarms per minute without any slip, by detector and course of the grip."""
    rates: dict[str, dict[str, float]] = {}
    for detector, grip in itertools.product(sorted({r["detector"] for r in rows}), GRIPS):
        chosen = [
            r
            for r in rows
            if (r["detector"], r["grip"]) == (detector, grip) and r["largest_mobilised"] < 0.8
        ]
        time = sum(r["hold_s"] for r in chosen)
        rates.setdefault(detector, {})[grip] = (
            60 * sum(r["alarms"] for r in chosen) / time if time else float("nan")
        )
    return rates
