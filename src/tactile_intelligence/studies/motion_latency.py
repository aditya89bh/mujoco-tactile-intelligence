"""Where the time goes between a load from outside and the grip that answers it.

1. The chain: when does each stage of C3 pass half of its change after a sudden load?
2. Computing time of a decision, in parts.
3. What is gained by shortening each part alone, and lost by missed deadlines. Exploratory, on
   the tuning scenarios, with the gates for ripple and overshoot repeated for each variant.
"""

from __future__ import annotations

import dataclasses
import itertools
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from tactile_intelligence.config import ControllerConfig, ExperimentConfig
from tactile_intelligence.controllers.adaptive import LoadController
from tactile_intelligence.controllers.load import AGGREGATE, LoadEstimator, grasp_wrench
from tactile_intelligence.environments.moving_bench import MovingBench
from tactile_intelligence.experiments.adaptive_batch import C1, C3_AGG, INNER
from tactile_intelligence.experiments.batch import parallel_map
from tactile_intelligence.experiments.motion_episodes import (
    C4,
    C5,
    C6,
    describe,
    make,
    run_motion,
)
from tactile_intelligence.experiments.motion_scenarios import (
    MOTION_SIZE,
    SEQUENCE,
    MotionScenario,
    MotionSet,
    sample_motion,
)
from tactile_intelligence.interfaces import (
    FloatArray,
    GripMode,
    GripRequest,
    Observation,
)
from tactile_intelligence.studies.adaptive_benchmark import SUCCESS
from tactile_intelligence.studies.adaptive_validation import LOADS, case
from tactile_intelligence.studies.motion_benchmark import FAMILIES, FROZEN, Rules, load_rules
from tactile_intelligence.studies.motion_validation import scenario, steadiness
from tactile_intelligence.studies.output import Row, write_csv, write_summary

STAGES = ("load on the pads", "sensor frame", "smoothed", "wanted", "set-point", "grip force")
STUDIED_AT = 1.25  # of the primary exposure


@dataclasses.dataclass(frozen=True)
class Variant:
    """One part of the loop changed. The defaults are the loop of every other study."""

    name: str
    sensor_delay_s: float = 0.01
    smoothing_s: float = 0.01
    period_s: float = 0.002
    taper_s: float = INNER.setpoint_taper_s
    rate_n_s: float = INNER.force_rate_n_s
    computing_periods: int = 0
    missed_share: float = 0.0
    missed_in_a_row: int = 1

    @property
    def inner(self) -> ControllerConfig:
        return dataclasses.replace(
            INNER,
            period_s=self.period_s,
            setpoint_taper_s=self.taper_s,
            force_rate_n_s=self.rate_n_s,
        )

    def applied(self, config: ExperimentConfig) -> ExperimentConfig:
        assert config.tactile is not None
        errors = dataclasses.replace(config.tactile.errors, delay_s=self.sensor_delay_s)
        return dataclasses.replace(
            config,
            controller=dataclasses.replace(config.controller, period_s=self.period_s),
            tactile=dataclasses.replace(config.tactile, errors=errors),
        )

    def busy(self, seed: int) -> Callable[[int], bool] | None:
        """Periods whose decision comes too late: random bursts of a fixed length."""
        if not self.missed_share:
            return None
        rng = np.random.default_rng([1505, 77, seed])
        bursts = np.repeat(
            rng.random(3000 // self.missed_in_a_row + 1) < self.missed_share, self.missed_in_a_row
        )
        return lambda period: bool(bursts[period])


AS_IS = Variant("as it is")
VARIANTS = (
    AS_IS,
    Variant("no sensor delay", sensor_delay_s=0.0),
    Variant("sensor delay 30 ms", sensor_delay_s=0.03),
    Variant("hardly any smoothing", smoothing_s=0.002),
    Variant("smoothing 30 ms", smoothing_s=0.03),
    Variant("control period 1 ms", period_s=0.001),
    Variant("control period 10 ms", period_s=0.01),
    Variant("taper 15 ms", taper_s=0.015),
    Variant("rate 800 N/s", rate_n_s=800.0),
    Variant("taper 15 ms and rate 800 N/s", taper_s=0.015, rate_n_s=800.0),
    Variant("computing takes 1 period", computing_periods=1),
    Variant("10 % of deadlines missed", missed_share=0.1),
    Variant("30 % missed, 10 in a row", missed_share=0.3, missed_in_a_row=10),
)


def crossing(time_s: FloatArray, values: FloatArray, begin_s: float) -> float:
    """When, after ``begin_s``, the values pass half of their largest change."""
    before = float(values[time_s <= begin_s][-1])
    later = (time_s > begin_s) & (time_s < begin_s + 0.3)
    change = values[later] - before
    size = np.abs(change)
    top = float(size.max())
    first = int(np.argmax(size >= 0.5 * top))
    return float(time_s[later][first] - begin_s)


def _chain(task: tuple[str, float, Rules]) -> Row:
    load, target, rules = task
    made = scenario(case("cylinder", LOADS[load]), "still")
    controller = make(C3_AGG, target, made, rules.law, rules.anticipation)
    assert isinstance(controller, LoadController)
    part = 2 if "moment" in load else 1
    rows: list[tuple[float, ...]] = []
    lift = SEQUENCE.settle_s + SEQUENCE.grasp_s

    def listen(bench: MovingBench, seen: Observation, time_s: float) -> None:
        if time_s < lift + 0.4:
            return
        truth = bench.ground_truth()
        assert truth.patches is not None and seen.tactile is not None
        at = seen.tactile[0].positions_m

        def total(normal: list[FloatArray], shear: list[FloatArray]) -> float:
            values = np.stack(
                [np.column_stack([n, s]) for n, s in zip(normal, shear, strict=True)]
            )
            return grasp_wrench(values, at)[part]

        rows.append(
            (
                time_s - lift,
                total([p.normal_n for p in truth.patches], [p.shear_n for p in truth.patches]),
                total([f.normal_n for f in seen.tactile], [f.shear_n for f in seen.tactile]),
                # Of the period before: the controller has not run yet.
                controller.load.wrench[part] if controller.load else 0.0,
                controller.wanted_n,
                controller.setpoint_n,
                float(np.mean([p.normal_n.sum() for p in truth.patches])),
            )
        )

    run_motion(made, controller, on_control=listen)
    table = np.array(rows).T
    begin = SEQUENCE.lift_s + 0.2
    times = [1e3 * crossing(table[0], values, begin) for values in table[1:]]
    return {"load": load, "target": target, **dict(zip(STAGES, times, strict=True))}


def _computing(rules: Rules, settings: dict[str, float], repeats: int = 3) -> list[Row]:
    """One process, the same recorded observations for everybody."""
    made = sample_motion(MotionSet.PILOT, 4)
    seen: list[Observation] = []
    run_motion(
        made,
        make(C1, 10.0, made, rules.law, rules.anticipation),
        on_control=lambda _bench, observation, _time: seen.append(observation),
    )
    first = len(seen) - round((SEQUENCE.lift_s + SEQUENCE.hold_s) / INNER.period_s)
    plan = made.plan
    requests = [
        GripRequest(
            GripMode.GRIP,
            10.0,
            k >= first,
            plan.preview((k - first) * INNER.period_s) if k >= first else None,
        )
        for k in range(len(seen))
    ]
    rows: list[Row] = []

    def note(name: str, spent: list[float]) -> None:
        rows.append(
            {
                "part": name,
                "median_ms": float(np.median(spent)),
                "p99_ms": float(np.quantile(spent, 0.99)),
                "slowest_ms": max(spent),
                "share_of_period": float(np.median(spent)) / (1e3 * INNER.period_s),
            }
        )

    estimator, spent = LoadEstimator(AGGREGATE), []
    for observation in seen[first:] * repeats:
        assert observation.tactile is not None
        begin = time.perf_counter()
        estimator.update(observation.tactile)
        spent.append(1e3 * (time.perf_counter() - begin))
    note("load estimation alone", spent)
    for name in (C1, C3_AGG, C4, C5, C6):
        controller = make(name, settings[name], made, rules.law, rules.anticipation)
        spent = []
        for _ in range(repeats):
            controller.reset()
            for observation, request in zip(seen, requests, strict=True):
                begin = time.perf_counter()
                controller.update(observation, request)
                if request.carrying:
                    spent.append(1e3 * (time.perf_counter() - begin))
        note(f"whole decision of {name}", spent)
    return rows


def _varied(
    variant: Variant, name: str, setting: float, made: MotionScenario, rules: Rules, seed: int
) -> Any:
    changed = dataclasses.replace(made, config=variant.applied(made.config))
    controller = make(
        name,
        setting,
        changed,
        rules.law,
        rules.anticipation,
        inner=variant.inner,
        smoothing_samples=variant.smoothing_s / variant.period_s,
    )
    return changed, run_motion(
        changed,
        controller,
        busy=variant.busy(seed),
        computing_periods=variant.computing_periods,
    )


def _episode(task: tuple[Variant, str, float, int, Rules]) -> Row:
    variant, name, setting, index, rules = task
    made, result = _varied(
        variant, name, setting, sample_motion(MotionSet.TUNE, index), rules, index
    )
    return {"variant": variant.name} | describe(name, setting, index, made, result)


def _gate(task: tuple[Variant, str, float, str, Rules]) -> Row:
    variant, name, setting, load, rules = task
    made = scenario(case("cylinder", LOADS[load]), "still")
    _, result = _varied(variant, name, setting, made, rules, 0)
    return {"variant": variant.name, "controller": name, "load": load} | steadiness(
        result, load, "still"
    )


def middle_settings(
    rules: Rules, tuned: list[dict[str, str]], at: float = STUDIED_AT
) -> dict[str, float]:
    """The setting of each controller whose exposure in tuning is nearest to ``at`` times
    the primary one.

    At the primary exposure itself the adaptive controllers rest on the law's lower bound most
    of the time, which would hide faults of the loop and of the knowledge.
    """
    wanted = at * rules.exposure_n
    return {
        name: float(
            min(
                (r for r in tuned if r["controller"] == name),
                key=lambda r: abs(float(r["exposure_n"]) - wanted),
            )["setting"]
        )
        for name in (C1, C3_AGG, C4, C5, C6)
    }


def by_case(rows: list[Row], key: str, base: str) -> list[Row]:
    """Mean success and exposure per case and controller, and paired changes against ``base``."""
    found: list[Row] = []
    rng = np.random.default_rng(0)
    groups: dict[tuple[str, str], list[Row]] = {}
    for row in rows:
        groups.setdefault((row[key], row["controller"]), []).append(row)
    for (value, name), part in groups.items():
        kept = np.array([float(r[SUCCESS]) for r in part])
        reference = np.array([float(r[SUCCESS]) for r in groups[base, name]])
        draws = rng.integers(len(kept), size=(4000, len(kept)))
        low, high = np.quantile((kept - reference)[draws].mean(axis=1), [0.025, 0.975])
        found.append(
            {
                key: value,
                "controller": name,
                "scenarios": len(part),
                "success": float(kept.mean()),
                "change": float((kept - reference).mean()),
                "low": float(low),
                "high": float(high),
                "exposure_n": float(np.mean([r["exposure_n"] for r in part])),
                **{
                    f"success {family}": float(
                        np.mean([float(r[SUCCESS]) for r in part if r["family"] == family])
                    )
                    for family in FAMILIES
                },
            }
        )
    return found


def run(output: Path, workers: int | None = None, frozen: Path = FROZEN) -> None:
    from tactile_intelligence.studies.figures import read

    rules = load_rules(frozen)
    settings = middle_settings(rules, read(frozen.parent / "tuning_settings.csv"))
    # Alone on the machine, before any other process starts.
    computing = _computing(rules, settings)
    write_csv(output / "latency_computing.csv", computing)
    chain = parallel_map(
        _chain,
        [
            (load, target, rules)
            for load in ("step of shear", "step of moment")
            for target in (settings[C3_AGG], 0.5)
        ],
        workers,
    )
    write_csv(output / "latency_chain.csv", chain)
    steady = parallel_map(
        _gate,
        [
            (v, n, settings[n], load, rules)
            for v, n, load in itertools.product(
                VARIANTS, (C3_AGG, C5), ("none", "step of shear", "step of moment")
            )
        ],
        workers,
    )
    write_csv(output / "latency_gates.csv", steady)
    rows = parallel_map(
        _episode,
        [
            (v, n, settings[n], i, rules)
            for v, n, i in itertools.product(
                VARIANTS, (C3_AGG, C5), range(MOTION_SIZE[MotionSet.TUNE])
            )
        ],
        workers,
    )
    write_csv(output / "latency_variants.csv", by_case(rows, "variant", AS_IS.name))
    write_summary(output / "latency_summary.json", {"settings": settings, "episodes": len(rows)})
