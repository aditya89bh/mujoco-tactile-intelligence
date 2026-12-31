"""The controllers of Phase 05 by name, and paired runs of them over scenario sets."""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from tactile_intelligence.config import ControllerConfig, ExperimentConfig
from tactile_intelligence.controllers.adaptive import (
    EventController,
    LoadController,
    LoadLaw,
    ScheduledForceController,
    StepLaw,
    YokedController,
)
from tactile_intelligence.controllers.fixed import FixedEffortController
from tactile_intelligence.controllers.load import AGGREGATE, DISTRIBUTED, SignalChoice
from tactile_intelligence.detection.detectors import DetectorDesign
from tactile_intelligence.experiments.adaptive_episodes import AdaptiveResult, run_adaptive
from tactile_intelligence.experiments.adaptive_scenarios import (
    ADAPTIVE_SIZE,
    AdaptiveSet,
    oracle_schedule,
    sample_adaptive,
)
from tactile_intelligence.experiments.batch import parallel_map
from tactile_intelligence.interfaces import GripController, GripRequest, Observation

INNER = ControllerConfig(kind="c1_force")
C0, C1, ORACLE = "C0 fixed effort", "C1 fixed force", "Oracle"
C2_DIST, C2_AGG = "C2 distributed", "C2 aggregate"
YOKED_DIST, YOKED_AGG = "Yoked to C2 distributed", "Yoked to C2 aggregate"
C3_AGG, C3_DIST = "C3 aggregate", "C3 distributed"
ONLY_DEMAND, ONLY_FRICTION = "C3 demand from taxels", "C3 friction from taxels"
SIGNALS = {
    C3_AGG: AGGREGATE,
    C3_DIST: DISTRIBUTED,
    ONLY_DEMAND: SignalChoice(demand_from_pattern=True),
    ONLY_FRICTION: SignalChoice(friction_from_pattern=True),
}
# Frozen in Phase 04B, moderate errors, strict threshold.
DETECTORS = {C2_DIST: "R2 rotational", C2_AGG: "forces and moment"}
DONORS = {YOKED_DIST: C2_DIST, YOKED_AGG: C2_AGG}
CONTROLLERS = (
    C0,
    C1,
    C2_DIST,
    YOKED_DIST,
    C2_AGG,
    YOKED_AGG,
    C3_AGG,
    C3_DIST,
    ONLY_DEMAND,
    ONLY_FRICTION,
    ORACLE,
)

Steps = tuple[tuple[float, float], ...]


@dataclass(frozen=True)
class Laws:
    """Everything tuned. The same for every controller of a kind."""

    load: LoadLaw = LoadLaw()  # noqa: RUF009 - frozen
    step: StepLaw = StepLaw()  # noqa: RUF009 - frozen


class _FixedEffort(FixedEffortController):
    """C0 with its command visible to the recorder."""

    def __init__(self, effort_n: float) -> None:
        self.setpoint_n = effort_n

    def update(self, observation: Observation, request: GripRequest) -> float:
        return super().update(
            observation, dataclasses.replace(request, target_force_n=self.setpoint_n)
        )


def build(
    name: str,
    setting: float,
    config: ExperimentConfig,
    laws: Laws,
    designs: Mapping[str, DetectorDesign],
    donated: Steps = (),
) -> GripController:
    """``setting`` is what is swept: effort, force, base force, target utilisation or safety."""
    effort = config.gripper.max_force_n
    if name == C0:
        return _FixedEffort(setting)
    if name == C1:
        return ScheduledForceController(INNER, effort, setting, lambda _: setting)
    if name == ORACLE:
        schedule = oracle_schedule(config, setting)
        base = min(max(schedule(0.0), 1.0), 40.0)
        return ScheduledForceController(INNER, effort, base, schedule, floor_n=1.0)
    if name in SIGNALS:
        return LoadController(INNER, effort, setting, laws.load, SIGNALS[name])
    if name in DETECTORS:
        return EventController(INNER, effort, setting, laws.step, designs[DETECTORS[name]])
    if name in DONORS:
        return YokedController(INNER, effort, setting, laws.step, donated)
    raise ValueError(f"unknown controller {name!r}")


@dataclass(frozen=True)
class Task:
    which: AdaptiveSet
    index: int
    controller: str
    setting: float
    laws: Laws
    donated: Steps = ()
    donor: int = -1
    label: str = ""
    designs: Mapping[str, DetectorDesign] = field(default_factory=dict, repr=False)


def run_task(task: Task) -> tuple[dict[str, Any], Steps]:
    scenario = sample_adaptive(task.which, task.index)
    config = scenario.config
    controller = build(
        task.controller, task.setting, config, task.laws, task.designs, task.donated
    )
    result: AdaptiveResult = run_adaptive(config, controller)
    row = {
        "controller": task.controller,
        "setting": task.setting,
        "scenario": task.index,
        "load": str(scenario.load),
        "family": scenario.family,
        "shape": config.object.shape,
        **result.outcome,
        "steps": len(result.steps),
        "step_total_n": float(sum(size for _, size in result.steps)),
        "donor": task.donor,
    }
    return ({"label": task.label} if task.label else {}) | row, result.steps


def derangement(groups: Sequence[str], seed: int = 0) -> list[int]:
    """A donor for every index: from the same group, each used once, none for itself."""
    rng = np.random.default_rng([505, seed])
    donors = [-1] * len(groups)
    for group in sorted(set(groups)):
        members = np.array([i for i, g in enumerate(groups) if g == group])
        if len(members) < 2:
            raise ValueError(f"{group} has no second episode to take a schedule from")
        # A cycle through the members in random order never maps one to itself.
        order = rng.permutation(members)
        for at, member in enumerate(order.tolist()):
            donors[member] = int(order[(at + 1) % len(order)])
    return donors


def run_set(
    which: AdaptiveSet,
    settings: Mapping[str, Sequence[float]],
    laws: Laws,
    designs: Mapping[str, DetectorDesign],
    workers: int | None = None,
) -> list[dict[str, Any]]:
    """All controllers and settings on all scenarios of a set. Yoked runs follow their donors."""
    indices = range(ADAPTIVE_SIZE[which])
    first = [
        Task(which, i, name, value, laws, designs=_needed(name, designs))
        for name, values in settings.items()
        if name not in DONORS
        for value in values
        for i in indices
    ]
    done = parallel_map(run_task, first, workers)
    made = {
        (t.controller, t.setting, t.index): steps
        for t, (_, steps) in zip(first, done, strict=True)
    }
    loads = [str(sample_adaptive(which, i).load) for i in indices]
    donors = derangement(loads)
    second = [
        Task(
            which,
            i,
            name,
            value,
            laws,
            donated=made[DONORS[name], value, donors[i]],
            donor=donors[i],
        )
        for name, values in settings.items()
        if name in DONORS
        for value in values
        for i in indices
    ]
    return [row for row, _ in (*done, *parallel_map(run_task, second, workers))]


def _needed(name: str, designs: Mapping[str, DetectorDesign]) -> dict[str, DetectorDesign]:
    """Only what this controller needs travels to the worker."""
    return {DETECTORS[name]: designs[DETECTORS[name]]} if name in DETECTORS else {}
