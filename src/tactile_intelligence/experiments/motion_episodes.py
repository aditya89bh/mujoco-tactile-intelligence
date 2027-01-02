"""One episode on the moving bench, and the controllers of Phase 05B by name.

The controller receives the observation, and with the request the preview of the planned
motion. Loads from outside are never part of the preview.
"""

from __future__ import annotations

import dataclasses
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np

from tactile_intelligence.config import ControllerConfig
from tactile_intelligence.controllers.adaptive import (
    CEILING_N,
    LoadController,
    LoadLaw,
    ScheduledForceController,
)
from tactile_intelligence.controllers.anticipation import (
    AnticipatingController,
    AnticipationLaw,
    ObjectEstimate,
)
from tactile_intelligence.controllers.load import AGGREGATE, SMOOTHING_SAMPLES
from tactile_intelligence.environments.base import EnvironmentCommand
from tactile_intelligence.environments.moving_bench import MovingBench
from tactile_intelligence.experiments.adaptive_batch import C1, C3_AGG, INNER, ORACLE
from tactile_intelligence.experiments.adaptive_episodes import (
    COLUMNS,
    AdaptiveResult,
    GraspMeter,
    grasp_outcome,
)
from tactile_intelligence.experiments.batch import parallel_map
from tactile_intelligence.experiments.metrics import CONTACT_LOSS_S
from tactile_intelligence.experiments.motion_plan import MotionPlan
from tactile_intelligence.experiments.motion_scenarios import (
    NEED_STEP_S,
    NEST_OFF_S,
    MotionScenario,
    MotionSet,
    motion_need,
    sample_motion,
)
from tactile_intelligence.interfaces import (
    FloatArray,
    GripController,
    GripMode,
    GripRequest,
    MotionPreview,
    Observation,
)
from tactile_intelligence.simulation.disturbances import external_wrench

C4, C5, C6 = "C4 feed-forward", "C5 hybrid", "C6 robust hybrid"
CONTROLLERS = (C1, C3_AGG, C4, C5, C6, ORACLE)
# The margin of C6, fixed before any run: 10 % of mass, 2 mm beside and 10 mm above or below
# the pads (the lift does not reveal the height), and 20 ms of timing.
MARGINS = {
    "mass_margin": 0.10,
    "offset_margin_y_m": 0.002,
    "offset_margin_z_m": 0.010,
    "lead_margin_s": 0.02,
}
LOOK_AHEAD_S = 0.2  # of the oracle, as in Phase 05

Alter = Callable[[Observation], Observation]


def make(
    name: str,
    setting: float,
    scenario: MotionScenario,
    law: LoadLaw,
    anticipation: AnticipationLaw,
    known: ObjectEstimate | None = None,
    *,
    inner: ControllerConfig = INNER,
    smoothing_samples: float = SMOOTHING_SAMPLES,
    ceiling_n: float = CEILING_N,
) -> GripController:
    """``setting`` is what is swept: force, target utilisation, or safety of the oracle."""
    config = scenario.config
    effort = config.gripper.max_force_n
    if name == C1:
        return ScheduledForceController(inner, effort, setting, lambda _: setting, ceiling_n)
    if name == C3_AGG:
        return LoadController(inner, effort, setting, law, AGGREGATE, ceiling_n, smoothing_samples)
    if name == ORACLE:
        schedule = oracle_from(scenario, setting)
        base = min(max(schedule(0.0), 1.0), 40.0)
        return ScheduledForceController(inner, effort, base, schedule, ceiling_n, floor_n=1.0)
    if name == C6:
        anticipation = dataclasses.replace(anticipation, **MARGINS)
    if name not in (C4, C5, C6):
        raise ValueError(f"unknown controller {name!r}")
    return AnticipatingController(
        inner,
        effort,
        setting,
        law,
        anticipation,
        reactive=name != C4,
        known=known,
        ceiling_n=ceiling_n,
        smoothing_samples=smoothing_samples,
    )


def oracle_from(scenario: MotionScenario, safety: float) -> Callable[[float], float]:
    """Largest true need within the next 0.2 s, times ``safety``. Privileged."""
    time, needed = motion_need(scenario.config, scenario.plan)
    window = round(LOOK_AHEAD_S / NEED_STEP_S) + 1
    padded = np.concatenate([needed, np.full(window, needed[-1])])
    coming = np.array([padded[i : i + window].max() for i in range(len(needed))])
    return lambda t: safety * float(coming[min(int(t / NEED_STEP_S), len(time) - 1)])


def run_motion(
    scenario: MotionScenario,
    controller: GripController,
    *,
    announced: MotionPlan | None = None,
    alter: Alter | None = None,
    alter_preview: Callable[[MotionPreview], MotionPreview] | None = None,
    busy: Callable[[int], bool] | None = None,
    computing_periods: int = 0,
    on_control: Callable[[MovingBench, Observation, float], None] | None = None,
) -> AdaptiveResult:
    """Grasp, let go of the nest, lift, move.

    ``announced`` is the plan the controller is told of, if the robot does not execute what it
    announces. In a period for which ``busy`` is true the decision misses its deadline: the
    last effort stays and that observation is never processed. ``computing_periods`` is how many
    periods later than its observation a decision takes effect.
    """
    config = scenario.config
    plan = scenario.plan
    told = announced or plan
    env = MovingBench(config)
    controller.reset()
    assert config.fingertip is not None
    meter = GraspMeter(env, config.fingertip.taxels)
    sequence, dt = config.sequence, config.solver.timestep_s
    every = round(config.controller.period_s / dt)
    period = every * dt
    grasp_from = round(sequence.settle_s / dt)
    lift_from = grasp_from + round(sequence.grasp_s / dt)
    nest_off = lift_from - round(NEST_OFF_S / dt)
    steps = lift_from + round((sequence.lift_s + sequence.hold_s) / dt)
    patience = round(CONTACT_LOSS_S / period)
    rows: list[tuple[float, ...]] = []
    start: tuple[FloatArray, FloatArray] | None = None
    effort, lost = 0.0, 0
    waiting: deque[float] = deque([0.0] * computing_periods)
    for step in range(steps):
        since = (step - lift_from) * dt
        carrying = step >= lift_from
        if step == grasp_from:
            env.tare_sensors()
        if step == nest_off:
            env.release_nest()
        if step % every == 0:
            seen = env.observe()
            if on_control is not None:
                on_control(env, seen, step * dt)
            if busy is None or not busy(step // every):
                preview = told.preview(since) if carrying else None
                if preview is not None and alter_preview is not None:
                    preview = alter_preview(preview)
                request = GripRequest(
                    GripMode.GRIP if step >= grasp_from else GripMode.OPEN,
                    config.controller.target_force_n,
                    carrying,
                    preview,
                )
                waiting.append(
                    controller.update(alter(seen) if alter is not None else seen, request)
                )
                effort = waiting.popleft()
            if carrying:
                normal, used = meter.contact()
                position, rotation = meter.pose()
                if start is None:
                    start = position, rotation
                cosine = (float(np.sum(start[1] * rotation)) - 1) / 2
                rows.append(
                    (
                        since,
                        float(normal.mean()),
                        float(getattr(controller, "setpoint_n", float("nan"))),
                        used,
                        float(np.linalg.norm((position - start[0])[1:])),
                        float(np.arccos(np.clip(cosine, -1, 1))),
                        effort,
                    )
                )
                lost = lost + 1 if (normal <= 0).any() else 0
                if lost >= patience:
                    break
        side, lift, turn = plan.command(since) if carrying else (0.0, 0.0, 0.0)
        env.step(
            EnvironmentCommand(effort, lift, side_m=side, turn_rad=turn),
            external_wrench(config.disturbances, since - sequence.lift_s),
        )
    series = dict(zip(COLUMNS, np.array(rows).T, strict=True))
    outcome = grasp_outcome(series, lost, period, config, motion_need(config, plan)) | {
        "warnings": int(sum(w.number for w in env.data.warning)),
        "finite": bool(np.isfinite(env.data.qpos).all()),
    }
    return AdaptiveResult(outcome, series)


@dataclass(frozen=True)
class MotionTask:
    which: MotionSet
    index: int
    controller: str
    setting: float
    law: LoadLaw
    anticipation: AnticipationLaw


def run_task(task: MotionTask) -> dict[str, Any]:
    scenario = sample_motion(task.which, task.index)
    result = run_motion(
        scenario, make(task.controller, task.setting, scenario, task.law, task.anticipation)
    )
    return describe(task.controller, task.setting, task.index, scenario, result)


def describe(
    name: str, setting: float, index: int, scenario: MotionScenario, result: AdaptiveResult
) -> dict[str, Any]:
    return {
        "controller": name,
        "setting": setting,
        "scenario": index,
        "load": str(scenario.kind),
        "family": scenario.family,
        "shape": scenario.config.object.shape,
        **result.outcome,
    }


def run_tasks(tasks: list[MotionTask], workers: int | None = None) -> list[dict[str, Any]]:
    return parallel_map(run_task, tasks, workers)
