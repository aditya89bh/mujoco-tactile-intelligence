"""Runs one deterministic episode."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from tactile_intelligence.config import ExperimentConfig
from tactile_intelligence.controllers import build_controller
from tactile_intelligence.environments.base import EnvironmentCommand, GraspEnvironment
from tactile_intelligence.environments.bench import GripperBench
from tactile_intelligence.experiments.metrics import EpisodeMetrics, evaluate
from tactile_intelligence.experiments.sequence import Phase, sequence_at, total_steps
from tactile_intelligence.experiments.trace import Trace, TraceRecorder
from tactile_intelligence.interfaces import GripRequest
from tactile_intelligence.simulation.disturbances import external_wrench


class EpisodeInterruptedError(Exception):
    """The caller stopped the episode before it finished."""


@dataclass(frozen=True)
class EpisodeResult:
    config: ExperimentConfig
    trace: Trace
    metrics: EpisodeMetrics


def run_episode(
    config: ExperimentConfig,
    environment: GraspEnvironment | None = None,
    on_step: Callable[[], bool] | None = None,
) -> EpisodeResult:
    """Run the whole grasp sequence.

    ``on_step`` is called after every physics step (used by the viewer). Returning
    False raises ``EpisodeInterruptedError``: a partial episode has no valid metrics.
    """
    env = GripperBench(config) if environment is None else environment
    env.reset()
    controller = build_controller(config.controller, config.gripper)
    controller.reset()
    dt = config.solver.timestep_s
    control_every = round(config.controller.period_s / dt)
    steps = total_steps(config.sequence, dt)
    recorder = TraceRecorder(steps)
    effort = 0.0
    tared = False
    for step in range(steps):
        point = sequence_at(config.sequence, step, dt)
        if point.phase is Phase.GRASP and not tared:
            env.tare_sensors()
            tared = True
        if step % control_every == 0:
            # The controller gets the observation and the request, nothing else.
            request = GripRequest(point.grip_mode, config.controller.target_force_n)
            effort = controller.update(env.observe(), request)
        command = EnvironmentCommand(effort, point.lift_m)
        hold_time = point.phase_time_s if point.phase is Phase.HOLD else -1.0
        env.step(command, external_wrench(config.disturbances, hold_time))
        recorder.append(step * dt, point.phase, command, env.observe(), env.ground_truth())
        if on_step is not None and not on_step():
            raise EpisodeInterruptedError
    trace = recorder.finish()
    return EpisodeResult(config, trace, evaluate(trace, config))
