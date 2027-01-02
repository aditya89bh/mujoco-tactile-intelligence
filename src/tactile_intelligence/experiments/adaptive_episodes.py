"""One episode with an adaptive grip controller, and its privileged outcome.

Same bench, sequence and control period as ``episode.run_episode``. It records only what the
comparison needs and stops when the object is lost, so that thousands of episodes are
affordable. The controller receives an ``Observation`` and a ``GripRequest``, nothing else.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from tactile_intelligence.config import ExperimentConfig
from tactile_intelligence.environments.base import EnvironmentCommand
from tactile_intelligence.environments.bench import GripperBench
from tactile_intelligence.environments.moving_bench import MovingBench
from tactile_intelligence.experiments.adaptive_scenarios import needed_over_time
from tactile_intelligence.experiments.metrics import (
    CONTACT_LOSS_S,
    SLIP_DISPLACEMENT_M,
    SLIP_ROTATION_RAD,
)
from tactile_intelligence.experiments.sequence import Phase, sequence_at
from tactile_intelligence.interfaces import (
    Finger,
    FloatArray,
    GripController,
    GripMode,
    GripRequest,
    Observation,
)
from tactile_intelligence.simulation.disturbances import external_wrench
from tactile_intelligence.simulation.model import CARRIAGE, OBJECT, object_geom_name, pad_name
from tactile_intelligence.simulation.taxels import taxel_name

CEILING_N = 40.0
ANGLES_RAD = (SLIP_ROTATION_RAD, 0.1, 0.2)
RISE_SHARE, RISE_WINDOW_S, SAFE_USE = 0.05, 0.05, 0.8
RIPPLE_WINDOW_S = 0.05
COLUMNS = ("time_s", "force_n", "setpoint_n", "mobilised", "shift_m", "turn_rad", "effort_n")


class GraspMeter:
    """Privileged state of the grasp, read directly from the solver."""

    def __init__(self, bench: GripperBench | MovingBench, taxels: int) -> None:
        self._model, self._data = bench.model, bench.data
        model = self._model
        self._object = int(model.body(OBJECT).id)
        self._gripper = int(model.body(CARRIAGE).id)
        # 0 for no pad, 1 and 2 for the fingers.
        self._finger = np.zeros(model.ngeom, dtype=np.int64)
        for finger in Finger:
            pad = pad_name(finger)
            for name in (pad, *(taxel_name(pad, i) for i in range(taxels**2))):
                self._finger[model.geom(name).id] = finger.value + 1
        self._is_object = np.zeros(model.ngeom, dtype=bool)
        self._is_object[model.geom(object_geom_name(0)).id] = True

    def contact(self) -> tuple[FloatArray, float]:
        """Normal force of each finger on the object, and the share of friction in use."""
        data, n = self._data, self._data.ncon
        geoms = np.array(data.contact.geom[:n]).reshape(-1, 2)
        address = np.array(data.contact.efc_address[:n])
        rows = np.flatnonzero(self._is_object[geoms].any(axis=1) & (address >= 0))
        finger = self._finger[geoms[rows]].max(axis=1)
        force = np.array(data.efc_force)[address[rows][:, None] + np.arange(3)].reshape(-1, 3)
        normal = np.bincount(finger, force[:, 0], minlength=3)[1:]
        on_pad = finger > 0
        limit = float((data.contact.friction[:n][rows, 0] * force[:, 0])[on_pad].sum())
        used = float(np.linalg.norm(force[on_pad, 1:], axis=1).sum())
        return normal, used / limit if limit > 1e-9 else 0.0

    def pose(self) -> tuple[FloatArray, FloatArray]:
        """Position and rotation of the object in the gripper."""
        data = self._data
        gripper = np.array(data.xmat[self._gripper]).reshape(3, 3)
        offset = np.array(data.xpos[self._object] - data.xpos[self._gripper])
        return gripper.T @ offset, gripper.T @ np.array(data.xmat[self._object]).reshape(3, 3)


@dataclass(frozen=True)
class AdaptiveResult:
    """``series`` holds one row per control period of the carry, columns ``COLUMNS``."""

    outcome: dict[str, Any]
    series: dict[str, FloatArray] = field(repr=False)
    steps: tuple[tuple[float, float], ...] = ()


def run_adaptive(
    config: ExperimentConfig,
    controller: GripController,
    *,
    bench: GripperBench | None = None,
    alter: Callable[[Observation], Observation] | None = None,
    push: Callable[[float], FloatArray] | None = None,
    on_control: Callable[[GripperBench, Observation, float], None] | None = None,
) -> AdaptiveResult:
    """Grasp, lift and hold. ``controller`` sees ``alter(observation)`` if given.

    ``push`` replaces the disturbances by a wrench over the time of the hold.
    ``on_control`` is for videos: bench, observation and time, once per period.
    """
    env = bench or GripperBench(config)
    env.reset()
    controller.reset()
    assert config.fingertip is not None
    meter = GraspMeter(env, config.fingertip.taxels)
    sequence, dt = config.sequence, config.solver.timestep_s
    every = round(config.controller.period_s / dt)
    period = every * dt
    lift_from = round((sequence.settle_s + sequence.grasp_s) / dt)
    steps = lift_from + round((sequence.lift_s + sequence.hold_s) / dt)
    patience = round(CONTACT_LOSS_S / period)
    rows: list[tuple[float, ...]] = []
    start: tuple[FloatArray, FloatArray] | None = None
    effort, tared, lost = 0.0, False, 0
    for step in range(steps):
        point = sequence_at(sequence, step, dt)
        if point.phase is Phase.GRASP and not tared:
            env.tare_sensors()
            tared = True
        if step % every == 0:
            carrying = point.phase in (Phase.LIFT, Phase.HOLD)
            seen = env.observe()
            if on_control is not None:
                on_control(env, seen, step * dt)
            request = GripRequest(
                GripMode.GRIP if point.phase is not Phase.SETTLE else GripMode.OPEN,
                config.controller.target_force_n,
                carrying,
            )
            effort = controller.update(alter(seen) if alter is not None else seen, request)
            if carrying:
                normal, used = meter.contact()
                position, rotation = meter.pose()
                if start is None:
                    start = position, rotation
                shift = float(np.linalg.norm((position - start[0])[1:]))
                cosine = (float(np.sum(start[1] * rotation)) - 1) / 2
                rows.append(
                    (
                        (step - lift_from) * dt,
                        float(normal.mean()),
                        float(getattr(controller, "setpoint_n", request.target_force_n)),
                        used,
                        shift,
                        float(np.arccos(np.clip(cosine, -1, 1))),
                        effort,
                    )
                )
                lost = lost + 1 if (normal <= 0).any() else 0
                if lost >= patience:
                    break
        hold_time = point.phase_time_s if point.phase is Phase.HOLD else -1.0
        wrench = (
            external_wrench(config.disturbances, hold_time) if push is None else push(hold_time)
        )
        env.step(EnvironmentCommand(effort, point.lift_m), wrench)
    series = dict(zip(COLUMNS, np.array(rows).T, strict=True))
    warnings = int(sum(w.number for w in env.data.warning))
    outcome = _outcome(series, lost, period, config) | {
        "warnings": warnings,
        "finite": bool(np.isfinite(env.data.qpos).all()),
    }
    return AdaptiveResult(outcome, series, tuple(getattr(controller, "steps", ())))


def _outcome(
    series: dict[str, FloatArray], lost: int, period_s: float, config: ExperimentConfig
) -> dict[str, Any]:
    return grasp_outcome(series, lost, period_s, config, needed_over_time(config))


def grasp_outcome(
    series: dict[str, FloatArray],
    lost: int,
    period_s: float,
    config: ExperimentConfig,
    needs: tuple[FloatArray, FloatArray],
) -> dict[str, Any]:
    """``needs``: time since the lift and the static grip needed then."""
    force, setpoint = series["force_n"], series["setpoint_n"]
    count = len(force)
    planned = round((config.sequence.lift_s + config.sequence.hold_s) / period_s)
    held = count - lost
    kept = force[:held] if held else force[:1]
    # A drop: the last set-point counts for the rest of the horizon, see the protocol.
    dropped = lost > 0
    carried = float(kept.sum() + (planned - held) * setpoint[max(held - 1, 0)])
    if not dropped:
        carried = float(force.sum())
    still = series["shift_m"] <= SLIP_DISPLACEMENT_M
    failed = np.flatnonzero(~still | (series["turn_rad"] > SLIP_ROTATION_RAD))
    first = held if dropped else None
    if failed.size and (first is None or failed[0] < first):
        first = int(failed[0])
    before = force[: max(first, 1)] if first is not None else force
    time, needed = needs
    need = np.interp(series["time_s"][: len(kept)], time, needed)
    hold = series["time_s"] >= config.sequence.lift_s
    rises, cost = _unnecessary(series, period_s)
    return {
        "dropped": dropped,
        "max_shift_mm": 1e3 * float(series["shift_m"].max()),
        "max_turn_rad": float(series["turn_rad"].max()),
        **{
            f"kept_{limit:g}": bool(
                not dropped and still.all() and (series["turn_rad"] <= limit).all()
            )
            for limit in ANGLES_RAD
        },
        "exposure_n": carried / planned,
        "exposure_zero_n": float(kept.sum()) / planned,
        "integral_n_s": float(kept.sum()) * period_s,
        "before_failure_n": float(before.mean()),
        "failure_s": None if first is None else first * period_s,
        "peak_n": float(force.max()),
        "over_ceiling": float(force.max()) > CEILING_N,
        "excess_n": float(np.maximum(kept - need, 0).mean()),
        "above_1.5_need": float((kept > 1.5 * need).mean()),
        "need_n": float(needed.max()),
        "unnecessary_per_min": 60 * rises / (count * period_s),
        "unnecessary_n": cost,
        "ripple_n": ripple(force[hold], period_s) if hold.sum() > 50 else None,
    }


def _unnecessary(series: dict[str, FloatArray], period_s: float) -> tuple[int, float]:
    """Rises of the set-point while friction has reserves, and the force they add."""
    setpoint = series["setpoint_n"]
    window = round(RISE_WINDOW_S / period_s)
    if len(setpoint) <= window:
        return 0, 0.0
    growth = setpoint[window:] / setpoint[:-window] - 1
    idle = series["mobilised"][window:] < SAFE_USE
    rising = (growth > RISE_SHARE) & idle
    begins = rising & ~np.concatenate([[False], rising[:-1]])
    step = np.diff(setpoint)[window - 1 :]
    return int(begins.sum()), float(np.maximum(step, 0)[rising].sum())


def ripple(force_n: FloatArray, period_s: float) -> float:
    """Standard deviation of the force about its running mean."""
    window = round(RIPPLE_WINDOW_S / period_s) | 1
    mean = np.convolve(force_n, np.ones(window) / window, mode="valid")
    half = window // 2
    return float((force_n[half : len(force_n) - half] - mean).std())
