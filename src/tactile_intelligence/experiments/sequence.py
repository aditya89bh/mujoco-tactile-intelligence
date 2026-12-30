"""Time-based grasp, lift, hold and release schedule."""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum

from tactile_intelligence.config import SequenceConfig
from tactile_intelligence.interfaces import GripMode


class Phase(IntEnum):
    SETTLE = 0
    GRASP = 1
    LIFT = 2
    HOLD = 3
    RELEASE = 4


@dataclass(frozen=True)
class SequencePoint:
    phase: Phase
    phase_time_s: float
    grip_mode: GripMode
    lift_m: float


def sequence_at(config: SequenceConfig, step: int, timestep_s: float) -> SequencePoint:
    """Return the schedule at a physics step.

    Phase boundaries are rounded to whole steps, so they do not depend on the
    accumulated floating-point time.
    """
    durations = (config.settle_s, config.grasp_s, config.lift_s, config.hold_s, config.release_s)
    phase, elapsed = Phase.RELEASE, step
    for candidate, duration in zip(Phase, durations, strict=True):
        length = round(duration / timestep_s)
        if elapsed < length:
            phase = candidate
            break
        elapsed -= length
    phase_time = elapsed * timestep_s
    if phase < Phase.LIFT:
        lift = 0.0
    elif phase is Phase.LIFT:
        lift = config.lift_height_m * minimum_jerk(phase_time / config.lift_s)
    else:
        lift = config.lift_height_m
    gripping = phase in (Phase.GRASP, Phase.LIFT, Phase.HOLD)
    return SequencePoint(phase, phase_time, GripMode.GRIP if gripping else GripMode.OPEN, lift)


def total_steps(config: SequenceConfig, timestep_s: float) -> int:
    durations = (config.settle_s, config.grasp_s, config.lift_s, config.hold_s, config.release_s)
    return sum(round(d / timestep_s) for d in durations)


def minimum_jerk(fraction: float) -> float:
    """Smooth 0-to-1 profile with zero end velocity and acceleration."""
    s = min(1.0, max(0.0, fraction))
    return s**3 * (10 - 15 * s + 6 * s * s)


def peak_lift_acceleration(config: SequenceConfig) -> float:
    """Largest acceleration of the minimum-jerk lift: 10 / sqrt(3) * h / T^2."""
    return float(10 / 3**0.5 * config.lift_height_m / config.lift_s**2)
