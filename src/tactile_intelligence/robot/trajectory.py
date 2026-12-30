"""Joint trajectories sampled at the physics timestep.

Motions start and end at rest. Cartesian paths are solved with inverse kinematics at
knots and interpolated with a clamped cubic spline, so position, velocity and
acceleration of the reference are consistent with each other.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from tactile_intelligence.config import SpeedProfile
from tactile_intelligence.interfaces import FloatArray
from tactile_intelligence.robot.kinematics import (
    LIMIT_MARGIN_RAD,
    PandaKinematics,
    Pose,
    rotation_matrix,
)
from tactile_intelligence.robot.panda import ACCELERATION_LIMITS, VELOCITY_LIMITS

KNOT_SPACING_S = 0.01
# Share of the motion spent accelerating (and again decelerating) in a trapezoid.
RAMP_FRACTION = 0.25
# Automatic durations use at most this share of the velocity and acceleration limits.
SPEED_SHARE = 0.4


class LimitError(ValueError):
    """A planned motion would exceed a joint limit."""


@dataclass(frozen=True)
class JointTrajectory:
    """Rows are physics steps; row 0 is one step after the start."""

    position: FloatArray
    velocity: FloatArray
    acceleration: FloatArray

    @property
    def steps(self) -> int:
        return int(self.position.shape[0])


def hold(joints: FloatArray, duration_s: float, timestep_s: float) -> JointTrajectory:
    steps = round(duration_s / timestep_s)
    still = np.zeros((steps, joints.size))
    return JointTrajectory(np.tile(joints, (steps, 1)), still, still)


def profile(kind: SpeedProfile, s: FloatArray) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Path fraction with its first and second derivative for ``s`` in [0, 1]."""
    if kind == "minimum_jerk":
        return (
            s**3 * (10 - 15 * s + 6 * s**2),
            30 * s**2 * (1 - s) ** 2,
            60 * s * (1 - s) * (1 - 2 * s),
        )
    ramp, peak = RAMP_FRACTION, 1 / (1 - RAMP_FRACTION)
    rate = peak / ramp
    up, down = s < ramp, s > 1 - ramp
    value = np.where(
        up,
        0.5 * rate * s**2,
        np.where(down, 1 - 0.5 * rate * (1 - s) ** 2, peak * (s - ramp / 2)),
    )
    speed = np.where(up, rate * s, np.where(down, rate * (1 - s), peak))
    return value, speed, rate * (up.astype(float) - down.astype(float))


def joint_move(
    start: FloatArray, end: FloatArray, timestep_s: float, duration_s: float | None = None
) -> JointTrajectory:
    """Straight minimum-jerk motion in joint space."""
    change = end - start
    if duration_s is None:
        # Peaks of the minimum-jerk profile: 15/8 in speed, 10/sqrt(3) in acceleration.
        by_speed = 1.875 * np.abs(change) / (SPEED_SHARE * VELOCITY_LIMITS)
        by_acceleration = np.sqrt(
            10 / 3**0.5 * np.abs(change) / (SPEED_SHARE * ACCELERATION_LIMITS)
        )
        needed = max(0.2, float(by_speed.max()), float(by_acceleration.max()))
        duration_s = float(np.ceil(needed / timestep_s)) * timestep_s
    steps = max(1, round(duration_s / timestep_s))
    duration = steps * timestep_s
    value, speed, rate = profile("minimum_jerk", np.arange(1, steps + 1) / steps)
    return JointTrajectory(
        start + np.outer(value, change),
        np.outer(speed, change) / duration,
        np.outer(rate, change) / duration**2,
    )


def cartesian_move(
    kinematics: PandaKinematics,
    start: FloatArray,
    translation_m: FloatArray,
    rotation_vector_rad: FloatArray,
    duration_s: float,
    timestep_s: float,
    speed: SpeedProfile = "minimum_jerk",
) -> JointTrajectory:
    """Move the gripper on a straight line while turning it about a fixed world axis."""
    origin = kinematics.forward(start)

    def pose_at(fraction: float) -> Pose:
        turn = rotation_matrix(fraction * rotation_vector_rad)
        return Pose(origin.position_m + fraction * translation_m, turn @ origin.rotation)

    return _follow(kinematics, start, pose_at, duration_s, timestep_s, speed)


def _follow(
    kinematics: PandaKinematics,
    start: FloatArray,
    pose_at: Callable[[float], Pose],
    duration_s: float,
    timestep_s: float,
    speed: SpeedProfile,
) -> JointTrajectory:
    steps = max(1, round(duration_s / timestep_s))
    duration = steps * timestep_s
    knots = max(5, round(duration / KNOT_SPACING_S) + 1)
    times = np.linspace(0.0, duration, knots)
    fractions, _, _ = profile(speed, times / duration)
    joints = np.empty((knots, start.size))
    joints[0] = start
    for index in range(1, knots):
        joints[index] = kinematics.inverse(
            pose_at(float(fractions[index])), joints[index - 1], settle_posture=False
        )
    return _spline(times, joints, np.arange(1, steps + 1) * timestep_s)


def _spline(knots: FloatArray, values: FloatArray, times: FloatArray) -> JointTrajectory:
    """Cubic spline on uniform knots with zero velocity at both ends."""
    count, h = knots.size, float(knots[1] - knots[0])
    matrix = np.zeros((count, count))
    right = np.zeros_like(values)
    matrix[0, 0] = matrix[-1, -1] = 1.0
    inner = np.arange(1, count - 1)
    matrix[inner, inner - 1] = matrix[inner, inner + 1] = 1.0
    matrix[inner, inner] = 4.0
    right[1:-1] = 3 / h * (values[2:] - values[:-2])
    slopes = np.linalg.solve(matrix, right)
    index = np.clip(((times - knots[0]) / h).astype(int), 0, count - 2)
    u = ((times - knots[index]) / h)[:, None]
    y0, y1, m0, m1 = values[index], values[index + 1], h * slopes[index], h * slopes[index + 1]
    a, b = 2 * (y0 - y1) + m0 + m1, 3 * (y1 - y0) - 2 * m0 - m1
    return JointTrajectory(
        ((a * u + b) * u + m0) * u + y0,
        ((3 * a * u + 2 * b) * u + m0) / h,
        (6 * a * u + 2 * b) / h**2,
    )


def stop_from(
    position: FloatArray, velocity: FloatArray, timestep_s: float, duration_s: float = 0.25
) -> JointTrajectory:
    """Bring a moving reference to rest at constant deceleration."""
    steps = round(duration_s / timestep_s)
    t = (np.arange(1, steps + 1) * timestep_s)[:, None]
    return JointTrajectory(
        position + velocity * (t - t**2 / (2 * duration_s)),
        velocity * (1 - t / duration_s),
        np.tile(-velocity / duration_s, (steps, 1)),
    )


def check_limits(trajectory: JointTrajectory, kinematics: PandaKinematics) -> None:
    """Raise ``LimitError`` if any sample violates a position, speed or acceleration limit."""
    slack = LIMIT_MARGIN_RAD / 2
    outside = (trajectory.position < kinematics.lower + slack) | (
        trajectory.position > kinematics.upper - slack
    )
    checks = (
        ("position", outside),
        ("velocity", np.abs(trajectory.velocity) > VELOCITY_LIMITS),
        ("acceleration", np.abs(trajectory.acceleration) > ACCELERATION_LIMITS),
    )
    for name, violated in checks:
        if violated.any():
            joint = int(np.flatnonzero(violated.any(axis=0))[0]) + 1
            raise LimitError(f"joint{joint} would exceed its {name} limit")
