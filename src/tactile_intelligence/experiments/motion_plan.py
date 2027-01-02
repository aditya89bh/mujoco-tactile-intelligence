"""Planned motion of the gripper on the moving bench.

A plan is the vertical lift off the support plus pulses of acceleration on three axes. All
derivatives come from one integration, so position, velocity and acceleration agree. Every
commanded motion ends at rest.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

from tactile_intelligence.config import SequenceConfig
from tactile_intelligence.interfaces import FloatArray, MotionPreview

Axis = Literal["side", "lift", "turn"]
AXES: tuple[Axis, ...] = ("side", "lift", "turn")
STEP_S = 0.001
PREVIEW_STEP_S = 0.01
PREVIEW_ROWS = 61  # 0.6 s


@dataclass(frozen=True)
class Pulse:
    """Acceleration that rises and falls smoothly within ``ramp_s`` and is constant between."""

    axis: Axis
    start_s: float  # since the lift began
    duration_s: float  # both ramps included
    size: float  # m/s^2 or rad/s^2
    ramp_s: float = 0.02

    def __post_init__(self) -> None:
        if not 0 < self.ramp_s <= self.duration_s / 2 + 1e-12 or self.start_s < 0:
            raise ValueError("a pulse needs start_s >= 0 and 0 < ramp_s <= duration_s / 2")

    @property
    def change(self) -> float:
        """Change of speed."""
        return self.size * (self.duration_s - self.ramp_s)

    def at(self, time_s: FloatArray) -> FloatArray:
        since = time_s - self.start_s
        edge = np.clip(np.minimum(since, self.duration_s - since) / self.ramp_s, 0, 1)
        return np.asarray(self.size * 0.5 * (1 - np.cos(np.pi * edge)))


def move(
    axis: Axis, start_s: float, speed: float, speeding: float, braking: float, cruise_s: float,
    ramp_s: float = 0.02,
) -> tuple[Pulse, Pulse]:  # fmt: skip
    """From rest to ``speed`` at ``speeding``, cruise, back to rest at ``braking``."""
    size = abs(speed)
    sign = 1 if speed > 0 else -1
    first = Pulse(axis, start_s, max(size / speeding + ramp_s, 2 * ramp_s), 0.0, ramp_s)
    last_from = start_s + first.duration_s + cruise_s
    last = Pulse(axis, last_from, max(size / braking + ramp_s, 2 * ramp_s), 0.0, ramp_s)
    return tuple(  # type: ignore[return-value]
        Pulse(p.axis, p.start_s, p.duration_s, way * sign * size / (p.duration_s - ramp_s), ramp_s)
        for p, way in ((first, 1), (last, -1))
    )


class MotionPlan:
    """Arrays over the time since the lift began, one row per ``STEP_S``, (side, lift, turn)."""

    def __init__(
        self, sequence: SequenceConfig, pulses: tuple[Pulse, ...], wrist_m: float
    ) -> None:
        self.pulses = pulses
        self.duration_s = sequence.lift_s + sequence.hold_s
        # Longer than the episode, so that a preview never runs out of rows.
        extra = PREVIEW_ROWS * PREVIEW_STEP_S + 0.5
        time = np.arange(round((self.duration_s + extra) / STEP_S) + 1) * STEP_S
        s = np.clip(time / sequence.lift_s, 0, 1)
        acceleration = np.zeros((len(time), 3))
        acceleration[:, 1] = (
            sequence.lift_height_m / sequence.lift_s**2 * (60 * s - 180 * s**2 + 120 * s**3)
        )
        for pulse in pulses:
            if pulse.start_s + pulse.duration_s > self.duration_s + 1e-9:
                raise ValueError("a planned motion must end within the episode")
            acceleration[:, AXES.index(pulse.axis)] += pulse.at(time)
        for axis in range(3):
            change = sum(p.change for p in pulses if AXES.index(p.axis) == axis)
            if abs(change) > 1e-6:
                raise ValueError(f"the planned motion along {AXES[axis]} does not end at rest")
        self.time_s = time
        self.acceleration = acceleration
        self.velocity = _integral(acceleration)
        self.position = _integral(self.velocity)
        angle, rate, twist = self.position[:, 2], self.velocity[:, 2], acceleration[:, 2]
        sine, cosine = np.sin(angle), np.cos(angle)
        # The pads hang ``wrist_m`` below the axis of the turn.
        self.pads = np.column_stack([self.position[:, 0], self.position[:, 1]]) + wrist_m * (
            np.column_stack([sine, 1 - cosine])
        )
        pads = acceleration[:, :2] + wrist_m * np.column_stack(
            [cosine * twist - sine * rate**2, sine * twist + cosine * rate**2]
        )
        self._rows = np.column_stack([pads, angle, rate, twist])

    def command(self, since_lift_s: float) -> tuple[float, float, float]:
        """Servo targets (side, lift, turn)."""
        side, lift, turn = self.position[self._index(since_lift_s)].tolist()
        return side, lift, turn

    def preview(self, since_lift_s: float) -> MotionPreview:
        stride = round(PREVIEW_STEP_S / STEP_S)
        first = self._index(since_lift_s)
        rows = self._rows[first : first + PREVIEW_ROWS * stride : stride]
        return MotionPreview(PREVIEW_STEP_S, rows)

    def _index(self, since_lift_s: float) -> int:
        last = round((self.duration_s + 0.5) / STEP_S)
        return min(max(round(since_lift_s / STEP_S), 0), last)


def _integral(values: FloatArray) -> FloatArray:
    middle = 0.5 * (values[1:] + values[:-1]) * STEP_S
    return np.concatenate([np.zeros((1, values.shape[1])), np.cumsum(middle, axis=0)])
