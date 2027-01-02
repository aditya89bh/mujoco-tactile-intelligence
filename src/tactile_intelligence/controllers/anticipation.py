"""Grip controllers that know the robot's own planned motion: C4, C5 and C6.

The robot's planner knows how it will accelerate; the fingertips, while the object is lifted,
tell how heavy it is and how far off centre it hangs. From both follows the load that the
motion will cause. Nothing else enters: no friction beyond the assumed lower bound, no true
mass, no load from outside. Equations: docs/phase_05b_experimental_protocol.md.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np

from tactile_intelligence.config import ControllerConfig
from tactile_intelligence.controllers.adaptive import CEILING_N, LoadController, LoadLaw
from tactile_intelligence.controllers.load import AGGREGATE, SMOOTHING_SAMPLES, GraspLoad
from tactile_intelligence.detection.features import LOWEST_FRICTION, PATCH_RADIUS_AT_1N
from tactile_intelligence.interfaces import (
    FloatArray,
    GripRequest,
    MotionPreview,
    Observation,
)

_G = 9.81


@dataclass(frozen=True)
class ObjectEstimate:
    """What the robot believes about the object. Offsets from the pads, in gripper axes."""

    mass_kg: float = 0.0
    offset_y_m: float = 0.0
    offset_z_m: float = 0.0


@dataclass(frozen=True)
class AnticipationLaw:
    """Fixed before the comparison. The last four are the margin of C6 and zero elsewhere."""

    # Time that the force loop needs to follow a change of its set-point.
    lead_s: float = 0.1
    # The object is identified for this long from the start of the lift, then never again:
    # later the sensed load may contain forces that are not the object's own.
    identify_s: float = 0.6
    average_s: float = 0.05
    # Servo lag, sensor delay and smoothing, 10 ms each: age of what the sensor shows.
    sensed_late_s: float = 0.03
    gyration_m: float = 0.025  # typical of hand-sized objects; mass times this squared
    mass_margin: float = 0.0  # share
    offset_margin_y_m: float = 0.0
    offset_margin_z_m: float = 0.0
    lead_margin_s: float = 0.0

    def __post_init__(self) -> None:
        if min(self.lead_s, self.mass_margin, self.offset_margin_y_m) < 0:
            raise ValueError("lead and margins must not be negative")
        if min(self.identify_s, self.average_s, self.offset_margin_z_m + 1) <= 0:
            raise ValueError("the object must be identified over a positive time")


def specific_force(rows: FloatArray) -> FloatArray:
    """Acceleration of the pads' centre minus gravity, (n, 2), along the gripper's y and z."""
    side, up = rows[:, 0], rows[:, 1] + _G
    sine, cosine = np.sin(rows[:, 2]), np.cos(rows[:, 2])
    return np.column_stack([cosine * side + sine * up, cosine * up - sine * side])


def planned_wrench(
    rows: FloatArray,
    mass_kg: FloatArray,
    offset_y_m: FloatArray,
    offset_z_m: FloatArray,
    gyration_m: float,
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Force y, force z and moment that the pads must supply, each (objects, rows).

    Newton and Euler for a rigid object that moves with the gripper. ``rows`` are those of a
    ``MotionPreview``; the other arrays have one entry per assumed object.
    """
    felt = specific_force(rows)
    square, twist = rows[:, 3] ** 2, rows[:, 4]
    m, y, z = (v[:, None] for v in (mass_kg, offset_y_m, offset_z_m))
    force_y = m * (felt[:, 0] - twist * z - square * y)
    force_z = m * (felt[:, 1] + twist * y - square * z)
    return force_y, force_z, m * gyration_m**2 * twist + y * force_z - z * force_y


class ObjectIdentifier:
    """Mass and sideways offset from the load that a known motion causes, by least squares.

    A lift without turning or sideways acceleration does not reveal the height of the centre
    of mass: that offset stays unknown and is taken as zero.
    """

    def __init__(self, period_s: float, average_s: float, sensed_late_s: float) -> None:
        self._gain = min(1.0, period_s / average_s)
        self._late = round(sensed_late_s / period_s) + 1
        self.reset()

    def reset(self) -> None:
        self._motion: deque[FloatArray] = deque(maxlen=self._late)
        self._sums: FloatArray | None = None

    def update(self, motion_now: FloatArray, load: GraspLoad) -> ObjectEstimate:
        """``motion_now`` is the first row of the preview."""
        self._motion.append(specific_force(motion_now[None])[0])
        y, z = self._motion[0].tolist()  # the motion that the sensor shows now
        force_y, force_z, moment = load.wrench
        new = np.array([y * y + z * z, y * force_y + z * force_z, z * z, z * moment])
        self._sums = new if self._sums is None else self._sums + self._gain * (new - self._sums)
        square, work, vertical, turning = self._sums.tolist()
        mass = max(work / square, 0.0) if square > 0 else 0.0
        return ObjectEstimate(mass, turning / (mass * vertical) if mass > 0.02 else 0.0)


class AnticipatingController(LoadController):
    """C4, or C5 and C6 with ``reactive``.

    The set-point is raised so early that the loop, with its rate limit and lag, has the force
    when the planned motion needs it. ``reactive`` adds the law of C3: the larger of both
    counts, so this never holds less tightly than C3 would after the same history.
    """

    def __init__(
        self,
        config: ControllerConfig,
        max_effort_n: float,
        target: float,
        law: LoadLaw,
        anticipation: AnticipationLaw,
        *,
        reactive: bool,
        known: ObjectEstimate | None = None,
        ceiling_n: float = CEILING_N,
        smoothing_samples: float = SMOOTHING_SAMPLES,
    ) -> None:
        """``known`` replaces the identification by prior knowledge of the object."""
        self._plan_law = anticipation
        self._reactive = reactive
        self._known = known
        self._identifier = ObjectIdentifier(
            config.period_s, anticipation.average_s, anticipation.sensed_late_s
        )
        super().__init__(
            config, max_effort_n, target, law, AGGREGATE, ceiling_n, smoothing_samples
        )

    def reset(self) -> None:
        super().reset()
        self._identifier.reset()
        self.estimate = self._known or ObjectEstimate()
        self._preview: MotionPreview | None = None
        self.planned_n = 0.0  # what the planned motion alone calls for

    def update(self, observation: Observation, request: GripRequest) -> float:
        self._preview = request.preview
        return super().update(observation, request)

    def _carry(self, observation: Observation, since_lift_s: float) -> float:
        setpoint = super()._carry(observation, since_lift_s)
        if self.load is None:  # blind, but the plan and the estimate remain
            self.planned_n = self._planned()
            return max(setpoint, self.planned_n)
        return setpoint

    def _combine(self, reactive_n: float, since_lift_s: float) -> float:
        assert self.load is not None
        if (
            self._known is None
            and self._preview is not None
            and since_lift_s < self._plan_law.identify_s
        ):
            self.estimate = self._identifier.update(self._preview.rows[0], self.load)
        self.planned_n = self._planned()
        return max(reactive_n, self.planned_n) if self._reactive else self.planned_n

    def _planned(self) -> float:
        """Set-point needed now so that no coming moment of the plan finds too little grip."""
        if self._preview is None:
            return 0.0
        law, believed, rows = self._plan_law, self.estimate, self._preview.rows
        mass, offset_y, offset_z = (
            np.array([v]) for v in (believed.mass_kg, believed.offset_y_m, believed.offset_z_m)
        )
        if law.mass_margin or law.offset_margin_y_m or law.offset_margin_z_m:
            # The worst of the corners. More mass is always worse than less.
            mass = np.full(4, believed.mass_kg * (1 + law.mass_margin))
            offset_y = believed.offset_y_m + law.offset_margin_y_m * np.array([1, 1, -1, -1])
            offset_z = believed.offset_z_m + law.offset_margin_z_m * np.array([1, -1, 1, -1])
        y, z, moment = planned_wrench(rows, mass, offset_y, offset_z, law.gyration_m)
        # As the reactive signal: two fingers, elliptic limit surface, patch at this grip.
        lever = 8 / 15 * PATCH_RADIUS_AT_1N * max(self.setpoint_n, 0.1) ** 0.25
        demand = 0.5 * np.sqrt(y**2 + z**2 + (moment / lever) ** 2).max(axis=0)
        wanted = np.minimum(demand / (LOWEST_FRICTION * self._target), self._ceiling_n)
        ahead = np.arange(len(rows)) * self._preview.step_s
        left = np.maximum(ahead - law.lead_s - law.lead_margin_s, 0.0)
        return float((wanted - self._rate_n_s * left).max())
