"""C1: conventional closed-loop grip-force control."""

from __future__ import annotations

from enum import Enum

from tactile_intelligence.config import ControllerConfig
from tactile_intelligence.controllers.fixed import OPENING_EFFORT_N
from tactile_intelligence.interfaces import GripMode, GripRequest, Observation


class _State(Enum):
    IDLE = 0
    APPROACH = 1
    REGULATE = 2


class ForceController:
    """PI regulation of the mean fingertip normal force with feedforward.

    The fingers approach with low effort until both load cells report contact.
    The setpoint then rises from the measured force to the target at a limited rate
    and tapers exponentially into it. Losing contact on either finger restarts the
    approach.

    The taper matters. During a ramp the integrator absorbs the drive's viscous lag,
    and an abrupt stop releases it as 10-40 % overshoot. Holding the integrator
    during the ramp instead left the drive's gain error uncorrected. The integrator
    stops while the effort is saturated in the direction of the error (anti-windup).
    """

    def __init__(self, config: ControllerConfig, max_effort_n: float) -> None:
        self._config = config
        self._max_effort_n = max_effort_n
        self.reset()

    def reset(self) -> None:
        self._state = _State.IDLE
        self._setpoint_n = 0.0
        self._integral_n = 0.0

    def update(self, observation: Observation, request: GripRequest) -> float:
        if request.mode is GripMode.OPEN:
            self.reset()
            return -OPENING_EFFORT_N
        weakest = min(observation.left.normal_n, observation.right.normal_n)
        if weakest < self._config.contact_threshold_n:
            self._state = _State.APPROACH
            self._integral_n = 0.0
            return min(self._config.approach_effort_n, request.target_force_n)
        measured = observation.mean_normal_n
        if self._state is not _State.REGULATE:
            self._state = _State.REGULATE
            self._setpoint_n = min(measured, request.target_force_n)
        return self._regulate(measured, request.target_force_n)

    def _regulate(self, measured_n: float, target_n: float) -> float:
        config = self._config
        step = config.force_rate_n_s * config.period_s
        change = target_n - self._setpoint_n
        tapered = change * min(1.0, config.period_s / config.setpoint_taper_s)
        self._setpoint_n += min(step, max(-step, tapered))

        error = self._setpoint_n - measured_n
        integral = self._integral_n + config.ki_per_s * config.period_s * error
        effort = self._setpoint_n + config.kp * error + integral
        limited = min(self._max_effort_n, max(0.0, effort))
        if limited == effort or (effort - limited) * error < 0:
            self._integral_n = integral
        return limited
