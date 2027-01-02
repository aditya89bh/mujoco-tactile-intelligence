"""Grip controllers that change the set-point of C1. They differ in nothing else.

Every one ends in the same ``ForceController``: same gains, rate limit, taper and effort
limit. ``setpoint_n`` is what the outer law asks for, never above the ceiling.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

from tactile_intelligence.config import ControllerConfig
from tactile_intelligence.controllers.force import ForceController
from tactile_intelligence.controllers.load import (
    SMOOTHING_SAMPLES,
    GraspLoad,
    LoadEstimator,
    SignalChoice,
)
from tactile_intelligence.detection.detectors import DetectorDesign, SlipDetector
from tactile_intelligence.detection.filters import SavitzkyGolay
from tactile_intelligence.interfaces import GripMode, GripRequest, Observation

CEILING_N = 40.0
# Without a usable sensor the grip is kept; after this long it is raised once.
BLIND_S = 0.1
BLIND_RISE = 1.5
_LEAD_SAMPLES = 10


@dataclass(frozen=True)
class LoadLaw:
    """Continuous regulation of the friction utilisation. Shared by every C3."""

    base_n: float = 10.0  # grip at the lift
    floor_n: float = 10.0  # the set-point never falls below this afterwards
    release_s: float = 0.5
    lead_s: float = 0.0

    def __post_init__(self) -> None:
        if not 0 < self.floor_n <= self.base_n or self.release_s <= 0 or self.lead_s < 0:
            raise ValueError("need 0 < floor_n <= base_n, release_s > 0 and lead_s >= 0")


@dataclass(frozen=True)
class StepLaw:
    """What one alarm adds, as a share of the base force, and how it fades."""

    share: float = 0.25
    decay_s: float = math.inf
    repeat_s: float = 0.1

    def __post_init__(self) -> None:
        if self.share <= 0 or self.decay_s <= 0 or self.repeat_s <= 0:
            raise ValueError("step share, decay and repetition must be positive")


class SetpointController:
    """C1 below a set-point that subclasses move while the object is carried."""

    def __init__(
        self, config: ControllerConfig, max_effort_n: float, base_n: float, ceiling_n: float
    ) -> None:
        if not 0 < base_n <= ceiling_n:
            raise ValueError("the base force must lie between 0 and the ceiling")
        self._inner = ForceController(config, max_effort_n)
        self._period_s = config.period_s
        self._rate_n_s = config.force_rate_n_s
        self._base_n = base_n
        self._ceiling_n = ceiling_n
        self._floor_n = base_n
        self.reset()

    def reset(self) -> None:
        self._inner.reset()
        self.setpoint_n = self._base_n
        self._carried = 0

    def update(self, observation: Observation, request: GripRequest) -> float:
        if request.mode is GripMode.GRIP and request.carrying:
            wanted = self._carry(observation, self._carried * self._period_s)
            self._carried += 1
            # One rate limit for every law, on top of that of the inner loop.
            step = self._rate_n_s * self._period_s
            wanted = min(max(wanted, self.setpoint_n - step), self.setpoint_n + step)
            self.setpoint_n = min(self._ceiling_n, max(self._floor_n, wanted))
        else:
            self._prepare(observation, unloaded=request.mode is GripMode.OPEN)
        return self._inner.update(observation, GripRequest(request.mode, self.setpoint_n))

    def _prepare(self, observation: Observation, *, unloaded: bool) -> None:
        """Before the lift."""

    def _carry(self, observation: Observation, since_lift_s: float) -> float:
        """The set-point wanted now."""
        return self._base_n


class ScheduledForceController(SetpointController):
    """Follows a set-point given as a function of the time since the lift.

    The function comes from outside. That makes this the oracle, whose schedule is
    privileged, and a plain C1 when the function is constant.
    """

    def __init__(
        self,
        config: ControllerConfig,
        max_effort_n: float,
        base_n: float,
        schedule: Callable[[float], float],
        ceiling_n: float = CEILING_N,
        floor_n: float | None = None,
    ) -> None:
        self._schedule = schedule
        super().__init__(config, max_effort_n, base_n, ceiling_n)
        if floor_n is not None:
            self._floor_n = floor_n

    def _carry(self, observation: Observation, since_lift_s: float) -> float:
        return self._schedule(since_lift_s)


class LoadController(SetpointController):
    """C3: keeps the estimated friction utilisation at a target.

    ``wanted = u N / target``. It rises at once and falls slowly, because too little grip
    loses the object and too much only costs force. There is no integrator to wind up.
    """

    def __init__(
        self,
        config: ControllerConfig,
        max_effort_n: float,
        target: float,
        law: LoadLaw,
        choice: SignalChoice,
        ceiling_n: float = CEILING_N,
        smoothing_samples: float = SMOOTHING_SAMPLES,
    ) -> None:
        if not target > 0:
            raise ValueError("the target utilisation must be positive")
        self._target = target
        self._law = law
        self._estimator = LoadEstimator(choice, smoothing_samples)
        super().__init__(config, max_effort_n, law.base_n, ceiling_n)
        self._floor_n = law.floor_n

    def reset(self) -> None:
        super().reset()
        self._estimator.reset()
        self._slope = SavitzkyGolay(_LEAD_SAMPLES, 1, 1)
        self._blind_s = 0.0
        self._raised = False
        self.load: GraspLoad | None = None
        self.wanted_n = self._base_n  # before the slow release; limited to the ceiling

    def _prepare(self, observation: Observation, *, unloaded: bool) -> None:
        if observation.tactile is not None:
            self._estimator.observe(observation.tactile, unloaded=unloaded)

    def _carry(self, observation: Observation, since_lift_s: float) -> float:
        frames = observation.tactile
        self.load = None if frames is None else self._estimator.update(frames)
        if self.load is None:
            self._blind_s += self._period_s
            if self._blind_s >= BLIND_S and not self._raised:
                self._raised = True
                self._blind_n = min(self._ceiling_n, BLIND_RISE * self.setpoint_n)
            return self._blind_n if self._raised else self.setpoint_n
        self._blind_s, self._raised = 0.0, False
        wanted = self.load.needed_n / self._target
        if self._law.lead_s > 0:
            slope = float(self._slope.update(wanted)) / self._period_s  # type: ignore[arg-type]
            wanted += self._law.lead_s * max(slope, 0.0)
        # Beyond the ceiling the demand must not count, or the release would start late.
        self.wanted_n = wanted = min(self._combine(wanted, since_lift_s), self._ceiling_n)
        if wanted >= self.setpoint_n:
            return wanted
        share = 1 - math.exp(-self._period_s / self._law.release_s)
        return self.setpoint_n + share * (wanted - self.setpoint_n)

    def _combine(self, reactive_n: float, since_lift_s: float) -> float:
        """Lets subclasses add what they know to the force that the sensed load calls for."""
        return reactive_n


class StepController(SetpointController):
    """Base force plus steps that fade. Subclasses say when a step comes."""

    def __init__(
        self,
        config: ControllerConfig,
        max_effort_n: float,
        base_n: float,
        law: StepLaw,
        ceiling_n: float = CEILING_N,
    ) -> None:
        self._law = law
        super().__init__(config, max_effort_n, base_n, ceiling_n)

    def reset(self) -> None:
        super().reset()
        self._extra_n = 0.0
        # When (s since the lift) and by how much. A yoked controller repeats them.
        self.steps: list[tuple[float, float]] = []

    def _carry(self, observation: Observation, since_lift_s: float) -> float:
        self._extra_n *= math.exp(-self._period_s / self._law.decay_s)
        added = self._step(observation, since_lift_s)
        if added > 0:
            self._extra_n += added
            self.steps.append((since_lift_s, added))
        return self._base_n + self._extra_n

    def _step(self, observation: Observation, since_lift_s: float) -> float:
        raise NotImplementedError


class EventController(StepController):
    """C2: every alarm of a frozen slip detector adds a step."""

    def __init__(
        self,
        config: ControllerConfig,
        max_effort_n: float,
        base_n: float,
        law: StepLaw,
        design: DetectorDesign,
        ceiling_n: float = CEILING_N,
    ) -> None:
        self._design = design
        super().__init__(config, max_effort_n, base_n, law, ceiling_n)

    def reset(self) -> None:
        super().reset()
        self._detector = SlipDetector(self._design, self._period_s)
        self._prepared = False
        self._last_step_s = -math.inf

    def _prepare(self, observation: Observation, *, unloaded: bool) -> None:
        if _usable(observation):
            self._detector.update(observation, unloaded=unloaded)
            self._prepared = True

    def _step(self, observation: Observation, since_lift_s: float) -> float:
        # A detector cannot judge a frame with missing numbers. It then stays silent.
        if not (self._prepared and _usable(observation)):
            return 0.0
        found = self._detector.update(observation, carrying=True)
        if found is None or not found.alarm:
            return 0.0
        waited = since_lift_s - self._last_step_s >= self._law.repeat_s - 1e-9
        if not (found.started or waited):
            return 0.0
        self._last_step_s = since_lift_s
        return self._law.share * self._base_n


class YokedController(StepController):
    """The steps of another episode at their original times, whatever happens here."""

    def __init__(
        self,
        config: ControllerConfig,
        max_effort_n: float,
        base_n: float,
        law: StepLaw,
        schedule: tuple[tuple[float, float], ...],
        ceiling_n: float = CEILING_N,
    ) -> None:
        self._schedule = schedule
        super().__init__(config, max_effort_n, base_n, law, ceiling_n)

    def reset(self) -> None:
        super().reset()
        self._waiting = sorted(self._schedule)

    def _step(self, observation: Observation, since_lift_s: float) -> float:
        added = 0.0
        while self._waiting and self._waiting[0][0] <= since_lift_s + 1e-9:
            added += self._waiting.pop(0)[1]
        return added


def _usable(observation: Observation) -> bool:
    frames = observation.tactile
    return frames is not None and all(
        math.isfinite(float(f.normal_n.sum()) + float(f.shear_n.sum())) and f.valid.any()
        for f in frames
    )
