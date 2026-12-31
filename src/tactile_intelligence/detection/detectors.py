"""Slip detectors: a score per sample, and an alarm with hysteresis.

A score says how close the grasp seems to gross slip. It is not a friction estimate:
no detector here knows the friction coefficient, and D1 in particular only compares the
load ratio with a fixed number.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal, Protocol

import numpy as np

from tactile_intelligence.detection.features import ALL_FEATURES, FEATURES, FeatureExtractor
from tactile_intelligence.detection.filters import FILTERS
from tactile_intelligence.interfaces import FloatArray, Observation

CONFIRM_SAMPLES = 2
RELEASE_SHARE = 0.9
MERGE_S = 0.05


def column(features: FloatArray, name: str) -> FloatArray:
    return np.asarray(features[..., ALL_FEATURES.index(name)])


class Scorer(Protocol):
    """Maps features (..., features) to non-negative scores (...)."""

    def score(self, features: FloatArray) -> FloatArray: ...


@dataclass(frozen=True)
class ForceRatio:
    """D1: total shear over total normal force."""

    def score(self, features: FloatArray) -> FloatArray:
        return column(features, "ratio")


@dataclass(frozen=True)
class RatioRate:
    """D2: how fast that ratio rises, per second."""

    def score(self, features: FloatArray) -> FloatArray:
        return np.maximum(column(features, "ratio_rate"), 0.0)


@dataclass(frozen=True)
class ShearDistribution:
    """D3: how close the shear distribution is to that of gross slip.

    D4 when ``lead_s`` is positive: the same, extrapolated with its present rate.
    """

    index: Literal["limit_use", "uniformity", "progress"] = "limit_use"
    lead_s: float = 0.0

    def score(self, features: FloatArray) -> FloatArray:
        now = column(features, self.index)
        if self.lead_s == 0:
            return now
        return np.maximum(now + self.lead_s * column(features, f"{self.index}_rate"), 0.0)


@dataclass(frozen=True)
class Index:
    """R1: one feature as it is. ``mobilised`` is the estimated share of friction in use."""

    name: str = "mobilised"

    def score(self, features: FloatArray) -> FloatArray:
        return np.maximum(column(features, self.name), 0.0)


@dataclass(frozen=True)
class Logistic:
    """D5: logistic regression on standardised features. The score is a probability."""

    names: tuple[str, ...]
    centre: tuple[float, ...]
    scale: tuple[float, ...]
    weights: tuple[float, ...]
    intercept: float

    def score(self, features: FloatArray) -> FloatArray:
        chosen = features[..., [ALL_FEATURES.index(n) for n in self.names]]
        logit = (chosen - np.array(self.centre)) / np.array(self.scale) @ np.array(self.weights)
        # Clipped where the probability is 0 or 1 to machine precision.
        return np.asarray(1 / (1 + np.exp(-np.clip(logit + self.intercept, -30, 30))))


def fit_logistic(
    features: FloatArray,
    positive: FloatArray,
    names: Sequence[str],
    penalty: float,
    weights: FloatArray | None = None,
) -> Logistic:
    """Newton's method for logistic regression with a ridge penalty on the coefficients.

    ``penalty`` is per unit of total sample weight, so it does not depend on the amount
    of data. The intercept is not penalised.
    """
    if penalty <= 0:
        raise ValueError("the penalty must be positive, or separable data has no solution")
    if not 0 < positive.mean() < 1:
        raise ValueError("training data needs both classes")
    x = features[:, [ALL_FEATURES.index(n) for n in names]]
    w = np.ones(len(x)) if weights is None else weights
    w = w / w.sum()
    centre = w @ x
    scale = np.sqrt(w @ (x - centre) ** 2)
    scale = np.where(scale > 1e-9, scale, 1.0)
    design = np.column_stack([np.ones(len(x)), (x - centre) / scale])
    ridge = np.diag([0.0, *[penalty] * len(names)])
    beta = np.zeros(design.shape[1])
    for _ in range(100):
        p = 1 / (1 + np.exp(-np.clip(design @ beta, -30, 30)))
        gradient = design.T @ (w * (p - positive)) + ridge @ beta
        curvature = (design * (w * np.maximum(p * (1 - p), 1e-10))[:, None]).T @ design + ridge
        step = np.linalg.solve(curvature, gradient)
        # Bounded steps keep the first iterations stable when classes separate well.
        beta = beta - step * min(1.0, 5.0 / max(float(np.abs(step).max()), 1e-12))
        if float(np.abs(step).max()) < 1e-8:
            break
    return Logistic(
        tuple(names),
        tuple(centre.tolist()),
        tuple(scale.tolist()),
        tuple(beta[1:].tolist()),
        float(beta[0]),
    )


def needs_rotational(scorer: Scorer) -> bool:
    """Whether a detector reads features beyond those of Phase 04A."""
    names = scorer.names if isinstance(scorer, Logistic) else ()
    return isinstance(scorer, Index) or any(name not in FEATURES for name in names)


class Alarm:
    """Turns scores into alarms. Works on arrays of independent score streams."""

    def __init__(self, threshold: float | FloatArray, sample_s: float = 0.002) -> None:
        self._threshold = np.asarray(threshold, dtype=np.float64)
        self._merge = round(MERGE_S / sample_s)
        self._above: Any = 0
        self._since_end: Any = np.inf
        self._on: Any = np.False_

    def update(self, score: FloatArray | float) -> tuple[Any, Any]:
        """Returns whether the alarm is on, and whether a new one starts now."""
        high = np.asarray(score) >= self._threshold
        self._above = np.where(high, self._above + 1, 0)
        stays = self._on & (np.asarray(score) >= RELEASE_SHARE * self._threshold)
        rises = ~self._on & (self._above >= CONFIRM_SAMPLES)
        on = stays | rises
        starts = rises & (self._since_end >= self._merge)
        self._since_end = np.where(on, 0, self._since_end + 1)
        self._on = on
        return on, starts


@dataclass(frozen=True)
class DetectorDesign:
    """Everything a deployed detector consists of."""

    scorer: Scorer
    filter_name: str
    threshold: float


@dataclass(frozen=True)
class Detection:
    score: float
    alarm: bool
    started: bool


class SlipDetector:
    """The online detector for one gripper with two taxel arrays.

    Call ``update`` once per control period. The task layer says when nothing is in contact
    yet and when the lift begins; both are known to any gripper controller.
    """

    def __init__(self, design: DetectorDesign, sample_s: float = 0.002) -> None:
        self._design = design
        self._sample_s = sample_s
        self._extractor: FeatureExtractor | None = None
        self._alarm = Alarm(design.threshold, sample_s)
        self._started = False

    def update(
        self, observation: Observation, *, unloaded: bool = False, carrying: bool = False
    ) -> Detection | None:
        """Returns None until the object is carried."""
        frames = observation.tactile
        if frames is None:
            raise ValueError("this detector needs tactile frames")
        values = np.stack([np.column_stack([f.normal_n, f.shear_n]) for f in frames])[None]
        valid = np.stack([f.valid for f in frames])[None]
        if self._extractor is None:
            self._extractor = FeatureExtractor(
                frames[0].positions_m,
                FILTERS[self._design.filter_name],
                self._sample_s,
                rotational=needs_rotational(self._design.scorer),
            )
        if not carrying:
            self._extractor.observe(values, valid, unloaded=unloaded)
            return None
        if not self._started:
            self._extractor.start()
            self._started = True
        score = float(self._design.scorer.score(self._extractor.update(values, valid))[0])
        if not math.isfinite(score):
            raise ValueError("the sensor delivered non-finite values")
        on, starts = self._alarm.update(score)
        return Detection(score, bool(on), bool(starts))
