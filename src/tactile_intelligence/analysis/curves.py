"""Force-success curves and paired comparisons between them.

A curve joins (exposure, success) of one controller at several settings by straight lines.
Nothing is extrapolated. Uncertainty comes from resampling scenarios: every controller and
setting keeps the same scenarios within a sample, and the curves are drawn anew in each.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from statistics import NormalDist

import numpy as np

from tactile_intelligence.interfaces import FloatArray

RESAMPLES = 10_000


@dataclass(frozen=True)
class Runs:
    """One controller. Both arrays are (settings, scenarios), scenarios in a common order."""

    exposure_n: FloatArray
    success: FloatArray

    def __post_init__(self) -> None:
        if self.exposure_n.shape != self.success.shape or self.exposure_n.ndim != 2:
            raise ValueError("exposure and success must both be (settings, scenarios)")


def resamples(scenarios: int, count: int = RESAMPLES, seed: int = 0) -> FloatArray:
    """How often each scenario occurs in each bootstrap sample: (count, scenarios)."""
    rng = np.random.default_rng(seed)
    return np.asarray(
        rng.multinomial(scenarios, np.full(scenarios, 1 / scenarios), size=count), np.float64
    )


def curve(runs: Runs, weights: FloatArray | None = None) -> tuple[FloatArray, FloatArray]:
    """Mean exposure and success of every setting, (samples, settings), by rising exposure."""
    w = np.ones((1, runs.success.shape[1])) if weights is None else weights
    total = w.sum(axis=1, keepdims=True)
    exposure, success = w @ runs.exposure_n.T / total, w @ runs.success.T / total
    order = np.argsort(exposure, axis=1, kind="stable")
    return np.take_along_axis(exposure, order, 1), np.take_along_axis(success, order, 1)


def interpolate(x: FloatArray, y: FloatArray, at: FloatArray | float) -> FloatArray:
    """Row by row, y at ``at``; NaN outside the range of x. x must rise along each row."""
    at = np.broadcast_to(np.asarray(at, dtype=np.float64), x.shape[:1])
    right = np.clip((x < at[:, None]).sum(axis=1), 1, x.shape[1] - 1)
    rows = np.arange(len(x))
    x0, x1, y0, y1 = x[rows, right - 1], x[rows, right], y[rows, right - 1], y[rows, right]
    share = np.divide(at - x0, x1 - x0, out=np.zeros_like(x0), where=x1 > x0)
    inside = (at >= x[:, 0] - 1e-9) & (at <= x[:, -1] + 1e-9)
    return np.where(inside, y0 + share * (y1 - y0), np.nan)


def success_at(runs: Runs, exposure_n: float, weights: FloatArray | None = None) -> FloatArray:
    return interpolate(*curve(runs, weights), exposure_n)


def exposure_for(runs: Runs, success: float, weights: FloatArray | None = None) -> FloatArray:
    """Smallest exposure at which the curve reaches a success rate; NaN if it never does.

    A curve that already starts above it has no answer either: that would be extrapolation.
    """
    x, y = curve(runs, weights)
    reached = y >= success - 1e-12
    first = reached.argmax(axis=1)
    rows = np.arange(len(x))
    before = np.maximum(first - 1, 0)
    y0, y1 = y[rows, before], y[rows, first]
    share = np.divide(success - y0, y1 - y0, out=np.zeros_like(y0), where=y1 > y0)
    found = x[rows, before] + share * (x[rows, first] - x[rows, before])
    valid = reached.any(axis=1) & ((first > 0) | (np.abs(y[:, 0] - success) < 1e-9))
    return np.where(valid, found, np.nan)


@dataclass(frozen=True)
class Difference:
    """``p`` is two-sided. NaN throughout if a curve does not reach the exposure."""

    first: float
    second: float
    value: float
    low: float
    high: float
    p: float
    covered: float  # share of samples in which both curves reach the exposure

    def equivalent(self, margin: float) -> bool:
        """The whole interval lies within the margin fixed beforehand."""
        return bool(self.low > -margin and self.high < margin)


def _summary(first: float, second: float, samples: FloatArray) -> Difference:
    known = samples[np.isfinite(samples)]
    covered = known.size / samples.size
    # Leaving out many samples would bias the interval.
    if not np.isfinite(first - second) or covered < 0.95:
        none = float("nan")
        return Difference(first, second, first - second, none, none, none, covered)
    low, high = np.quantile(known, [0.025, 0.975])
    n = known.size
    tail = min((known <= 0).sum(), (known >= 0).sum())
    p = min(1.0, 2 * (tail + 1) / (n + 1))
    return Difference(first, second, first - second, float(low), float(high), float(p), covered)


def compare_success(a: Runs, b: Runs, exposure_n: float, weights: FloatArray) -> Difference:
    """Success of a minus that of b at equal exposure."""
    one, other = (float(success_at(r, exposure_n)[0]) for r in (a, b))
    return _summary(
        one, other, success_at(a, exposure_n, weights) - success_at(b, exposure_n, weights)
    )


def compare_exposure(a: Runs, b: Runs, success: float, weights: FloatArray) -> Difference:
    """Exposure of a minus that of b at equal reliability."""
    one, other = (float(exposure_for(r, success)[0]) for r in (a, b))
    return _summary(
        one, other, exposure_for(a, success, weights) - exposure_for(b, success, weights)
    )


def power(samples: FloatArray, effect: float, share: float, alpha: float) -> dict[str, float]:
    """Chance to demonstrate ``effect``, from bootstrap samples of a paired difference.

    ``share`` is the size of the present set over that of the planned one. The bootstrap
    already contains the disagreement of the pairs and the interpolation of both curves.
    """
    known = samples[np.isfinite(samples)]
    error = float(known.std()) * math.sqrt(share)
    normal = NormalDist()
    critical = normal.inv_cdf(1 - alpha / 2)
    return {
        "standard_error": error,
        "power": normal.cdf(effect / error - critical) if error > 0 else 1.0,
        # Effect found with 80 % probability.
        "detectable": (critical + normal.inv_cdf(0.8)) * error,
    }


def advantage(runs: Runs, reference: Runs) -> float:
    """Mean success above the reference curve at the exposures ``runs`` was measured at.

    Settings outside the reference's range count with its nearest end.
    """
    x, y = curve(reference)
    exposure, success = runs.exposure_n.mean(axis=1), runs.success.mean(axis=1)
    return float(np.mean(success - np.interp(exposure, x[0], y[0])))


def intervals(runs: Runs, weights: FloatArray) -> tuple[FloatArray, FloatArray]:
    """95 % interval of the success of every setting, in the given order of settings."""
    rates = weights @ runs.success.T / weights.sum(axis=1, keepdims=True)
    low, high = np.quantile(rates, [0.025, 0.975], axis=0)
    return low, high
