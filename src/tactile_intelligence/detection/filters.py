"""Causal filters. Each call takes the newest sample and returns the newest output.

A filter keeps its own history and never sees a later sample. Samples may have any shape,
so one object can filter all taxels, or many episodes side by side. The first sample fills
the history, which avoids a start-up transient from zero.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Protocol

import numpy as np
from numpy.typing import NDArray

from tactile_intelligence.interfaces import FloatArray


class Filter(Protocol):
    def update(self, sample: FloatArray) -> FloatArray: ...


class Unfiltered:
    def update(self, sample: FloatArray) -> FloatArray:
        return sample


class _Window:
    """The last ``length`` samples, oldest first."""

    def __init__(self, length: int) -> None:
        if length < 1:
            raise ValueError(f"window needs at least one sample, got {length}")
        self._length = length
        self._ring: FloatArray | None = None
        self._next = 0

    def push(self, sample: FloatArray) -> FloatArray:
        """Store a sample and return the history, unordered."""
        if self._ring is None:
            self._ring = np.repeat(np.asarray(sample, dtype=np.float64)[None], self._length, 0)
        self._ring[self._next] = sample
        self._next = (self._next + 1) % self._length
        return self._ring

    @property
    def age(self) -> NDArray[np.intp]:
        """Age in samples of every row that ``push`` returned; 0 is the newest."""
        return np.asarray((self._next - 1 - np.arange(self._length)) % self._length)


class MovingAverage:
    def __init__(self, samples: int) -> None:
        self._window = _Window(samples)

    def update(self, sample: FloatArray) -> FloatArray:
        mean: FloatArray = self._window.push(sample).mean(axis=0)
        return mean


class Median:
    def __init__(self, samples: int) -> None:
        self._window = _Window(samples)

    def update(self, sample: FloatArray) -> FloatArray:
        return np.asarray(np.median(self._window.push(sample), axis=0))


class Exponential:
    """First-order smoothing with time constant ``samples``, in samples."""

    def __init__(self, samples: float) -> None:
        if samples <= 0:
            raise ValueError("the time constant must be positive")
        self._gain = 1 - math.exp(-1 / samples)
        self._value: FloatArray | None = None

    def update(self, sample: FloatArray) -> FloatArray:
        if self._value is None:
            self._value = np.array(sample, dtype=np.float64)
        self._value = self._value + self._gain * (sample - self._value)
        return self._value


class LowPass:
    """Second-order Butterworth. ``cutoff`` is a share of the sampling rate, below 0.5."""

    def __init__(self, cutoff: float) -> None:
        if not 0 < cutoff < 0.5:
            raise ValueError("the cutoff must lie between 0 and half the sampling rate")
        warped = math.tan(math.pi * cutoff)
        norm = 1 + math.sqrt(2) * warped + warped**2
        self._b = warped**2 / norm * np.array([1.0, 2.0, 1.0])
        self._a = np.array([2 * (warped**2 - 1), 1 - math.sqrt(2) * warped + warped**2]) / norm
        self._x: list[FloatArray] = []
        self._y: list[FloatArray] = []

    def update(self, sample: FloatArray) -> FloatArray:
        sample = np.asarray(sample, dtype=np.float64)
        if not self._x:
            self._x, self._y = [sample, sample], [sample, sample]
        b, a = self._b, self._a
        value: FloatArray = (
            b[0] * sample
            + b[1] * self._x[0]
            + b[2] * self._x[1]
            - a[0] * self._y[0]
            - a[1] * self._y[1]
        )
        self._x, self._y = [sample, self._x[0]], [value, self._y[0]]
        return value


class SavitzkyGolay:
    """Polynomial fitted to the last samples and evaluated at the newest one.

    The usual filter evaluates it at the centre of the window, which needs future samples.
    ``derivative`` 1 returns the slope per sample.
    """

    def __init__(self, samples: int, order: int = 1, derivative: int = 0) -> None:
        if not 0 <= derivative <= order < samples:
            raise ValueError("need 0 <= derivative <= order < samples")
        ages = -np.arange(samples, dtype=np.float64)
        powers = np.vander(ages, order + 1, increasing=True)
        self._weights = np.linalg.pinv(powers)[derivative] * math.factorial(derivative)
        self._window = _Window(samples)

    def update(self, sample: FloatArray) -> FloatArray:
        history = self._window.push(sample)
        return np.asarray(np.tensordot(self._weights[self._window.age], history, axes=1))


class RollingDeviation:
    """Standard deviation of the last samples."""

    def __init__(self, samples: int) -> None:
        self._window = _Window(samples)

    def update(self, sample: FloatArray) -> FloatArray:
        return np.asarray(self._window.push(sample).std(axis=0))


class NoiseFloor:
    """Running mean and deviation of a signal that is known to be zero (no contact)."""

    def __init__(self) -> None:
        self._count = 0
        self._mean: FloatArray | None = None
        self._square: FloatArray | None = None

    def update(self, sample: FloatArray) -> FloatArray:
        """Welford's update. Returns the deviation so far."""
        sample = np.asarray(sample, dtype=np.float64)
        if self._mean is None or self._square is None:
            self._mean, self._square = np.zeros_like(sample), np.zeros_like(sample)
        self._count += 1
        delta = sample - self._mean
        self._mean = self._mean + delta / self._count
        self._square = self._square + delta * (sample - self._mean)
        return np.asarray(np.sqrt(self._square / self._count))


def smooth_over_neighbours(maps: FloatArray, side: int) -> FloatArray:
    """Binomial 3 x 3 mean over the taxel grid, for arrays shaped (..., taxels, channels).

    Edge taxels average over the neighbours they have.
    """
    grid = maps.reshape(*maps.shape[:-2], side, side, maps.shape[-1])
    for axis in (-3, -2):
        weight = np.full(side, 4.0)
        weight[[0, -1]] = 3.0
        moved = np.moveaxis(grid, axis, -1)
        total = 2 * moved
        total[..., 1:] += moved[..., :-1]
        total[..., :-1] += moved[..., 1:]
        grid = np.moveaxis(total / weight, -1, axis)
    return grid.reshape(maps.shape)


class OverNeighbours:
    """``smooth_over_neighbours`` followed by another filter."""

    def __init__(self, side: int, then: Filter) -> None:
        self._side, self._then = side, then

    def update(self, sample: FloatArray) -> FloatArray:
        return self._then.update(smooth_over_neighbours(sample, self._side))


# Settings are in samples of 2 ms. Every family appears with about 10 and 30 ms of memory.
FILTERS: dict[str, Callable[[], Filter]] = {
    "none": Unfiltered,
    "moving average 10 ms": lambda: MovingAverage(5),
    "moving average 30 ms": lambda: MovingAverage(15),
    "exponential 5 ms": lambda: Exponential(2.5),
    "exponential 15 ms": lambda: Exponential(7.5),
    "median 10 ms": lambda: Median(5),
    "median 30 ms": lambda: Median(15),
    "low-pass 40 Hz": lambda: LowPass(0.08),
    "low-pass 15 Hz": lambda: LowPass(0.03),
    "Savitzky-Golay 30 ms": lambda: SavitzkyGolay(15, 1),
    "Savitzky-Golay 60 ms": lambda: SavitzkyGolay(30, 2),
}

# Studied, but not offered to the detectors: smoothing over taxels blurs what they look at.
SPATIAL_FILTERS: dict[str, Callable[[], Filter]] = {
    "3 x 3 taxels": lambda: OverNeighbours(8, Unfiltered()),
    "3 x 3 taxels, exponential 5 ms": lambda: OverNeighbours(8, Exponential(2.5)),
}
