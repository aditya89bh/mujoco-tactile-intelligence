"""Imperfections between the true element forces and the reported tactile frame.

Stages follow the path of a signal: the skin (gain, cross-axis coupling, hysteresis), the
transducer (bias, drift, noise, saturation), the converter (resolution) and the bus
(delay, dropout). Each stage is off at its default. The magnitudes in this repository are
round numbers for sensitivity studies. They describe no commercial sensor.
"""

from __future__ import annotations

from collections import deque

import numpy as np
from numpy.typing import NDArray

from tactile_intelligence.config import SensorErrorConfig
from tactile_intelligence.interfaces import FloatArray, TactileFrame

_PLAY_ELEMENTS = 4


class SensorErrors:
    """Turns true frames into reported ones. Deterministic for a given seed and stream.

    ``advance`` takes the true frame of every physics step; ``latest`` returns what the
    host has received by then.
    """

    def __init__(self, config: SensorErrorConfig, elements: int, stream: int) -> None:
        self._config = config
        self._elements = elements
        self._stream = stream
        # Thresholds spread evenly, so their mean is the half width of the loop.
        steps = (2 * np.arange(_PLAY_ELEMENTS) + 1) / _PLAY_ELEMENTS
        self._play_radius = config.hysteresis_n * steps
        self.reset()

    def reset(self) -> None:
        config, shape = self._config, (self._elements, 3)
        self._random = np.random.default_rng([config.seed, self._stream])
        # Fixed for one sensor, drawn once.
        self._gain = 1 + config.gain_error * self._random.standard_normal(shape)
        self._bias = config.bias_n * self._random.standard_normal(shape)
        self._drift = config.drift_n_s * self._random.standard_normal(shape)
        self._play = np.zeros((_PLAY_ELEMENTS, *shape))
        self._offset = np.zeros(shape)
        self._start_s: float | None = None
        self._next_s = 0.0
        self._underway: deque[TactileFrame] = deque()
        self._received: TactileFrame | None = None

    def advance(self, frame: TactileFrame) -> None:
        now = frame.time_s
        if self._start_s is None:
            self._start_s = self._next_s = now
        # A tenth of a microsecond absorbs rounding of the simulation time.
        if now >= self._next_s - 1e-7:
            self._underway.append(self._sample(frame))
            self._next_s += self._config.period_s
        while self._underway and self._underway[0].time_s + self._config.delay_s <= now + 1e-7:
            self._received = self._hold_lost(self._underway.popleft())

    def latest(self, template: TactileFrame) -> TactileFrame:
        """Newest frame that has arrived, or an invalid one before the first."""
        if self._received is not None:
            return self._received
        count = self._elements
        return _with(template, np.zeros((count, 3)), np.zeros(count, dtype=np.bool_))

    def tare(self) -> None:
        """Subtract the present reading from all later ones."""
        if self._received is not None:
            self._offset = self._offset + _values(self._received)

    def _sample(self, frame: TactileFrame) -> TactileFrame:
        config = self._config
        value = _values(frame) * self._gain
        value[:, 1:] += config.crosstalk * value[:, :1]
        if config.hysteresis_n > 0:
            radius = self._play_radius[:, None, None]
            self._play = np.clip(self._play, value - radius, value + radius)
            value = self._play.mean(axis=0)
        assert self._start_s is not None
        value = value + self._bias + self._drift * (frame.time_s - self._start_s)
        if config.noise_n > 0:
            value = value + config.noise_n * self._random.standard_normal(value.shape)
        limits = np.array([config.saturation_normal_n] + 2 * [config.saturation_shear_n])
        value = np.clip(value, -limits, limits)
        if config.resolution_n > 0:
            value = config.resolution_n * np.round(value / config.resolution_n)
        valid = frame.valid
        if config.dropout > 0:
            valid = valid & (self._random.random(self._elements) >= config.dropout)
        return _with(frame, value - self._offset, valid)

    def _hold_lost(self, frame: TactileFrame) -> TactileFrame:
        """A lost element keeps its last value and is marked invalid."""
        if frame.valid.all() or self._received is None:
            return frame
        kept = np.where(frame.valid[:, None], _values(frame), _values(self._received))
        return _with(frame, kept, frame.valid)


def _values(frame: TactileFrame) -> FloatArray:
    return np.column_stack([frame.normal_n, frame.shear_n])


def _with(frame: TactileFrame, values: FloatArray, valid: NDArray[np.bool_]) -> TactileFrame:
    return TactileFrame(
        time_s=frame.time_s,
        source=frame.source,
        positions_m=frame.positions_m,
        element_area_m2=frame.element_area_m2,
        normal_n=values[:, 0],
        shear_n=values[:, 1:],
        valid=valid,
    )
