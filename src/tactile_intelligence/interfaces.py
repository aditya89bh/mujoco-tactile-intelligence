"""Types that cross the boundary between environment, sensors and controllers.

Nothing here depends on MuJoCo. A controller receives an ``Observation`` and a
``GripRequest`` and returns an effort. Ground truth has its own type and is never
part of an ``Observation``.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum, StrEnum
from typing import Protocol

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]


class Finger(Enum):
    """Finger index. LEFT is at negative x and closes towards positive x."""

    LEFT = 0
    RIGHT = 1


class GripMode(StrEnum):
    OPEN = "open"
    GRIP = "grip"


@dataclass(frozen=True)
class GripRequest:
    """What the task layer asks of a grip controller."""

    mode: GripMode
    target_force_n: float


@dataclass(frozen=True)
class FingertipForce:
    """Force one pad applies to the object, as a fingertip load cell measures it.

    Pad axes: ``normal_n`` along the inward pad normal (positive when pressing),
    ``shear_n`` along (pad y, pad z), where pad z is up and pad y completes a
    right-handed frame.
    """

    normal_n: float
    shear_n: tuple[float, float]


@dataclass(frozen=True)
class Observation:
    """Signals a physical gripper could provide. No simulator ground truth."""

    time_s: float
    opening_m: float
    closing_speed_m_s: float
    left: FingertipForce
    right: FingertipForce

    @property
    def mean_normal_n(self) -> float:
        return 0.5 * (self.left.normal_n + self.right.normal_n)


class GripController(Protocol):
    """Maps observations to gripper closing effort (N per finger, positive closes)."""

    def reset(self) -> None: ...

    def update(self, observation: Observation, request: GripRequest) -> float: ...
