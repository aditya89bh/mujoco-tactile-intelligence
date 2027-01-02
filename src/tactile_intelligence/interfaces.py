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
class MotionPreview:
    """The motion the robot is about to command, as its own planner knows it.

    Rows are ``step_s`` apart and the first is now. Columns: acceleration of the pads' centre
    along world y and z (m/s^2), then angle, rate and angular acceleration of the gripper
    about its closing axis. It says nothing about the object or about forces from outside.
    """

    step_s: float
    rows: FloatArray  # (n, 5)


@dataclass(frozen=True)
class GripRequest:
    """What the task layer asks of a grip controller."""

    mode: GripMode
    target_force_n: float
    # The gripper lifts or holds the object. The task layer commands that and so knows it.
    carrying: bool = False
    # Only a task layer that plans its motion can offer this.
    preview: MotionPreview | None = None


@dataclass(frozen=True)
class FingertipForce:
    """Force one pad applies to the object, as a fingertip load cell measures it.

    Pad axes: ``normal_n`` along the inward pad normal (positive when pressing),
    ``shear_n`` along (pad y, pad z), where pad z is up and pad y completes a
    right-handed frame.
    """

    normal_n: float
    shear_n: tuple[float, float]


class TactileSource(StrEnum):
    """Where a tactile frame comes from, which decides what it may be used for."""

    LOAD_CELL = "load_cell"  # one element: the whole pad
    BRUSH_MODEL = "brush_model"  # computed from a load cell, not measured per element
    TAXEL_ARRAY = "taxel_array"  # deflection of physically simulated taxels


@dataclass(frozen=True)
class TactileFrame:
    """One reading of a fingertip's force distribution, in pad axes.

    Signs follow ``FingertipForce``: the force the pad applies to the object.
    ``positions_m`` are the elements' rest positions along (pad y, pad z).
    ``time_s`` is when the forces were sampled, not when the frame arrived.
    """

    time_s: float
    source: TactileSource
    positions_m: FloatArray  # (n, 2)
    element_area_m2: float
    normal_n: FloatArray  # (n,)
    shear_n: FloatArray  # (n, 2)
    valid: NDArray[np.bool_]  # (n,)

    @property
    def total(self) -> FingertipForce:
        """Sum over the valid elements."""
        y, z = self.shear_n[self.valid].sum(axis=0).tolist()
        return FingertipForce(float(self.normal_n[self.valid].sum()), (y, z))


@dataclass(frozen=True)
class Observation:
    """Signals a physical gripper could provide. No simulator ground truth."""

    time_s: float
    opening_m: float
    closing_speed_m_s: float
    left: FingertipForce
    right: FingertipForce
    # (left, right), if the gripper has tactile fingertips.
    tactile: tuple[TactileFrame, TactileFrame] | None = None

    @property
    def mean_normal_n(self) -> float:
        return 0.5 * (self.left.normal_n + self.right.normal_n)


class GripController(Protocol):
    """Maps observations to gripper closing effort (N per finger, positive closes)."""

    def reset(self) -> None: ...

    def update(self, observation: Observation, request: GripRequest) -> float: ...
