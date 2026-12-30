"""Three-axis fingertip load cell between pad and finger.

The reading comes from a MuJoCo force sensor at the pad-finger weld: the force the
finger exerts on the pad. In equilibrium that is the force the pad exerts on the
object plus the pad's own weight. ``tare`` removes the weight, as zeroing a real
cell does; the pad's inertial force stays in the signal.

Phase 01 models an ideal cell: no noise, bias, bandwidth or saturation.
"""

from __future__ import annotations

import mujoco
import numpy as np

from tactile_intelligence.interfaces import Finger, FingertipForce
from tactile_intelligence.simulation.model import load_cell_name


class FingertipLoadCell:
    def __init__(self, model: mujoco.MjModel, finger: Finger) -> None:
        self._address = int(model.sensor(load_cell_name(finger)).adr[0])
        self._offset = np.zeros(3)

    def reset(self) -> None:
        self._offset = np.zeros(3)

    def tare(self, data: mujoco.MjData) -> None:
        """Zero the cell. Call only while the pad touches nothing."""
        self._offset = self._raw(data)

    def read(self, data: mujoco.MjData) -> FingertipForce:
        normal, shear_y, shear_z = (self._raw(data) - self._offset).tolist()
        return FingertipForce(normal, (shear_y, shear_z))

    def _raw(self, data: mujoco.MjData) -> np.ndarray:
        return np.array(data.sensordata[self._address : self._address + 3], dtype=np.float64)
