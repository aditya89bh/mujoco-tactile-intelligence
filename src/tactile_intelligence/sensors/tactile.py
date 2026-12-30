"""One tactile fingertip behind a common interface, whatever produces its frames.

- ``taxel_array``: spring deflections of the compliant fingertip. A simulated measurement.
- ``brush_model``: a contact model driven by the load cell. It knows the total force only;
  the distribution, and any slip it implies, are its assumptions.
- ``load_cell``: the total force as a single element.
"""

from __future__ import annotations

import mujoco
import numpy as np

from tactile_intelligence.analysis.partial_slip import BrushPatch
from tactile_intelligence.config import ExperimentConfig, FingertipConfig, TactileConfig
from tactile_intelligence.interfaces import Finger, FingertipForce, TactileFrame, TactileSource
from tactile_intelligence.sensors.errors import SensorErrors
from tactile_intelligence.sensors.load_cell import FingertipLoadCell
from tactile_intelligence.simulation.model import pad_name
from tactile_intelligence.simulation.taxels import TaxelArray, taxel_grid, taxel_stiffness

# The brush ignores loads below this, where a tared cell shows inertial forces only.
BRUSH_THRESHOLD_N = 0.02


class BrushSensor:
    """Distributes a load-cell reading over a nominal fingertip.

    It assumes a friction coefficient and a centred load, because a three-axis load cell
    can measure neither.
    """

    def __init__(
        self, fingertip: FingertipConfig, friction: float, half_size_m: tuple[float, float]
    ) -> None:
        normal, shear = taxel_stiffness(fingertip, half_size_m)
        self._brush = BrushPatch(
            fingertip.taxels,
            2 * half_size_m[0],
            fingertip.curvature_radius_m,
            normal,
            friction,
            shear,
        )
        self.positions_m = taxel_grid(fingertip.taxels, half_size_m)
        self._area = 4 * half_size_m[0] * half_size_m[1] / fingertip.taxels**2

    def reset(self) -> None:
        self._brush.reset()

    def read(self, force: FingertipForce, time_s: float) -> TactileFrame:
        normal = force.normal_n if force.normal_n > BRUSH_THRESHOLD_N else 0.0
        self._brush.update(normal, np.array(force.shear_n))
        return TactileFrame(
            time_s=time_s,
            source=TactileSource.BRUSH_MODEL,
            positions_m=self.positions_m,
            element_area_m2=self._area,
            normal_n=self._brush.normal_n.copy(),
            shear_n=self._brush.shear_n.copy(),
            valid=np.ones(len(self.positions_m), dtype=np.bool_),
        )


class TactileFingertip:
    """Ideal source followed by the configured sensor errors."""

    def __init__(
        self,
        model: mujoco.MjModel,
        config: ExperimentConfig,
        tactile: TactileConfig,
        finger: Finger,
        cell: FingertipLoadCell,
    ) -> None:
        self._half = config.gripper.pad_half_size_m[1:]
        self._cell = cell
        self._array: TaxelArray | None = None
        self._brush: BrushSensor | None = None
        if tactile.source == "taxel_array":
            assert config.fingertip is not None
            self._array = TaxelArray(model, pad_name(finger), config.fingertip, self._half)
        elif tactile.source == "brush_model":
            nominal = config.fingertip or FingertipConfig()
            self._brush = BrushSensor(nominal, tactile.assumed_friction, self._half)
        source = self._array or self._brush
        elements = 1 if source is None else len(source.positions_m)
        self._errors = SensorErrors(tactile.errors, elements, list(Finger).index(finger))
        self._last: TactileFrame | None = None

    def reset(self) -> None:
        self._errors.reset()
        self._last = None
        if self._brush is not None:
            self._brush.reset()

    def advance(self, data: mujoco.MjData) -> None:
        """Call once per physics step."""
        if self._last is not None and self._last.time_s == float(data.time):
            return
        self._last = self._ideal(data)
        self._errors.advance(self._last)

    def tare(self) -> None:
        self._errors.tare()

    def read(self, data: mujoco.MjData) -> TactileFrame:
        self.advance(data)
        assert self._last is not None
        return self._errors.latest(self._last)

    def _ideal(self, data: mujoco.MjData) -> TactileFrame:
        if self._array is not None:
            return self._array.read(data)
        force, time = self._cell.read(data), float(data.time)
        if self._brush is not None:
            return self._brush.read(force, time)
        return TactileFrame(
            time_s=time,
            source=TactileSource.LOAD_CELL,
            positions_m=np.zeros((1, 2)),
            element_area_m2=4 * self._half[0] * self._half[1],
            normal_n=np.array([force.normal_n]),
            shear_n=np.array([force.shear_n]),
            valid=np.ones(1, dtype=np.bool_),
        )
