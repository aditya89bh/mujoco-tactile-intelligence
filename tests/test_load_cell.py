from __future__ import annotations

import numpy as np
import pytest
from helpers import SHAPES, config_for

from tactile_intelligence.environments.base import EnvironmentCommand
from tactile_intelligence.environments.bench import GripperBench
from tactile_intelligence.interfaces import FingertipForce, Observation

pytestmark = pytest.mark.physics


@pytest.mark.parametrize("shape", SHAPES)
def test_static_reading_matches_the_contact_forces(shape: str) -> None:
    """The cell never reads the contact list, so agreement checks both paths."""
    bench = GripperBench(config_for(shape))
    for _ in range(100):
        bench.step(EnvironmentCommand(-2.0, 0.0), np.zeros(6))
    bench.tare_sensors()
    assert bench.observe().left == FingertipForce(0.0, (0.0, 0.0))
    load = np.array([0.5, 1.0, -1.5, 0, 0, 0])
    for step in range(1700):
        lift = 0.05 * min(1.0, max(0.0, (step - 700) / 400))
        bench.step(EnvironmentCommand(12.0, lift), load if step > 1300 else np.zeros(6))
    observation, truth = bench.observe(), bench.ground_truth()
    cells = (observation.left, observation.right)
    for cell, contacts, inward in zip(cells, truth.pad_contacts, (1.0, -1.0), strict=True):
        # Pad axes in world coordinates: x inward, z up, y = z cross x.
        pad_axes = np.array([[inward, 0, 0], [0, inward, 0], [0, 0, 1]])
        expected = pad_axes @ np.sum([c.force_n for c in contacts], axis=0)
        measured = [cell.normal_n, *cell.shear_n]
        assert measured == pytest.approx(expected, abs=2e-3)
    # The pads carry the weight and the downward pull between them.
    vertical = observation.left.shear_n[1] + observation.right.shear_n[1]
    assert vertical == pytest.approx(0.3 * 9.81 + 1.5, abs=5e-3)


def test_reset_clears_the_tare() -> None:
    bench = GripperBench(config_for("cuboid"))
    untared = bench.observe()
    bench.tare_sensors()
    bench.reset()
    assert bench.observe() == untared


def test_observation_exposes_only_measurable_signals() -> None:
    """Guard the privileged boundary: adding a field must be a deliberate decision."""
    assert set(Observation.__dataclass_fields__) == {
        "time_s",
        "opening_m",
        "closing_speed_m_s",
        "left",
        "right",
        "tactile",
    }
