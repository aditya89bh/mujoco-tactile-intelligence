from __future__ import annotations

import pytest

from tactile_intelligence.config import DisturbanceConfig
from tactile_intelligence.simulation.disturbances import external_wrench

STEP = DisturbanceConfig(start_s=0.1, duration_s=0.2, force_n=(1.0, 0.0, -2.0))
PULSE = DisturbanceConfig(0.1, 0.2, torque_n_m=(0.0, 0.4, 0.0), shape="half_sine")


@pytest.mark.parametrize("time_s", [-1.0, 0.0, 0.0999, 0.3001, 5.0])
def test_wrench_is_zero_outside_the_window(time_s: float) -> None:
    assert not external_wrench([STEP, PULSE], time_s).any()


def test_overlapping_disturbances_add() -> None:
    assert external_wrench([STEP, PULSE], 0.2) == pytest.approx([1, 0, -2, 0, 0.4, 0])
    assert external_wrench([PULSE], 0.15)[4] == pytest.approx(0.4 * 0.5**0.5)
