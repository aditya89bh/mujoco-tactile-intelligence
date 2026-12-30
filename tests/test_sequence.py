from __future__ import annotations

import numpy as np
import pytest

from tactile_intelligence.config import SequenceConfig
from tactile_intelligence.experiments.sequence import (
    Phase,
    peak_lift_acceleration,
    sequence_at,
    total_steps,
)
from tactile_intelligence.interfaces import GripMode

CONFIG = SequenceConfig()


def test_phases_run_in_order_with_the_configured_lengths() -> None:
    dt = 0.001
    phases = [sequence_at(CONFIG, i, dt).phase for i in range(total_steps(CONFIG, dt))]
    assert phases == sorted(phases)
    assert [phases.count(p) for p in Phase] == [100, 700, 600, 1000, 400]
    assert sequence_at(CONFIG, 10**6, dt).phase is Phase.RELEASE


def test_the_gripper_closes_only_from_grasp_to_hold() -> None:
    modes = {
        p: sequence_at(CONFIG, i, 0.001).grip_mode
        for p, i in zip(Phase, (0, 200, 900, 1500, 2500), strict=True)
    }
    assert [m is GripMode.GRIP for m in modes.values()] == [False, True, True, True, False]


def test_lift_profile_is_smooth_and_its_peak_acceleration_is_known() -> None:
    dt = 0.001
    lift = np.array([sequence_at(CONFIG, i, dt).lift_m for i in range(total_steps(CONFIG, dt))])
    assert lift[0] == 0
    assert lift[-1] == CONFIG.lift_height_m
    acceleration = np.diff(lift, 2) / dt**2
    assert acceleration.max() == pytest.approx(peak_lift_acceleration(CONFIG), rel=1e-3)
