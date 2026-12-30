"""Analytical friction models, and spot checks of the arm against them."""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from tactile_intelligence.analysis.friction import (
    coulomb_slip,
    minimum_grip_force,
    object_load,
    off_centre_grip_force,
    slip_limited_grip_force,
)
from tactile_intelligence.config import MotionConfig, ObjectConfig
from tactile_intelligence.robot.panda import downward_grasp
from tactile_intelligence.studies.arm_physics import (
    BENCH_LIFT,
    SHORT_HOLD,
    DriftCase,
    LimitCase,
    drift_cases,
    limit_cases,
    measure_consistency,
    measure_drift,
    measure_limit,
    measure_saturation,
    measure_slip_rise,
)

PAD = (0.01, 0.01)


def test_a_centred_load_needs_the_plain_coulomb_force() -> None:
    expected = minimum_grip_force(5.0, 0.4)
    assert off_centre_grip_force(5.0, 0.0, 0.4, PAD, 0.005) == pytest.approx(expected)


def test_off_centre_loads_need_more_force_up_to_the_pure_moment_limit() -> None:
    forces = [off_centre_grip_force(5.0, d, 0.4, PAD, 0.005) for d in (0.0, 0.005, 0.01, 0.02)]
    assert forces == sorted(forces)
    # Far away the load is a pure moment, carried by four corners and their torsion.
    corner = np.hypot(0.4 * np.hypot(*PAD), 0.005)
    far = off_centre_grip_force(5.0, 10.0, 0.4, PAD, 0.005)
    assert far == pytest.approx(5.0 * 10.0 / (2 * corner), rel=2e-3)


def test_object_load_separates_the_closing_axis() -> None:
    rotation = downward_grasp()[None]
    load = object_load(2.0, np.array([[1.0, 3.0, 0.5]]), rotation, 10.0)
    # The gripper closes along world y; its y axis points to world -x.
    assert load[0] == pytest.approx([6.0, -2.0, 21.0])


def test_coulomb_slip_matches_constant_acceleration() -> None:
    steps, dt, mass, friction, grip = 1000, 1e-4, 0.5, 0.5, 4.0
    load = np.tile([0.0, 5.0], (steps, 1))
    acceleration = (5.0 - 2 * friction * grip) / mass
    expected = 0.5 * acceleration * (steps * dt) ** 2
    assert coulomb_slip(load, mass, friction, grip, dt) == pytest.approx(expected, rel=2e-3)
    assert coulomb_slip(load, mass, friction, 5.01, dt) == 0
    limit = slip_limited_grip_force(load, mass, friction, dt, expected)
    assert limit == pytest.approx(grip, rel=1e-2)


@pytest.mark.physics
@pytest.mark.parametrize("study", ["grid", "off-centre grasp", "asymmetric mass"])
def test_arm_reproduces_the_predicted_friction_limit(study: str) -> None:
    case = [c for c in limit_cases() if c.study == study][1]
    # Slips at the lower force, holds at the upper one.
    assert measure_limit(case, (0.95, 1.0), 0)["measured_over_predicted"] is not None


@pytest.mark.physics
def test_a_brief_inertial_load_slips_as_the_coulomb_block_predicts() -> None:
    case = next(c for c in limit_cases() if c.label == "across 0.06 m in 0.4 s")
    row = measure_limit(case, (0.83, 0.89), 0)
    assert row["critical_stage"] == "transport"
    assert row["measured_over_predicted"] is not None
    assert 0.83 < row["expected_ratio_for_1mm"] < 0.89


@pytest.mark.physics
def test_creep_vanishes_with_the_timestep_only_when_corrected() -> None:
    motion = MotionConfig("transport", 0.8, (0.0, 0.24, 0.0))
    base = DriftCase("test", motion)
    coarse, fine = (
        measure_drift(dataclasses.replace(base, timestep_s=dt))["displacement_um"]
        for dt in (0.002, 0.0005)
    )
    assert fine < 0.5 * coarse < 5
    raw = measure_drift(dataclasses.replace(base, correct=False))["displacement_um"]
    assert raw > 1000


@pytest.mark.physics
def test_load_cell_error_is_the_pads_own_mass() -> None:
    row = measure_consistency("cylinder")
    assert row["force_residual_n"] < 1e-6
    assert row["load_cell_error_n"] > 0.05
    assert row["load_cell_error_after_pad_mass_n"] < 0.005
    assert row["max_joint_torque_share"] < 1


@pytest.mark.physics
def test_normal_force_rises_during_slip_on_the_arm_as_on_the_bench() -> None:
    bench, arm = (measure_slip_rise((setup, 6.0, 8.0, 0.3)) for setup in ("bench", "arm"))
    assert bench["normal_rise_max"] > 0.3
    assert arm["normal_rise_mean"] == pytest.approx(bench["normal_rise_mean"], abs=0.02)


@pytest.mark.physics
def test_a_saturated_drive_delivers_its_maximum_and_stays_stable() -> None:
    row = measure_saturation(("weak", 0.8))
    assert row["max_effort_n"] == pytest.approx(60.0)
    assert row["final_force_n"] == pytest.approx(48.0, abs=0.5)
    assert row["force_ripple_n"] < 0.01


def test_study_cases_are_distinct() -> None:
    limits = [(c.study, c.label) for c in limit_cases()]
    assert len(set(limits)) == len(limits)
    assert len(set(drift_cases())) == len(drift_cases())
    assert LimitCase("a", "b", ObjectConfig(), (BENCH_LIFT, SHORT_HOLD)).correct
