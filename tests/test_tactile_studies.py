"""Calibration, transforms and study code behind the Phase 03 report."""

from __future__ import annotations

import csv
import dataclasses
import json
from pathlib import Path

import numpy as np
import pytest

from tactile_intelligence.config import SensorErrorConfig
from tactile_intelligence.experiments.tactile_episodes import preliminary_configs
from tactile_intelligence.studies import tactile_figures
from tactile_intelligence.studies.arm_tactile import evaluate
from tactile_intelligence.studies.brush_validation import compare
from tactile_intelligence.studies.labelled_episodes import record
from tactile_intelligence.studies.output import Row
from tactile_intelligence.studies.slip_observability import measure_ramp, separation
from tactile_intelligence.studies.tactile_calibration import calibrate, characterise, locate
from tactile_intelligence.studies.tactile_gates import DESIGNS, ON_THE_TIP, measure_sliding
from tactile_intelligence.studies.tactile_sweeps import rig_cases, sweep_case

RESULTS = Path("results/phase_03")


def test_an_ideal_sensor_calibrates_to_unity() -> None:
    metrics, points = calibrate(("ideal", SensorErrorConfig()))
    assert metrics["normal_gain"] == pytest.approx(1, abs=1e-3)
    assert metrics["shear_gain"] == pytest.approx(1, abs=1e-3)
    assert abs(metrics["normal_into_shear"]) < 1e-3
    assert metrics["normal_loop_n"] < 0.01
    assert metrics["latency_ms"] == pytest.approx(0, abs=1e-9)
    # Readings have the sign and axis of the applied load.
    for point in points:
        assert point["read_shear_n"] == pytest.approx(point["applied_shear_n"], abs=0.01)


def test_calibration_finds_the_errors_that_were_put_in() -> None:
    errors = SensorErrorConfig(crosstalk=0.05, delay_s=0.02)
    metrics, _ = calibrate(("known", errors))
    assert metrics["normal_into_shear"] == pytest.approx(0.05, abs=2e-3)
    assert metrics["latency_ms"] == pytest.approx(20, abs=0.1)


def test_the_centre_of_pressure_follows_the_ball() -> None:
    for y, z in ((0.004, 0.0), (0.0, -0.004)):
        row = locate(("ideal", SensorErrorConfig(), 0.005, y, z))
        assert row["error_mm"] < 0.5 * 2.5  # half a taxel
        read = np.array([row["read_y_mm"], row["read_z_mm"]])
        assert read @ np.array([y, z]) > 0


def test_characterisation_reports_only_the_error_that_is_on() -> None:
    ideal, noisy = characterise({"noise": SensorErrorConfig(noise_n=0.005)})
    assert all(value == 0 for name, value in ideal.items() if name != "error")
    assert noisy["taxel_normal_n"] == pytest.approx(0.005, rel=0.05)


def test_brush_validation_metrics() -> None:
    metrics, curve = compare(16)
    assert metrics["share_mean_error"] < 0.04
    assert metrics["torsion_limit_ratio"] == pytest.approx(1, abs=0.02)
    assert metrics["residual_shift_ratio"] == pytest.approx(1, abs=0.05)
    assert len(curve) == 99


def test_separation_is_a_rank_statistic() -> None:
    low, high = np.array([0.1, 0.2, 0.3]), np.array([0.4, 0.5])
    assert separation(low, high) == 1
    assert separation(high, low) == 0
    assert separation(low, low) == pytest.approx(0.5)


def test_a_ramp_ends_in_gross_slip() -> None:
    rows = measure_ramp(("flat", 0.5, 8.0, 0))
    states = [row["state_10um"] for row in rows]
    assert states[0] == 1
    assert states[-1] == 3
    assert np.mean([row["agree"] for row in rows]) > 0.99


def test_the_default_sweep_case_matches_the_brush() -> None:
    row = sweep_case(rig_cases()[0])
    assert row["share_error_brush"] < 0.05
    assert row["shift_at_0.8_mm"] == pytest.approx(row["theory_shift_at_0.8_mm"], rel=0.05)


def test_sliding_does_not_raise_the_grip_force_of_the_fingertip() -> None:
    default = list(DESIGNS.values())[-1]
    rows = measure_sliding((default, "cuboid", 0.3, ON_THE_TIP))
    assert len(rows) >= 4
    assert max(abs(r["normal_over_command_mean"] - 1) for r in rows) < 0.05


def test_a_labelled_episode_is_saved_and_indexed(tmp_path: Path) -> None:
    config = next(c for c in preliminary_configs() if c.name == "cuboid-0.6-weak")
    row = record((config, tmp_path))
    assert row["outcome"] == "dropped"
    assert row["gross_onset_s"] < row["displaced_1mm_s"]
    assert len(list(tmp_path.iterdir())) == 1


def test_an_unbracketed_limit_fails_its_check() -> None:
    limit = {"measured_over_predicted": None, "lever_mm": 6.0, "expected_ratio_for_1mm": None}
    good = {"measured_over_predicted": 0.98, "lever_mm": 0.0, "expected_ratio_for_1mm": 0.98}
    names = (
        "displacement_um", "drift_um_s", "force_residual_share", "sensor_error_held",
        "sensor_error_moving", "warnings",
    )  # fmt: skip
    base = {**dict.fromkeys(names, 0.0), "pads": "taxels", "bias_corrected": True, "finite": True}
    carries: list[Row] = [{**base, "motion": "m", "timestep_ms": step} for step in (1.0, 0.5)]
    slides: list[Row] = [{"normal_over_command_std": 0.0, "pads": "taxels", "speed_high_mm_s": 30}]
    checks = evaluate([limit, good], carries, slides)
    assert {c["check"] for c in checks if not c["passed"]} == {"A2"}


def test_the_reported_design_is_the_default_and_passed() -> None:
    default = list(DESIGNS.items())[-1]
    summary = json.loads((RESULTS / "gates_summary.json").read_text())
    assert summary["design"] == default[0]
    assert summary["passed"]
    assert dataclasses.asdict(default[1]) == dataclasses.asdict(type(default[1])())
    with (RESULTS / "gates.csv").open(newline="") as stream:
        rows = [r for r in csv.DictReader(stream) if r["design"] == default[0]]
    assert {r["gate"] for r in rows} == {f"G{i}" for i in range(1, 14)}


def test_report_figures_are_drawn_from_the_results(tmp_path: Path) -> None:
    tactile_figures.run(RESULTS, tmp_path)
    assert len(list(tmp_path.glob("*.png"))) == 7
