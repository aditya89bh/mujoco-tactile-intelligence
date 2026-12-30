from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pytest

from tactile_intelligence.cli import main
from tactile_intelligence.config import ControllerConfig, config_from_dict
from tactile_intelligence.experiments.batch import parallel_map
from tactile_intelligence.experiments.scenarios import (
    SPLIT_SIZE,
    Split,
    sample_scenario,
    split_seed,
    with_controller,
)
from tactile_intelligence.experiments.statistics import (
    mcnemar_exact,
    paired_bootstrap,
    wilson_interval,
)
from tactile_intelligence.studies import baseline, figures, tuning
from tactile_intelligence.studies.physics import LimitCase, measure_limit
from tactile_intelligence.visualisation import write_png

CONFIGS = Path(__file__).parents[1] / "configs"


def test_splits_are_disjoint_and_held_out_is_locked() -> None:
    development = {split_seed(Split.DEVELOPMENT, i) for i in (0, SPLIT_SIZE - 1)}
    tuned = {split_seed(Split.TUNING, i) for i in (0, SPLIT_SIZE - 1)}
    held_out = {split_seed(Split.HELD_OUT, i, allow_held_out=True) for i in (0, SPLIT_SIZE - 1)}
    assert max(development) < min(tuned)
    assert max(tuned) < min(held_out)
    with pytest.raises(PermissionError):
        split_seed(Split.HELD_OUT, 0)
    with pytest.raises(ValueError, match="index"):
        split_seed(Split.TUNING, SPLIT_SIZE)


def test_scenarios_are_reproducible_and_valid() -> None:
    for seed in range(200):
        scenario = sample_scenario(seed, calibrated=False)
        assert sample_scenario(seed, calibrated=False) == scenario
        ideal = sample_scenario(seed, calibrated=True)
        assert ideal.gripper.effort_gain == 1.0
        assert dataclasses.replace(ideal, gripper=scenario.gripper) == scenario
    assert {sample_scenario(s, calibrated=True).object.shape for s in range(20)} == {
        "cuboid",
        "cylinder",
        "sphere",
    }


def test_wilson_interval_matches_published_values() -> None:
    # Newcombe (1998), table I: 81/263 and 0/20.
    assert wilson_interval(81, 263) == pytest.approx((0.2553, 0.3662), abs=1e-4)
    assert wilson_interval(0, 20) == pytest.approx((0.0, 0.1611), abs=1e-4)
    with pytest.raises(ValueError, match="successes"):
        wilson_interval(3, 2)


def test_mcnemar_is_the_exact_binomial_test() -> None:
    assert mcnemar_exact(0, 0) == 1.0
    assert mcnemar_exact(0, 6) == pytest.approx(2 / 64)
    assert mcnemar_exact(5, 5) == 1.0


def test_paired_bootstrap_brackets_the_mean() -> None:
    values = np.random.default_rng(1).normal(2.0, 1.0, 100).tolist()
    mean, low, high = paired_bootstrap(values)
    assert low < mean < high
    assert high - low == pytest.approx(2 * 1.96 * 0.1, rel=0.3)
    assert paired_bootstrap(values) == (mean, low, high)
    with pytest.raises(ValueError, match="no differences"):
        paired_bootstrap([])


def test_parallel_results_keep_input_order() -> None:
    items = [ControllerConfig(target_force_n=float(i)) for i in range(1, 9)]
    assert parallel_map(repr, items, workers=2) == parallel_map(repr, items, workers=1)


def test_c1_defaults_are_the_committed_tuning_selection() -> None:
    summary = Path(__file__).parents[1] / "results/phase_01/c1_tuning_summary.json"
    selected = json.loads(summary.read_text())["selected"]
    default = ControllerConfig()
    for name in ("kp", "ki_per_s", "force_rate_n_s", "setpoint_taper_s"):
        assert getattr(default, name) == selected[name]


def test_selection_rule_rejects_unsuitable_gains() -> None:
    def row(overshoot: float, error: float, settling: float) -> dict[str, float]:
        return {
            "worst_overshoot": overshoot,
            "worst_hold_error": error,
            "mean_settling_s": settling,
            "ki_per_s": 1.0,
            "kp": 1.0,
        }

    good = row(0.04, 0.005, 0.2)
    assert tuning.select([row(0.06, 0.0, 0.1), row(0.0, 0.02, 0.1), good]) == good
    assert tuning.select([row(0.06, 0.0, 0.1)]) is None


def test_controllers_are_compared_on_identical_scenarios() -> None:
    scenario = sample_scenario(3, calibrated=False)
    first = with_controller(scenario, ControllerConfig(kind="c0_fixed"))
    second = with_controller(scenario, ControllerConfig(kind="c1_force"))
    assert dataclasses.replace(first, controller=second.controller) == second


def test_baseline_study_writes_a_paired_comparison(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(baseline, "SCENARIOS", 2)
    monkeypatch.setattr(baseline, "TARGETS_N", (20.0,))
    baseline.run(tmp_path, workers=1)
    episodes = (tmp_path / "baseline_episodes.csv").read_text().splitlines()
    assert len(episodes) == 1 + 2 * 2 * 2
    summary = json.loads((tmp_path / "baseline_summary.json").read_text())
    assert summary["split"] == "development"
    assert summary["episodes"] == 8


def test_figures_are_drawn_from_the_committed_results(tmp_path: Path) -> None:
    figures.run(Path(__file__).parents[1] / "results/phase_01", tmp_path)
    assert len(list(tmp_path.glob("*.png"))) == 4


def test_png_writer_encodes_pixels(tmp_path: Path) -> None:
    pixels = np.zeros((4, 6, 3), dtype=np.uint8)
    pixels[1, 2] = (255, 128, 0)
    write_png(tmp_path / "image.png", pixels)
    decoded = plt.imread(tmp_path / "image.png")
    assert (decoded * 255).round().astype(np.uint8).tolist() == pixels.tolist()


@pytest.mark.physics
def test_measured_friction_limit_is_close_to_theory() -> None:
    row = measure_limit(LimitCase("test", "cuboid", 0.3, 0.5))
    # Slightly below 1: the peak lift load lasts too short a time for 1 mm of slip.
    assert 0.95 < row["measured_over_lift_limit"] < 1.0


def test_cli_records_a_reproducible_run(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["run", str(CONFIGS / "stable_grasp.toml"), "--output", str(tmp_path)]) == 0
    assert '"outcome": "held"' in capsys.readouterr().out
    (directory,) = tmp_path.iterdir()
    manifest = json.loads((directory / "manifest.json").read_text())
    assert (directory / "trace.npz").exists()
    assert config_from_dict(manifest["config"]).digest == manifest["config_digest"]
    assert manifest["versions"]["mujoco"]
