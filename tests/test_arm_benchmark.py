"""The benchmark follows its protocol."""

from __future__ import annotations

import dataclasses

import pytest

from tactile_intelligence.experiments.arm_scenarios import (
    FAMILIES,
    Family,
    sample_arm_scenario,
    scenario_seed,
)
from tactile_intelligence.experiments.scenarios import Split
from tactile_intelligence.experiments.statistics import holm
from tactile_intelligence.studies.arm_benchmark import (
    PAIRS_PER_FAMILY,
    POOLED,
    Trial,
    compare,
    run_trial,
    select_target,
)


def test_the_held_out_split_stays_closed() -> None:
    with pytest.raises(PermissionError):
        scenario_seed(Split.HELD_OUT, "static", 0)


def test_only_profile_shares_seeds() -> None:
    seeds = [
        scenario_seed(split, family, index)
        for split in (Split.TUNING, Split.DEVELOPMENT)
        for family in POOLED
        for index in range(PAIRS_PER_FAMILY)
    ]
    assert len(set(seeds)) == len(seeds)
    assert "profile" not in POOLED
    assert scenario_seed(Split.TUNING, "profile", 3) == scenario_seed(Split.TUNING, "transport", 3)


def test_profile_differs_from_transport_only_in_speed() -> None:
    smooth, abrupt = (sample_arm_scenario(105, f) for f in ("transport", "profile"))
    assert smooth.episode.object == abrupt.episode.object
    assert smooth.episode.gripper == abrupt.episode.gripper
    assert abrupt.task.motions[1].speed == "trapezoidal"
    motions = tuple(dataclasses.replace(m, speed="minimum_jerk") for m in abrupt.task.motions)
    assert motions == smooth.task.motions


@pytest.mark.parametrize("family", FAMILIES)
def test_scenarios_stay_in_their_ranges(family: Family) -> None:
    for seed in range(50):
        config = sample_arm_scenario(seed, family)
        assert 0.2 <= config.episode.object.mass_kg <= 1.0
        assert 0.2 <= config.episode.object.friction <= 0.7
        assert abs(config.task.grasp_offset_m[0]) <= 0.012
        assert bool(config.episode.disturbances) == (family in ("disturbance", "combined"))


def test_target_selection_rule() -> None:
    assert select_target({5.0: (62, 70), 10.0: (63, 70), 15.0: (70, 70)}) == (10.0, True)
    # Nothing qualifies: the best, and the smaller of equals, is flagged.
    assert select_target({5.0: (10, 70), 10.0: (40, 70), 15.0: (40, 70)}) == (10.0, False)


def test_holm_adjustment() -> None:
    assert holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    assert holm([0.9, 0.8]) == [1.0, 1.0]


def test_comparison_counts_pairs_and_ignores_forces_of_failures() -> None:
    def row(seed: int, kept: bool, force: float) -> dict[str, object]:
        names = ("carry_force_error_n", "peak_grip_force_n", "mean_grip_force_n")
        return {"seed": seed, "kept": kept, "target_n": 10.0, **dict.fromkeys(names, force)}

    c0 = [row(1, True, 1.0), row(2, False, 99.0), row(3, True, 2.0)]
    c1 = [row(1, True, 0.5), row(2, True, 0.5), row(3, True, 0.5)]
    result = compare("test", c0, c1)
    assert (result["c0_kept"], result["c1_kept"]) == (2, 3)
    assert (result["c0_only"], result["c1_only"], result["both_kept"]) == (0, 1, 2)
    assert result["peak_grip_force_n_diff"] == pytest.approx(-1.0)
    with pytest.raises(ValueError, match="not paired"):
        compare("test", c0, c1[::-1])


@pytest.mark.physics
def test_a_trial_reports_the_paired_scenario() -> None:
    c0, c1 = (
        run_trial(Trial(Split.TUNING, "combined", 0, 40.0, kind))
        for kind in ("c0_fixed", "c1_force")
    )
    for key in ("seed", "mass_kg", "friction", "effort_gain", "family"):
        assert c0[key] == c1[key]
    assert c1["carry_force_error_n"] < c0["carry_force_error_n"]
