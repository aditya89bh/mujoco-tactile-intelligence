"""The Phase 04B detector and signal studies on small or synthetic inputs."""

from __future__ import annotations

import csv
import dataclasses
import json
import math
from pathlib import Path

import numpy as np
import pytest

from tactile_intelligence.config import FingertipConfig, load_config
from tactile_intelligence.detection.detectors import Index
from tactile_intelligence.detection.evaluation import Truth
from tactile_intelligence.detection.features import ALL_FEATURES, CELL
from tactile_intelligence.experiments.tactile_episodes import record_episode
from tactile_intelligence.experiments.turn_dataset import record_turn
from tactile_intelligence.experiments.turn_scenarios import Turning, TurnSet
from tactile_intelligence.interfaces import FloatArray
from tactile_intelligence.studies import turn_detection
from tactile_intelligence.studies.offcentre import TurnCase, timeline, twist_curve
from tactile_intelligence.studies.output import Row
from tactile_intelligence.studies.slip_detection import (
    POINTS,
    design,
    evaluate_scores,
    event_rates,
    load_designs,
    scores_of,
)
from tactile_intelligence.studies.slip_features import FeatureSet
from tactile_intelligence.studies.turn_detection import (
    INPUTS,
    NEW,
    _verdict,
    for_target,
    frozen_designs,
    joined,
    loss_of_hold,
    variants,
)
from tactile_intelligence.studies.turn_signals import describe, series, signal_case, snapshots
from tactile_intelligence.tactile_media import TactilePanel, turned_angle

NAN = float("nan")
FROZEN = Path("results/phase_04/detector_designs.json")


def turning_set(seed: int, episodes: int = 24) -> FeatureSet:
    """Half of the episodes turn away at 2 s; only the moment announces it."""
    rng = np.random.default_rng(seed)
    time = 0.65 + 0.002 * np.arange(900)
    features = rng.normal(0, 0.02, (episodes, time.size, len(ALL_FEATURES)))
    truths = []
    for i in range(episodes):
        turns = i % 2 == 0
        if turns:
            for name in ("mobilised", "cell_moment"):
                features[i, :, ALL_FEATURES.index(name)] += np.clip((time - 1.7) / 0.1, 0, 1)
        truths.append(
            Truth(0.65, 2.05, 2.0, 1.75, 1.95) if turns else Truth(0.65, 2.4, NAN, NAN, NAN)
        )
    return FeatureSet(
        features.astype(np.float32), truths, [str(i) for i in range(episodes)],
        [("cuboid", "cylinder", "sphere")[i // 2 % 3] for i in range(episodes)],
        [list(Turning)[i % len(Turning)] for i in range(episodes)], np.full(episodes, 0.5),
        np.zeros((episodes, time.size), dtype=np.float32), 0.65,
    )  # fmt: skip


def test_loss_of_hold_is_the_first_of_gross_slip_and_failure() -> None:
    early = loss_of_hold(Truth(0.65, 2.1, 2.0, 1.75, 1.9))
    assert early.gross_s == early.until_s == 1.9
    assert early.near_limit_s <= early.gross_s
    late = loss_of_hold(Truth(0.65, 2.1, 2.0, 1.75, 2.1))
    assert late.gross_s == 2.0
    only = loss_of_hold(Truth(0.65, 2.4, NAN, NAN, 1.5))
    assert only.gross_s == 1.5
    stable = Truth(0.65, 2.4, NAN, NAN, NAN)
    assert loss_of_hold(stable) == stable


def test_target_changes_the_truth_and_not_the_features() -> None:
    data = turning_set(0, 4)
    aimed = for_target(data, "loss of hold")
    assert aimed.features is data.features
    assert aimed.truths[0].gross_s == 1.95
    assert for_target(data, "gross slip") is data


def test_joined_sets_keep_their_order_and_refuse_another_sequence() -> None:
    first, second = turning_set(0, 4), turning_set(1, 6)
    both = joined(first, second)
    assert len(both.truths) == 10
    np.testing.assert_array_equal(both.features[4:], second.features)
    with pytest.raises(ValueError, match="sequence"):
        joined(first, dataclasses.replace(second, first_s=0.7))


def _in_time(name: str, fresh: FeatureSet) -> dict[str, FloatArray]:
    made, *_ = design((name, {"none": (turning_set(0), turning_set(1))}), variants)
    strict = made["strict"]
    return event_rates(evaluate_scores(scores_of(strict.scorer, fresh), fresh, strict.threshold))


@pytest.mark.parametrize("name", ["R1 mobilised friction", "R2 rotational", "forces and moment"])
def test_new_detectors_learn_turning_and_forces_alone_do_not(name: str) -> None:
    fresh = turning_set(2)
    found = _in_time(name, fresh)
    # Not 1: among equal thresholds the protocol takes the highest, which has no reserve.
    assert found["in_time"][0] > 0.6
    assert found["false_per_min"][0] == 0
    assert _in_time("forces only", fresh)["in_time"][0] < 0.4


def test_aggregate_control_sees_no_distribution() -> None:
    assert set(INPUTS["forces and moment"]) - set(INPUTS["forces only"]) == set(CELL)
    assert set(NEW) == {"R1 mobilised friction", *INPUTS}
    assert isinstance(variants("R1 mobilised friction", turning_set(0, 4))[0][1], Index)


def test_frozen_detectors_are_those_of_the_file() -> None:
    frozen = frozen_designs(FROZEN)
    for point in POINTS:
        original = load_designs(FROZEN, "moderate", point)
        assert frozen["moderate", "04A D5 all"][point] == original["D5 all"]
        assert frozen["moderate", "04A D3 distribution"][point] == original["D3 distribution"]


@pytest.mark.parametrize(
    ("in_time", "false", "worst", "passes"),
    [(0.9, 1.0, 0.7, True), (0.79, 1.0, 0.7, False), (0.9, 2.1, 0.7, False), (0.9, 1, 0.5, False)],
)
def test_verdict_applies_the_old_criterion(
    in_time: float, false: float, worst: float, passes: bool
) -> None:
    row = {
        "set": TurnSet.VALIDATE, "condition": "moderate", "point": "strict",
        "target": "gross slip", "detector": "x", "in_time_warnable": in_time,
        "false_per_min": false,
    }  # fmt: skip
    parts: list[Row] = [
        {"detector": "x", "by": "shape", "part": s, "target": "gross slip", "in_time_warnable": v}
        for s, v in (("cuboid", 1.0), ("sphere", worst))
    ]
    assert _verdict([row], parts)["any_passes"] is passes


def test_moment_turns_the_object_before_gross_slip_and_a_force_does_not() -> None:
    episode = record_turn(signal_case("cuboid", "moment", "slow"))
    row = describe(episode, "moment", "slow")
    assert row["gross_to_failure_ms"] < 0 < row["mobilised_80_to_gross_ms"]
    assert row["moment_error_ideal"] < 0.01
    [*_, last] = series(episode, "moment")
    assert last["obs_moment_mnm"] == pytest.approx(last["contact_moment_mnm"], rel=0.02)
    # The sum of the shear hardly shows a moment.
    assert last["obs_shear_n"] < 1.0
    taxels = snapshots(episode, "moment")
    assert {r["mobilised"] for r in taxels} == {0.5, 0.8, 0.95}
    assert len(taxels) == 3 * 64


def test_panel_shows_the_turn_of_an_off_centre_object() -> None:
    pytest.importorskip("matplotlib").use("Agg")
    episode = record_episode(load_config(Path("configs/tactile/offcentre_weak.toml")))
    angle = turned_angle(episode)
    assert math.degrees(np.nanmax(np.abs(angle))) == pytest.approx(19.3, abs=1.0)
    panel = TactilePanel(episode, scene=False, turning=True)
    panel.show(1.2)
    titles = [axes.get_title(loc="left") for axes in panel.figure.axes]
    assert "True turn of the object in the hand (degrees)" in titles


RESULTS = Path("results/phase_04b")


def _rows(name: str) -> list[dict[str, str]]:
    with (RESULTS / name).open(newline="") as stream:
        return list(csv.DictReader(stream))


def test_figures_are_drawn_from_the_committed_results(tmp_path: Path) -> None:
    pytest.importorskip("matplotlib")
    from tactile_intelligence.studies import turn_figures

    turn_figures.run(RESULTS, tmp_path)
    assert len(list(tmp_path.glob("*.png"))) == 8


def test_committed_study_keeps_the_failed_arm_check() -> None:
    """The verdicts of the reports. If one of these changes, so must the documents."""
    checks = {r["check"]: r["passed"] for r in _rows("design_arm_checks.csv")}
    assert checks["A2"] == "False"
    failed = {r["design"] for r in _rows("design_gates.csv") if r["passed"] == "False"}
    assert failed == {r["design"] for r in _rows("design_gates.csv")}
    verdict = json.loads((RESULTS / "turn_detection_summary.json").read_text())
    assert verdict["any_passes"] is False


def test_committed_lifts_agree_with_the_independent_reference() -> None:
    for row in _rows("offcentre_split.csv"):
        assert float(row["bench_over_reference"]) == pytest.approx(1.0, abs=0.03)
        assert float(row["bench_over_static"]) > 1.1


def test_committed_factors_show_no_numerical_cause() -> None:
    rows = _rows("offcentre_factors.csv")
    [nominal] = [float(r["largest_turn_mrad"]) for r in rows if r["factor"] == "nominal"]
    numerical = [r for r in rows if r["factor"] in ("contact solver", "timestep")]
    assert len(numerical) == 7
    for row in numerical:
        assert float(row["largest_turn_mrad"]) == pytest.approx(nominal, rel=0.03)


def test_evaluation_writes_both_targets_and_a_paired_comparison(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    train, tune = turning_set(0), turning_set(1)
    designs = frozen_designs(FROZEN)
    for name in NEW:
        made, *_ = design((name, {"none": (train, tune)}), variants)
        for condition in turn_detection.DESIGN_CONDITIONS:
            designs[condition, name] = made
    filters = {d["strict"].filter_name for d in designs.values()}
    conditions = (*turn_detection.DESIGN_CONDITIONS, *turn_detection.OTHER_CONDITIONS)
    fresh = turning_set(2)
    data = {(w, c, f): fresh for w in TurnSet for c in conditions for f in filters}
    monkeypatch.setattr(
        turn_detection,
        "_mobilised_reference",
        lambda part, *_: part.features[..., ALL_FEATURES.index("mobilised")].astype(np.float64),
    )
    turn_detection.evaluate(tmp_path, designs, data, tmp_path, workers=1)
    with (tmp_path / "turn_detection_comparison.csv").open(newline="") as stream:
        compared = list(csv.DictReader(stream))
    primary = [r for r in compared if r["primary"] == "True"]
    assert [(r["detector"], r["against"]) for r in primary] == [
        ("R2 rotational", "forces and moment")
    ]
    with (tmp_path / "turn_detection.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert {r["target"] for r in rows} == {"gross slip", "loss of hold"}
    assert any(r["condition"] == "privileged" for r in rows)


def test_curves_for_the_figures_follow_the_theory() -> None:
    rows = twist_curve(("6", FingertipConfig()))
    middle = rows[len(rows) // 2]
    assert middle["rig_mrad"] == pytest.approx(middle["brush_mrad"], rel=0.03)
    assert middle["closed_form_mrad"] == pytest.approx(middle["brush_mrad"], rel=0.15)
    lift = timeline(TurnCase(level="nominal", hold_s=0.2))
    assert abs(lift[-1]["turn_mrad"]) == pytest.approx(abs(lift[-1]["reference_mrad"]), rel=0.15)
    assert abs(lift[-1]["rigid_pads_mrad"]) < 0.01
