"""The Phase 04A studies on small or synthetic inputs, and their committed results."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import pytest

from tactile_intelligence.cli import main
from tactile_intelligence.config import SensorErrorConfig
from tactile_intelligence.detection.evaluation import EventClass, Truth
from tactile_intelligence.detection.features import FEATURES
from tactile_intelligence.detection.filters import FILTERS
from tactile_intelligence.experiments.slip_dataset import record_scenario, save
from tactile_intelligence.experiments.slip_scenarios import SlipSet, scenarios
from tactile_intelligence.experiments.tactile_episodes import preliminary_configs
from tactile_intelligence.experiments.trace import Trace
from tactile_intelligence.studies.grip_response import step_response
from tactile_intelligence.studies.signal_processing import characterise, timing
from tactile_intelligence.studies.slip_detection import (
    POINTS,
    design,
    evaluate_scores,
    event_rates,
    report_row,
    scores_of,
)
from tactile_intelligence.studies.slip_diagnosis import Cell, cells, run_ramp, separations
from tactile_intelligence.studies.slip_features import CONDITIONS, FeatureSet, extract, truth_of
from tactile_intelligence.studies.slip_truth import check_episode

NAN = float("nan")
RESULTS = Path("results/phase_04")


def synthetic(seed: int, episodes: int = 24) -> FeatureSet:
    """Half of the episodes slip at 2 s. The distribution announces it 200 ms ahead, the
    ratio does not, and one near miss in the others looks half as bad."""
    rng = np.random.default_rng(seed)
    time = 0.65 + 0.002 * np.arange(900)
    features = rng.normal(0, 0.02, (episodes, time.size, len(FEATURES)))
    truths = []
    for i in range(episodes):
        slips = i % 2 == 0
        rise = np.clip((time - 1.7) / 0.1, 0, 1) if slips else 0.5 * (np.abs(time - 1.2) < 0.05)
        features[i, :, FEATURES.index("limit_use")] += rise
        truths.append(
            Truth(0.65, 2.05, 2.0, 1.75, 2.05) if slips else Truth(0.65, 2.4, NAN, NAN, NAN)
        )
    shapes = [("cuboid", "cylinder", "sphere")[i // 2 % 3] for i in range(episodes)]
    return FeatureSet(
        features.astype(np.float32), truths, [str(i) for i in range(episodes)], shapes,
        ["x"] * episodes, np.full(episodes, 0.5),
        np.zeros((episodes, time.size), dtype=np.float32), 0.65,
    )  # fmt: skip


@pytest.mark.parametrize("name", ["D3 distribution", "D5 all"])
def test_design_finds_what_is_there_and_generalises(name: str) -> None:
    pairs = {n: (synthetic(0), synthetic(1)) for n in FILTERS}
    made, _, met = design((name, pairs))
    assert set(made) == set(met) == set(POINTS)
    assert met["strict"]
    fresh = synthetic(2)
    scored = evaluate_scores(
        scores_of(made["strict"].scorer, fresh), fresh, made["strict"].threshold
    )
    rates = event_rates(scored)
    # Not 1: among equal thresholds the protocol takes the highest, which has no reserve.
    assert rates["in_time"][0] > 0.8
    assert rates["false_per_min"][0] == 0
    row = report_row(scored, 50)
    assert row["events"] == row["warnable_events"] == 12
    assert row["in_time_low"] <= row["in_time"] <= row["in_time_high"]


def test_a_blind_detector_finds_nothing() -> None:
    pairs = {n: (synthetic(0), synthetic(1)) for n in FILTERS}
    made, _, _ = design(("control: normal force", pairs))
    fresh = synthetic(2)
    scored = evaluate_scores(
        scores_of(made["strict"].scorer, fresh), fresh, made["strict"].threshold
    )
    assert scored.samples["auroc"] == pytest.approx(0.5, abs=0.05)
    assert sum(e.event is EventClass.IN_TIME for e in scored.episodes) <= 4


@pytest.mark.parametrize(
    ("name", "noise", "lag"),
    [("none", 1.0, 0.0), ("moving average 30 ms", 15**-0.5, 14.0), ("exponential 5 ms", NAN, NAN)],
)
def test_filter_characteristics(name: str, noise: float, lag: float) -> None:
    row = characterise(name)
    assert row["noise_left"] <= 1.02
    if noise == noise:
        assert row["noise_left"] == pytest.approx(noise, rel=0.05)
        assert row["ramp_lag_ms"] == pytest.approx(lag)


def test_timing_reports_every_detector() -> None:
    rows = timing(120)
    assert len(rows) == 5
    assert all(0 < r["median_us"] <= r["p99_us"] for r in rows)


def test_the_bench_raises_its_grip_within_tens_of_milliseconds() -> None:
    index = [c.name.endswith("0.6-stable") for c in preliminary_configs()].index(True)
    row = step_response(index)
    assert 0 < row["reached_10_ms"] < row["reached_50_ms"] < row["reached_90_ms"] < 50


def test_removing_the_tilt_restores_separation_on_a_ball() -> None:
    ramps = [run_ramp((Cell("as in Phase 03", "sphere"), mu, 10.0)) for mu in (0.4, 0.8)]
    found = separations(ramps, SensorErrorConfig())
    assert found["uniformity"] > found["evenness"] + 0.2
    assert found["evenness, true contact axes"] > 0.9
    assert len(cells()) == len(set(cells()))


def test_label_checks_and_held_normal_force(tmp_path: Path) -> None:
    scenario = next(
        s
        for s in scenarios(SlipSet.TRAIN)
        if s.loading == "weak" and s.config.object.shape == "cuboid"
    )
    episode = record_scenario(scenario)
    row = check_episode(save(episode, tmp_path))
    assert row["gross"]
    assert row["utilisation_at_gross"] == pytest.approx(1, abs=0.05)
    assert truth_of(episode).slips
    ideal, held = (
        extract([episode], CONDITIONS[c], ["none"])["none"][0]
        for c in ("moderate", "moderate, normal force held")
    )
    change = FEATURES.index("normal_change")
    assert np.abs(held[:, change]).max() < np.abs(ideal[:, change]).max()


@pytest.mark.skipif(not RESULTS.exists(), reason="results not generated")
def test_committed_results_belong_to_these_scenarios() -> None:
    with (RESULTS / "slip_dataset.csv").open(newline="") as stream:
        index = {r["name"]: r for r in csv.DictReader(stream)}
    planned = {s.config.name: s for which in SlipSet for s in scenarios(which)}
    assert set(index) == set(planned)
    for name, scenario in planned.items():
        assert index[name]["loading"] == scenario.loading
        assert float(index[name]["grip_n"]) == pytest.approx(
            scenario.config.controller.target_force_n, rel=1e-5
        )


@pytest.mark.skipif(not RESULTS.exists(), reason="results not generated")
def test_figures_are_drawn_from_the_committed_results(tmp_path: Path) -> None:
    pytest.importorskip("matplotlib")
    from tactile_intelligence.studies import slip_figures

    slip_figures.run(RESULTS, tmp_path)
    assert len(list(tmp_path.glob("*.png"))) == 11


@pytest.mark.skipif(not RESULTS.exists(), reason="results not generated")
def test_listed_false_alarms_match_the_reported_rate() -> None:
    def rows(name: str) -> list[dict[str, str]]:
        with (RESULTS / name).open() as file:
            return list(csv.DictReader(file))

    listed = [
        r for r in rows("false_alarms.csv")
        if (r["condition"], r["detector"], r["point"]) == ("moderate", "D3 distribution", "risk")
    ]  # fmt: skip
    [reported] = [
        r for r in rows("detector_validation.csv")
        if (r["condition"], r["detector"], r["point"]) == ("moderate", "D3 distribution", "risk")
    ]  # fmt: skip
    far = sum(r["near_limit"] == "False" for r in listed)
    ratio = float(reported["unjustified_per_min"]) / float(reported["false_per_min"])
    assert far / len(listed) == pytest.approx(ratio, abs=1e-4)


def test_the_command_line_option_gives_the_taxels_errors(tmp_path: Path) -> None:
    noise = []
    for i, extra in enumerate(([], ["--moderate-errors"])):
        path = tmp_path / f"{i}.npz"
        main(["tactile", "configs/tactile/stable.toml", "--record", str(path), *extra])
        force = Trace.load(path).arrays["obs/tactile_normal_n"]
        noise.append(float(np.abs(np.diff(force[-400:-300, 0], axis=0)).max()))
    assert noise[0] < 0.002 < noise[1]
