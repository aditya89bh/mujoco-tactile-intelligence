"""Filters, features, detectors, event scoring, splits, and what a detector may see."""

from __future__ import annotations

import ast
import dataclasses
import itertools
import math
from pathlib import Path

import numpy as np
import pytest

from tactile_intelligence.config import GripperConfig, SensorErrorConfig
from tactile_intelligence.detection import filters
from tactile_intelligence.detection.detectors import (
    Alarm,
    DetectorDesign,
    ForceRatio,
    Logistic,
    RatioRate,
    ShearDistribution,
    SlipDetector,
    column,
    fit_logistic,
)
from tactile_intelligence.detection.evaluation import (
    EventClass,
    RankedSamples,
    Samples,
    Truth,
    alarm_starts,
    choose_threshold,
    collect_samples,
    interval,
    resample_weights,
    sample_rates,
    score_alarms,
)
from tactile_intelligence.detection.features import (
    AGGREGATE,
    FEATURES,
    NORMAL_ONLY,
    FeatureExtractor,
    slip_progress,
)
from tactile_intelligence.experiments.scenarios import SPLIT_SIZE, Split
from tactile_intelligence.experiments.slip_dataset import (
    SlipEpisode,
    digest,
    find_events,
    load,
    record_scenario,
    reported_frames,
    save,
)
from tactile_intelligence.experiments.slip_scenarios import (
    SET_SIZE,
    Loading,
    SlipScenario,
    SlipSet,
    sample_slip_scenario,
    scenarios,
)
from tactile_intelligence.interfaces import (
    FingertipForce,
    FloatArray,
    Observation,
    TactileFrame,
    TactileSource,
)
from tactile_intelligence.simulation.taxels import taxel_grid
from tactile_intelligence.studies.slip_detection import (
    LOGISTIC_INPUTS,
    load_designs,
    save_designs,
)

NAN = float("nan")
PLACES = taxel_grid(8, GripperConfig().pad_half_size_m[1:])
SOURCE = Path(__file__).parents[1] / "src/tactile_intelligence"


# --- Filters


@pytest.mark.parametrize("name", list(filters.FILTERS))
def test_filters_are_causal(name: str) -> None:
    rng = np.random.default_rng(0)
    first = rng.normal(size=(80, 3))
    second = first.copy()
    second[50:] += rng.normal(size=(30, 3))
    one, two = filters.FILTERS[name](), filters.FILTERS[name]()
    a = np.array([one.update(x) for x in first])
    b = np.array([two.update(x) for x in second])
    np.testing.assert_array_equal(a[:50], b[:50])
    assert not np.allclose(a[50:], b[50:])


@pytest.mark.parametrize("name", list(filters.FILTERS))
def test_filters_keep_a_constant_from_the_first_sample(name: str) -> None:
    chosen = filters.FILTERS[name]()
    for _ in range(40):
        np.testing.assert_allclose(chosen.update(np.array([3.0, -2.0])), [3.0, -2.0])


def test_filters_match_their_definitions() -> None:
    signal = np.random.default_rng(1).normal(size=30)
    average, median = filters.MovingAverage(4), filters.Median(5)
    smooth, slope = filters.SavitzkyGolay(8, 2), filters.SavitzkyGolay(8, 2, 1)
    for value in signal:
        found = [f.update(np.array([value]))[0] for f in (average, median, smooth, slope)]
    fit = np.polyfit(np.arange(-7, 1), signal[-8:], 2)
    np.testing.assert_allclose(
        found, [signal[-4:].mean(), np.median(signal[-5:]), fit[2], fit[1]], atol=1e-9
    )


def test_low_pass_has_its_cutoff_at_three_decibels() -> None:
    low = filters.LowPass(0.08)
    wave = np.sin(2 * np.pi * 0.08 * np.arange(1000))
    out = np.array([low.update(np.array([v]))[0] for v in wave])
    assert out[500:].std() / wave[500:].std() == pytest.approx(1 / math.sqrt(2), rel=0.01)


def test_noise_floor_and_rolling_deviation() -> None:
    noise = np.random.default_rng(2).normal(5, 0.3, size=(400, 2))
    floor, rolling = filters.NoiseFloor(), filters.RollingDeviation(50)
    for row in noise:
        deviation, recent = floor.update(row), rolling.update(row)
    np.testing.assert_allclose(deviation, noise.std(axis=0))
    np.testing.assert_allclose(recent, noise[-50:].std(axis=0))


def test_spatial_smoothing_keeps_a_uniform_map() -> None:
    maps = np.ones((2, 64, 3))
    np.testing.assert_allclose(filters.smooth_over_neighbours(maps, 8), maps)
    maps = np.zeros((64, 1))
    maps[27] = 1.0
    assert filters.smooth_over_neighbours(maps, 8)[27, 0] == pytest.approx(0.25)


@pytest.mark.parametrize(
    "make",
    [
        lambda: filters.MovingAverage(0),
        lambda: filters.Exponential(0),
        lambda: filters.LowPass(0.5),
        lambda: filters.SavitzkyGolay(3, 3),
    ],
)
def test_impossible_filters_are_rejected(make: object) -> None:
    with pytest.raises(ValueError, match=r"window|constant|cutoff|need"):
        make()  # type: ignore[operator]


# --- Features


def pressed(tilt: float = 0.0, friction: float = 0.5, shift: float = 1.0) -> FloatArray:
    """One fingertip of the brush model: spring shear up to the friction limit.

    ``shift`` is the displacement of the object as a share of that at gross slip.
    """
    distance2 = (PLACES**2).sum(axis=1)
    normal = np.maximum(1 - distance2 / 0.008**2, 0.0)
    shear = np.minimum(shift * friction, friction * normal) + tilt * normal * PLACES[:, 1] / 0.01
    return np.column_stack([normal, np.zeros(64), np.where(normal > 0, shear, 0.0)])


def features_after(*history: FloatArray, hold: int = 40) -> dict[str, float]:
    extractor = FeatureExtractor(PLACES)
    valid = np.ones((1, 2, 64), dtype=np.bool_)
    grasp = pressed(shift=0.0)
    extractor.observe(np.zeros((1, 2, 64, 3)), valid, unloaded=True)
    extractor.observe(np.stack([grasp, grasp])[None], valid)
    extractor.start()
    for frame, _ in itertools.product(history, range(hold)):
        out = extractor.update(np.stack([frame, frame])[None], valid)[0]
    return dict(zip(FEATURES, out.tolist(), strict=True))


@pytest.mark.parametrize("friction", [0.3, 0.8])
def test_distribution_features_reach_one_in_gross_slip_for_any_friction(friction: float) -> None:
    gross = features_after(pressed(friction=friction, shift=2.0))
    early = features_after(pressed(friction=friction, shift=0.2))
    assert gross["ratio"] == pytest.approx(friction)
    for name in ("progress", "uniformity", "evenness", "edge_activity", "limit_use"):
        assert gross[name] == pytest.approx(1.0, abs=1e-6), name
    assert early["limit_use"] < 0.6
    assert early["uniformity"] < 0.7


def test_a_tilted_contact_spoils_evenness_but_not_the_corrected_features() -> None:
    ball = features_after(pressed(tilt=0.2, friction=0.4, shift=2.0))
    assert ball["evenness"] < 0.7
    assert ball["uniformity"] == pytest.approx(1.0, abs=1e-5)
    assert ball["limit_use"] == pytest.approx(1.0, abs=1e-5)


def test_limit_use_remembers_the_friction_after_unloading() -> None:
    """After a peak the pattern may look uniform. Only the memory of the peak tells it apart."""
    peak = pressed(friction=0.5, shift=0.9)
    eased = pressed(friction=0.2, shift=2.0)
    after = features_after(peak, eased)
    assert after["uniformity"] == pytest.approx(1.0, abs=1e-6)
    assert after["limit_use"] < 0.5


def test_aggregate_features_cannot_see_the_distribution() -> None:
    even, uneven = pressed(shift=0.5), pressed(shift=0.5)
    uneven[:, 1:] = 0.0
    loaded = uneven[:, 0] > 0
    uneven[loaded, 2] = even[:, 2].sum() * uneven[loaded, 0] / uneven[:, 0].sum()
    a, b = features_after(even), features_after(uneven)
    for name in AGGREGATE:
        assert a[name] == pytest.approx(b[name], abs=1e-9)
    assert abs(a["uniformity"] - b["uniformity"]) > 0.1


def test_features_survive_empty_and_dead_frames() -> None:
    extractor = FeatureExtractor(PLACES)
    nothing, valid = np.zeros((1, 2, 64, 3)), np.ones((1, 2, 64), dtype=np.bool_)
    extractor.observe(nothing, valid, unloaded=True)
    extractor.start()
    frame = np.stack([pressed(), pressed()])[None]
    for values, mask in ((nothing, valid), (frame, ~valid), (-frame, valid), (frame, valid)):
        assert np.isfinite(extractor.update(values, mask)).all()


def test_the_extractor_must_be_started() -> None:
    extractor = FeatureExtractor(PLACES)
    with pytest.raises(RuntimeError, match="observe"):
        extractor.start()
    with pytest.raises(RuntimeError, match="start"):
        extractor.update(np.zeros((1, 2, 64, 3)), np.ones((1, 2, 64), dtype=np.bool_))


def test_equal_pressure_gives_no_progress() -> None:
    loaded = np.ones(9, dtype=np.bool_)
    assert slip_progress(np.ones(9), np.full(9, 0.3), loaded) == 0


# --- Detectors


def feature_row(**values: float) -> FloatArray:
    row = np.zeros(len(FEATURES))
    for name, value in values.items():
        row[FEATURES.index(name)] = value
    return row


def test_simple_scores() -> None:
    row = feature_row(ratio=0.3, ratio_rate=-2.0, limit_use=0.6, limit_use_rate=4.0)
    assert ForceRatio().score(row) == 0.3
    assert RatioRate().score(row) == 0.0
    assert ShearDistribution().score(row) == 0.6
    assert ShearDistribution(lead_s=0.05).score(row) == pytest.approx(0.8)


def test_logistic_regression_recovers_known_coefficients() -> None:
    rng = np.random.default_rng(3)
    features = rng.normal(size=(40_000, len(FEATURES)))
    logit = 1.5 * column(features, "ratio") - 0.7 * column(features, "progress") - 1.0
    label = (rng.random(len(features)) < 1 / (1 + np.exp(-logit))).astype(np.float64)
    fitted = fit_logistic(features, label, ("ratio", "progress"), 1e-6)
    np.testing.assert_allclose(fitted.weights, [1.5, -0.7], atol=0.06)
    assert fitted.intercept == pytest.approx(-1.0, abs=0.05)


def test_logistic_regression_edge_cases() -> None:
    features = np.zeros((10, len(FEATURES)))
    label = np.r_[np.zeros(5), np.ones(5)]
    # A constant column has no scale; separable data has no finite solution without penalty.
    constant = fit_logistic(features, label, ("ratio",), 1e-3)
    assert constant.weights == (0.0,)
    features[5:, 0] = 1.0
    assert np.isfinite(fit_logistic(features, label, ("ratio",), 1e-3).weights).all()
    with pytest.raises(ValueError, match="both classes"):
        fit_logistic(features, np.zeros(10), ("ratio",), 1e-3)
    with pytest.raises(ValueError, match="penalty"):
        fit_logistic(features, label, ("ratio",), 0.0)


def test_alarm_confirms_holds_and_merges() -> None:
    alarm = Alarm(1.0)
    scores = [0, 1.1, 0, 1.1, 1.1, 0.95, 0.8, *[0] * 10, 1.2, 1.2, 0, *[0] * 30, 2, 2]
    states = [alarm.update(s) for s in scores]
    on, starts = (np.flatnonzero([bool(s[i]) for s in states]) for i in (0, 1))
    assert on[0] == 4  # confirmed by a second sample
    assert 5 in on  # held above 90 % of the threshold
    assert 6 not in on
    assert starts.tolist() == [4, len(scores) - 1]  # the one after 20 ms is the same alarm


# --- Scoring


def truth(gross: float = 2.0, near: float = 1.8) -> Truth:
    return Truth(0.5, 2.05 if gross == gross else 3.0, gross, near, NAN, ((1.0, 1.1),))


@pytest.mark.parametrize(
    ("starts", "kind", "false"),
    [
        ([1.9], EventClass.IN_TIME, 0),
        ([1.95], EventClass.IN_TIME, 0),
        ([1.96], EventClass.LATE, 0),
        ([2.0], EventClass.AFTER, 0),
        ([2.2], EventClass.MISSED, 0),
        ([1.4], EventClass.MISSED, 1),  # too early is a false alarm, not a detection
        ([1.4, 1.7, 1.99], EventClass.IN_TIME, 1),
        ([], EventClass.MISSED, 0),
    ],
)
def test_event_classes(starts: list[float], kind: EventClass, false: int) -> None:
    scored = score_alarms(starts, truth())
    assert (scored.event, len(scored.false_alarms)) == (kind, false)


def test_every_alarm_is_false_without_slip_but_some_are_justified() -> None:
    scored = score_alarms([0.6, 1.05, 2.9, 3.5], truth(NAN, NAN))
    assert scored.event is None
    assert scored.false_alarms == (0.6, 1.05, 2.9)
    assert scored.unjustified == 2


def test_an_alarm_that_never_ends_detects_nothing() -> None:
    [starts] = alarm_starts(np.ones((1, 1000)), np.array([0.5]), 0.5)
    scored = score_alarms(starts[0], truth())
    assert (scored.event, len(scored.false_alarms)) == (EventClass.MISSED, 1)


def test_warnable_needs_time_near_the_limit() -> None:
    assert truth().warnable
    assert not truth(near=1.96).warnable
    assert not truth(NAN, NAN).warnable
    assert truth().quiet_s == pytest.approx(1.0)


def test_sample_labels_open_before_the_event() -> None:
    samples = collect_samples(np.zeros((1, 1000)), [truth()], 0.5)
    assert samples.positive.sum() == 76  # 100 ms before the event to 50 ms after it
    visible = collect_samples(np.zeros((1, 1000)), [truth(near=1.96)], 0.5, visible_only=True)
    assert visible.positive.sum() == 46


def test_areas_match_direct_counts_and_weights_match_repetition() -> None:
    rng = np.random.default_rng(4)
    score = np.round(rng.random(300), 1)  # many ties
    positive = rng.random(300) < 0.2 + 0.4 * score
    samples = Samples(score, positive, np.repeat(np.arange(10), 30))
    roc, _ = RankedSamples(samples).areas()
    pairs = score[positive][:, None] - score[~positive][None]
    assert roc == pytest.approx((pairs > 0).mean() + 0.5 * (pairs == 0).mean())
    weights = np.array([2, 0, 1, 1, 3, 0, 1, 1, 1, 0], dtype=np.float64)
    index = np.concatenate([np.flatnonzero(samples.episode == e) for e in range(10)
                            for _ in range(int(weights[e]))])  # fmt: skip
    repeated = Samples(score[index], positive[index], np.zeros(len(index), dtype=np.intp))
    assert RankedSamples(samples).areas(weights) == pytest.approx(RankedSamples(repeated).areas())
    perfect = Samples(positive.astype(np.float64), positive, samples.episode)
    assert RankedSamples(perfect).areas() == (1.0, 1.0)


def test_areas_without_both_classes_are_undefined() -> None:
    none = Samples(np.ones(4), np.zeros(4, dtype=np.bool_), np.zeros(4, dtype=np.intp))
    assert np.isnan(RankedSamples(none).areas()).all()
    assert sample_rates(none, 2.0)["precision"] == 0
    assert np.isnan(interval(np.array([NAN]))).all()


def test_threshold_rule_prefers_warnings_within_the_false_alarm_limit() -> None:
    times = 0.5 + 0.002 * np.arange(1000)
    slip = np.where(times > 1.8, 1.0, 0.0)
    near_miss = np.where((times > 1.0) & (times < 1.05), 0.7, 0.0)
    scores = np.stack([slip, near_miss])
    truths = [truth(), dataclasses.replace(truth(NAN, NAN), until_s=2.5)]
    threshold, met = choose_threshold(scores, truths, 0.5)
    assert met
    assert threshold > 0.7
    # If the near miss always scores higher, no threshold qualifies, and the rule says so.
    _, met = choose_threshold(np.stack([0.5 * slip, near_miss]), truths, 0.5)
    assert not met


def test_resampling_draws_whole_episodes() -> None:
    weights = resample_weights(7, 50)
    assert (weights.sum(axis=1) == 7).all()
    np.testing.assert_array_equal(weights, resample_weights(7, 50))


# --- Data and separation


def test_sets_are_disjoint_balanced_and_separate_from_the_controller_splits() -> None:
    seeds = [s.seed for which in SlipSet for s in scenarios(which)]
    assert len(set(seeds)) == len(seeds) == sum(SET_SIZE.values())
    digests = [s.config.digest for which in SlipSet for s in scenarios(which)]
    assert len(set(digests)) == len(digests)
    # Seeds alone could coincide with controller seeds, so the stream has its own key.
    assert max(seeds) < len(Split) * SPLIT_SIZE
    for which in SlipSet:
        cells = [(s.loading, s.config.object.shape) for s in scenarios(which)]
        assert len({cells.count(c) for c in cells}) == 1
        assert len(set(cells)) == 27


def test_shifted_sets_leave_the_training_range() -> None:
    trained = [s.config for s in scenarios(SlipSet.TRAIN)]
    top = max(c.object.friction for c in trained)
    assert min(s.config.object.friction for s in scenarios(SlipSet.ROUGH)) > top
    heaviest = max(c.object.mass_kg for c in trained)
    assert min(s.config.object.mass_kg for s in scenarios(SlipSet.HEAVY)) > heaviest


def test_scenarios_repeat_exactly_and_bad_indices_fail() -> None:
    assert sample_slip_scenario(SlipSet.TUNE, 5) == sample_slip_scenario(SlipSet.TUNE, 5)
    with pytest.raises(ValueError, match="scenarios"):
        sample_slip_scenario(SlipSet.TUNE, SET_SIZE[SlipSet.TUNE])


def test_detection_code_cannot_reach_privileged_state() -> None:
    allowed = {
        "tactile_intelligence.interfaces",
        "tactile_intelligence.detection.detectors",
        "tactile_intelligence.detection.features",
        "tactile_intelligence.detection.filters",
    }
    for path in (SOURCE / "detection").glob("*.py"):
        for node in ast.walk(ast.parse(path.read_text())):
            names = [node.module or ""] if isinstance(node, ast.ImportFrom) else []
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            for name in names:
                assert not name.startswith("mujoco")
                assert not name.startswith("tactile_intelligence") or name in allowed, path


def test_only_the_control_reads_the_normal_force_alone() -> None:
    for name, inputs in LOGISTIC_INPUTS.items():
        assert bool(set(inputs) & set(NORMAL_ONLY)) == name.startswith("control")


def test_events_need_the_carry_phase() -> None:
    time = 0.002 * np.arange(1000)
    carry = time >= 0.5
    state = np.where(time > 1.5, 3.0, 2.0)
    use = np.where((time > 0.6) & (time < 0.7) | (time > 1.3), 0.9, 0.5)
    moved = np.where(time > 1.55, 0.002, 0.0)
    events = find_events(time, carry, state, np.full(1000, 0.6), use, moved, None)
    assert events.partial_s == pytest.approx(0.5)
    assert events.gross_s == pytest.approx(1.502)
    assert events.near_limit_s == pytest.approx(1.302)  # the last stretch, not the first
    assert events.failure_s == events.scored_until_s == pytest.approx(1.552)


@pytest.fixture(scope="module")
def shocked() -> tuple[SlipScenario, SlipEpisode]:
    scenario = next(s for s in scenarios(SlipSet.TRAIN) if s.loading is Loading.OVERLOAD)
    return scenario, record_scenario(scenario)


def test_recording_repeats_and_survives_a_round_trip(
    shocked: tuple[SlipScenario, SlipEpisode], tmp_path: Path
) -> None:
    scenario, episode = shocked
    assert digest(record_scenario(scenario)) == digest(episode)
    again = load(save(episode, tmp_path))
    assert digest(again) == digest(episode)
    assert again.events == episode.events


def test_the_online_detector_equals_the_batch_and_ignores_the_future(
    shocked: tuple[SlipScenario, SlipEpisode],
) -> None:
    _, episode = shocked
    reported, valid = reported_frames(episode, SensorErrorConfig(noise_n=0.005, delay_s=0.01))
    values = reported.astype(np.float64)
    made = DetectorDesign(ShearDistribution(), "exponential 5 ms", 0.7)
    online, scores, starts = SlipDetector(made), [], []
    stop = 900
    for step in range(stop):
        frames = [
            TactileFrame(
                0.0, TactileSource.TAXEL_ARRAY, PLACES, 1.0,
                values[step, f, :, 0], values[step, f, :, 1:], valid[step, f],
            )
            for f in (0, 1)
        ]  # fmt: skip
        force = FingertipForce(0.0, (0.0, 0.0))
        seen = Observation(step * 0.002, 0.0, 0.0, force, force, (frames[0], frames[1]))
        out = online.update(seen, unloaded=step < episode.grasp, carrying=step >= episode.start)
        assert (out is None) == (step < episode.start)
        if out is not None:
            scores.append(out.score)
            if out.started:
                starts.append(step * 0.002)

    pair = np.stack([values, values])
    # The other grasp in the batch has another future and must not matter.
    pair[1, 700:] = 0.0
    extractor = FeatureExtractor(PLACES, filters.FILTERS[made.filter_name])
    mask = np.stack([valid, valid])
    for step in range(episode.start):
        extractor.observe(pair[:, step], mask[:, step], unloaded=step < episode.grasp)
    extractor.start()
    batch = np.stack(
        [
            made.scorer.score(extractor.update(pair[:, k], mask[:, k]))
            for k in range(episode.start, stop)
        ],
        axis=1,
    )
    np.testing.assert_allclose(batch[0], scores, atol=1e-12)
    np.testing.assert_allclose(batch[1, : 700 - episode.start], scores[: 700 - episode.start])
    [found] = alarm_starts(batch, np.array([made.threshold]), episode.start * 0.002)
    assert found[0] == pytest.approx(starts)


def test_reported_frames_are_paired_and_mark_dead_taxels(
    shocked: tuple[SlipScenario, SlipEpisode],
) -> None:
    _, episode = shocked
    ideal, valid = reported_frames(episode, SensorErrorConfig())
    # Zeroing the sensor in mid-air removes at most the taxels' tiny inertial reading.
    np.testing.assert_allclose(ideal, episode.frames, atol=1e-3)
    assert valid.all()
    errors = SensorErrorConfig(noise_n=0.01)
    np.testing.assert_array_equal(
        reported_frames(episode, errors)[0], reported_frames(episode, errors)[0]
    )
    broken, valid = reported_frames(episode, SensorErrorConfig(), dead_taxels=5)
    assert ((~valid).sum(axis=-1) == 5).all()
    assert (broken[~valid] == 0).all()


def test_a_logistic_score_is_a_probability() -> None:
    model = Logistic(("ratio",), (0.0,), (1.0,), (1e6,), 0.0)
    scores = model.score(np.stack([feature_row(ratio=r) for r in (-1.0, 0.0, 1.0)]))
    assert np.isfinite(scores).all()
    assert scores[0] < 1e-9 < scores[1] == 0.5 < scores[2]


def test_designs_survive_a_round_trip(tmp_path: Path) -> None:
    fitted = Logistic(("ratio", "progress"), (0.1, 0.2), (1.0, 2.0), (0.3, 0.4), -1.0)
    strict = DetectorDesign(fitted, "median 10 ms", 0.9)
    risk = dataclasses.replace(strict, threshold=0.7)
    save_designs(tmp_path / "d.json", {("moderate", "D5 all"): {"strict": strict, "risk": risk}})
    assert load_designs(tmp_path / "d.json", "moderate") == {"D5 all": strict}
    assert load_designs(tmp_path / "d.json", "moderate", "risk") == {"D5 all": risk}
    assert load_designs(tmp_path / "d.json", "ideal") == {}


def test_local_share_of_the_limit_marks_the_sliding_edge() -> None:
    extractor = FeatureExtractor(PLACES)
    valid = np.ones((1, 2, 64), dtype=np.bool_)
    grasp, partly = pressed(shift=0.0), pressed(shift=0.5)
    extractor.observe(np.zeros((1, 2, 64, 3)), valid, unloaded=True)
    extractor.observe(np.stack([grasp, grasp])[None], valid)
    extractor.start()
    for _ in range(3):
        extractor.update(np.stack([partly, partly])[None], valid)
    assert extractor.local_limit_use is not None
    share = extractor.local_limit_use[0, 0]
    slides = (partly[:, 0] > 0.05) & (partly[:, 0] < 0.45)
    rests = partly[:, 0] > 0.55
    assert share[slides].min() > share[rests].max()
    assert share[slides].min() > 0.95
