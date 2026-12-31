"""Scenarios, outcome rules and statistics of the comparison of adaptive controllers."""

from __future__ import annotations

import dataclasses
import math
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from tactile_intelligence.analysis.curves import (
    Runs,
    advantage,
    compare_exposure,
    compare_success,
    curve,
    exposure_for,
    power,
    resamples,
    success_at,
)
from tactile_intelligence.controllers.adaptive import ScheduledForceController
from tactile_intelligence.experiments import adaptive_batch
from tactile_intelligence.experiments.adaptive_batch import (
    C1,
    INNER,
    YOKED_DIST,
    Laws,
    derangement,
    run_task,
)
from tactile_intelligence.experiments.adaptive_batch import Task as BatchTask
from tactile_intelligence.experiments.adaptive_episodes import _outcome, run_adaptive
from tactile_intelligence.experiments.adaptive_scenarios import (
    ADAPTIVE_SIZE,
    LARGEST_LEVER_M,
    LARGEST_NEED_N,
    MODERATE_ERRORS,
    AdaptiveSet,
    Load,
    needed_grip,
    needed_over_time,
    oracle_schedule,
    sample_adaptive,
)
from tactile_intelligence.experiments.turn_scenarios import static_grip
from tactile_intelligence.interfaces import FloatArray
from tactile_intelligence.studies.adaptive_benchmark import runs_of
from tactile_intelligence.studies.tactile_calibration import IMPERFECT


def test_sensor_errors_are_those_of_the_earlier_phases() -> None:
    assert MODERATE_ERRORS == IMPERFECT


@pytest.mark.parametrize("which", list(AdaptiveSet))
def test_a_third_is_undisturbed_and_loadings_are_balanced(which: AdaptiveSet) -> None:
    scenarios = [sample_adaptive(which, i) for i in range(ADAPTIVE_SIZE[which])]
    loads = Counter(s.load for s in scenarios)
    assert loads[Load.NONE] == len(scenarios) // 3
    assert len({n for k, n in loads.items() if k is not Load.NONE}) == 1
    shapes = Counter(s.config.object.shape for s in scenarios)
    assert max(shapes.values()) - min(shapes.values()) <= 9
    assert len({s.config.digest for s in scenarios}) == len(scenarios)


def test_the_sets_share_no_scenario_and_repeat_exactly() -> None:
    seen: set[str] = set()
    for which in AdaptiveSet:
        digests = {sample_adaptive(which, i).config.digest for i in range(ADAPTIVE_SIZE[which])}
        assert not seen & digests
        seen |= digests
    assert sample_adaptive(AdaptiveSet.TUNE, 7) == sample_adaptive(AdaptiveSet.TUNE, 7)
    with pytest.raises(ValueError):
        sample_adaptive(AdaptiveSet.PILOT, 90)


def test_disturbances_need_what_the_protocol_says() -> None:
    for index in range(ADAPTIVE_SIZE[AdaptiveSet.PILOT]):
        scenario = sample_adaptive(AdaptiveSet.PILOT, index)
        config = scenario.config
        _, needed = needed_over_time(config)
        rest = config.object.mass_kg * 9.81 / (2 * config.object.friction)
        # Up to 3 times the lift's need, which is 1.16 times that at rest.
        assert 0.99 * rest <= needed.max() <= min(3.0 * 1.17 * rest, LARGEST_NEED_N) * 1.01
        if scenario.load not in (Load.NONE, Load.OFF_CENTRE):
            assert needed.max() > 1.25 * rest
        lever = abs(config.object.centre_of_mass_shift_m[1])
        assert lever <= LARGEST_LEVER_M[config.object.shape]
        assert (lever > 0) == (scenario.load is Load.OFF_CENTRE)


def test_the_needed_grip_agrees_with_the_brush_model() -> None:
    config = sample_adaptive(AdaptiveSet.PILOT, 0).config
    skin, obj = config.fingertip, config.object
    assert skin is not None
    for load, lever in ((4.0, 0.0), (4.0, 0.003), (3.0, 0.008)):
        reference = static_grip(skin, obj, load, lever)
        assert needed_grip(skin, obj, load, load * lever) == pytest.approx(reference, rel=0.1)


def test_the_oracle_looks_ahead_and_never_below_the_need() -> None:
    config = sample_adaptive(AdaptiveSet.PILOT, 4).config  # sudden shear
    time, needed = needed_over_time(config)
    schedule = oracle_schedule(config, 1.0)
    planned = np.array([schedule(t + 1e-6) for t in time.tolist()])
    assert (planned >= needed - 1e-9).all()
    jump = int(np.argmax(np.diff(needed)))
    assert planned[jump - 15] == pytest.approx(needed[jump + 1], rel=0.05)


def test_donors_are_a_derangement_within_each_loading() -> None:
    groups = [str(sample_adaptive(AdaptiveSet.TUNE, i).load) for i in range(135)]
    donors = derangement(groups)
    assert sorted(donors) == list(range(135))
    assert all(d != i and groups[d] == groups[i] for i, d in enumerate(donors))
    assert donors == derangement(groups)
    with pytest.raises(ValueError):
        derangement(["a", "a", "b"])


def _series(force: FloatArray, setpoint: float) -> dict[str, FloatArray]:
    n = len(force)
    return {
        "time_s": 0.002 * np.arange(n),
        "force_n": force,
        "setpoint_n": np.full(n, setpoint),
        "mobilised": np.zeros(n),
        "shift_m": np.zeros(n),
        "turn_rad": np.zeros(n),
        "effort_n": force,
    }


def test_an_early_drop_does_not_look_gentle() -> None:
    config = sample_adaptive(AdaptiveSet.PILOT, 0).config
    held = _outcome(_series(np.full(950, 8.0), 8.0), 0, 0.002, config)
    force = np.full(110, 8.0)
    force[100:] = 0.0
    dropped = _outcome(_series(force, 8.0), 10, 0.002, config)
    assert held["exposure_n"] == pytest.approx(8.0)
    assert held["kept_0.05"] and held["failure_s"] is None
    assert not dropped["kept_0.05"] and not dropped["kept_0.2"]
    # Same force until the drop: same exposure. Counting zeros would give 0.84 N.
    assert dropped["exposure_n"] == pytest.approx(8.0)
    assert dropped["exposure_zero_n"] == pytest.approx(8.0 * 100 / 950)
    assert dropped["before_failure_n"] == pytest.approx(8.0)
    assert dropped["failure_s"] == pytest.approx(0.2)


def test_angles_and_shifts_decide_success_separately() -> None:
    config = sample_adaptive(AdaptiveSet.PILOT, 0).config
    series = _series(np.full(950, 8.0), 8.0)
    series["turn_rad"][500:] = 0.07
    turned = _outcome(series, 0, 0.002, config)
    assert (turned["kept_0.05"], turned["kept_0.1"]) == (False, True)
    series["shift_m"][700:] = 0.0011
    assert not _outcome(series, 0, 0.002, config)["kept_0.2"]
    assert turned["failure_s"] == pytest.approx(1.0)


def test_a_rise_counts_as_unnecessary_only_while_friction_has_reserves() -> None:
    config = sample_adaptive(AdaptiveSet.PILOT, 0).config
    series = _series(np.full(950, 8.0), 8.0)
    series["setpoint_n"][500:] = 10.0
    assert _outcome(series, 0, 0.002, config)["unnecessary_per_min"] > 0
    series["mobilised"][480:560] = 0.95
    assert _outcome(series, 0, 0.002, config)["unnecessary_per_min"] == 0


LINE = Runs(
    np.array([[2.0] * 4, [6.0] * 4, [10.0] * 4]), np.array([[0.0] * 4, [1, 1, 0, 0], [1.0] * 4])
)


def test_curves_interpolate_and_never_extrapolate() -> None:
    assert success_at(LINE, 4.0)[0] == pytest.approx(0.25)
    assert success_at(LINE, 10.0)[0] == 1.0
    assert math.isnan(success_at(LINE, 11.0)[0]) and math.isnan(success_at(LINE, 1.0)[0])
    assert exposure_for(LINE, 0.75)[0] == pytest.approx(8.0)
    above = Runs(LINE.exposure_n[1:], LINE.success[1:])
    assert math.isnan(exposure_for(above, 0.4)[0])
    never = Runs(LINE.exposure_n[:2], LINE.success[:2])
    assert math.isnan(exposure_for(never, 0.8)[0])


def test_settings_may_come_in_any_order() -> None:
    shuffled = Runs(LINE.exposure_n[[2, 0, 1]], LINE.success[[2, 0, 1]])
    np.testing.assert_array_equal(curve(shuffled)[0], curve(LINE)[0])
    assert success_at(shuffled, 4.0)[0] == success_at(LINE, 4.0)[0]


def _simulated(shift: float, seed: int, n: int = 270) -> tuple[Runs, Runs]:
    """Two controllers on the same scenarios; the second needs ``shift`` more force."""
    rng = np.random.default_rng(seed)
    need = rng.uniform(2, 30, n)
    forces = np.array([4, 6, 9, 13, 18, 26, 38.0])
    exposure = np.repeat(forces[:, None], n, axis=1)
    noise = rng.normal(0, 1.5, (2, 7, n))
    return tuple(  # type: ignore[return-value]
        Runs(exposure, (exposure > need + extra + noise[k]).astype(float))
        for k, extra in enumerate((0.0, shift))
    )


def test_a_real_difference_is_found_and_no_difference_is_not() -> None:
    weights = resamples(270, 2000)
    better, worse = _simulated(5.0, 1)
    found = compare_success(better, worse, 15.0, weights)
    assert found.low > 0 and found.p < 0.05
    assert found.value == pytest.approx(5 / 28, abs=0.06)
    assert compare_exposure(better, worse, 0.6, weights).high < 0
    one, other = _simulated(0.0, 2)
    same = compare_success(one, other, 15.0, weights)
    assert same.low < 0 < same.high and same.p > 0.05
    assert advantage(better, better) == pytest.approx(0.0)
    assert advantage(better, worse) > 0.05


def test_false_positives_stay_near_five_percent() -> None:
    weights = resamples(270, 400)
    hits = sum(
        compare_success(*_simulated(0.0, 100 + s), 15.0, weights).p < 0.05 for s in range(150)
    )
    assert hits <= 15


def test_not_significant_is_not_equivalent() -> None:
    one, other = _simulated(0.0, 8, n=30)
    few = compare_success(one, other, 15.0, resamples(30, 2000))
    assert few.p > 0.05 and not few.equivalent(0.10)
    same = compare_success(one, one, 15.0, resamples(30, 2000))
    assert same.equivalent(0.10) and same.p == 1.0


def test_a_comparison_outside_a_curve_is_refused() -> None:
    better, worse = _simulated(5.0, 1)
    refused = compare_success(better, worse, 50.0, resamples(270, 200))
    assert math.isnan(refused.low) and math.isnan(refused.p) and refused.covered == 0


def test_resampling_keeps_scenarios_paired() -> None:
    """Bootstrap of a paired difference is narrower than of independent samples."""
    weights = resamples(270, 2000)
    better, worse = _simulated(2.0, 5)
    paired = compare_success(better, worse, 15.0, weights)
    a, b = success_at(better, 15.0, weights), success_at(worse, 15.0, weights[::-1])
    independent = np.quantile(a - b, 0.975) - np.quantile(a - b, 0.025)
    assert paired.high - paired.low < 0.8 * independent


def test_incomplete_results_are_refused() -> None:
    rows = [
        {"controller": "a", "setting": s, "scenario": i, "exposure_n": 1.0, "kept_0.05": True}
        for s in (1.0, 2.0)
        for i in range(3)
    ]
    assert runs_of(rows, "a").success.shape == (2, 3)
    with pytest.raises(ValueError):
        runs_of(rows[:-1], "a")
    with pytest.raises(ValueError):
        runs_of([*rows, rows[0]], "a")


@pytest.mark.physics
def test_episodes_repeat_exactly_and_report_their_scenario() -> None:
    task = BatchTask(AdaptiveSet.PILOT, 4, C1, 9.0, Laws())
    first, _ = run_task(task)
    assert first == run_task(task)[0]
    assert (first["scenario"], first["load"], first["family"]) == (4, "sudden shear", "sudden")
    yoked = dataclasses.replace(
        task, controller=YOKED_DIST, donated=((0.2, 2.0),), donor=13, setting=9.0
    )
    row, steps = run_task(yoked)
    np.testing.assert_allclose(steps, [[0.2, 2.0]])
    assert row["donor"] == 13 and row["exposure_n"] > first["exposure_n"]


@pytest.mark.physics
def test_the_meter_agrees_with_the_simulators_ground_truth() -> None:
    config = sample_adaptive(AdaptiveSet.PILOT, 0).config
    truths: list[tuple[float, float]] = []

    def compare(bench: object, seen: object, time_s: float) -> None:
        truth = bench.ground_truth()  # type: ignore[attr-defined]
        assert truth.patches is not None
        limit = sum(p.friction_limit_n.sum() for p in truth.patches)
        used = sum(np.linalg.norm(p.shear_n, axis=1).sum() for p in truth.patches)
        normal = np.mean([p.normal_n.sum() for p in truth.patches])
        truths.append((float(normal), float(used / limit) if limit else 0.0))

    made = ScheduledForceController(INNER, 60.0, 6.0, lambda _: 6.0)
    series = run_adaptive(config, made, on_control=compare).series
    expected = np.array(truths[-len(series["time_s"]) :])
    np.testing.assert_allclose(series["force_n"], expected[:, 0], rtol=1e-9)
    np.testing.assert_allclose(series["mobilised"], expected[:, 1], atol=1e-6)


def test_power_grows_with_the_set_and_matches_the_normal_approximation() -> None:
    samples = np.random.default_rng(0).normal(0.0, 0.04, 20_000)
    same, twice = (power(samples, 0.1, share, 0.05) for share in (1.0, 0.5))
    # Effect of 2.5 standard errors against a critical value of 1.96.
    assert same["power"] == pytest.approx(0.705, abs=0.02)
    assert twice["power"] > 0.9
    assert same["detectable"] == pytest.approx(2.80 * 0.04, rel=0.03)


def test_a_run_in_parts_equals_one_run_and_resumes(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from tactile_intelligence.studies import adaptive_benchmark as study
    from tactile_intelligence.studies.adaptive_validation import frozen_detectors

    def cheap(task: BatchTask) -> tuple[dict[str, object], tuple[tuple[float, float], ...]]:
        """No physics: which scenario ran, and whose steps it received."""
        row = {
            "controller": task.controller,
            "setting": task.setting,
            "scenario": task.index,
            "donated": task.donated,
        }
        return row, ((float(task.index), task.setting),)

    monkeypatch.setattr(adaptive_batch, "run_task", cheap)
    names = (C1, adaptive_batch.C2_AGG, adaptive_batch.YOKED_AGG)
    rules = study.Frozen(Laws(), dict.fromkeys(names, (9.0, 12.0)), {})
    whole = adaptive_batch.run_set(
        AdaptiveSet.PILOT, rules.settings, rules.laws, frozen_detectors(), 1
    )

    def by_run(rows: list[dict[str, object]]) -> list[str]:
        return sorted(map(repr, rows))

    assert by_run(study.run_in_parts(AdaptiveSet.PILOT, rules, tmp_path, 1)) == by_run(whole)

    def never(*_: object) -> None:
        raise AssertionError("finished parts must not run again")

    monkeypatch.setattr(study, "run_set", never)
    assert by_run(study.run_in_parts(AdaptiveSet.PILOT, rules, tmp_path, 1)) == by_run(whole)
    other = dataclasses.replace(rules, levels={"0.7": 1.0})
    with pytest.raises(RuntimeError, match="other rules"):
        study.run_in_parts(AdaptiveSet.PILOT, other, tmp_path, 1)


def test_tuning_freezes_the_best_laws_and_continues_from_its_trials(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from tactile_intelligence.studies import adaptive_benchmark as study

    calls: list[Laws] = []

    def invented(
        which: AdaptiveSet,
        settings: dict[str, tuple[float, ...]],
        laws: Laws,
        *_: object,
    ) -> list[dict[str, object]]:
        """Success grows with force; one law of each kind is better than the others."""
        assert which is AdaptiveSet.TUNE
        calls.append(laws)
        bonus = 0.05 * (laws.load.base_n == 6 and laws.load.floor_n == 3)
        bonus += 0.05 * (laws.step.share == 0.5 and laws.step.decay_s == 0.5)
        return [
            {
                "controller": name,
                "setting": value,
                "scenario": i,
                "exposure_n": 4.0 + 5 * k,
                study.SUCCESS: i < 135 * min(1.0, 0.25 + 0.12 * k + bonus),
            }
            for name, values in settings.items()
            for k, value in enumerate(values)
            for i in range(135)
        ]

    def table(rows: list[dict[str, object]], *_: object) -> list[dict[str, object]]:
        keys = dict.fromkeys((r["controller"], r["setting"]) for r in rows)
        return [{"controller": c, "setting": s} for c, s in keys]

    monkeypatch.setattr(study, "run_set", invented)
    monkeypatch.setattr(study, "setting_rows", table)
    study.tune(tmp_path, 1)
    rules = study.load_frozen(tmp_path / "frozen.json")
    assert (rules.laws.load.base_n, rules.laws.load.floor_n) == (6, 3)
    assert (rules.laws.step.share, rules.laws.step.decay_s) == (0.5, 0.5)
    assert set(rules.levels) == {"0.5", "0.7", "0.9"}
    first, before = len(calls), (tmp_path / "frozen.json").read_text()
    study.tune(tmp_path, 1)
    assert len(calls) == first + 2  # C1 and the chosen laws, no trial
    assert (tmp_path / "frozen.json").read_text() == before
