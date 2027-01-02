"""Analysis and runner of Phase 05B."""

from __future__ import annotations

import csv
import dataclasses
import itertools
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from tactile_intelligence.analysis.curves import resamples
from tactile_intelligence.controllers.adaptive import LoadLaw
from tactile_intelligence.controllers.anticipation import AnticipationLaw
from tactile_intelligence.experiments.adaptive_batch import C1, C3_AGG, ORACLE
from tactile_intelligence.experiments.motion_episodes import (
    C4,
    C5,
    C6,
    CONTROLLERS,
    make,
    run_motion,
)
from tactile_intelligence.experiments.motion_scenarios import Kind, MotionSet, sample_motion
from tactile_intelligence.experiments.scenarios import SHAPES
from tactile_intelligence.studies import motion_benchmark
from tactile_intelligence.studies.adaptive_benchmark import runs_of
from tactile_intelligence.studies.motion_benchmark import (
    FAMILIES,
    Rules,
    analyse,
    checks,
    read_episodes,
    recovered,
)
from tactile_intelligence.studies.motion_latency import (
    STAGES,
    Variant,
    _chain,
    _computing,
    _gate,
    by_case,
    crossing,
)
from tactile_intelligence.studies.motion_sensitivity import Case, _announced
from tactile_intelligence.studies.motion_sensitivity import _episode as _sensitivity_episode
from tactile_intelligence.studies.motion_validation import _fault, _response, gates
from tactile_intelligence.studies.output import Row

# Chance to keep the object at 4, 8 and 12 N.
CHANCES = {
    C1: (0.4, 0.6, 0.8),
    C3_AGG: (0.4, 0.6, 0.8),
    C4: (0.55, 0.75, 0.95),
    C5: (0.55, 0.75, 0.95),
    C6: (0.55, 0.75, 0.95),
    ORACLE: (0.7, 0.9, 1.0),
}
RULES = Rules(LoadLaw(), AnticipationLaw(), dict.fromkeys(CONTROLLERS, (1.0, 2.0, 3.0)), 8.0)


def made_up(count: int = 300) -> list[dict[str, Any]]:
    luck = np.random.default_rng(3).random(count)
    families = ("predictable", "unpredictable", "mixed", "undisturbed")
    return [
        {
            "controller": name,
            "setting": float(k + 1),
            "scenario": i,
            "load": families[i % 4],
            "family": families[i % 4],
            "shape": "cuboid",
            "exposure_n": 4.0 * (k + 1),
            **dict.fromkeys(("kept_0.05", "kept_0.1", "kept_0.2"), bool(luck[i] < chance)),
            **dict.fromkeys(("peak_n", "excess_n", "above_1.5_need", "unnecessary_per_min"), 1.0),
            "dropped": False,
            "warnings": 0,
            "finite": True,
        }
        for name, chances in CHANCES.items()
        for k, chance in enumerate(chances)
        for i in range(count)
    ]


def table(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def test_the_analysis_finds_what_was_put_in(tmp_path: Path) -> None:
    rows = made_up()
    analyse(tmp_path, rows, RULES)
    primary = {r["comparison"]: r for r in table(tmp_path / "primary.csv")}
    assert float(primary["P1"]["difference"]) == pytest.approx(0.15, abs=0.05)
    assert [primary[k]["demonstrated"] for k in ("P1", "P2", "P3")] == ["True", "True", "False"]
    assert primary["P3"]["equivalent"] == "True"
    saved = table(tmp_path / "force_savings.csv")
    one = next(r for r in saved if (r["first"], r["second"]) == (C4, C1))
    assert float(one["share"]) < -0.1
    parts = {r["part"] for r in table(tmp_path / "parts.csv") if r["by"] == "family"}
    assert {"predictable", "unpredictable"} <= parts


def test_recovered_share_needs_an_advantage_of_the_oracle() -> None:
    rows = made_up()
    runs = {n: runs_of(rows, n) for n in CONTROLLERS}
    weights = resamples(300, 1000)
    found = recovered(runs, C4, C1, 8.0, weights)
    assert found["low"] < found["recovered"] < found["high"]
    assert found["recovered"] == pytest.approx(0.5, abs=0.15)
    useless = recovered(runs | {ORACLE: runs[C1]}, C4, C1, 8.0, weights)
    assert np.isnan(useless["recovered"]) and np.isnan(useless["low"])


def test_missing_episodes_are_noticed() -> None:
    rows = made_up(8)
    assert checks(rows, RULES.settings, 8)["complete"]
    assert not checks(rows[1:], RULES.settings, 8)["complete"]


def test_a_gate_fails_when_its_limit_is_passed() -> None:
    case = {
        "load": "none", "dropped": False, "ripple": 0.001, "overshoot": 0.0, "growth": 0.0,
        "setpoint_rate_n_s": 200.0, "warnings": 0,
    }  # fmt: skip
    full: list[Row] = [{"passed": True, "reached_ceiling": True}]
    fault: dict[str, Any] = {
        "fault": "all invalid", "error": "", "finite": True,
        "setpoint_before_n": 8.0, "lowest_after_n": 8.0,
    }  # fmt: skip
    good = gates([case], full, [fault])
    assert all(g["passed"] for k, g in good.items() if k != "warnings")
    assert not gates([case | {"overshoot": 0.3}], full, [fault])["G2 overshoot"]["passed"]
    assert not gates([case], full, [fault | {"lowest_after_n": 4.0}])["G7 faults"]["passed"]


@pytest.mark.physics
def test_one_case_of_each_gate_runs() -> None:
    found = _response((C5, 1.0, 1, 0.1, "step of shear", "stop", 0.01))
    assert found["warnings"] == 0 and found["setpoint_rate_n_s"] <= 200.01
    assert _fault((C4, "all invalid", "stop"))["finite"]


@pytest.mark.physics
def test_missed_deadlines_keep_the_last_effort() -> None:
    scenario = sample_motion(MotionSet.PILOT, 4)
    made = make(C5, 1.0, scenario, LoadLaw(6.0, 3.0), AnticipationLaw())
    result = run_motion(scenario, made, busy=lambda period: period % 2 == 1)
    effort = result.series["effort_n"]
    # The lift begins in an odd period, which repeats the one before.
    later = effort[2::2]
    assert np.array_equal(later, effort[1::2][: len(later)])


def test_the_comparison_runs_in_parts_and_refuses_foreign_ones(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[str] = []
    rows = made_up(40)

    def fake(which: MotionSet, settings: dict[str, Any], *_: Any) -> list[dict[str, Any]]:
        calls.extend(settings)
        return [r for r in rows if r["controller"] in settings]

    rules = [RULES]
    monkeypatch.setattr(motion_benchmark, "run_all", fake)
    monkeypatch.setattr(motion_benchmark, "load_rules", lambda _: rules[0])
    monkeypatch.setattr(motion_benchmark, "git_revision", lambda: {"commit": "a"})
    motion_benchmark.develop(tmp_path, only=(C1, C4))
    assert not (tmp_path / "episodes.csv").exists()
    motion_benchmark.develop(tmp_path)
    assert calls == [C1, C4, C3_AGG, C5, C6, ORACLE]
    back = read_episodes(tmp_path / "episodes.csv")
    assert len(back) == len(rows)
    assert back[0]["kept_0.05"] == rows[0]["kept_0.05"]
    rules[0] = dataclasses.replace(RULES, exposure_n=9.0)
    with pytest.raises(RuntimeError, match="other rules"):
        motion_benchmark.develop(tmp_path)


def test_kinds_are_spread_over_shapes() -> None:
    drawn = [sample_motion(MotionSet.DEVELOP, i) for i in range(54)]
    pairs = {(s.kind, s.config.object.shape) for s in drawn}
    assert pairs == set(itertools.product(Kind, SHAPES))


def test_crossing_times_order_the_stages() -> None:
    time = np.arange(0, 0.6, 0.002)
    early, late = (np.clip((time - t) / 0.02, 0, 1) for t in (0.20, 0.24))
    assert crossing(time, early, 0.2) == pytest.approx(0.010, abs=0.0021)
    assert crossing(time, 1 - late, 0.2) == pytest.approx(0.050, abs=0.0021)


@pytest.mark.physics
def test_the_chain_of_delays_is_in_order_and_computing_is_measured() -> None:
    found = _chain(("step of shear", 1.0, RULES))
    times = [found[s] for s in STAGES]
    assert times == sorted(times)
    # The configured delay lies between the pads and the frame.
    assert times[1] - times[0] == pytest.approx(10, abs=6)
    parts = _computing(RULES, dict.fromkeys(CONTROLLERS, 1.0), repeats=1)
    assert all(0 < r["median_ms"] <= r["p99_ms"] <= r["slowest_ms"] for r in parts)


@pytest.mark.parametrize("period_s", [0.001, 0.01])
def test_the_steadiness_gate_follows_the_control_period(period_s: float) -> None:
    row = _gate((Variant("period", period_s=period_s), C3_AGG, 1.1, "none", RULES))
    assert not row["dropped"] and 0 < row["ripple"] < 0.02


def test_deadline_bursts_have_the_wanted_share_and_repeat() -> None:
    variant = Variant("late", missed_share=0.3, missed_in_a_row=10)
    missed, again = variant.busy(1), variant.busy(1)
    assert missed is not None and again is not None
    hits = [missed(k) for k in range(1000)]
    assert hits == [again(k) for k in range(1000)]
    assert all(len(set(hits[k : k + 10])) == 1 for k in range(0, 1000, 10))
    assert 0.15 < np.mean(hits) < 0.45
    assert Variant("never").busy(1) is None


@pytest.mark.physics
@pytest.mark.parametrize(
    "case",
    [
        Case("as it is"),
        Case("wrong mass", told=True, mass_factor=0.7),
        Case("late", announced_late_s=0.1),
        Case("cancelled", cancelled=True),
    ],
    ids=lambda c: c.name,
)
def test_cases_of_wrong_knowledge_run(case: Case) -> None:
    row = _sensitivity_episode((case, C5, 1.0, 4, RULES))
    assert row["case"] == case.name and row["finite"] and row["warnings"] == 0


def test_an_announcement_can_differ_from_the_motion() -> None:
    made = sample_motion(MotionSet.TUNE, 4)
    true = made.plan
    start = made.pulses[0].start_s
    weak = _announced(made, Case("weak", announced_size=0.5)).preview(start).rows
    assert np.abs(weak[:, 0]).max() == pytest.approx(
        0.5 * np.abs(true.preview(start).rows[:, 0]).max(), rel=1e-3
    )
    late = _announced(made, Case("late", announced_late_s=0.1))
    assert late.preview(start + 0.1).rows[:30, 0] == pytest.approx(
        true.preview(start).rows[:30, 0], abs=1e-9
    )
    assert not _announced(made, Case("none", announced_size=0.0)).preview(start).rows.any()


def test_paired_changes_are_against_the_named_case() -> None:
    rows: list[Row] = [
        {
            "case": case, "controller": C5, "kept_0.05": kept, "exposure_n": 9.0,
            "family": family,
        }
        for case, chances in (("as it is", (1, 1, 1, 0)), ("bad", (1, 0, 0, 0)))
        for kept, family in zip(chances, FAMILIES, strict=True)
    ]  # fmt: skip
    found = {r["case"]: r for r in by_case(rows, "case", "as it is")}
    assert found["bad"]["change"] == -0.5 and found["as it is"]["change"] == 0
    assert found["bad"]["low"] < -0.5 < found["bad"]["high"]
