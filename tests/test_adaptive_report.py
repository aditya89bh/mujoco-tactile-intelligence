"""From the episodes of the comparison to its tables and figures, on invented episodes."""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from tactile_intelligence.experiments.adaptive_batch import (
    C1,
    C3_AGG,
    C3_DIST,
    DONORS,
    ORACLE,
    derangement,
)
from tactile_intelligence.experiments.adaptive_episodes import run_adaptive
from tactile_intelligence.experiments.adaptive_scenarios import (
    ADAPTIVE_SIZE,
    AdaptiveSet,
    sample_adaptive,
)
from tactile_intelligence.studies import adaptive_benchmark as study
from tactile_intelligence.studies import (
    adaptive_latency,
    adaptive_limits,
    adaptive_robustness,
    adaptive_tables,
)
from tactile_intelligence.studies.figures import read
from tactile_intelligence.studies.output import write_csv

RESULTS = Path("results/phase_05")
FORCES = (4.0, 6.0, 9.0, 13.0, 18.0, 26.0, 38.0)


def _invented() -> list[dict[str, Any]]:
    """Every controller needs the same force, except the oracle, which needs 4 N less."""
    rules = study.load_frozen()
    scenarios = [
        sample_adaptive(AdaptiveSet.PILOT, i) for i in range(ADAPTIVE_SIZE[AdaptiveSet.PILOT])
    ]
    donors = derangement([str(s.load) for s in scenarios])
    needs = np.random.default_rng(0).uniform(2, 30, len(scenarios))
    rows: list[dict[str, Any]] = []
    for name, settings in rules.settings.items():
        for force, setting in zip(FORCES, settings, strict=True):
            for i, scenario in enumerate(scenarios):
                kept = bool(force > needs[i] - 4.0 * (name == ORACLE))
                rows.append(
                    {
                        "controller": name,
                        "setting": setting,
                        "scenario": i,
                        "load": str(scenario.load),
                        "family": scenario.family,
                        "shape": scenario.config.object.shape,
                        "dropped": not kept,
                        **dict.fromkeys(("kept_0.05", "kept_0.1", "kept_0.2"), kept),
                        "failure_s": None if kept else 0.5,
                        "over_ceiling": False,
                        "finite": True,
                        "warnings": 0,
                        "donor": donors[i] if name in DONORS else -1,
                        "steps": 0,
                        **dict.fromkeys(
                            (
                                "exposure_n",
                                "exposure_zero_n",
                                "integral_n_s",
                                "before_failure_n",
                                "peak_n",
                                "excess_n",
                                "above_1.5_need",
                                "unnecessary_per_min",
                                "unnecessary_n",
                                "max_shift_mm",
                                "max_turn_rad",
                                "ripple_n",
                                "step_total_n",
                            ),
                            force,
                        ),
                    }
                )
    return rows


@pytest.fixture(scope="module")
def tables(tmp_path_factory: pytest.TempPathFactory) -> Path:
    output = tmp_path_factory.mktemp("compared")
    write_csv(output / "episodes.csv", _invented())
    adaptive_tables.run(output)
    return output


def test_episodes_survive_the_file(tables: Path) -> None:
    assert study.read_episodes(tables / "episodes.csv") == _invented()


def test_equal_controllers_show_no_difference_and_a_better_one_does(tables: Path) -> None:
    for row in read(tables / "primary.csv"):
        assert (row["first"], row["second"]) == study.COMPARISONS[row["comparison"]]
        assert float(row["difference"]) == 0.0
        assert row["demonstrated"] == "False"
    found = [
        r
        for r in read(tables / "secondary.csv")
        if (r["first"], r["second"]) == (ORACLE, C1) and r["measure"] == "exposure_n"
    ]
    # Known by construction: 4 N less for the same reliability.
    assert found and all(float(r["difference"]) < -1 for r in found if r["low"] != "nan")
    assert float(found[0]["difference"]) == pytest.approx(-4.0, abs=1.5)


def test_other_readings_leave_equal_controllers_equal(tables: Path) -> None:
    adaptive_robustness.run(tables)
    rows = read(tables / "robustness.csv")
    assert len(rows) == 9 and all(float(r["difference"]) == 0.0 for r in rows)
    counts = {r["reading"]: int(r["scenarios"]) for r in rows}
    assert counts["as planned"] == counts["exposure ends with a drop"] == 90
    assert 0 < counts["as planned"] - counts["without off-centre balls"] < 10


@pytest.mark.physics
def test_examples_and_figures_come_from_the_tables(
    tables: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("matplotlib").use("Agg")
    from tactile_intelligence.studies import adaptive_examples, adaptive_figures

    def kept(task: tuple[int, dict[str, float], study.Frozen]) -> dict[str, bool]:
        """One pattern of success per family, instead of 270 episodes."""
        patterns = {"sudden": (False, True, True), "rotational": (True, True, False)}
        family = sample_adaptive(AdaptiveSet.PILOT, task[0]).family
        return dict(zip((C1, C3_AGG, C3_DIST), patterns.get(family, (False,) * 3), strict=True))

    monkeypatch.setattr(adaptive_examples, "_kept", kept)
    monkeypatch.setattr("shutil.which", lambda _: None)  # no video
    adaptive_examples.run(tables, 1)
    shown = {r["case"]: int(r["scenario"]) for r in read(tables / "examples.csv")}
    assert set(shown) == set(adaptive_examples.KINDS)
    for case, index in shown.items():
        family = adaptive_examples.KINDS[case][0]
        assert family in ("", sample_adaptive(AdaptiveSet.PILOT, index).family)

    for name in ("frozen.json", "stability_responses.csv", "stability_more_grip.csv"):
        (tables / name).write_bytes((RESULTS / name).read_bytes())
    write_csv(
        tables / "limits.csv",
        [
            {"controller": name, "exposure_n": force, "success": force / 40}
            for name in (C1, *adaptive_limits.SIGHT_S, adaptive_limits.KNOWN)
            for force in FORCES
        ],
    )
    adaptive_figures.run(tables, tmp_path)
    assert {p.name for p in tmp_path.glob("*.png")} == {
        f"adaptive_{n}.png"
        for n in ("curves", "primary", "parts", "force", "stability", "examples", "limits")
    }


@pytest.mark.physics
def test_every_computing_controller_is_timed(tmp_path: Path) -> None:
    adaptive_latency.run(tmp_path, repeats=1)
    rows = read(tmp_path / "latency.csv")
    assert {r["controller"] for r in rows} == set(study.load_frozen().settings) - set(DONORS)
    assert all(0 < float(r["median_ms"]) <= float(r["slowest_ms"]) for r in rows)
    assert {int(r["decisions"]) for r in rows} == {950}


@pytest.mark.physics
def test_known_friction_and_late_knowledge_change_what_they_should() -> None:
    laws = study.load_frozen().laws
    config = sample_adaptive(AdaptiveSet.PILOT, 4).config  # sudden shear
    early, late = (
        adaptive_limits.make(n, 1.5, config, laws) for n in ("need 0.2 s ahead", "need 50 ms late")
    )
    # Both wait for the lift at their first planned force, never beyond the ceiling.
    assert 1.0 <= late.setpoint_n <= early.setpoint_n <= 40.0  # type: ignore[attr-defined]
    same = dataclasses.replace(config, object=dataclasses.replace(config.object, friction=0.2))
    known, plain = (
        adaptive_limits.make(n, 0.5, same, laws) for n in (adaptive_limits.KNOWN, C3_AGG)
    )
    seen = [run_adaptive(same, c).outcome for c in (known, plain)]
    assert seen[0] == seen[1]  # with the assumed friction true, both are one controller
