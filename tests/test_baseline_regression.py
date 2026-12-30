"""The published Phase 01 episodes still come out the same.

Phase 02 shares the gripper, object and contact code with the bench. The committed
CSV was produced on macOS arm64. On Linux x86-64 every outcome compared so far matches
(80 episodes) and C0's peak forces agree to 0.003 %, but C1's differ by up to 1.7 %. C1
switches from approach to regulation when a force crosses a threshold, so a rounding
difference can move that switch by a control period. The tolerances reflect this.
"""

from __future__ import annotations

import csv
from pathlib import Path

import pytest

from tactile_intelligence.config import ControllerConfig, load_config
from tactile_intelligence.experiments.episode import run_episode
from tactile_intelligence.experiments.scenarios import sample_scenario, with_controller

ROOT = Path(__file__).parents[1]
PEAK_FORCE_TOLERANCE = {"c0_fixed": 1e-3, "c1_force": 0.03}


def _published() -> list[dict[str, str]]:
    with (ROOT / "results/phase_01/baseline_episodes.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    # Two scenarios per shape at a low and a middle target, both controllers.
    chosen: dict[str, list[str]] = {}
    for row in rows:
        seeds = chosen.setdefault(row["shape"], [])
        if len(seeds) < 2 and row["seed"] not in seeds:
            seeds.append(row["seed"])
    return [
        r
        for r in rows
        if r["seed"] in chosen[r["shape"]]
        and r["drive"] == "uncalibrated"
        and r["target_n"] in ("5.0", "10.0")
    ]


@pytest.mark.parametrize(
    "row", _published(), ids=lambda r: f"{r['seed']}-{r['target_n']}-{r['controller']}"
)
def test_published_episode_is_reproduced(row: dict[str, str]) -> None:
    scenario = sample_scenario(int(row["seed"]), calibrated=False)
    controller = ControllerConfig(
        kind="c1_force" if row["controller"] == "c1_force" else "c0_fixed",
        target_force_n=float(row["target_n"]),
    )
    metrics = run_episode(with_controller(scenario, controller)).metrics
    assert metrics.outcome == row["outcome"]
    tolerance = PEAK_FORCE_TOLERANCE[row["controller"]]
    published = float(row["peak_grip_force_n"])
    assert metrics.peak_grip_force_n == pytest.approx(published, rel=tolerance)


@pytest.mark.parametrize(
    ("name", "digest"),
    [
        ("disturbed_hold", "3db43a8b19718dc2"),
        ("object_drop", "345f654b4402d69d"),
        ("stable_grasp", "8f42e600d796e9e8"),
    ],
)
def test_configuration_digests_are_stable(name: str, digest: str) -> None:
    assert load_config(ROOT / f"configs/{name}.toml").digest.startswith(digest)
