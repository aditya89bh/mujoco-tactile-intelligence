"""The compliant fingertip on the arm, and its report code."""

from __future__ import annotations

import dataclasses
import functools
from pathlib import Path

import numpy as np
import pytest

from tactile_intelligence.analysis.friction import minimum_grip_force
from tactile_intelligence.analysis.partial_slip import BrushPatch
from tactile_intelligence.config import SequenceConfig, load_config
from tactile_intelligence.experiments.tactile_episodes import record_episode
from tactile_intelligence.studies.arm_physics import patch_grip_force
from tactile_intelligence.studies.arm_tactile import CarryCase, carry, tactile_limit_cases
from tactile_intelligence.tactile_media import SIZE, TactilePanel, contact_states, watch

TACTILE = sorted(Path("configs/tactile").glob("*.toml"))


def test_off_centre_grips_need_more_force_than_centred_ones() -> None:
    brush = functools.partial(BrushPatch, 8, 0.02, 0.04, 1000.0, 0.5, 1000.0)
    centred = patch_grip_force(3.0, 0.0, 0.5, brush)
    assert centred == pytest.approx(minimum_grip_force(3.0, 0.5))
    forces = [patch_grip_force(3.0, lever, 0.5, brush) for lever in (0.0, 0.003, 0.006, 0.014)]
    assert forces == sorted(forces)
    assert forces[-1] > 1.5 * centred


def test_the_arm_study_covers_shapes_motions_and_off_centre_grips() -> None:
    cases = tactile_limit_cases()
    assert len(cases) >= 11
    assert {c.obj.shape for c in cases} == {"cuboid", "cylinder", "sphere"}
    assert all(c.fingertip is not None and c.correct for c in cases)


def test_a_compliant_grasp_survives_a_fast_move_on_the_arm() -> None:
    row = carry(CarryCase("across 0.06 m in 0.4 s"))
    # Limits of docs/tactile_physics_validation.md, checks A3, A4, A5 and A8.
    assert row["displacement_um"] < 100
    assert row["drift_um_s"] < 10
    assert row["force_residual_share"] < 0.01
    assert row["sensor_error_held"] < 0.01
    assert row["sensor_error_moving"] < 0.02
    assert row["finite"]
    assert row["warnings"] == 0


@pytest.mark.parametrize("path", TACTILE, ids=lambda p: p.stem)
def test_tactile_configurations_load(path: Path) -> None:
    config = load_config(path)
    assert config.name == path.stem
    assert config.fingertip is not None


def test_the_panel_draws_observation_and_truth() -> None:
    config = load_config(Path("configs/tactile/stable.toml"))
    brief = SequenceConfig(settle_s=0.02, grasp_s=0.3, lift_s=0.3, hold_s=0.05, release_s=0.02)
    episode = record_episode(dataclasses.replace(config, sequence=brief))
    states = contact_states(episode.trace)
    assert states.shape == (len(episode.trace["time_s"]), 64)
    assert set(np.unique(states)) <= {0, 1, 2, 3}
    panel = TactilePanel(episode, scene=False)
    panel.show(0.1)
    before = panel.pixels()
    panel.show(0.6)
    after = panel.pixels()
    assert before.shape == after.shape == (SIZE[1], SIZE[0], 3)
    assert (before != after).any()


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_the_live_map_leaves_the_episode_unchanged() -> None:
    config = load_config(Path("configs/tactile/stable.toml"))
    brief = SequenceConfig(settle_s=0.02, grasp_s=0.25, lift_s=0.1, hold_s=0.02, release_s=0.02)
    config = dataclasses.replace(config, sequence=brief)
    assert watch(config, refresh_hz=10).trace.digest == record_episode(config).trace.digest
