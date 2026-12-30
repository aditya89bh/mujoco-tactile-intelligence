"""Slip labels: definitions, independence from forces, and labelled episodes."""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from tactile_intelligence.analysis.slip_labels import SlipLabeller, SlipState, object_state
from tactile_intelligence.config import FingertipConfig, SensorErrorConfig, TactileConfig
from tactile_intelligence.experiments.sequence import Phase
from tactile_intelligence.experiments.tactile_episodes import (
    TactileEpisode,
    preliminary_configs,
    record_episode,
)
from tactile_intelligence.simulation.taxels import PatchTruth

DT = 1e-3


def patch(slip_um: list[float], speed: float = 0.0, shear: float = 0.0) -> PatchTruth:
    count = len(slip_um)
    along = np.zeros((count, 2))
    along[:, 0] = np.array(slip_um) * 1e-6
    velocity, force = np.zeros((count, 2)), np.zeros((count, 2))
    velocity[:, 0], force[:, 0] = speed, shear
    return PatchTruth(
        normal_n=np.ones(count),
        shear_n=force,
        normal_velocity_m_s=np.zeros(count),
        slip_velocity_m_s=velocity,
        slip_m=along,
        friction_limit_n=np.full(count, 0.5),
        centre_m=np.zeros(3),
        pad_rotation=np.eye(3),
        penetration_m=0.0,
    )


def test_states_follow_the_share_of_taxels_that_slid() -> None:
    labeller = SlipLabeller()
    labeller.start(patch([0, 0, 0, 0]))
    assert labeller.update(patch([5, 5, 5, 5]), DT).state is SlipState.STICK
    partial = labeller.update(patch([5, 5, 5, 15], speed=1e-3), DT)
    assert partial.state is SlipState.PARTIAL
    assert partial.slipped_fraction == 0.25
    assert partial.active_fraction == 1.0
    # Every taxel has slid by now, but never all of them at the same time.
    assert labeller.update(patch([11, 12, 13, 25]), DT).state is SlipState.PARTIAL
    assert labeller.update(patch([16, 17, 18, 30], speed=5e-3), DT).state is SlipState.PARTIAL
    assert labeller.update(patch([22, 23, 24, 36], speed=5e-3), DT).state is SlipState.GROSS


def test_gross_slip_ends_after_a_rest_and_paths_start_again() -> None:
    labeller = SlipLabeller()
    labeller.start(patch([0, 0]))
    assert labeller.update(patch([500, 500], speed=0.01), DT).state is SlipState.GROSS
    states = [labeller.update(patch([500, 500]), DT).state for _ in range(25)]
    assert states[18] is SlipState.GROSS
    assert states[-1] is SlipState.STICK
    assert labeller.update(patch([500, 512]), DT).state is SlipState.PARTIAL


def test_labels_do_not_depend_on_forces() -> None:
    """A patch at the friction limit that has not moved is still sticking."""
    labeller = SlipLabeller()
    labeller.start(patch([0, 0]))
    label = labeller.update(patch([0.1, 0.1], shear=0.5), DT)
    assert label.state is SlipState.STICK
    assert label.utilisation == pytest.approx(1.0)


def test_lost_contact_and_grasp_state() -> None:
    labeller = SlipLabeller()
    lost = dataclasses.replace(patch([0, 0]), normal_n=np.zeros(2))
    assert labeller.update(lost, DT).state is SlipState.NO_CONTACT
    stick, gross, none = SlipState.STICK, SlipState.GROSS, SlipState.NO_CONTACT
    assert object_state(gross, gross) is gross
    assert object_state(stick, gross) is SlipState.PARTIAL
    assert object_state(stick, none) is none


def episode(name: str, tactile: TactileConfig | None = None) -> TactileEpisode:
    config = next(c for c in preliminary_configs() if c.name == name)
    fingertip = FingertipConfig(taxels=6)
    return record_episode(dataclasses.replace(config, fingertip=fingertip, tactile=tactile))


@pytest.mark.physics
def test_an_overloaded_grasp_passes_through_partial_to_gross_slip() -> None:
    run = episode("cuboid-0.6-overload")
    partial, gross = run.onset_s(SlipState.PARTIAL), run.onset_s(SlipState.GROSS)
    assert partial is not None
    assert gross is not None
    moved = run.result.metrics.slip_time_s
    assert moved is not None
    assert partial < gross < moved
    # Labels and forces are computed independently and agree on when gross slip begins.
    used = run.trace["label/utilisation"].min(axis=1)
    time = run.trace["time_s"]
    assert float(time[np.flatnonzero((used > 0.999) & (time > 1.3))[0]]) == pytest.approx(
        gross, abs=0.03
    )


@pytest.mark.physics
def test_episodes_repeat_exactly_and_keep_truth_apart_from_observations() -> None:
    errors = TactileConfig(errors=SensorErrorConfig(noise_n=0.01, dropout=0.05))
    first, again = (episode("cylinder-0.6-pulse", tactile=errors) for _ in range(2))
    assert first.trace.digest == again.trace.digest
    names = set(first.trace.arrays) - {"time_s", "phase"}
    assert all(n.startswith(("obs/", "truth/", "label/")) for n in names)
    assert {n for n in names if n.startswith("obs/")} == {
        "obs/tactile_time_s",
        "obs/tactile_normal_n",
        "obs/tactile_shear_n",
        "obs/tactile_valid",
    }
    settle = first.trace["phase"] < Phase.LIFT
    assert (first.trace["label/object_state"][settle] == SlipState.NO_CONTACT).all()


def test_the_episode_grid_is_unique_and_uses_no_benchmark_split() -> None:
    configs = preliminary_configs()
    assert len({c.digest for c in configs}) == len(configs) == 30
    assert not any(c.name.startswith("scenario-") for c in configs)
