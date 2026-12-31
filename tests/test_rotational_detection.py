"""Rotational features, the scenarios behind them and the new detectors."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from tactile_intelligence.config import FingertipConfig
from tactile_intelligence.detection.detectors import Index, Logistic, needs_rotational
from tactile_intelligence.detection.features import (
    ALL_FEATURES,
    CELL,
    FEATURES,
    ROTATIONAL,
    FeatureExtractor,
    remove_curvature,
)
from tactile_intelligence.experiments.slip_dataset import save
from tactile_intelligence.experiments.slip_scenarios import SlipSet, sample_slip_scenario
from tactile_intelligence.experiments.turn_dataset import (
    load_turn,
    mobilised_friction,
    record_turn,
)
from tactile_intelligence.experiments.turn_scenarios import (
    TURN_SIZE,
    Turning,
    TurnSet,
    sample_turn_scenario,
    turn_scenarios,
)
from tactile_intelligence.interfaces import FloatArray
from tactile_intelligence.studies.slip_features import sensor_positions

PLACES = sensor_positions()
RADIUS = np.linalg.norm(PLACES, axis=1)
PRESSURE = np.maximum(1 - (RADIUS / 0.0075) ** 2, 0) * 0.6


def _turned(friction: float = 0.5, share: float = 1.0) -> FloatArray:
    """Shear of a patch in which every loaded taxel slides around the centre."""
    around = np.column_stack([-PLACES[:, 1], PLACES[:, 0]]) / RADIUS[:, None]
    return np.asarray(share * friction * PRESSURE[:, None] * around)


def _features(shear: FloatArray, scale: float = 1.0) -> dict[str, float]:
    extractor = FeatureExtractor(PLACES, rotational=True)
    frame = scale * np.column_stack([PRESSURE, shear])
    values = np.broadcast_to(frame, (1, 2, *frame.shape)).copy()
    still = values.copy()
    still[..., 1:] = 0
    valid = np.ones(values.shape[:-1], dtype=bool)
    extractor.observe(still, valid)
    extractor.start()
    for _ in range(30):
        found = extractor.update(values, valid)
    return dict(zip(ALL_FEATURES, found[0].tolist(), strict=True))


def test_curvature_correction_removes_any_smooth_surface_and_keeps_turning() -> None:
    normal = PRESSURE
    for curvature in ([[25.0, 0], [0, 25.0]], [[25.0, 0], [0, 0]], [[10.0, 7.0], [7.0, -5.0]]):
        tilt = PLACES @ np.array(curvature)
        assert np.abs(remove_curvature(tilt, normal, PLACES)).max() < 1e-3
    turn = PLACES @ np.array([[0, 30.0], [-30.0, 0]])
    assert remove_curvature(turn, normal, PLACES) == pytest.approx(turn, abs=1e-3)
    pull = np.tile([0.1, 0.3], (64, 1))
    assert remove_curvature(pull, normal, PLACES) == pytest.approx(pull)


def test_mobilised_friction_does_not_depend_on_the_direction() -> None:
    pulled = 0.5 * PRESSURE[:, None] * np.array([0.6, 0.8])
    turning, pulling = _features(_turned()), _features(pulled)
    assert turning["mobilised"] == pytest.approx(1, abs=0.03)
    assert pulling["mobilised"] == pytest.approx(1, abs=0.03)
    # The feature of Phase 04A sees nothing of the first.
    assert turning["ratio"] < 0.01 < pulling["ratio"]
    assert turning["spin_share"] == pytest.approx(1, abs=0.05)
    assert pulling["spin_share"] < 0.05
    assert turning["moment_use"] > 0.9 and pulling["moment_use"] < 0.05


def test_rotational_features_do_not_depend_on_the_grip_force() -> None:
    one, four = _features(_turned(share=0.7)), _features(_turned(share=0.7), 4.0)
    for name in ROTATIONAL:
        assert one[name] == pytest.approx(four[name], abs=1e-6), name


def test_moment_of_a_load_cell_is_one_at_the_capacity_of_the_patch() -> None:
    # A pressure profile that belongs to its force: 10 N on a flat face.
    peak = 1.6e8 * 0.0075113**2 / (2 * 0.04) * 0.0025**2
    pressure = np.maximum(1 - (RADIUS / 0.0075113) ** 2, 0) * peak
    around = np.column_stack([-PLACES[:, 1], PLACES[:, 0]]) / RADIUS[:, None]
    frame = np.column_stack([pressure, 0.5 * pressure[:, None] * around])[None, None]
    extractor = FeatureExtractor(PLACES, rotational=True)
    valid = np.ones((1, 1, 64), dtype=bool)
    extractor.observe(frame, valid)
    extractor.start()
    found = extractor.update(frame, valid)[0]
    assert found[ALL_FEATURES.index("cell_moment")] == pytest.approx(0.5, rel=0.05)


def test_old_features_are_untouched_by_the_new_ones() -> None:
    assert ALL_FEATURES[: len(FEATURES)] == FEATURES
    assert ALL_FEATURES[len(FEATURES) :] == (*ROTATIONAL, *CELL)
    rng = np.random.default_rng(1)
    values = np.abs(rng.normal(0.3, 0.1, (40, 3, 2, 64, 3)))
    valid = np.ones((3, 2, 64), dtype=bool)
    outputs = []
    for rotational in (False, True):
        extractor = FeatureExtractor(PLACES, rotational=rotational)
        for step in range(10):
            extractor.observe(values[step], valid, unloaded=step < 5)
        extractor.start()
        outputs.append(np.stack([extractor.update(v, valid) for v in values[10:]]))
    old, new = outputs
    assert old.shape[-1] == len(FEATURES)
    np.testing.assert_array_equal(old, new[..., : len(FEATURES)])


def test_which_detectors_need_the_new_features() -> None:
    plain = Logistic(("ratio",), (0.0,), (1.0,), (1.0,), 0.0)
    assert not needs_rotational(plain)
    assert needs_rotational(Logistic(("mobilised",), (0.0,), (1.0,), (1.0,), 0.0))
    assert needs_rotational(Index())


def test_turn_sets_are_balanced_and_independent() -> None:
    names, digests = set(), set()
    for which in TurnSet:
        found = [sample_turn_scenario(which, i) for i in range(27)]
        assert {(s.loading, s.config.object.shape) for s in found} == {
            (loading, shape) for loading in Turning for shape in ("cuboid", "cylinder", "sphere")
        }
        names |= {s.config.name for s in found}
        digests |= {s.config.digest for s in found}
        assert TURN_SIZE[which] % 27 == 0
    assert len(names) == len(digests) == 27 * len(TurnSet)
    old = {sample_slip_scenario(SlipSet.TRAIN, i).config.digest for i in range(27)}
    assert not old & digests
    assert sample_turn_scenario(TurnSet.TUNE, 5) == sample_turn_scenario(TurnSet.TUNE, 5)
    with pytest.raises(ValueError, match="scenarios"):
        sample_turn_scenario(TurnSet.TUNE, 1000)


def test_only_the_flatter_set_uses_another_fingertip() -> None:
    for which in TurnSet:
        skin = sample_turn_scenario(which, 0).config.fingertip
        assert (skin == FingertipConfig()) == (which is not TurnSet.FLATTER)


def test_mobilised_friction_counts_every_direction() -> None:
    normal, shear = PRESSURE[None], _turned()[None]
    assert mobilised_friction(normal, shear, 0.5) == pytest.approx([1.0])
    assert np.linalg.norm(shear.sum(axis=1)) < 1e-12
    assert mobilised_friction(np.zeros((1, 4)), np.zeros((1, 4, 2)), 0.5) == pytest.approx([0])


def test_recorded_turn_is_stored_with_its_failure(tmp_path: Path) -> None:
    scenario = next(s for s in turn_scenarios(TurnSet.TRAIN)[:9] if s.loading is Turning.SUDDEN)
    episode = record_turn(scenario)
    again = load_turn(save(episode, tmp_path))
    np.testing.assert_array_equal(again.turn_rad, episode.turn_rad)
    assert again.events.failure_s == episode.events.failure_s
    # The box is turned away: the angle passes 0.05 rad before it has moved by 1 mm.
    step = round(episode.events.failure_s / 0.002)
    assert abs(episode.turn_rad[step]) > 0.05
    assert episode.displacement_m[step] < 1e-3
    assert math.isfinite(episode.events.gross_s)
