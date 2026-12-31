"""Recordings of turning objects, in the format of the slip dataset.

Two privileged channels mean something else than in ``slip_dataset``: ``utilisation`` holds
the mobilised friction, which counts shear in any direction, and the failure time includes
turning by 0.05 rad. See docs/rotational_slip_analysis.md.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from tactile_intelligence.experiments.batch import parallel_map
from tactile_intelligence.experiments.metrics import SLIP_DISPLACEMENT_M, SLIP_ROTATION_RAD
from tactile_intelligence.experiments.sequence import Phase
from tactile_intelligence.experiments.slip_dataset import (
    SAMPLE_S,
    SlipEpisode,
    digest,
    find_events,
    save,
    stored_values,
)
from tactile_intelligence.experiments.tactile_episodes import record_episode
from tactile_intelligence.experiments.turn_scenarios import TurnScenario, TurnSet, turn_scenarios
from tactile_intelligence.interfaces import FloatArray
from tactile_intelligence.simulation.taxels import taxel_grid


@dataclass(frozen=True)
class TurnEpisode(SlipEpisode):
    lever_m: float
    turn_rad: NDArray[np.float32]  # about the closing axis since the lift
    moment_n_m: NDArray[np.float32]  # (time, finger), true contact moment about the pad centre


def mobilised_friction(normal_n: FloatArray, shear_n: FloatArray, friction: float) -> FloatArray:
    """Share of all friction in use, whatever its direction. Privileged: needs ``friction``."""
    used = np.linalg.norm(shear_n, axis=-1).sum(axis=-1)
    limit = friction * normal_n.sum(axis=-1)
    share: FloatArray = np.divide(used, limit, out=np.zeros_like(used), where=limit > 1e-9)
    return share


def record_turn(scenario: TurnScenario) -> TurnEpisode:
    config = scenario.config
    recorded = record_episode(config, every=2)
    trace, full = recorded.trace, recorded.result.trace
    phase = trace["phase"]
    carry = (phase == Phase.LIFT) | (phase == Phase.HOLD)
    start = int(np.flatnonzero(carry)[0])
    offset = trace["truth/object_in_gripper_m"] - trace["truth/object_in_gripper_m"][start]
    displacement = np.linalg.norm(offset[:, 1:], axis=1)
    matrices = full["truth/object_rotation_in_gripper"][::2].reshape(-1, 3, 3)
    turn = np.unwrap(np.arctan2(matrices[:, 2, 1], matrices[:, 1, 1]))
    turn = turn - turn[start]
    normal, shear = trace["truth/taxel_normal_n"], trace["truth/taxel_shear_n"]
    mobilised = mobilised_friction(normal, shear, config.object.friction).mean(axis=1)
    slipped = trace["label/slipped_fraction"].mean(axis=1)
    time = SAMPLE_S * np.arange(len(phase), dtype=np.float64)
    # Whichever limit is reached first, in units of the one for displacement.
    motion = np.maximum(displacement, np.abs(turn) / SLIP_ROTATION_RAD * SLIP_DISPLACEMENT_M)
    events = find_events(
        time,
        carry,
        trace["label/object_state"],
        slipped,
        mobilised,
        motion,
        recorded.result.metrics.drop_time_s,
    )
    skin = config.fingertip
    assert skin is not None
    frames = np.concatenate(
        [trace["obs/tactile_normal_n"][..., None], trace["obs/tactile_shear_n"]], axis=-1
    )
    places = taxel_grid(skin.taxels, config.gripper.pad_half_size_m[1:])
    moment = places[:, 0] * shear[..., 1] - places[:, 1] * shear[..., 0]
    return TurnEpisode(
        name=config.name,
        loading=str(scenario.loading),
        shape=config.object.shape,
        mass_kg=config.object.mass_kg,
        friction=config.object.friction,
        grip_n=config.controller.target_force_n,
        start=start,
        grasp=int(np.flatnonzero(phase == Phase.GRASP)[0]),
        events=events,
        frames=frames.astype(np.float32),
        utilisation=mobilised.astype(np.float32),
        slipped_fraction=slipped.astype(np.float32),
        displacement_m=displacement.astype(np.float32),
        sliding=(normal > 1e-6) & (trace["truth/taxel_slip_speed_m_s"] >= 0.05e-3),
        lever_m=config.object.centre_of_mass_shift_m[1],
        turn_rad=turn.astype(np.float32),
        moment_n_m=moment.sum(axis=-1).astype(np.float32),
    )


def load_turn(path: Path) -> TurnEpisode:
    return TurnEpisode(**stored_values(path))


def _record_to(task: tuple[TurnScenario, Path]) -> dict[str, Any]:
    scenario, directory = task
    episode = record_turn(scenario)
    save(episode, directory)
    return {
        "name": episode.name,
        "config_digest": scenario.config.digest[:16],
        "episode_digest": digest(episode),
        "loading": episode.loading,
        "shape": episode.shape,
        "mass_kg": episode.mass_kg,
        "friction": episode.friction,
        "grip_n": episode.grip_n,
        "lever_mm": 1e3 * episode.lever_m,
        "largest_turn_rad": float(np.abs(episode.turn_rad[episode.start : -25]).max()),
        "largest_mobilised": float(episode.utilisation[episode.start : -25].max()),
        **{k: None if np.isnan(v) else v for k, v in dataclasses.asdict(episode.events).items()},
    }


def record_turn_sets(
    sets: list[TurnSet], directory: Path, workers: int | None = None
) -> list[dict[str, Any]]:
    """Record whole sets to ``directory/<set>/`` and return their index."""
    tasks = [(s, directory / which) for which in sets for s in turn_scenarios(which)]
    return parallel_map(_record_to, tasks, workers)
