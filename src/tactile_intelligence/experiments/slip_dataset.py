"""Recorded slip episodes: ideal sensor frames, privileged events, and reported frames.

Sensor errors do not act back on the bench, whose controller never reads the taxels. One
recording can therefore be passed through any number of sensors, which makes comparisons
between sensor conditions paired.
"""

from __future__ import annotations

import dataclasses
import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from tactile_intelligence.analysis.slip_labels import SlipState
from tactile_intelligence.config import SensorErrorConfig
from tactile_intelligence.environments.bench import GripperBench
from tactile_intelligence.experiments.batch import parallel_map
from tactile_intelligence.experiments.metrics import SLIP_DISPLACEMENT_M
from tactile_intelligence.experiments.sequence import Phase
from tactile_intelligence.experiments.slip_scenarios import SlipScenario, SlipSet, scenarios
from tactile_intelligence.experiments.tactile_episodes import record_episode
from tactile_intelligence.experiments.trace import Trace
from tactile_intelligence.interfaces import FloatArray, TactileFrame, TactileSource
from tactile_intelligence.sensors.errors import SensorErrors

SAMPLE_S = 0.002
# From here on the grasp counts as close to its limit. Used to sort, never as a label.
NEAR_LIMIT = 0.8

Frames = NDArray[np.float32]  # (time, finger, taxel, [normal, shear y, shear z])


@dataclass(frozen=True)
class SlipEvents:
    """Privileged event times in seconds from the start of the episode; NaN if absent."""

    scored_from_s: float
    scored_until_s: float
    partial_s: float
    advanced_s: float
    near_limit_s: float  # start of the last stretch near the limit before gross slip
    gross_s: float
    failure_s: float


@dataclass(frozen=True)
class SlipEpisode:
    name: str
    loading: str
    shape: str
    mass_kg: float
    friction: float
    grip_n: float
    start: int  # first sample of the lift
    grasp: int  # first sample of the grasp, when the sensor is zeroed
    events: SlipEvents
    frames: Frames
    # Privileged channels, for evaluation only.
    utilisation: NDArray[np.float32]
    slipped_fraction: NDArray[np.float32]
    displacement_m: NDArray[np.float32]
    sliding: NDArray[np.bool_]  # (time, finger, taxel)

    @property
    def time_s(self) -> FloatArray:
        return SAMPLE_S * np.arange(len(self.frames), dtype=np.float64)


def _first(mask: NDArray[np.bool_], times: FloatArray) -> float:
    found = np.flatnonzero(mask)
    return float(times[found[0]]) if found.size else float("nan")


def find_events(
    time_s: FloatArray,
    carry: NDArray[np.bool_],
    state: FloatArray,
    slipped: FloatArray,
    utilisation: FloatArray,
    displacement_m: FloatArray,
    drop_s: float | None,
) -> SlipEvents:
    """Event times of one episode. See docs/detector_evaluation_protocol.md."""
    times = time_s[carry]
    gross = _first(state[carry] == SlipState.GROSS, times)
    moved = _first(displacement_m[carry] > SLIP_DISPLACEMENT_M, times)
    failure = float(np.nanmin([moved, np.nan if drop_s is None else drop_s, np.inf]))
    until = min(float(times[-1]), failure)
    near = float("nan")
    if np.isfinite(gross):
        before = np.flatnonzero(carry & (time_s <= gross))
        low = np.flatnonzero(utilisation[before] < NEAR_LIMIT)
        entered = min(int(low[-1]) + 1, before.size - 1) if low.size else 0
        near = float(time_s[before[entered]])
        until = max(until, gross)
    return SlipEvents(
        scored_from_s=float(times[0]),
        scored_until_s=until,
        partial_s=_first(state[carry] >= SlipState.PARTIAL, times),
        advanced_s=_first(slipped[carry] >= 0.5, times),
        near_limit_s=near,
        gross_s=gross,
        failure_s=failure if np.isfinite(failure) else float("nan"),
    )


def record_scenario(scenario: SlipScenario) -> SlipEpisode:
    """Simulate one scenario and keep what detection needs."""
    config = scenario.config
    bench = GripperBench(config)
    if scenario.friction_spread > 0:
        # Every taxel its own coefficient. The mean stays; the validated law does too.
        rng = np.random.default_rng([scenario.seed, 1])
        spread = scenario.friction_spread
        factor = 1 + rng.uniform(-spread, spread, bench.model.npair)
        bench.model.pair_friction[:, :2] *= factor[:, None]
    recorded = record_episode(config, environment=bench, every=2)
    trace = recorded.trace
    phase = trace["phase"]
    carry = (phase == Phase.LIFT) | (phase == Phase.HOLD)
    start = int(np.flatnonzero(carry)[0])
    offset = trace["truth/object_in_gripper_m"] - trace["truth/object_in_gripper_m"][start]
    displacement = np.linalg.norm(offset[:, 1:], axis=1)
    utilisation = trace["label/utilisation"].mean(axis=1)
    slipped = trace["label/slipped_fraction"].mean(axis=1)
    # Whole samples, so that times do not carry rounding from the simulation clock.
    time = SAMPLE_S * np.arange(len(phase), dtype=np.float64)
    events = find_events(
        time,
        carry,
        trace["label/object_state"],
        slipped,
        utilisation,
        displacement,
        recorded.result.metrics.drop_time_s,
    )
    frames = np.concatenate(
        [trace["obs/tactile_normal_n"][..., None], trace["obs/tactile_shear_n"]], axis=-1
    )
    loaded = trace["truth/taxel_normal_n"] > 1e-6
    return SlipEpisode(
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
        utilisation=utilisation.astype(np.float32),
        slipped_fraction=slipped.astype(np.float32),
        displacement_m=displacement.astype(np.float32),
        sliding=loaded & (trace["truth/taxel_slip_speed_m_s"] >= 0.05e-3),
    )


_ARRAYS = ("frames", "utilisation", "slipped_fraction", "displacement_m", "sliding")


def digest(episode: SlipEpisode) -> str:
    """Hash of all recorded channels."""
    return Trace({n: np.asarray(getattr(episode, n), dtype=np.float64) for n in _ARRAYS}).digest[
        :16
    ]


def save(episode: SlipEpisode, directory: Path) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    fields: dict[str, Any] = {
        f.name: getattr(episode, f.name) for f in dataclasses.fields(episode) if f.name != "events"
    }
    path = directory / f"{episode.name}.npz"
    np.savez(path, **fields, events=np.array(dataclasses.astuple(episode.events)))
    return path


def stored_values(path: Path) -> dict[str, Any]:
    """Constructor arguments of the episode in a file."""
    with np.load(path) as stored:
        values = {name: stored[name] for name in stored.files}
    events = SlipEvents(*(float(v) for v in values.pop("events")))
    plain = {k: v.item() if v.ndim == 0 else v for k, v in values.items()}
    return {"events": events, **plain}


def load(path: Path) -> SlipEpisode:
    return SlipEpisode(**stored_values(path))


def _record_to(task: tuple[SlipScenario, Path]) -> dict[str, Any]:
    scenario, directory = task
    episode = record_scenario(scenario)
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
        **{k: None if np.isnan(v) else v for k, v in dataclasses.asdict(episode.events).items()},
    }


def record_sets(
    sets: list[SlipSet], directory: Path, workers: int | None = None
) -> list[dict[str, Any]]:
    """Record whole sets to ``directory/<set>/`` and return their index."""
    tasks = [(s, directory / which) for which in sets for s in scenarios(which)]
    return parallel_map(_record_to, tasks, workers)


def load_set(which: SlipSet, directory: Path) -> list[SlipEpisode]:
    return [load(directory / which / f"{s.config.name}.npz") for s in scenarios(which)]


def reported_frames(
    episode: SlipEpisode, errors: SensorErrorConfig, dead_taxels: int = 0
) -> tuple[Frames, NDArray[np.bool_]]:
    """What a sensor with these errors would have reported, and which elements are valid.

    Every fingertip of every episode is a different specimen of the same sensor. Dead
    taxels are known to be dead: they read zero and are marked invalid.
    """
    identity = int(hashlib.sha256(episode.name.encode()).hexdigest()[:8], 16)
    ideal = episode.frames.astype(np.float64)
    steps, fingers, taxels, _ = ideal.shape
    values = np.zeros_like(ideal)
    valid = np.zeros((steps, fingers, taxels), dtype=np.bool_)
    everywhere = np.ones(taxels, dtype=np.bool_)
    places = np.zeros((taxels, 2))
    for finger in range(fingers):
        sensor = SensorErrors(
            dataclasses.replace(errors, seed=errors.seed + identity), taxels, finger
        )
        for step in range(steps):
            frame = TactileFrame(
                time_s=step * SAMPLE_S,
                source=TactileSource.TAXEL_ARRAY,
                positions_m=places,
                element_area_m2=1.0,
                normal_n=ideal[step, finger, :, 0],
                shear_n=ideal[step, finger, :, 1:],
                valid=everywhere,
            )
            if step == episode.grasp:
                sensor.tare()
            sensor.advance(frame)
            seen = sensor.latest(frame)
            values[step, finger, :, 0], values[step, finger, :, 1:] = seen.normal_n, seen.shear_n
            valid[step, finger] = seen.valid
        if dead_taxels:
            rng = np.random.default_rng([identity, finger, 7])
            dead = rng.choice(taxels, dead_taxels, replace=False)
            values[:, finger, dead], valid[:, finger, dead] = 0.0, False
    return values.astype(np.float32), valid
