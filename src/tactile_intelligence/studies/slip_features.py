"""Features of recorded episodes for any sensor condition and filter, in parallel."""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from tactile_intelligence.config import FingertipConfig, GripperConfig, SensorErrorConfig
from tactile_intelligence.detection.evaluation import Truth
from tactile_intelligence.detection.features import FeatureExtractor
from tactile_intelligence.detection.filters import FILTERS, SPATIAL_FILTERS
from tactile_intelligence.experiments.batch import parallel_map
from tactile_intelligence.experiments.slip_dataset import (
    NEAR_LIMIT,
    SAMPLE_S,
    SlipEpisode,
    load,
    reported_frames,
)
from tactile_intelligence.experiments.slip_scenarios import SET_SIZE, SlipSet
from tactile_intelligence.experiments.turn_dataset import load_turn
from tactile_intelligence.experiments.turn_scenarios import TURN_SIZE, TurnSet
from tactile_intelligence.interfaces import FloatArray
from tactile_intelligence.simulation.taxels import taxel_grid
from tactile_intelligence.studies.tactile_calibration import IMPERFECT

CHUNK = 27


@dataclass(frozen=True)
class SensorCondition:
    errors: SensorErrorConfig = SensorErrorConfig()  # noqa: RUF009 - frozen
    dead_taxels: int = 0
    # Test only: replace the total normal force by its value at the lift, so that no
    # detector can profit from the solver raising it during sliding.
    hold_normal: bool = False


def _scaled(factor: float) -> SensorErrorConfig:
    names = (
        "noise_n",
        "resolution_n",
        "bias_n",
        "gain_error",
        "crosstalk",
        "hysteresis_n",
        "delay_s",
    )
    return SensorErrorConfig(**{n: factor * getattr(IMPERFECT, n) for n in names})


# Assumed magnitudes, multiples of those of Phase 03. They describe no product. Single
# errors are twice the moderate size on an otherwise ideal sensor.
CONDITIONS: dict[str, SensorCondition] = {
    "ideal": SensorCondition(),
    "low": SensorCondition(_scaled(0.5)),
    "moderate": SensorCondition(IMPERFECT),
    "high": SensorCondition(_scaled(2.0)),
    "noise": SensorCondition(SensorErrorConfig(noise_n=0.01)),
    "quantisation": SensorCondition(SensorErrorConfig(resolution_n=0.02)),
    "bias": SensorCondition(SensorErrorConfig(bias_n=0.02)),
    "gain": SensorCondition(SensorErrorConfig(gain_error=0.1)),
    "crosstalk": SensorCondition(SensorErrorConfig(crosstalk=0.06)),
    "hysteresis": SensorCondition(SensorErrorConfig(hysteresis_n=0.02)),
    "delay 20 ms": SensorCondition(SensorErrorConfig(delay_s=0.02)),
    "sampled at 100 Hz": SensorCondition(SensorErrorConfig(period_s=0.01)),
    "sampled at 50 Hz": SensorCondition(SensorErrorConfig(period_s=0.02)),
    "dropout 5 %": SensorCondition(SensorErrorConfig(dropout=0.05)),
    "6 dead taxels": SensorCondition(dead_taxels=6),
    "combined": SensorCondition(
        dataclasses.replace(IMPERFECT, period_s=0.01, dropout=0.02), dead_taxels=3
    ),
    "moderate, normal force held": SensorCondition(IMPERFECT, hold_normal=True),
}


@dataclass(frozen=True)
class FeatureSet:
    """Features from the lift on, (episodes, samples, features), with their truth."""

    features: NDArray[np.float32]
    truths: list[Truth]
    names: list[str]
    shapes: list[str]
    loadings: list[str]
    frictions: FloatArray
    displacement_m: NDArray[np.float32]
    first_s: float

    def only(self, keep: list[int]) -> FeatureSet:
        return FeatureSet(
            self.features[keep],
            [self.truths[i] for i in keep],
            [self.names[i] for i in keep],
            [self.shapes[i] for i in keep],
            [self.loadings[i] for i in keep],
            self.frictions[keep],
            self.displacement_m[keep],
            self.first_s,
        )


def sensor_positions() -> FloatArray:
    return taxel_grid(FingertipConfig().taxels, GripperConfig().pad_half_size_m[1:])


def truth_of(episode: SlipEpisode) -> Truth:
    e = episode.events
    near = np.diff((episode.utilisation >= NEAR_LIMIT).astype(np.int8), prepend=0, append=0)
    time = episode.time_s
    spans = tuple(
        (float(time[a]), float(time[b - 1]))
        for a, b in zip(np.flatnonzero(near == 1), np.flatnonzero(near == -1), strict=True)
    )
    return Truth(e.scored_from_s, e.scored_until_s, e.gross_s, e.near_limit_s, e.failure_s, spans)


def extract(
    episodes: list[SlipEpisode],
    condition: SensorCondition,
    filters: list[str],
    rotational: bool = False,
) -> dict[str, NDArray[np.float32]]:
    """Run the online extractor over whole episodes side by side."""
    start, grasp = episodes[0].start, episodes[0].grasp
    assert all((e.start, e.grasp) == (start, grasp) for e in episodes)
    reported = [reported_frames(e, condition.errors, condition.dead_taxels) for e in episodes]
    values = np.stack([r[0] for r in reported]).astype(np.float64)
    valid = np.stack([r[1] for r in reported])
    if condition.hold_normal:
        total = values[..., 0].sum(axis=-1)
        before = np.median(total[:, start - 20 : start], axis=1, keepdims=True)
        scale = before / np.where(np.abs(total) > 1e-6, total, 1.0)
        values[:, start:, ..., 0] *= np.clip(scale[:, start:], 0.5, 2.0)[..., None]
    result = {}
    for name in filters:
        extractor = FeatureExtractor(
            sensor_positions(),
            (FILTERS | SPATIAL_FILTERS)[name],
            SAMPLE_S,
            rotational=rotational,
        )
        for step in range(start):
            extractor.observe(values[:, step], valid[:, step], unloaded=step < grasp)
        extractor.start()
        rows = [
            extractor.update(values[:, step], valid[:, step])
            for step in range(start, values.shape[1])
        ]
        result[name] = np.stack(rows, axis=1).astype(np.float32)
    return result


def _task(
    task: tuple[list[Path], str, list[str], bool],
) -> tuple[dict[str, NDArray[np.float32]], FeatureSet]:
    paths, condition, filters, rotational = task
    episodes = [load_turn(p) if p.name.startswith("turn-") else load(p) for p in paths]
    found = extract(episodes, CONDITIONS[condition], filters, rotational)
    start = episodes[0].start
    about = FeatureSet(
        np.zeros((len(episodes), 0, 0), dtype=np.float32),
        [truth_of(e) for e in episodes],
        [e.name for e in episodes],
        [e.shape for e in episodes],
        [e.loading for e in episodes],
        np.array([e.friction for e in episodes]),
        np.stack([e.displacement_m[start:] for e in episodes]),
        float(episodes[0].time_s[start]),
    )
    return found, about


def compute[S: (SlipSet, TurnSet)](
    requests: list[tuple[S, str, list[str]]],
    recordings: Path,
    workers: int | None = None,
    *,
    rotational: bool = False,
) -> dict[tuple[S, str, str], FeatureSet]:
    """Feature sets for (set, condition, filters) requests, keyed by set, condition, filter."""
    sizes: dict[str, int] = {str(k): n for k, n in (*SET_SIZE.items(), *TURN_SIZE.items())}
    tasks, owners = [], []
    for which, condition, filters in requests:
        paths = [recordings / which / f"{which}-{i:03d}.npz" for i in range(sizes[which])]
        for at in range(0, len(paths), CHUNK):
            tasks.append((paths[at : at + CHUNK], condition, filters, rotational))
            owners.append((which, condition))
    done = parallel_map(_task, tasks, workers)
    result = {}
    for which, condition, filters in requests:
        parts = [d for d, o in zip(done, owners, strict=True) if o == (which, condition)]
        about = [a for _, a in parts]
        for name in filters:
            result[which, condition, name] = FeatureSet(
                np.concatenate([found[name] for found, _ in parts]),
                [t for a in about for t in a.truths],
                [n for a in about for n in a.names],
                [s for a in about for s in a.shapes],
                [k for a in about for k in a.loadings],
                np.concatenate([a.frictions for a in about]),
                np.concatenate([a.displacement_m for a in about]),
                about[0].first_s,
            )
    return result
