"""Do the slip labels agree with forces and motion, and can single taxels be seen to slide?

Labels come from kinematics: how far each taxel has moved over the object. The checks use
what the labels do not: forces relative to the true friction, and the object's motion.
Training and tuning recordings only.
"""

from __future__ import annotations

import itertools
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from tactile_intelligence.analysis.partial_slip import winkler_slip_fraction
from tactile_intelligence.detection.evaluation import RankedSamples, Samples
from tactile_intelligence.detection.features import FeatureExtractor
from tactile_intelligence.detection.filters import FILTERS
from tactile_intelligence.experiments.batch import parallel_map
from tactile_intelligence.experiments.slip_dataset import (
    SAMPLE_S,
    SlipEpisode,
    load,
    reported_frames,
)
from tactile_intelligence.experiments.slip_scenarios import SET_SIZE, SlipSet
from tactile_intelligence.interfaces import FloatArray
from tactile_intelligence.studies.output import Row, write_csv, write_summary
from tactile_intelligence.studies.slip_features import CONDITIONS, sensor_positions
from tactile_intelligence.studies.slip_recording import RECORDINGS

SHAPES = ("cuboid", "cylinder", "sphere")
AT_LIMIT = 0.95
EVERY = 10  # samples between two looks at the single taxels


def _paths(recordings: Path, *sets: SlipSet) -> list[Path]:
    return [recordings / s / f"{s}-{i:03d}.npz" for s in sets for i in range(SET_SIZE[s])]


def _until(episode: SlipEpisode) -> int:
    return round(episode.events.scored_until_s / SAMPLE_S)


def _ms(late: float, early: float) -> float:
    return 1000 * (late - early)


def check_episode(path: Path) -> Row:
    """Event times next to forces and motion that did not enter the labels."""
    episode = load(path)
    events, start, stop = episode.events, episode.start, _until(episode)
    frames = episode.frames[start:stop].astype(np.float64)
    normal = np.maximum(frames[..., 0], 0.0)
    pressed = normal > 0.05 * normal.max(axis=-1, keepdims=True)
    # On a flat face sensor axes are contact axes, so every ratio is a friction coefficient.
    use = np.linalg.norm(frames[..., 1:], axis=-1) / np.maximum(normal, 1e-9) / episode.friction
    sliding = episode.sliding[start:stop] & pressed
    resting = pressed & ~episode.sliding[start:stop]
    at_limit = use >= AT_LIMIT
    u = episode.utilisation
    long_at_limit = np.convolve(u[start:stop] >= 0.99, np.ones(10), "valid").max() >= 10
    row: dict[str, object] = {
        "name": episode.name,
        "shape": episode.shape,
        "loading": episode.loading,
        "sliding_samples": int(sliding.sum()),
        "sliding_at_limit": int((sliding & at_limit).sum()),
        "resting_samples": int(resting.sum()),
        "resting_at_limit": int((resting & at_limit).sum()),
        "at_limit_without_gross": bool(long_at_limit and not np.isfinite(events.gross_s)),
        "gross": bool(np.isfinite(events.gross_s)),
        "partial_ms": _ms(events.partial_s, events.scored_from_s),
        "partial_to_gross_ms": _ms(events.gross_s, events.partial_s),
        "advanced_to_gross_ms": _ms(events.gross_s, events.advanced_s),
        "near_limit_to_gross_ms": _ms(events.gross_s, events.near_limit_s),
        "gross_to_failure_ms": _ms(events.failure_s, events.gross_s),
        "slipped_minus_model": float("nan"),
        "utilisation_at_gross": float("nan"),
        "displacement_at_gross_um": float("nan"),
    }
    if np.isfinite(events.gross_s):
        at = round(events.gross_s / SAMPLE_S)
        row["utilisation_at_gross"] = float(u[at])
        row["displacement_at_gross_um"] = 1e6 * float(episode.displacement_m[at])
    # The spring model holds while the load rises: compare at the first passage of 0.6.
    passed = np.flatnonzero(u[start:stop] >= 0.6)
    if passed.size and episode.loading not in ("shock", "pulse", "step"):
        at = start + int(passed[0])
        row["slipped_minus_model"] = float(
            episode.slipped_fraction[at] - winkler_slip_fraction(float(u[at]))
        )
    return row


def _local_task(
    task: tuple[Path, str],
) -> tuple[str, str, FloatArray, FloatArray, NDArray[np.bool_]]:
    """Per-taxel scores of one episode, and whether each taxel slides. Truth is not input."""
    path, condition = task
    episode = load(path)
    sensor = CONDITIONS[condition]
    reported, valid = reported_frames(episode, sensor.errors, sensor.dead_taxels)
    values = reported.astype(np.float64)
    extractor = FeatureExtractor(sensor_positions(), FILTERS["exponential 5 ms"], SAMPLE_S)
    for step in range(episode.start):
        extractor.observe(values[None, step], valid[None, step], unloaded=step < episode.grasp)
    extractor.start()
    raw, corrected, truth = [], [], []
    for step in range(episode.start, _until(episode)):
        extractor.update(values[None, step], valid[None, step])
        if (step - episode.start) % EVERY:
            continue
        found = extractor.local_limit_use
        assert found is not None
        normal = values[step, ..., 0]
        # Judge only what the sensor can see: taxels with a tenth of the peak force.
        seen = normal > 0.1 * normal.max(axis=-1, keepdims=True)
        shear = np.linalg.norm(values[step, ..., 1:], axis=-1)
        raw.append((shear / np.maximum(normal, 1e-9))[seen])
        corrected.append(found[0][seen])
        truth.append(episode.sliding[step][seen])
    return (
        episode.shape,
        condition,
        np.concatenate(raw),
        np.concatenate(corrected),
        np.concatenate(truth),
    )


def _local_rows(recordings: Path, workers: int | None) -> list[Row]:
    conditions = ("ideal", "moderate", "high")
    tasks = list(itertools.product(_paths(recordings, SlipSet.TUNE), conditions))
    found = parallel_map(_local_task, tasks, workers)
    rows: list[Row] = []
    for condition, shape in itertools.product(conditions, SHAPES):
        parts = [f for f in found if f[:2] == (shape, condition)]
        truth = np.concatenate([p[4] for p in parts])
        episode = np.zeros(len(truth), dtype=np.intp)
        scores = {
            "shear / normal": np.concatenate([p[2] for p in parts]),
            "share of estimated limit": np.concatenate([p[3] for p in parts]),
        }
        for name, score in scores.items():
            auroc, ap = RankedSamples(Samples(score, truth, episode)).areas()
            alarmed = score >= 0.9
            fixed = name != "shear / normal"
            rows.append(
                {
                    "condition": condition,
                    "shape": shape,
                    "score": name,
                    "taxel_samples": len(truth),
                    "sliding_share": float(truth.mean()),
                    "auroc": auroc,
                    "pr_auc": ap,
                    "precision_at_0.9": float(truth[alarmed].mean()) if fixed else None,
                    "recall_at_0.9": float(alarmed[truth].mean()) if fixed else None,
                }
            )
    return rows


def run(output: Path, workers: int | None = None, recordings: Path = RECORDINGS) -> None:
    rows = parallel_map(check_episode, _paths(recordings, SlipSet.TRAIN, SlipSet.TUNE), workers)
    write_csv(output / "label_checks.csv", rows)
    local = _local_rows(recordings, workers)
    write_csv(output / "local_slip.csv", local)

    flat = [r for r in rows if r["shape"] == "cuboid"]
    gross = [r for r in rows if r["gross"]]

    def middle(name: str, chosen: list[Row]) -> dict[str, float]:
        values = np.array([r[name] for r in chosen], dtype=np.float64)
        values = values[np.isfinite(values)]
        low, half, high = np.quantile(values, (0.1, 0.5, 0.9))
        return {"p10": float(low), "median": float(half), "p90": float(high), "n": len(values)}

    def share(part: str, whole: str) -> float:
        return float(sum(r[part] for r in flat) / sum(r[whole] for r in flat))

    timing = ("partial_to_gross_ms", "advanced_to_gross_ms", "near_limit_to_gross_ms")
    write_summary(
        output / "slip_truth_summary.json",
        {
            "flat: sliding taxels at their friction limit": share(
                "sliding_at_limit", "sliding_samples"
            ),
            "flat: resting taxels at their friction limit": share(
                "resting_at_limit", "resting_samples"
            ),
            "episodes": len(rows),
            "gross": len(gross),
            "at the limit for 20 ms, not labelled gross": sum(
                bool(r["at_limit_without_gross"]) for r in rows
            ),
            **{
                n: middle(n, gross)
                for n in (
                    "utilisation_at_gross",
                    "displacement_at_gross_um",
                    "gross_to_failure_ms",
                    *timing,
                )
            },
            "slipped share minus spring model": middle("slipped_minus_model", list(rows)),
        },
    )
