"""Records the preliminary labelled episodes of Phase 04 and an index of them.

The episodes themselves are too large for the repository. They are deterministic, so the
digests in the index identify them.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path

import numpy as np

from tactile_intelligence.analysis.slip_labels import SlipCriteria, SlipState
from tactile_intelligence.config import ExperimentConfig
from tactile_intelligence.experiments.batch import parallel_map
from tactile_intelligence.experiments.sequence import Phase
from tactile_intelligence.experiments.tactile_episodes import preliminary_configs, record_episode
from tactile_intelligence.studies.output import Row, write_csv, write_summary

EPISODES = Path("runs/tactile_episodes")


def record(task: tuple[ExperimentConfig, Path | None]) -> Row:
    config, folder = task
    episode = record_episode(config)
    if folder is not None:
        folder.mkdir(parents=True, exist_ok=True)
        episode.trace.save(folder / f"{config.name}.npz")
    states = episode.trace["label/object_state"]
    carry = np.isin(episode.trace["phase"], (Phase.LIFT, Phase.HOLD))
    metrics = episode.result.metrics
    return {
        "name": config.name,
        "config_digest": config.digest[:16],
        "trace_digest": episode.trace.digest[:16],
        "outcome": metrics.outcome,
        "samples": len(states),
        "stick_share": float((states[carry] == SlipState.STICK).mean()),
        "partial_share": float((states[carry] == SlipState.PARTIAL).mean()),
        "gross_share": float((states[carry] == SlipState.GROSS).mean()),
        "partial_onset_s": episode.onset_s(SlipState.PARTIAL),
        "gross_onset_s": episode.onset_s(SlipState.GROSS),
        "displaced_1mm_s": metrics.slip_time_s,
        "drop_s": metrics.drop_time_s,
    }


def run(output: Path, workers: int | None = None) -> None:
    rows = parallel_map(record, [(c, EPISODES) for c in preliminary_configs()], workers)
    write_csv(output / "labelled_episodes.csv", rows)
    write_summary(
        output / "labelled_episodes_summary.json",
        {
            "episodes": len(rows),
            "criteria": dataclasses.asdict(SlipCriteria()),
            "with_partial_slip": sum(r["partial_share"] > 0 for r in rows),
            "with_gross_slip": sum(r["gross_share"] > 0 for r in rows),
        },
    )
