"""Labelled tactile episodes: sensor frames, privileged truth and slip labels.

Channels keep the origin prefixes of ``trace.py``. ``obs/tactile_*`` holds the frames a
controller would receive; ``truth/taxel_*`` and ``label/*`` must never reach one.
"""

from __future__ import annotations

import dataclasses
import itertools
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from tactile_intelligence.analysis.slip_labels import (
    SlipCriteria,
    SlipLabeller,
    SlipState,
    object_state,
)
from tactile_intelligence.config import (
    ControllerConfig,
    DisturbanceConfig,
    ExperimentConfig,
    FingertipConfig,
    GripperConfig,
    ObjectConfig,
    ObjectShape,
    SensorErrorConfig,
    SequenceConfig,
    TactileConfig,
)
from tactile_intelligence.environments.base import GraspEnvironment
from tactile_intelligence.environments.bench import GripperBench
from tactile_intelligence.experiments.batch import parallel_map
from tactile_intelligence.experiments.episode import EpisodeResult, run_episode
from tactile_intelligence.experiments.sequence import Phase, sequence_at
from tactile_intelligence.experiments.trace import Trace
from tactile_intelligence.interfaces import FloatArray
from tactile_intelligence.studies.output import Row, write_csv, write_summary

SIZES: dict[ObjectShape, tuple[float, ...]] = {
    "cuboid": (0.05, 0.05, 0.08),
    "cylinder": (0.05, 0.09),
    "sphere": (0.05,),
}


@dataclass(frozen=True)
class TactileEpisode:
    result: EpisodeResult
    trace: Trace

    def onset_s(self, state: SlipState) -> float | None:
        """First time after the grasp at which the object reached ``state``."""
        found = np.flatnonzero(self.trace["label/object_state"] >= state)
        return float(self.trace["time_s"][found[0]]) if found.size else None


def record_episode(
    config: ExperimentConfig,
    *,
    criteria: SlipCriteria | None = None,
    every: int = 2,
    environment: GraspEnvironment | None = None,
    on_step: Callable[[GraspEnvironment], None] | None = None,
) -> TactileEpisode:
    """Run a bench episode with a compliant fingertip and label every physics step.

    Labels advance at every step; the trace keeps one row in ``every``.
    """
    env = environment or GripperBench(config)
    dt = config.solver.timestep_s
    labellers = SlipLabeller(criteria), SlipLabeller(criteria)
    rows: list[dict[str, object]] = []
    step = 0

    def after() -> bool:
        nonlocal step
        truth, frames = env.ground_truth(), env.observe().tactile
        if truth.patches is None or frames is None:
            raise ValueError("labelled episodes need a compliant fingertip")
        phase = sequence_at(config.sequence, step, dt).phase
        if phase is Phase.LIFT and sequence_at(config.sequence, step - 1, dt).phase is Phase.GRASP:
            for labeller, patch in zip(labellers, truth.patches, strict=True):
                labeller.start(patch)
        labels = [
            labeller.update(patch, dt)
            for labeller, patch in zip(labellers, truth.patches, strict=True)
        ]
        # Slip is defined for the carry only: closing and release slide on purpose.
        carry = phase in (Phase.LIFT, Phase.HOLD)
        states = [label.state if carry else SlipState.NO_CONTACT for label in labels]
        if step % every == 0:
            patches = truth.patches
            rows.append(
                {
                    "time_s": step * dt,
                    "phase": float(phase),
                    "obs/tactile_time_s": [f.time_s for f in frames],
                    "obs/tactile_normal_n": [f.normal_n for f in frames],
                    "obs/tactile_shear_n": [f.shear_n for f in frames],
                    "obs/tactile_valid": [f.valid for f in frames],
                    "truth/taxel_normal_n": [p.normal_n for p in patches],
                    "truth/taxel_shear_n": [p.shear_n for p in patches],
                    "truth/taxel_slip_m": [p.slip_m for p in patches],
                    "truth/taxel_slip_speed_m_s": [
                        np.linalg.norm(p.slip_velocity_m_s, axis=1) for p in patches
                    ],
                    "truth/object_in_gripper_m": truth.object_in_gripper_m,
                    "truth/object_velocity_m_s": truth.object_velocity_m_s,
                    "truth/external_wrench": truth.external_wrench,
                    "label/state": [float(s) for s in states],
                    "label/object_state": float(object_state(*states)),
                    "label/slipped_fraction": [label.slipped_fraction for label in labels],
                    "label/active_fraction": [label.active_fraction for label in labels],
                    "label/utilisation": [label.utilisation for label in labels],
                }
            )
        step += 1
        if on_step is not None:
            on_step(env)
        return True

    result = run_episode(config, env, after)
    arrays: dict[str, FloatArray] = {
        name: np.array([row[name] for row in rows], dtype=np.float64) for name in rows[0]
    }
    return TactileEpisode(result, Trace(arrays))


def preliminary_configs(errors: SensorErrorConfig | None = None) -> list[ExperimentConfig]:
    """A fixed grid that covers every label. It is not a benchmark split.

    The cases are written down rather than sampled, and share nothing with the
    development, tuning and held-out scenarios.
    """
    configs = []
    tactile = TactileConfig(errors=errors or SensorErrorConfig())
    lift = SequenceConfig(settle_s=0.05, grasp_s=0.6, lift_s=0.6, hold_s=1.3, release_s=0.05)
    for shape, friction in itertools.product(SIZES, (0.35, 0.6)):
        mass = 0.25
        weight = mass * 9.81
        # Grip force that holds the resting object with a margin of 1.6, or 0.9.
        firm, weak = (margin * weight / (2 * friction) for margin in (1.6, 0.9))
        beyond = 2 * friction * firm - weight
        down = DisturbanceConfig(0.2, 1.05, (0, 0, -1.25 * beyond), shape="ramp")
        pulse = DisturbanceConfig(0.3, 0.12, (0, 0, -1.5 * beyond), shape="half_sine")
        partial = DisturbanceConfig(0.2, 1.05, (0, 0, -0.85 * beyond), shape="ramp")
        cases: dict[str, tuple[float, tuple[DisturbanceConfig, ...]]] = {
            "stable": (firm, ()),
            "partial": (firm, (partial,)),
            "overload": (firm, (down,)),
            "pulse": (firm, (pulse,)),
            "weak": (weak, ()),
        }
        for name, (force, disturbances) in cases.items():
            configs.append(
                ExperimentConfig(
                    name=f"{shape}-{friction}-{name}",
                    object=ObjectConfig(shape, SIZES[shape], mass, friction),
                    gripper=GripperConfig(friction_loss_n=0.0),
                    controller=ControllerConfig(target_force_n=force),
                    sequence=lift,
                    disturbances=disturbances,
                    fingertip=FingertipConfig(),
                    tactile=tactile,
                )
            )
    return configs


def _generate(task: tuple[ExperimentConfig, Path | None]) -> Row:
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


def generate(results: Path, workers: int | None = None, folder: Path | None = None) -> list[Row]:
    """Write the episodes to ``folder`` and their index to ``results``."""
    rows = parallel_map(_generate, [(c, folder) for c in preliminary_configs()], workers)
    write_csv(results / "labelled_episodes.csv", rows)
    write_summary(
        results / "labelled_episodes_summary.json",
        {
            "episodes": len(rows),
            "criteria": dataclasses.asdict(SlipCriteria()),
            "with_partial_slip": sum(r["partial_share"] > 0 for r in rows),
            "with_gross_slip": sum(r["gross_share"] > 0 for r in rows),
        },
    )
    return rows
