"""Episode outcome and metrics, computed from privileged channels after the run."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

import numpy as np
from numpy.typing import NDArray

from tactile_intelligence.config import ExperimentConfig
from tactile_intelligence.experiments.sequence import Phase
from tactile_intelligence.experiments.trace import Trace
from tactile_intelligence.interfaces import FloatArray

# Object motion in the gripper that counts as slip. It is well above the
# numerical creep measured in docs/phase_01_report.md.
SLIP_DISPLACEMENT_M = 0.001
# Pivoting about the pads that counts as slip on the arm: 1 mm at a 20 mm lever.
SLIP_ROTATION_RAD = 0.05
# Two-pad contact interrupted for longer than this counts as a drop.
CONTACT_LOSS_S = 0.02


class Outcome(StrEnum):
    HELD = "held"
    SLIPPED = "slipped"  # still held at the end, but moved by more than 1 mm
    DROPPED = "dropped"
    NOT_GRASPED = "not_grasped"  # no two-pad contact when the lift began


@dataclass(frozen=True)
class EpisodeMetrics:
    """Forces are true contact normals averaged over both fingers.

    "Carry" is the lift and hold phases. After a drop, carry statistics cover only
    the time up to the drop, so they must not be compared with complete episodes.
    """

    outcome: Outcome
    slip_time_s: float | None
    drop_time_s: float | None
    max_displacement_m: float
    max_rotation_rad: float
    mean_grip_force_n: float
    peak_grip_force_n: float
    grip_impulse_n_s: float
    hold_force_error_n: float | None
    max_friction_utilisation: float
    max_penetration_m: float


def kept_in_place(metrics: EpisodeMetrics) -> bool:
    """Held without translating or pivoting: the success criterion on the arm.

    The bench grasps objects at their centre and needs no limit on rotation. An
    off-centre load can pivot an object while its origin hardly moves.
    """
    return metrics.outcome is Outcome.HELD and metrics.max_rotation_rad <= SLIP_ROTATION_RAD


def evaluate(trace: Trace, config: ExperimentConfig) -> EpisodeMetrics:
    """Metrics of a bench episode."""
    phase = trace["phase"]
    hold = np.flatnonzero(phase == Phase.HOLD)
    return evaluate_windows(
        trace,
        config,
        grasp=phase == Phase.GRASP,
        carry=np.flatnonzero((phase == Phase.LIFT) | (phase == Phase.HOLD)),
        settled=hold[hold.size // 2 :],
    )


def evaluate_windows(
    trace: Trace,
    config: ExperimentConfig,
    *,
    grasp: NDArray[np.bool_],
    carry: NDArray[np.intp],
    settled: NDArray[np.intp],
) -> EpisodeMetrics:
    """Metrics for any sequence, given its grasp mask, carry steps and settled hold steps."""
    dt = config.solver.timestep_s
    reference = int(carry[0])
    normals = trace["truth/pad_normal_n"]
    force = normals.mean(axis=1)

    drop = _first_loss(normals[carry], round(CONTACT_LOSS_S / dt))
    kept = carry if drop is None else carry[:drop]
    # A pad that slides past the object may lose it on the very first carry step.
    window = kept if kept.size else carry[:1]

    offset = trace["truth/object_in_gripper_m"] - trace["truth/object_in_gripper_m"][reference]
    # Pad plane only: motion along the closing axis is centring and compliance.
    displacement = np.linalg.norm(offset[window][:, 1:], axis=1)
    slipped = np.flatnonzero(displacement > SLIP_DISPLACEMENT_M)
    outcome = Outcome.HELD
    if drop == 0:
        outcome = Outcome.NOT_GRASPED
    elif drop is not None:
        outcome = Outcome.DROPPED
    elif slipped.size:
        outcome = Outcome.SLIPPED

    error = None
    if drop is None and settled.size:
        deviation = force[settled] - config.controller.target_force_n
        error = float(np.sqrt(np.mean(deviation**2)))
    time = trace["time_s"]
    gripping = np.flatnonzero(grasp | np.isin(np.arange(grasp.size), window))
    return EpisodeMetrics(
        outcome=outcome,
        slip_time_s=float(time[window[slipped[0]]]) if slipped.size else None,
        drop_time_s=None if drop is None else float(time[carry[drop]]),
        max_displacement_m=float(displacement.max()),
        max_rotation_rad=_max_rotation(trace["truth/object_rotation_in_gripper"], window),
        mean_grip_force_n=float(force[window].mean()),
        peak_grip_force_n=float(force[gripping].max()),
        grip_impulse_n_s=float(force[gripping].sum() * dt),
        hold_force_error_n=error,
        max_friction_utilisation=float(trace["truth/friction_utilisation"][window].max()),
        max_penetration_m=float(trace["truth/max_penetration_m"][window].max()),
    )


def _first_loss(normals: FloatArray, minimum_steps: int) -> int | None:
    """Index where two-pad contact ends for at least ``minimum_steps``.

    A loss that lasts until the end of the window also counts.
    """
    lost = (normals <= 0).any(axis=1)
    run = 0
    for index, value in enumerate(lost):
        run = run + 1 if value else 0
        if run >= minimum_steps or (run and index == lost.size - 1):
            return index - run + 1
    return None


def _max_rotation(rotations: FloatArray, window: NDArray[np.intp]) -> float:
    matrices = rotations[window].reshape(-1, 3, 3)
    trace = np.einsum("ij,nij->n", matrices[0], matrices)
    return float(np.arccos(np.clip((trace - 1) / 2, -1, 1)).max())
