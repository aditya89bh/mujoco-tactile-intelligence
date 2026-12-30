"""Privileged slip labels from the motion of the object over each taxel.

The labels use positions and velocities at the contacts, never forces or taxel readings.
A detector that works on sensor frames is therefore not scored against its own input. The
two still share the simulator's Coulomb law: see docs/slip_ground_truth.md.

States of one fingertip, from the path the object has slid over each loaded taxel since
the reference time:

- ``NO_CONTACT``: nothing touches.
- ``STICK``: no loaded taxel has slid by ``threshold_m``.
- ``PARTIAL``: some have, but not in gross slip.
- ``GROSS``: all loaded taxels slide at the same time and have done so for at least
  ``threshold_m``. It lasts until the object has rested on the fingertip for ``rest_s``;
  then the paths start again from zero.

Sliding at the same time matters. While the load changes, different taxels slide one after
the other, so after a while every one of them may have slid although the grasp always held.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum

import numpy as np

from tactile_intelligence.interfaces import FloatArray
from tactile_intelligence.simulation.taxels import PatchTruth


class SlipState(IntEnum):
    NO_CONTACT = 0
    STICK = 1
    PARTIAL = 2
    GROSS = 3


@dataclass(frozen=True)
class SlipCriteria:
    """Chosen in docs/slip_ground_truth.md, before any detector exists."""

    threshold_m: float = 10e-6
    rest_speed_m_s: float = 0.5e-3
    rest_s: float = 0.02
    active_speed_m_s: float = 0.05e-3


@dataclass(frozen=True)
class SlipLabel:
    state: SlipState
    # Share of the loaded taxels that have slid by the threshold.
    slipped_fraction: float
    # Share of the loaded taxels that are sliding right now.
    active_fraction: float
    # Friction used by the whole fingertip. A risk measure from forces, not a slip label.
    utilisation: float


class SlipLabeller:
    """Labels one fingertip. Call ``update`` once per physics step."""

    def __init__(self, criteria: SlipCriteria | None = None) -> None:
        self._criteria = criteria or SlipCriteria()
        self.reset()

    def reset(self) -> None:
        self._reference: FloatArray | None = None
        # Paths when some loaded taxel last stuck.
        self._together: FloatArray | None = None
        self._gross = False
        self._rested_s = 0.0

    def start(self, patch: PatchTruth) -> None:
        """Measure slip from here. Used at the end of the grasp."""
        self.reset()
        self._reference = patch.slip_m.copy()
        self._together = self._reference

    def update(self, patch: PatchTruth, timestep_s: float) -> SlipLabel:
        criteria, loaded = self._criteria, patch.loaded
        if not loaded.any():
            self.reset()
            return SlipLabel(SlipState.NO_CONTACT, 0.0, 0.0, 0.0)
        if self._reference is None:
            self.start(patch)
        assert self._reference is not None
        # Paths restart at zero when a taxel touches again.
        fresh = (patch.slip_m == 0).all(axis=1)
        self._reference = np.where(fresh[:, None], 0.0, self._reference)
        slid = np.linalg.norm(patch.slip_m - self._reference, axis=1) >= criteria.threshold_m
        speed = np.linalg.norm(patch.slip_velocity_m_s, axis=1)[loaded]
        share = float(slid[loaded].mean())

        active = speed >= criteria.active_speed_m_s
        if not active.all() or self._together is None:
            self._together = patch.slip_m.copy()
        common = np.linalg.norm(patch.slip_m - self._together, axis=1)[loaded]
        if common.min() >= criteria.threshold_m:
            self._gross = True
        if self._gross:
            resting = bool((speed < criteria.rest_speed_m_s).all())
            self._rested_s = self._rested_s + timestep_s if resting else 0.0
            if self._rested_s >= criteria.rest_s - 1e-9:
                self.start(patch)
                share = 0.0
        if self._gross:
            state = SlipState.GROSS
        else:
            state = SlipState.PARTIAL if share > 0 else SlipState.STICK
        used = float(np.linalg.norm(patch.shear_n.sum(axis=0)))
        limit = float(patch.friction_limit_n.sum())
        return SlipLabel(state, share, float(active.mean()), used / limit if limit > 0 else 0.0)


def object_state(left: SlipState, right: SlipState) -> SlipState:
    """State of the grasp. The object slips as a whole only if both fingertips do."""
    if SlipState.NO_CONTACT in (left, right):
        return SlipState.NO_CONTACT
    if left == right:
        return left
    return SlipState.PARTIAL
