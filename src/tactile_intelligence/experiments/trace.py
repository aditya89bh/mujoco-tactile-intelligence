"""Per-timestep episode recording.

Channel names carry their origin: ``obs/`` is what a controller could see,
``cmd/`` is what was commanded, ``truth/`` is privileged. Row ``i`` holds the state
at the start of physics step ``i`` and the command applied during it.

Exception: ``obs/`` and ``truth/`` force channels come from the solve performed
during step ``i``, from that same start-of-step state.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from enum import IntEnum
from pathlib import Path

import numpy as np

from tactile_intelligence.environments.base import EnvironmentCommand, GroundTruth
from tactile_intelligence.interfaces import FloatArray, Observation
from tactile_intelligence.simulation.contacts import ContactSample

CHANNELS: dict[str, int] = {
    "time_s": 1,
    "phase": 1,
    "cmd/effort_n": 1,
    "cmd/lift_m": 1,
    "obs/opening_m": 1,
    "obs/normal_n": 2,
    "obs/shear_n": 4,
    "truth/pad_normal_n": 2,
    # Force on the object from (left, right) pad, world axes.
    "truth/pad_force_n": 6,
    # Force-weighted mean contact position per pad, world axes; NaN without contact.
    "truth/pad_centre_m": 6,
    "truth/pad_contacts": 2,
    # Largest contact sliding speed and friction utilisation per pad.
    "truth/sliding_speed_m_s": 2,
    "truth/friction_utilisation": 2,
    "truth/max_penetration_m": 1,
    "truth/support_normal_n": 1,
    "truth/object_position_m": 3,
    "truth/object_quaternion": 4,
    "truth/object_acceleration_m_s2": 3,
    "truth/object_in_gripper_m": 3,
    "truth/object_rotation_in_gripper": 9,
    "truth/gripper_acceleration_m_s2": 1,
    "truth/external_wrench": 6,
    "truth/grip_actuator_n": 1,
    "truth/lift_actuator_n": 1,
}


class TraceRecorder:
    """Fills preallocated arrays, one row per physics step."""

    def __init__(self, steps: int, extra_channels: Mapping[str, int] | None = None) -> None:
        self._arrays = {
            name: np.full((steps, width) if width > 1 else (steps,), np.nan)
            for name, width in {**CHANNELS, **(extra_channels or {})}.items()
        }
        self._row = 0

    def append(
        self,
        time_s: float,
        phase: IntEnum,
        command: EnvironmentCommand,
        observation: Observation,
        truth: GroundTruth,
        extra: Mapping[str, object] | None = None,
    ) -> None:
        left, right = observation.left, observation.right
        pads = [_summarise(contacts) for contacts in truth.pad_contacts]
        contacts = [*truth.pad_contacts[0], *truth.pad_contacts[1]]
        row: dict[str, object] = {
            "time_s": time_s,
            "phase": float(phase),
            "cmd/effort_n": command.grip_effort_n,
            "cmd/lift_m": command.lift_m,
            "obs/opening_m": observation.opening_m,
            "obs/normal_n": (left.normal_n, right.normal_n),
            "obs/shear_n": (*left.shear_n, *right.shear_n),
            "truth/pad_normal_n": [p[0] for p in pads],
            "truth/pad_force_n": np.concatenate([p[1] for p in pads]),
            "truth/pad_centre_m": np.concatenate([p[2] for p in pads]),
            "truth/pad_contacts": [len(c) for c in truth.pad_contacts],
            "truth/sliding_speed_m_s": [p[3] for p in pads],
            "truth/friction_utilisation": [p[4] for p in pads],
            "truth/max_penetration_m": max((c.penetration_m for c in contacts), default=0.0),
            "truth/support_normal_n": sum(c.normal_force_n for c in truth.support_contacts),
            "truth/object_position_m": truth.object_position_m,
            "truth/object_quaternion": truth.object_quaternion,
            "truth/object_acceleration_m_s2": truth.object_acceleration_m_s2,
            "truth/object_in_gripper_m": truth.object_in_gripper_m,
            "truth/object_rotation_in_gripper": truth.object_rotation_in_gripper.ravel(),
            "truth/gripper_acceleration_m_s2": truth.gripper_acceleration_m_s2[2],
            "truth/external_wrench": truth.external_wrench,
            "truth/grip_actuator_n": truth.grip_actuator_force_n,
            "truth/lift_actuator_n": truth.lift_actuator_force_n,
        }
        row |= extra or {}
        for name, value in row.items():
            self._arrays[name][self._row] = value
        self._row += 1

    def finish(self) -> Trace:
        return Trace({name: values[: self._row] for name, values in self._arrays.items()})


class Trace:
    def __init__(self, arrays: dict[str, FloatArray]) -> None:
        self.arrays = arrays

    def __getitem__(self, name: str) -> FloatArray:
        return self.arrays[name]

    @property
    def digest(self) -> str:
        """SHA-256 over every channel's exact bytes."""
        digest = hashlib.sha256()
        for name in sorted(self.arrays):
            digest.update(name.encode())
            digest.update(np.ascontiguousarray(self.arrays[name]).tobytes())
        return digest.hexdigest()

    def save(self, path: Path) -> None:
        # Slashes would become directories inside the archive.
        names = {name.replace("/", "."): values for name, values in self.arrays.items()}
        with path.open("wb") as stream:
            np.savez_compressed(stream, allow_pickle=False, **names)

    @staticmethod
    def load(path: Path) -> Trace:
        with np.load(path, allow_pickle=False) as archive:
            return Trace({name.replace(".", "/"): archive[name] for name in archive.files})


def _summarise(
    contacts: tuple[ContactSample, ...],
) -> tuple[float, FloatArray, FloatArray, float, float]:
    if not contacts:
        return 0.0, np.zeros(3), np.full(3, np.nan), 0.0, 0.0
    normals = np.array([c.normal_force_n for c in contacts])
    positions = np.array([c.position_m for c in contacts])
    total = float(normals.sum())
    centre = normals @ positions / total if total > 0 else positions.mean(axis=0)
    # Lightly loaded contacts can slide while the pad as a whole holds, so report
    # the utilisation of the summed force rather than the worst contact.
    force = np.sum([c.force_n for c in contacts], axis=0)
    tangential = float(np.linalg.norm(np.sum([c.tangential_force_n for c in contacts], axis=0)))
    limit = contacts[0].friction * total
    speed = max(float(np.linalg.norm(c.sliding_velocity_m_s)) for c in contacts)
    return total, force, centre, speed, tangential / limit if limit > 1e-9 else 0.0
