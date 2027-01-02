"""Interface every grasping environment implements.

The bench and the three planned industrial environments share it, so controllers,
sequencing, recording and metrics do not depend on the scene or the robot.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from tactile_intelligence.interfaces import FloatArray, Observation
from tactile_intelligence.simulation.contacts import ContactSample
from tactile_intelligence.simulation.taxels import PatchTruth


@dataclass(frozen=True)
class ArmReference:
    """Joint-space reference for one physics step."""

    position: FloatArray
    velocity: FloatArray
    acceleration: FloatArray


@dataclass(frozen=True)
class EnvironmentCommand:
    """Actuator-level command, held until the next one.

    The bench uses ``lift_m``, the gripper's height above its grasp pose; the moving bench
    also ``side_m`` along y and ``turn_rad`` about the closing axis. An arm-based
    environment uses ``arm`` instead and may offer a disturbance rig.
    """

    grip_effort_n: float
    lift_m: float = float("nan")
    arm: ArmReference | None = None
    rig_force_n: float = 0.0
    side_m: float = 0.0
    turn_rad: float = 0.0


@dataclass(frozen=True)
class GroundTruth:
    """Privileged simulator state for evaluation, labelling and oracles only."""

    time_s: float
    object_position_m: FloatArray
    object_quaternion: FloatArray
    object_velocity_m_s: FloatArray
    object_acceleration_m_s2: FloatArray
    # Object pose expressed in the gripper frame.
    object_in_gripper_m: FloatArray
    object_rotation_in_gripper: FloatArray
    gripper_acceleration_m_s2: FloatArray
    # Contacts by surface; pad order is (left, right). A compliant fingertip appears as
    # one resultant contact, and ``patches`` holds its taxels.
    pad_contacts: tuple[tuple[ContactSample, ...], tuple[ContactSample, ...]]
    support_contacts: tuple[ContactSample, ...]
    grip_actuator_force_n: float
    lift_actuator_force_n: float
    external_wrench: FloatArray
    patches: tuple[PatchTruth, PatchTruth] | None = None


class GraspEnvironment(Protocol):
    @property
    def timestep_s(self) -> float: ...

    @property
    def time_s(self) -> float: ...

    def reset(self) -> None:
        """Return to the initial state, with the gripper open around the object."""
        ...

    def tare_sensors(self) -> None: ...

    def step(self, command: EnvironmentCommand, external_wrench: FloatArray) -> None:
        """Advance one physics timestep."""
        ...

    def observe(self) -> Observation:
        """Controller-visible signals."""
        ...

    def ground_truth(self) -> GroundTruth:
        """Privileged state. Never pass this to a controller."""
        ...
