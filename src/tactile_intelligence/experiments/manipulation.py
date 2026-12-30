"""Plans and executes one manipulation task with the Panda cell.

The nominal motion is planned completely before the arm moves, so an unreachable pose
or a violated joint limit ends the task without motion. During execution a monitor
watches signals a real cell has: load cells, joint encoders and commanded torques. Every
failure leads to a bounded reaction: at most ``max_attempts`` grasps, one controlled
stop, one return home, and otherwise a standstill.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from enum import IntEnum, StrEnum

import numpy as np

from tactile_intelligence.config import ManipulationConfig, RigConfig
from tactile_intelligence.controllers import build_controller
from tactile_intelligence.environments.base import ArmReference, EnvironmentCommand
from tactile_intelligence.environments.panda_cell import PandaCell, RobotState
from tactile_intelligence.experiments.episode import EpisodeInterruptedError
from tactile_intelligence.experiments.metrics import EpisodeMetrics, evaluate_windows
from tactile_intelligence.experiments.trace import Trace, TraceRecorder
from tactile_intelligence.interfaces import FloatArray, GripMode, GripRequest, Observation
from tactile_intelligence.robot.kinematics import PandaKinematics, Pose, UnreachableError
from tactile_intelligence.robot.panda import HOME
from tactile_intelligence.robot.trajectory import (
    JointTrajectory,
    LimitError,
    cartesian_move,
    check_limits,
    hold,
    joint_move,
    stop_from,
)
from tactile_intelligence.simulation.disturbances import external_wrench
from tactile_intelligence.simulation.laboratory import object_start

SETTLE_S = 0.1
RELEASE_S = 0.4
RECOVERY_HEIGHT_M = 0.35
RIG_RETRACT_N = 5.0

# Monitor thresholds.
CONTACT_N = 0.3
CONTACT_LOSS_S = 0.05
TRACKING_LIMIT_RAD = 0.05
TRACKING_FAULT_S = 0.02
SATURATION_FAULT_S = 0.1

ROBOT_CHANNELS = {
    "robot/joint_position": 7,
    "robot/joint_velocity": 7,
    "robot/joint_torque": 7,
    "robot/joint_reference": 7,
    "robot/gripper_position_m": 3,
    "robot/gripper_rotation": 9,
    "robot/gripper_acceleration_m_s2": 3,
    # Contacts of the robot other than its pads on the object.
    "robot/other_contacts": 1,
    "cmd/rig_force_n": 1,
}


class Stage(IntEnum):
    SETTLE = 0
    APPROACH = 1
    GRASP = 2
    LIFT = 3
    HOLD = 4
    TRANSPORT = 5
    ROTATE = 6
    PLACE = 7
    RELEASE = 8
    RETREAT = 9
    HOME = 10
    STOP = 11
    RECOVER = 12


# Stages in which the gripper alone carries the object. Placing ends in contact with
# the tray, so it is not part of the holding metrics.
CARRY = (Stage.LIFT, Stage.HOLD, Stage.TRANSPORT, Stage.ROTATE)


class Status(StrEnum):
    COMPLETED = "completed"
    NOT_GRASPED = "not_grasped"
    DROPPED = "dropped"
    UNREACHABLE = "unreachable"
    ARM_FAULT = "arm_fault"


@dataclass(frozen=True)
class Segment:
    stage: Stage
    trajectory: JointTrajectory
    grip: GripMode


@dataclass(frozen=True)
class Plan:
    start: FloatArray
    approach: tuple[Segment, ...]
    grasp: Segment
    # Backs away from a failed grasp and returns to the pose above the object.
    withdraw: tuple[Segment, ...]
    carry: tuple[Segment, ...]
    finish: tuple[Segment, ...]


@dataclass(frozen=True)
class ManipulationResult:
    config: ManipulationConfig
    status: Status
    detail: str
    attempts: int
    returned_home: bool
    # None if the plan was rejected and nothing moved.
    trace: Trace | None
    # None if the object was never lifted.
    metrics: EpisodeMetrics | None


def plan_task(config: ManipulationConfig, kinematics: PandaKinematics) -> Plan:
    """Plan every nominal motion. Raises ``UnreachableError`` or ``LimitError``."""
    task, dt = config.task, config.episode.solver.timestep_s
    position, rotation = object_start(config)
    y, z = task.grasp_offset_m
    target = position + rotation @ np.array([0.0, y, z])
    up = np.array([0.0, 0.0, task.approach_height_m])
    none = np.zeros(3)
    above = kinematics.inverse(Pose(target + up, rotation), HOME)

    def line(start: FloatArray, shift: FloatArray, duration: float) -> JointTrajectory:
        return cartesian_move(kinematics, start, shift, none, duration, dt)

    descend = line(above, -up, task.approach_s)
    at_object = descend.position[-1]
    grasp = Segment(Stage.GRASP, hold(at_object, task.grasp_s, dt), GripMode.GRIP)
    open_dwell = hold(at_object, RELEASE_S, dt)
    ascend = line(at_object, up, task.approach_s)
    descend_again = line(ascend.position[-1], -up, task.approach_s)
    withdraw = (
        Segment(Stage.RELEASE, open_dwell, GripMode.OPEN),
        Segment(Stage.RETREAT, ascend, GripMode.OPEN),
        Segment(Stage.APPROACH, descend_again, GripMode.OPEN),
    )
    approach: tuple[Segment, ...] = ()
    if not task.start_at_grasp:
        approach = (
            Segment(Stage.APPROACH, joint_move(HOME, above, dt), GripMode.OPEN),
            Segment(Stage.APPROACH, descend, GripMode.OPEN),
        )

    joints, carry = at_object, []
    for motion in task.motions:
        if motion.stage == "hold":
            path = hold(joints, motion.duration_s, dt)
        else:
            path = cartesian_move(
                kinematics,
                joints,
                np.array(motion.translation_m),
                np.array(motion.rotation_rad),
                motion.duration_s,
                dt,
                motion.speed,
            )
        carry.append(Segment(Stage[motion.stage.upper()], path, GripMode.GRIP))
        joints = path.position[-1]
    finish: tuple[Segment, ...] = ()
    if task.release:
        # Move straight up: with the fingers open this clears an upright object.
        leave = line(joints, up, task.approach_s)
        finish = (
            Segment(Stage.RELEASE, hold(joints, RELEASE_S, dt), GripMode.OPEN),
            Segment(Stage.RETREAT, leave, GripMode.OPEN),
            Segment(Stage.HOME, joint_move(leave.position[-1], HOME, dt), GripMode.OPEN),
        )
    plan = Plan(
        at_object if task.start_at_grasp else HOME,
        approach,
        grasp,
        withdraw,
        tuple(carry),
        finish,
    )
    for segment in (*approach, *withdraw, *carry, *finish):
        check_limits(segment.trajectory, kinematics)
    return plan


class _Monitor:
    """Raises a fault only after a condition has persisted for a set time."""

    def __init__(self, timestep_s: float, torque_limits: FloatArray) -> None:
        self._limits = torque_limits
        self._steps = {
            "tracking": round(TRACKING_FAULT_S / timestep_s),
            "saturation": round(SATURATION_FAULT_S / timestep_s),
            "contact": round(CONTACT_LOSS_S / timestep_s),
        }
        self._count = dict.fromkeys(self._steps, 0)

    def arm_fault(self, state: RobotState, reference: ArmReference) -> str | None:
        if not (np.isfinite(state.joint_position).all() and np.isfinite(state.joint_torque).all()):
            return "joint state is not finite"
        error = np.abs(state.joint_position - reference.position).max()
        if self._persists("tracking", bool(error > TRACKING_LIMIT_RAD)):
            return f"joint tracking error reached {error:.3f} rad"
        saturated = np.abs(state.joint_torque) > self._limits
        if self._persists("saturation", bool(saturated.any())):
            return f"joint{int(np.argmax(saturated)) + 1} torque stayed saturated"
        return None

    def object_lost(self, observation: Observation) -> bool:
        weakest = min(observation.left.normal_n, observation.right.normal_n)
        return self._persists("contact", weakest < CONTACT_N)

    def _persists(self, name: str, active: bool) -> bool:
        self._count[name] = self._count[name] + 1 if active else 0
        return self._count[name] >= self._steps[name]


class _FaultError(Exception):
    def __init__(self, status: Status, detail: str) -> None:
        super().__init__(detail)
        self.status = status


class _Execution:
    def __init__(
        self,
        config: ManipulationConfig,
        cell: PandaCell,
        plan: Plan,
        on_step: Callable[[], bool] | None,
    ) -> None:
        self._config = config
        self._cell = cell
        self._plan = plan
        self._on_step = on_step
        episode = config.episode
        self._dt = episode.solver.timestep_s
        self._controller = build_controller(episode.controller, episode.gripper)
        self._controller.reset()
        self._control_every = round(episode.controller.period_s / self._dt)
        self._monitor = _Monitor(self._dt, cell.control.torque_limits)
        self._recorder = TraceRecorder(self._capacity(), ROBOT_CHANNELS)
        self._step = 0
        self._effort = 0.0
        self._hold_step: int | None = None
        self._reference = ArmReference(plan.start, np.zeros(7), np.zeros(7))
        self.attempts = 0
        self.returned_home = False

    def _capacity(self) -> int:
        """Upper bound on the steps of any execution, including recovery."""
        plan = self._plan
        tries = self._config.task.max_attempts
        nominal = sum(s.trajectory.steps for s in (*plan.approach, *plan.carry, *plan.finish))
        repeated = plan.grasp.trajectory.steps + sum(s.trajectory.steps for s in plan.withdraw)
        return nominal + tries * repeated + round((SETTLE_S + 20.0) / self._dt)

    def run(self) -> tuple[Status, str]:
        try:
            self._nominal()
        except _FaultError as fault:
            if not self._config.task.start_at_grasp:
                self._recover(fault.status)
            return fault.status, str(fault)
        return Status.COMPLETED, ""

    def finish(self) -> Trace:
        return self._recorder.finish()

    def _nominal(self) -> None:
        plan = self._plan
        still = hold(plan.start, SETTLE_S, self._dt)
        self._play([Segment(Stage.SETTLE, still, GripMode.OPEN), *plan.approach])
        while True:
            self.attempts += 1
            self._cell.tare_sensors()
            self._play([plan.grasp])
            observation = self._cell.observe()
            if min(observation.left.normal_n, observation.right.normal_n) >= CONTACT_N:
                break
            if self.attempts == self._config.task.max_attempts:
                raise _FaultError(Status.NOT_GRASPED, f"no grasp in {self.attempts} attempts")
            self._play(plan.withdraw)
        self._play(plan.carry, watch_object=True)
        self._play(plan.finish)
        self.returned_home = bool(plan.finish)

    def _recover(self, status: Status) -> None:
        """Stop, open the gripper, rise to a safe height and return home."""
        kinematics, dt = self._cell.kinematics, self._dt
        # An arm fault keeps the grip: opening could throw the object.
        grip = GripMode.GRIP if status is Status.ARM_FAULT else GripMode.OPEN
        try:
            stop = stop_from(self._reference.position, self._reference.velocity, dt)
            self._play([Segment(Stage.STOP, stop, grip)])
            if status is Status.ARM_FAULT:
                return
            here = stop.position[-1]
            rise = max(0.0, RECOVERY_HEIGHT_M - float(kinematics.forward(here).position_m[2]))
            if rise > 0:
                path = cartesian_move(
                    kinematics, here, np.array([0, 0, rise]), np.zeros(3), 1.0, dt
                )
                check_limits(path, kinematics)
                self._play([Segment(Stage.RECOVER, path, grip)])
                here = path.position[-1]
            self._play([Segment(Stage.HOME, joint_move(here, HOME, dt), grip)])
            self.returned_home = True
        except (_FaultError, UnreachableError, LimitError):
            # The one recovery attempt failed: stand still where the reference ended.
            return

    def _play(self, segments: Iterable[Segment], *, watch_object: bool = False) -> None:
        for segment in segments:
            path = segment.trajectory
            for row in range(path.steps):
                reference = ArmReference(
                    path.position[row], path.velocity[row], path.acceleration[row]
                )
                self._advance(segment.stage, reference, segment.grip, watch_object)

    def _advance(
        self, stage: Stage, reference: ArmReference, grip: GripMode, watch_object: bool
    ) -> None:
        cell, episode = self._cell, self._config.episode
        if self._step % self._control_every == 0:
            # The controller gets the observation and the request, nothing else.
            request = GripRequest(grip, episode.controller.target_force_n)
            self._effort = self._controller.update(cell.observe(), request)
        if stage is Stage.HOLD and self._hold_step is None:
            self._hold_step = self._step
        elapsed = -1.0 if self._hold_step is None else (self._step - self._hold_step) * self._dt
        held = elapsed if stage is Stage.HOLD else -1.0
        rig = _rig_force(self._config.task.rig, held)
        command = EnvironmentCommand(self._effort, arm=reference, rig_force_n=rig)
        cell.step(command, external_wrench(episode.disturbances, held))
        self._reference = reference
        observation, state, truth = cell.observe(), cell.robot_state(), cell.ground_truth()
        position, rotation = cell.gripper_pose()
        self._recorder.append(
            self._step * self._dt,
            stage,
            command,
            observation,
            truth,
            {
                "robot/joint_position": state.joint_position,
                "robot/joint_velocity": state.joint_velocity,
                "robot/joint_torque": state.joint_torque,
                "robot/joint_reference": reference.position,
                "robot/gripper_position_m": position,
                "robot/gripper_rotation": rotation.ravel(),
                "robot/gripper_acceleration_m_s2": truth.gripper_acceleration_m_s2,
                "robot/other_contacts": len(cell.robot_contacts()),
                "cmd/rig_force_n": rig,
            },
        )
        self._step += 1
        if self._on_step is not None and not self._on_step():
            raise EpisodeInterruptedError
        fault = self._monitor.arm_fault(state, reference)
        if fault is not None:
            raise _FaultError(Status.ARM_FAULT, fault)
        if watch_object and stage is not Stage.PLACE and self._monitor.object_lost(observation):
            raise _FaultError(Status.DROPPED, "both load cells must report contact while carrying")


def _rig_force(rig: RigConfig | None, held_s: float) -> float:
    if rig is None:
        return 0.0
    active = rig.start_s <= held_s < rig.start_s + rig.duration_s
    return rig.force_n if active else -RIG_RETRACT_N


def run_manipulation(
    config: ManipulationConfig,
    cell: PandaCell | None = None,
    on_step: Callable[[], bool] | None = None,
) -> ManipulationResult:
    """Run one task. The result depends on the configuration alone."""
    cell = PandaCell(config) if cell is None else cell
    try:
        plan = plan_task(config, cell.kinematics)
    except (UnreachableError, LimitError) as error:
        return ManipulationResult(config, Status.UNREACHABLE, str(error), 0, True, None, None)
    cell.reset(plan.start)
    execution = _Execution(config, cell, plan, on_step)
    status, detail = execution.run()
    trace = execution.finish()
    return ManipulationResult(
        config,
        status,
        detail,
        execution.attempts,
        execution.returned_home,
        trace,
        evaluate_manipulation(trace, config),
    )


def evaluate_manipulation(trace: Trace, config: ManipulationConfig) -> EpisodeMetrics | None:
    """Holding metrics over the carry stages, by the definitions of the bench."""
    stage = trace["phase"]
    carry = np.flatnonzero(np.isin(stage, CARRY))
    if not carry.size:
        return None
    held = np.flatnonzero(stage == Stage.HOLD)
    return evaluate_windows(
        trace,
        config.episode,
        grasp=stage == Stage.GRASP,
        carry=carry,
        settled=held[held.size // 2 :],
    )
