"""Observation and ground truth of a grasp, shared by the bench and the arm.

Both environments use the same gripper, object and names, so they read their signals
through the same code. That is what makes a comparison between them meaningful.
"""

from __future__ import annotations

import mujoco
import numpy as np

from tactile_intelligence.config import ExperimentConfig, TactileConfig
from tactile_intelligence.environments.base import GroundTruth
from tactile_intelligence.interfaces import Finger, FloatArray, Observation, TactileFrame
from tactile_intelligence.sensors.load_cell import FingertipLoadCell
from tactile_intelligence.sensors.tactile import TactileFingertip
from tactile_intelligence.simulation.contacts import ContactSample, object_contacts
from tactile_intelligence.simulation.model import (
    CARRIAGE,
    GRIP_ACTUATOR,
    OBJECT,
    finger_name,
    object_geom_name,
    pad_name,
)
from tactile_intelligence.simulation.taxels import (
    PatchTruth,
    TaxelTruth,
    taxel_name,
)


class GraspProbe:
    def __init__(self, model: mujoco.MjModel, config: ExperimentConfig) -> None:
        self._model = model
        self._initial_opening_m = (
            config.object.grasp_width_m + 2 * config.gripper.approach_clearance_m
        )
        self.object_body = int(model.body(OBJECT).id)
        geoms = max(1, len(config.object.parts))
        self.object_geoms = frozenset(
            int(model.geom(object_geom_name(i)).id) for i in range(geoms)
        )
        self.pads = tuple(int(model.geom(pad_name(f)).id) for f in Finger)
        self.grip_actuator = int(model.actuator(GRIP_ACTUATOR).id)
        fingertip = config.fingertip
        self._taxel_geoms: frozenset[int] = frozenset()
        self._patches: tuple[TaxelTruth, TaxelTruth] | None = None
        if fingertip is not None:
            left, right = (pad_name(f) for f in Finger)
            self._taxel_geoms = frozenset(
                int(model.geom(taxel_name(pad, i)).id)
                for pad in (left, right)
                for i in range(fingertip.taxels**2)
            )
            self._patches = (
                TaxelTruth(model, left, fingertip.taxels, self.object_geoms),
                TaxelTruth(model, right, fingertip.taxels, self.object_geoms),
            )
        # Every geom that belongs to a pad's contact surface.
        self.pad_geoms = frozenset(self.pads) | self._taxel_geoms
        self._gripper = int(model.body(CARRIAGE).id)
        self._finger_qpos = [int(model.joint(finger_name(f)).qposadr[0]) for f in Finger]
        self._finger_dofs = [int(model.joint(finger_name(f)).dofadr[0]) for f in Finger]
        self._object_dof = int(model.body(OBJECT).dofadr[0])
        self._cells = tuple(FingertipLoadCell(model, f) for f in Finger)
        tactile = config.tactile
        if tactile is None and fingertip is not None:
            tactile = TactileConfig()
        self._tactile: tuple[TactileFingertip, ...] = ()
        if tactile is not None:
            self._tactile = tuple(
                TactileFingertip(model, config, tactile, f, cell)
                for f, cell in zip(Finger, self._cells, strict=True)
            )

    def reset(self) -> None:
        for cell in self._cells:
            cell.reset()
        for patch in self._patches or ():
            patch.reset()
        for fingertip in self._tactile:
            fingertip.reset()

    def advance(self, data: mujoco.MjData) -> None:
        """Let the tactile sensors see a physics step. Call after every one."""
        for fingertip in self._tactile:
            fingertip.advance(data)

    def tare(self, data: mujoco.MjData) -> None:
        for cell in self._cells:
            cell.tare(data)
        for fingertip in self._tactile:
            fingertip.tare()

    def observe(self, data: mujoco.MjData) -> Observation:
        left, right = (cell.read(data) for cell in self._cells)
        return Observation(
            time_s=float(data.time),
            opening_m=self._initial_opening_m - float(data.qpos[self._finger_qpos].sum()),
            closing_speed_m_s=float(data.qvel[self._finger_dofs].sum()),
            left=left,
            right=right,
            tactile=self._frames(data),
        )

    def _frames(self, data: mujoco.MjData) -> tuple[TactileFrame, TactileFrame] | None:
        if not self._tactile:
            return None
        left, right = (fingertip.read(data) for fingertip in self._tactile)
        return left, right

    def ground_truth(
        self, data: mujoco.MjData, gripper_acceleration: FloatArray, lift_force_n: float
    ) -> GroundTruth:
        """Privileged state at the last force computation.

        Positions, contacts and forces all come from MuJoCo's derived quantities,
        so they are mutually consistent; after a step they are one timestep older
        than ``time_s``.
        """
        contacts = object_contacts(self._model, data, self.object_geoms, self._taxel_geoms)
        left, right = (tuple(c for c in contacts if c.other_geom == pad) for pad in self.pads)
        patches = None
        if self._patches is not None:
            patches = (self._patches[0].read(data), self._patches[1].read(data))
            left, right = (
                _resultant(patch, pad) for patch, pad in zip(patches, self.pads, strict=True)
            )
        position = np.array(data.xpos[self.object_body])
        gripper = np.array(data.xmat[self._gripper]).reshape(3, 3)
        velocity = np.zeros(6)
        mujoco.mj_objectVelocity(
            self._model, data, mujoco.mjtObj.mjOBJ_BODY, self.object_body, velocity, 0
        )
        dof = self._object_dof
        return GroundTruth(
            time_s=float(data.time),
            object_position_m=position,
            object_quaternion=np.array(data.xquat[self.object_body]),
            object_velocity_m_s=velocity[3:],
            object_acceleration_m_s2=np.array(data.qacc[dof : dof + 3]),
            object_in_gripper_m=gripper.T @ (position - data.xpos[self._gripper]),
            object_rotation_in_gripper=gripper.T
            @ np.array(data.xmat[self.object_body]).reshape(3, 3),
            gripper_acceleration_m_s2=gripper_acceleration,
            pad_contacts=(left, right),
            support_contacts=tuple(c for c in contacts if c.other_geom not in self.pads),
            grip_actuator_force_n=float(data.actuator_force[self.grip_actuator]),
            lift_actuator_force_n=lift_force_n,
            external_wrench=np.array(data.xfrc_applied[self.object_body]),
            patches=patches,
        )


def _resultant(patch: PatchTruth, pad_geom: int) -> tuple[ContactSample, ...]:
    """All taxel contacts of one fingertip as a single contact along the pad's axis."""
    normal = float(patch.normal_n.sum())
    if normal <= 0:
        return ()
    limit = float(patch.friction_limit_n.sum())
    weights = patch.friction_limit_n / limit
    rotation = patch.pad_rotation
    return (
        ContactSample(
            other_geom=pad_geom,
            position_m=patch.centre_m,
            frame=rotation.T,
            normal_force_n=normal,
            tangential_force_n=rotation[:, 1:] @ patch.shear_n.sum(axis=0),
            # The distribution of the shear carries torsion; see ``GroundTruth.patches``.
            torsional_moment_n_m=0.0,
            sliding_velocity_m_s=rotation[:, 1:] @ (weights @ patch.slip_velocity_m_s),
            normal_velocity_m_s=float(weights @ patch.normal_velocity_m_s),
            penetration_m=patch.penetration_m,
            friction=limit / normal,
        ),
    )
