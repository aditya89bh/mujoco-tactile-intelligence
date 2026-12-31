"""One fingertip against one rigid object, with prescribed forces.

This is the calibration rig: the applied normal and tangential force are known exactly,
and nothing but the fingertip's contact carries them. The pad is fixed, its axes are the
world axes, and there is no gravity. The object translates, and turns about the pad's normal
only if the configuration allows it.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import mujoco
import numpy as np

from tactile_intelligence.config import FingertipConfig, GripperConfig, SolverConfig
from tactile_intelligence.interfaces import FloatArray, TactileFrame
from tactile_intelligence.simulation.taxels import (
    AXES,
    PatchTruth,
    TaxelArray,
    TaxelTruth,
    add_contacts,
    add_coupling,
    add_taxels,
    set_fingertip_options,
)

PAD = "pad"
PROBE_MASS_KG = 0.3
PRESS_DAMPING_N_S_M = 20.0
LOCK_INERTIA_KG = 1e7
# Moment of inertia of a turning probe about the pad's normal: that of a 0.3 kg box.
TURNING_INERTIA_KG_M2 = 2e-4


@dataclass(frozen=True)
class RigConfig:
    """``probe_m`` is the radius of a sphere or upright cylinder; a flat probe has none."""

    fingertip: FingertipConfig = field(default_factory=FingertipConfig)
    friction: float = 0.5
    solver: SolverConfig = field(default_factory=SolverConfig)
    probe: Literal["flat", "sphere", "cylinder"] = "flat"
    probe_m: float = 0.0
    probe_offset_m: tuple[float, float] = (0.0, 0.0)
    turns: bool = False
    turning_inertia_kg_m2: float = TURNING_INERTIA_KG_M2


class FingertipRig:
    def __init__(self, config: RigConfig) -> None:
        half = GripperConfig().pad_half_size_m[1:]
        self.model = _build(config, half).compile()
        self.data = mujoco.MjData(self.model)
        self._dofs = [int(self.model.joint(f"probe_{a}").dofadr[0]) for a in AXES]
        self._turn = int(self.model.joint("probe_turn").dofadr[0]) if config.turns else None
        self._sensor = TaxelArray(self.model, PAD, config.fingertip, half)
        self._truth = TaxelTruth(
            self.model, PAD, config.fingertip.taxels, [int(self.model.geom("probe").id)]
        )
        mujoco.mj_forward(self.model, self.data)

    @property
    def timestep_s(self) -> float:
        return float(self.model.opt.timestep)

    @property
    def time_s(self) -> float:
        return float(self.data.time)

    def step(
        self, normal_n: float, shear_n: tuple[float, float] = (0.0, 0.0), torsion_n_m: float = 0.0
    ) -> None:
        """Push the object onto the pad, along it and around its normal for one physics step."""
        self.data.qfrc_applied[self._dofs] = [-normal_n, *shear_n]
        if self._turn is not None:
            self.data.qfrc_applied[self._turn] = torsion_n_m
        elif torsion_n_m:
            raise ValueError("this probe cannot turn; set turns in the rig configuration")
        mujoco.mj_step(self.model, self.data)

    def frame(self) -> TactileFrame:
        return self._sensor.read(self.data)

    def truth(self) -> PatchTruth:
        """Call after every step if the local slip matters, because it is integrated."""
        return self._truth.read(self.data)

    @property
    def probe_position_m(self) -> FloatArray:
        """Displacement of the object along pad x, y and z."""
        return np.array(self.data.qpos[self._dofs])

    @property
    def probe_twist_rad(self) -> float:
        """Angle about the pad's normal, positive from pad y towards pad z."""
        return 0.0 if self._turn is None else float(self.data.qpos[self._turn])

    @property
    def probe_velocity_m_s(self) -> FloatArray:
        return np.array(self.data.qvel[self._dofs])


def _build(config: RigConfig, half_size_m: tuple[float, float]) -> mujoco.MjSpec:
    solver = config.solver
    spec = mujoco.MjSpec()
    spec.option.timestep = solver.timestep_s
    spec.option.gravity = [0, 0, 0]
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_EULER
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    spec.option.impratio = solver.impratio
    spec.option.noslip_iterations = solver.noslip_iterations
    spec.option.iterations = solver.iterations
    set_fingertip_options(spec)
    pad = spec.worldbody.add_body(name=PAD)
    # On a body without joints MuJoCo ignores the taxels' added inertia when it scales the
    # contact's softness, and the rig would not represent the gripper. This joint is locked
    # by its inertia.
    pad.explicitinertial = True
    pad.mass, pad.inertia = 0.02, (1e-6, 1e-6, 1e-6)
    pad.ipos, pad.iquat = (0.0, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0)
    pad.add_joint(
        name="pad_lock", type=mujoco.mjtJoint.mjJNT_SLIDE, axis=[1, 0, 0], armature=LOCK_INERTIA_KG
    )
    add_taxels(pad, PAD, config.fingertip, half_size_m)
    if config.fingertip.coupling > 0:
        add_coupling(spec, PAD, config.fingertip, half_size_m)

    kinds = {
        "flat": (mujoco.mjtGeom.mjGEOM_BOX, [0.01, 0.04, 0.04], 0.01),
        "sphere": (mujoco.mjtGeom.mjGEOM_SPHERE, [config.probe_m, 0, 0], config.probe_m),
        "cylinder": (mujoco.mjtGeom.mjGEOM_CYLINDER, [config.probe_m, 0.04, 0], config.probe_m),
    }
    kind, size, reach = kinds[config.probe]
    y, z = config.probe_offset_m
    probe = spec.worldbody.add_body(name="probe", pos=[reach, y, z])
    probe.explicitinertial = True
    about_normal = config.turning_inertia_kg_m2 if config.turns else 1e-3
    probe.mass, probe.inertia = PROBE_MASS_KG, (about_normal, 1e-3, 1e-3)
    probe.ipos, probe.iquat = (0.0, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0)
    for index, axis in enumerate(AXES):
        probe.add_joint(
            name=f"probe_{axis}",
            type=mujoco.mjtJoint.mjJNT_SLIDE,
            axis=np.eye(3)[index].tolist(),
            damping=[PRESS_DAMPING_N_S_M if axis == "x" else 0.0, 0, 0],
        )
    if config.turns:
        probe.add_joint(name="probe_turn", type=mujoco.mjtJoint.mjJNT_HINGE, axis=[1, 0, 0])
    probe.add_geom(
        name="probe",
        type=kind,
        size=size,
        contype=1,
        conaffinity=0,
    )
    add_contacts(
        spec, PAD, config.fingertip, half_size_m, ["probe"], config.friction, PROBE_MASS_KG
    )
    return spec
