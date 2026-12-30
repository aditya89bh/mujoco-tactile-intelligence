"""The industrial tactile laboratory: work surfaces, disturbance rig and Panda.

World frame: the robot's base is the origin, x points away from it across the bench,
z is up and the bench top is z = 0. This module holds everything that has contacts.
"""

from __future__ import annotations

import math

import mujoco
import numpy as np

from tactile_intelligence.config import ManipulationConfig, Vector3
from tactile_intelligence.interfaces import FloatArray
from tactile_intelligence.robot.panda import COLLISION_GROUP, add_panda, downward_grasp
from tactile_intelligence.simulation.decoration import decorate
from tactile_intelligence.simulation.model import (
    add_object,
    add_support,
    set_options,
)

BENCH_HALF: Vector3 = (0.55, 0.90, 0.03)
BENCH_CENTRE: Vector3 = (0.35, 0.0, -0.03)
TRAY_TOP_M = 0.05
TRAY_HALF_M = 0.13
PICK_TRAY_XY = (0.50, -0.22)
PLACE_TRAY_XY = (0.50, 0.22)
# Origin of the rig's rod; hold the object at x = 0.55 on this axis to be pushed.
RIG_AXIS: Vector3 = (0.76, 0.0, 0.30)
RIG_STROKE_M = 0.24
RIG_JOINT = "rig_slide"
RIG_ACTUATOR = "rig_force"
RIG_TIP = "rig_tip"
_TIP_RETRACTED_M = 0.10  # tip centre in front of the rig body when retracted
RIG_TIP_RADIUS_M = 0.012

_BENCH = (0.74, 0.76, 0.77, 1.0)
_TRAY = (0.28, 0.32, 0.36, 1.0)
_RIG = (0.80, 0.81, 0.83, 1.0)


def build_cell_spec(config: ManipulationConfig, *, visuals: bool = False) -> mujoco.MjSpec:
    """Return the cell. ``visuals`` adds decoration that never touches the physics."""
    episode = config.episode
    spec = mujoco.MjSpec()
    spec.modelname = "tactile_laboratory"
    spec.compiler.autolimits = True
    set_options(spec, episode)
    _set_integrator(spec, config)
    world = spec.worldbody
    add_support(world, "bench_top", BENCH_HALF, BENCH_CENTRE, _BENCH)
    for name, (x, y) in (("pick_tray", PICK_TRAY_XY), ("place_tray", PLACE_TRAY_XY)):
        half = TRAY_TOP_M / 2
        add_support(world, name, (TRAY_HALF_M, TRAY_HALF_M, half), (x, y, half), _TRAY)
    _add_rig(spec)
    position, _ = object_start(config)
    yaw = config.task.pick_yaw_rad
    # The object's x axis is its grasp width; the fingers close along world y at zero yaw.
    turn = yaw + math.pi / 2
    x, y, z = position.tolist()
    add_object(spec, episode, (x, y, z), (math.cos(turn / 2), 0.0, 0.0, math.sin(turn / 2)))
    add_panda(spec, episode, visuals=visuals)
    # Supports and rig also stop the fingertips (contype 2).
    for name in ("bench_top", "pick_tray", "place_tray"):
        spec.geom(name).conaffinity = 3
    if visuals:
        decorate(spec, config)
    return spec


def object_start(config: ManipulationConfig) -> tuple[FloatArray, FloatArray]:
    """Initial object position and the gripper orientation aligned with it."""
    x, y = config.task.pick_xy_m
    height = TRAY_TOP_M + config.episode.object.height_m / 2
    return np.array([x, y, height]), downward_grasp(config.task.pick_yaw_rad)


def _set_integrator(spec: mujoco.MjSpec, config: ManipulationConfig) -> None:
    if config.integrator == "implicitfast":
        spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    elif config.integrator == "euler_explicit":
        # Euler integrates joint damping implicitly by default, after the contact forces
        # are solved. The arm then accelerates less than the object it carries.
        spec.option.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_EULERDAMP)


def _add_rig(spec: mujoco.MjSpec) -> None:
    """Force-controlled linear actuator that pushes the held object towards the robot."""
    base = spec.worldbody.add_body(name="rig", pos=RIG_AXIS)
    rod = base.add_body(name="rig_rod")
    rod.explicitinertial = True
    rod.mass, rod.inertia, rod.ipos = 0.2, (1e-4, 1e-4, 1e-4), (0.0, 0.0, 0.0)
    rod.add_joint(
        name=RIG_JOINT,
        type=mujoco.mjtJoint.mjJNT_SLIDE,
        axis=[-1, 0, 0],
        limited=True,
        range=[0, RIG_STROKE_M],
        damping=[30.0, 0, 0],
    )
    rod.add_geom(
        name=RIG_TIP,
        type=mujoco.mjtGeom.mjGEOM_SPHERE,
        size=[RIG_TIP_RADIUS_M, 0, 0],
        pos=[-_TIP_RETRACTED_M, 0, 0],
        rgba=_RIG,
        contype=0,
        conaffinity=1,
        priority=2,
        condim=3,
        friction=[0.2, 0.005, 0.0001],
        solref=[0.01, 1],
        solimp=[0.9, 0.95, 0.001, 0.5, 2],
        group=COLLISION_GROUP - 3,
    )
    spec.add_actuator(
        name=RIG_ACTUATOR,
        target=RIG_JOINT,
        trntype=mujoco.mjtTrn.mjTRN_JOINT,
        ctrllimited=True,
        ctrlrange=[-40, 40],
    )
