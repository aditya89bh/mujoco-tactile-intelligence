"""Builds the parallel-jaw test rig as a MuJoCo model.

World frame: x is the closing axis, z is up, the support's top surface is z = 0.
The gripper hangs from a vertical carriage. One effort command drives both fingers
through a fixed tendon, and an equality constraint keeps them symmetric, as the
rack or linkage of an industrial parallel gripper does.

Each pad is a separate body welded to its finger. The weld carries a force sensor,
so the simulated load cell measures the pad-finger interaction force and not the
solver's contact list.
"""

from __future__ import annotations

import mujoco

from tactile_intelligence.config import ExperimentConfig, FingertipConfig, PartShape, Vector3
from tactile_intelligence.interfaces import Finger, FloatArray
from tactile_intelligence.simulation.objects import mass_properties, principal_inertia
from tactile_intelligence.simulation.taxels import (
    add_contacts,
    add_coupling,
    add_taxels,
    set_fingertip_options,
)

Quaternion = tuple[float, float, float, float]
Colour = tuple[float, float, float, float]

OBJECT = "object"
SUPPORT = "support"
CARRIAGE = "carriage"
LIFT_JOINT = "lift"
LIFT_ACTUATOR = "lift_servo"
GRIP_ACTUATOR = "grip_effort"
GRIP_TENDON = "grip"
SUPPORT_FRICTION = 0.5

# Rotations that turn a cylinder's height from z to the given axis.
_AXIS_QUATERNIONS: dict[str, Quaternion] = {
    "x": (0.5**0.5, 0.0, 0.5**0.5, 0.0),
    "y": (0.5**0.5, 0.5**0.5, 0.0, 0.0),
    "z": (1.0, 0.0, 0.0, 0.0),
}

_STEEL = (0.45, 0.48, 0.52, 1.0)
_DARK = (0.16, 0.17, 0.19, 1.0)
_PAD = (0.10, 0.45, 0.50, 1.0)
_OBJECT = (0.90, 0.55, 0.20, 1.0)
_SUPPORT = (0.72, 0.74, 0.76, 1.0)


def finger_name(finger: Finger) -> str:
    return f"{finger.name.lower()}_finger"


def pad_name(finger: Finger) -> str:
    return f"{finger.name.lower()}_pad"


def load_cell_name(finger: Finger) -> str:
    return f"{finger.name.lower()}_load_cell"


def build_spec(config: ExperimentConfig) -> mujoco.MjSpec:
    """Return an editable MuJoCo specification of the rig."""
    spec = mujoco.MjSpec()
    spec.modelname = "gripper_bench"
    set_options(spec, config)
    _add_scene(spec)
    add_object(spec, config, (0.0, 0.0, config.object.height_m / 2))
    _add_gripper(spec, config)
    return spec


def build_model(config: ExperimentConfig) -> mujoco.MjModel:
    return build_spec(config).compile()


def set_options(spec: mujoco.MjSpec, config: ExperimentConfig) -> None:
    solver = config.solver
    spec.option.timestep = solver.timestep_s
    spec.option.gravity = [0, 0, -solver.gravity_m_s2]
    # Not implicitfast: it applies the carriage servo's damping after the contact
    # forces are solved, so the gripper runs ahead of the object by about one
    # timestep of travel (0.3 mm at 0.3 m/s) without any slip.
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_EULER
    spec.option.solver = mujoco.mjtSolver.mjSOL_NEWTON
    spec.option.cone = (
        mujoco.mjtCone.mjCONE_ELLIPTIC
        if solver.cone == "elliptic"
        else mujoco.mjtCone.mjCONE_PYRAMIDAL
    )
    spec.option.impratio = solver.impratio
    spec.option.noslip_iterations = solver.noslip_iterations
    spec.option.iterations = solver.iterations


def _add_scene(spec: mujoco.MjSpec) -> None:
    spec.add_texture(
        name="sky",
        type=mujoco.mjtTexture.mjTEXTURE_SKYBOX,
        builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
        rgb1=[0.93, 0.94, 0.95],
        rgb2=[0.70, 0.73, 0.77],
        width=256,
        height=1536,
    )
    # Contact markers sized for a 20 mm pad.
    spec.visual.scale.contactwidth = 0.03
    spec.visual.scale.contactheight = 0.01
    spec.visual.scale.forcewidth = 0.015
    spec.visual.quality.shadowsize = 4096
    world = spec.worldbody
    world.add_light(pos=[0.3, -0.5, 1.0], dir=[-0.3, 0.5, -1.0], diffuse=[0.8, 0.8, 0.8])
    world.add_light(pos=[-0.5, -0.4, 0.8], dir=[0.5, 0.4, -0.8], diffuse=[0.35, 0.35, 0.4])
    world.add_camera(
        name="front",
        pos=[0.22, -0.50, 0.22],
        xyaxes=[0.915, 0.403, 0, -0.10, 0.226, 0.969],
        fovy=36,
    )
    add_support(world, SUPPORT, (0.15, 0.15, 0.02), (0.0, 0.0, -0.02), _SUPPORT)


def add_support(
    body: mujoco.MjsBody, name: str, half_size: Vector3, position: Vector3, rgba: Colour
) -> mujoco.MjsGeom:
    """Add a rigid surface that objects can stand on."""
    return body.add_geom(
        name=name,
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=half_size,
        pos=position,
        rgba=rgba,
        contype=0,
        conaffinity=1,
        # The support outranks the object: pad compliance must not apply to it.
        priority=2,
        condim=3,
        friction=[SUPPORT_FRICTION, 0.005, 0.0001],
        solref=[0.01, 1],
        solimp=[0.95, 0.99, 0.001, 0.5, 2],
    )


def object_geom_name(index: int) -> str:
    return OBJECT if index == 0 else f"{OBJECT}_{index}"


def add_object(
    spec: mujoco.MjSpec,
    config: ExperimentConfig,
    position: Vector3,
    quaternion: Quaternion = (1.0, 0.0, 0.0, 0.0),
) -> mujoco.MjsBody:
    """Add the free object. Its geoms are named by ``object_geom_name``."""
    obj = config.object
    body = spec.worldbody.add_body(name=OBJECT, pos=position, quat=quaternion)
    body.add_freejoint()
    centre, inertia = mass_properties(obj)
    if obj.parts:
        _set_full_inertial(body, obj.mass_kg, inertia, centre)
        for index, part in enumerate(obj.parts):
            geom = _object_geom(body, config, index, part.shape, part.size_m)
            geom.pos = part.position_m
            geom.quat = _AXIS_QUATERNIONS[part.axis]
    else:
        _set_inertial(body, obj.mass_kg, principal_inertia(obj), obj.centre_of_mass_shift_m)
        assert obj.shape != "compound"
        _object_geom(body, config, 0, obj.shape, obj.size_m)
    return body


def _object_geom(
    body: mujoco.MjsBody,
    config: ExperimentConfig,
    index: int,
    shape: PartShape,
    size_m: tuple[float, ...],
) -> mujoco.MjsGeom:
    contact = config.contact
    half = [s / 2 for s in size_m]
    geom_type, size = {
        "cuboid": (mujoco.mjtGeom.mjGEOM_BOX, half),
        "cylinder": (mujoco.mjtGeom.mjGEOM_CYLINDER, [*half, 0]),
        "sphere": (mujoco.mjtGeom.mjGEOM_SPHERE, [*half, 0, 0]),
    }[shape]
    return body.add_geom(
        name=object_geom_name(index),
        type=geom_type,
        size=size,
        rgba=_OBJECT,
        contype=1,
        conaffinity=0,
        condim=4,
        # Against a pad the object's parameters win, so the configured friction
        # is the contact's friction and not a maximum of two values.
        priority=1,
        friction=[
            config.object.friction,
            contact.torsional_friction_m,
            contact.rolling_friction_m,
        ],
        solref=[contact.time_constant_s, contact.damping_ratio],
        solimp=[
            contact.impedance_min,
            contact.impedance_max,
            contact.impedance_width_m,
            0.5,
            2,
        ],
    )


def _add_gripper(spec: mujoco.MjSpec, config: ExperimentConfig) -> None:
    grip = config.gripper
    carriage = spec.worldbody.add_body(name=CARRIAGE, pos=[0, 0, config.object.height_m / 2])
    _set_inertial(carriage, grip.carriage_mass_kg, (0.002, 0.002, 0.002))
    carriage.add_joint(name=LIFT_JOINT, type=mujoco.mjtJoint.mjJNT_SLIDE, axis=[0, 0, 1])
    _visual_box(carriage, [grip.max_opening_m / 2 + 0.03, 0.025, 0.02], [0, 0, 0.10], _DARK)
    _visual_box(carriage, [0.02, 0.02, 0.06], [0, 0, 0.18], _STEEL)

    for finger in Finger:
        body = add_finger(carriage, finger, config)
        half_x, half_y, _ = grip.pad_half_size_m
        x = -finger_direction(finger) * (2 * half_x + 0.006)
        _visual_box(body, [0.006, half_y, 0.05], [x, 0, 0.04], _STEEL)
    add_grip_drive(spec, config)

    moving_mass = grip.carriage_mass_kg + 2 * (grip.finger_mass_kg + grip.pad_mass_kg)
    stiffness = grip.carriage_stiffness_n_m
    damping = 2 * (stiffness * moving_mass) ** 0.5
    lift = spec.add_actuator(
        name=LIFT_ACTUATOR, target=LIFT_JOINT, trntype=mujoco.mjtTrn.mjTRN_JOINT
    )
    lift.biastype = mujoco.mjtBias.mjBIAS_AFFINE
    lift.gainprm[0] = stiffness
    lift.biasprm[:3] = [0, -stiffness, -damping]


def _connect_fingertips(
    spec: mujoco.MjSpec, config: ExperimentConfig, fingertip: FingertipConfig
) -> None:
    set_fingertip_options(spec)
    half = config.gripper.pad_half_size_m[1:]
    geoms = [object_geom_name(i) for i in range(max(1, len(config.object.parts)))]
    for finger in Finger:
        name = pad_name(finger)
        if fingertip.coupling > 0:
            add_coupling(spec, name, fingertip, half)
        add_contacts(
            spec, name, fingertip, half, geoms, config.object.friction, config.object.mass_kg
        )


def add_grip_drive(spec: mujoco.MjSpec, config: ExperimentConfig) -> None:
    """Couple the fingers, drive them with one effort and add the load cells."""
    grip = config.gripper
    tendon = spec.add_tendon(name=GRIP_TENDON)
    for finger in Finger:
        tendon.wrap_joint(finger_name(finger), 1.0)

    for finger in Finger:
        spec.add_sensor(
            name=load_cell_name(finger),
            type=mujoco.mjtSensor.mjSENS_FORCE,
            objtype=mujoco.mjtObj.mjOBJ_SITE,
            objname=load_cell_name(finger),
        )

    if config.fingertip is not None:
        _connect_fingertips(spec, config, config.fingertip)

    timestep = config.solver.timestep_s
    spec.add_equality(
        name="finger_coupling",
        type=mujoco.mjtEq.mjEQ_JOINT,
        name1=finger_name(Finger.LEFT),
        name2=finger_name(Finger.RIGHT),
        objtype=mujoco.mjtObj.mjOBJ_JOINT,
        data=[0, 1] + [0] * (mujoco.mjNEQDATA - 2),
        solref=[2 * timestep, 1],
        solimp=[0.99, 0.999, 0.0001, 0.5, 2],
    )

    effort = spec.add_actuator(
        name=GRIP_ACTUATOR,
        target=GRIP_TENDON,
        trntype=mujoco.mjtTrn.mjTRN_TENDON,
        ctrllimited=True,
        ctrlrange=[-grip.max_force_n, grip.max_force_n],
    )
    effort.gainprm[0] = grip.effort_gain


def finger_direction(finger: Finger) -> int:
    """Sign of the finger's closing direction along the gripper's x axis."""
    return 1 if finger is Finger.LEFT else -1


def add_finger(
    carriage: mujoco.MjsBody, finger: Finger, config: ExperimentConfig
) -> mujoco.MjsBody:
    """Add one instrumented finger to a body whose frame is the gripper frame."""
    grip = config.gripper
    inward = finger_direction(finger)
    half_x, half_y, half_z = grip.pad_half_size_m
    travel = config.object.grasp_width_m / 2 + grip.approach_clearance_m
    # The body origin is the centre of the pad's contact face.
    body = carriage.add_body(name=finger_name(finger), pos=[-inward * travel, 0, 0])
    _set_inertial(body, grip.finger_mass_kg, (1e-4, 1e-4, 1e-4))
    body.add_joint(
        name=finger_name(finger),
        type=mujoco.mjtJoint.mjJNT_SLIDE,
        axis=[inward, 0, 0],
        limited=True,
        range=[0, travel],
        damping=[grip.finger_damping_n_s_m, 0, 0],
        frictionloss=grip.friction_loss_n,
        # Explicit, because the Panda's default class would add its joint armature.
        armature=0.0,
    )

    # Pad axes: x inward (towards the object), z up.
    quaternion = [1, 0, 0, 0] if inward == 1 else [0, 0, 0, 1]
    pad = body.add_body(name=pad_name(finger), quat=quaternion)
    _set_inertial(pad, grip.pad_mass_kg, (1e-6, 1e-6, 1e-6), (-half_x, 0.0, 0.0))
    pad_geom = pad.add_geom(
        name=pad_name(finger),
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[half_x, half_y, half_z],
        pos=[-half_x, 0, 0],
        rgba=_PAD,
        contype=0,
        conaffinity=1,
    )
    if config.fingertip is not None:
        # The rigid pad becomes the backing plate behind the taxels.
        backing = 0.5 * half_x
        pad_geom.size = [backing, half_y, half_z]
        pad_geom.pos = [backing - 2 * half_x, 0, 0]
        pad_geom.conaffinity = 0
        add_taxels(pad, pad_name(finger), config.fingertip, (half_y, half_z))
    pad.add_site(name=load_cell_name(finger), pos=[-2 * half_x, 0, 0], size=[0.002, 0, 0])
    return body


def _set_inertial(
    body: mujoco.MjsBody, mass: float, inertia: Vector3, centre: Vector3 = (0.0, 0.0, 0.0)
) -> None:
    body.explicitinertial = True
    body.mass = mass
    body.inertia = inertia
    # An unset ipos does not default to zero: MuJoCo copies the body's position
    # into it, which moves the centre of mass away from the geometry.
    body.ipos = centre
    body.iquat = [1, 0, 0, 0]


def _set_full_inertial(
    body: mujoco.MjsBody, mass: float, inertia: FloatArray, centre: FloatArray
) -> None:
    body.explicitinertial = True
    body.mass = mass
    (xx, xy, xz), (_, yy, yz), (_, _, zz) = inertia.tolist()
    body.fullinertia = [xx, yy, zz, xy, xz, yz]
    body.ipos = centre


def _visual_box(
    body: mujoco.MjsBody,
    size: list[float],
    pos: list[float],
    rgba: tuple[float, float, float, float],
) -> None:
    body.add_geom(
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=size,
        pos=pos,
        rgba=rgba,
        contype=0,
        conaffinity=0,
        group=1,
    )
