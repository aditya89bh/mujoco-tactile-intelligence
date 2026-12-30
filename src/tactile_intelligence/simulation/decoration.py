"""Appearance of the laboratory: everything a camera sees and physics ignores.

All geoms here have no contacts and no mass. Parts are modelled from primitives in this
file, so no third-party asset beyond the Panda is needed. Lengths are in metres.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import mujoco

from tactile_intelligence.config import ManipulationConfig, ObjectConfig, Vector3
from tactile_intelligence.simulation.library import LIBRARY
from tactile_intelligence.simulation.model import CARRIAGE, OBJECT

VISUAL_GROUP = 2
FLOOR_Z = -0.80
_BENCH_X, _BENCH_Y = (-0.20, 0.90), (-0.90, 0.90)
_PROFILE = 0.02  # half width of a 40 mm extrusion
_CELL_X, _CELL_Y, _GUARD_TOP = (-0.75, 1.55), (-1.35, 1.35), 1.05
_GANTRY_Z = 1.15

BOX = mujoco.mjtGeom.mjGEOM_BOX
CYLINDER = mujoco.mjtGeom.mjGEOM_CYLINDER

# name: rgba, specular, shininess, reflectance
_MATERIALS: dict[str, tuple[tuple[float, float, float, float], float, float, float]] = {
    "aluminium": ((0.72, 0.74, 0.76, 1.0), 0.7, 0.6, 0.0),
    "groove": ((0.16, 0.17, 0.18, 1.0), 0.1, 0.1, 0.0),
    "powder_coat": ((0.17, 0.19, 0.21, 1.0), 0.3, 0.3, 0.0),
    "steel": ((0.60, 0.61, 0.63, 1.0), 0.9, 0.8, 0.0),
    "laminate": ((0.47, 0.49, 0.50, 1.0), 0.1, 0.2, 0.02),
    "tray": ((0.20, 0.27, 0.34, 1.0), 0.2, 0.2, 0.0),
    "rubber": ((0.07, 0.07, 0.08, 1.0), 0.1, 0.1, 0.0),
    "safety": ((0.93, 0.70, 0.08, 1.0), 0.3, 0.3, 0.0),
    "stop_red": ((0.74, 0.08, 0.07, 1.0), 0.5, 0.5, 0.0),
    "guard": ((0.70, 0.80, 0.85, 0.10), 0.8, 0.9, 0.0),
    "glass": ((0.05, 0.07, 0.12, 1.0), 1.0, 1.0, 0.0),
    "brass": ((0.74, 0.60, 0.30, 1.0), 0.9, 0.8, 0.0),
    "label": ((0.92, 0.92, 0.90, 1.0), 0.1, 0.1, 0.0),
    "carton": ((0.70, 0.53, 0.34, 1.0), 0.05, 0.05, 0.0),
    "tape": ((0.79, 0.66, 0.46, 1.0), 0.6, 0.6, 0.0),
    "milled": ((0.68, 0.70, 0.73, 1.0), 1.0, 0.7, 0.0),
    "cast": ((0.33, 0.35, 0.37, 1.0), 0.2, 0.2, 0.0),
    "blue_plastic": ((0.13, 0.36, 0.62, 1.0), 0.5, 0.5, 0.0),
    "bottle": ((0.45, 0.70, 0.62, 0.62), 0.9, 0.9, 0.0),
    "cap": ((0.90, 0.90, 0.91, 1.0), 0.4, 0.4, 0.0),
    "housing": ((0.24, 0.42, 0.36, 1.0), 0.3, 0.3, 0.0),
    "test_object": ((0.86, 0.43, 0.16, 1.0), 0.4, 0.4, 0.0),
}
# Materials of the library objects, one per part.
_OBJECT_MATERIALS: dict[str, tuple[str, ...]] = {
    "machined_part": ("milled", "milled"),
    "carton": ("carton",),
    "container": ("blue_plastic", "blue_plastic"),
    "bottle": ("bottle", "bottle", "cap"),
    "bracket": ("cast", "cast", "milled"),
    "unbalanced_housing": ("housing",),
}


def decorate(spec: mujoco.MjSpec, config: ManipulationConfig) -> None:
    """Add materials, lights, cameras and equipment to a finished cell."""
    for name, (rgba, specular, shininess, reflectance) in _MATERIALS.items():
        spec.add_material(
            name=name, rgba=rgba, specular=specular, shininess=shininess, reflectance=reflectance
        )
    _add_room(spec)
    _add_lights(spec)
    _add_cameras(spec)
    world = spec.worldbody
    _add_bench(world)
    _add_trays(spec)
    _add_gantry(world)
    _add_guarding(world)
    _add_rig(spec)
    _add_calibration_fixture(world)
    _add_controls(world)
    _paint_object(spec, config.episode.object)


def _geom(
    body: mujoco.MjsBody,
    kind: mujoco.mjtGeom,
    size: Sequence[float],
    pos: Sequence[float],
    material: str,
    axis: str = "z",
) -> None:
    half = math.sqrt(0.5)
    quaternion = {"z": (1, 0, 0, 0), "x": (half, 0, half, 0), "y": (half, half, 0, 0)}[axis]
    body.add_geom(
        type=kind,
        size=[*size, 0, 0][:3],
        pos=pos,
        quat=quaternion,
        material=material,
        contype=0,
        conaffinity=0,
        mass=0,
        group=VISUAL_GROUP,
    )


def _extrusion(body: mujoco.MjsBody, start: Vector3, end: Vector3) -> None:
    """A slotted 40 mm aluminium profile between two points on one axis."""
    centre = [(a + b) / 2 for a, b in zip(start, end, strict=True)]
    along = max(range(3), key=lambda i: abs(end[i] - start[i]))
    half = [_PROFILE] * 3
    half[along] = abs(end[along] - start[along]) / 2
    _geom(body, BOX, half, centre, "aluminium")
    for side in (i for i in range(3) if i != along):
        # A dark strip, proud by 0.2 mm on both faces, reads as the T-slot.
        slot = [0.004] * 3
        slot[along], slot[side] = half[along], _PROFILE + 0.0002
        _geom(body, BOX, slot, centre, "groove")


def _add_room(spec: mujoco.MjSpec) -> None:
    spec.add_texture(
        name="sky",
        type=mujoco.mjtTexture.mjTEXTURE_SKYBOX,
        builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
        rgb1=[0.80, 0.82, 0.84],
        rgb2=[0.55, 0.58, 0.61],
        width=256,
        height=1536,
    )
    spec.add_texture(
        name="floor",
        type=mujoco.mjtTexture.mjTEXTURE_2D,
        builtin=mujoco.mjtBuiltin.mjBUILTIN_FLAT,
        mark=mujoco.mjtMark.mjMARK_EDGE,
        rgb1=[0.47, 0.49, 0.50],
        rgb2=[0.47, 0.49, 0.50],
        markrgb=[0.40, 0.42, 0.43],
        width=512,
        height=512,
    )
    floor = spec.add_material(name="floor", specular=0.2, shininess=0.3, reflectance=0.08)
    floor.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "floor"
    floor.texrepeat = [0.8, 0.8]
    floor.texuniform = True
    world = spec.worldbody
    _geom(world, mujoco.mjtGeom.mjGEOM_PLANE, (6, 6, 0.1), (0, 0, FLOOR_Z), "floor")
    # Painted boundary around the cell.
    (x0, x1), (y0, y1) = _CELL_X, _CELL_Y
    margin, z = 0.18, FLOOR_Z + 0.001
    for y in (y0 - margin, y1 + margin):
        half = ((x1 - x0) / 2 + margin, 0.03, 0.001)
        _geom(world, BOX, half, ((x0 + x1) / 2, y, z), "safety")
    for x in (x0 - margin, x1 + margin):
        half = (0.03, (y1 - y0) / 2 + margin, 0.001)
        _geom(world, BOX, half, (x, (y0 + y1) / 2, z), "safety")


def _add_lights(spec: mujoco.MjSpec) -> None:
    spec.visual.headlight.ambient = [0.30, 0.30, 0.31]
    spec.visual.headlight.diffuse = [0.18, 0.18, 0.18]
    spec.visual.headlight.specular = [0.05, 0.05, 0.05]
    spec.visual.quality.shadowsize = 4096
    spec.visual.map.znear = 0.005
    # The statistics otherwise follow the 12 m floor, which coarsens the shadows.
    spec.stat.extent = 1.6
    spec.stat.center = [0.35, 0.0, 0.2]
    for pos, target, diffuse, shadow in (
        ((-0.6, -1.4, 2.6), (0.45, 0.0, 0.1), 0.55, True),
        ((1.8, 1.6, 2.4), (0.45, 0.0, 0.1), 0.20, False),
        ((0.4, 0.0, 2.8), (0.45, 0.0, 0.0), 0.14, False),
    ):
        spec.worldbody.add_light(
            type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL,
            pos=pos,
            dir=[t - p for t, p in zip(target, pos, strict=True)],
            diffuse=[diffuse] * 3,
            specular=[0.15] * 3,
            castshadow=shadow,
        )


def _look_at(position: Vector3, target: Vector3) -> list[float]:
    """``xyaxes`` of a camera without roll."""
    forward = [t - p for p, t in zip(position, target, strict=True)]
    right = (forward[1], -forward[0], 0.0)
    up = (
        right[1] * forward[2] - right[2] * forward[1],
        right[2] * forward[0] - right[0] * forward[2],
        right[0] * forward[1] - right[1] * forward[0],
    )
    return [*right, *up]


CAMERAS: dict[str, tuple[Vector3, Vector3, float]] = {
    # position, target, vertical field of view in degrees
    "overview": ((2.45, -1.02, 1.22), (0.30, 0.0, 0.16), 45),
    "operator": ((1.75, 0.02, 0.85), (0.35, 0.0, 0.22), 42),
    "task": ((1.12, -0.72, 0.92), (0.42, 0.02, 0.18), 45),
    "rig": ((0.40, -0.85, 0.42), (0.62, 0.0, 0.29), 34),
    "robot_side": ((0.35, 1.25, 0.55), (0.42, 0.0, 0.25), 45),
}


def _add_cameras(spec: mujoco.MjSpec) -> None:
    for name, (position, target, fovy) in CAMERAS.items():
        spec.worldbody.add_camera(
            name=name, pos=position, xyaxes=_look_at(position, target), fovy=fovy
        )
    spec.worldbody.add_camera(name="top", pos=[0.45, 0, 1.05], xyaxes=[0, 1, 0, -1, 0, 0], fovy=50)
    # Moves with the gripper, looking at the pads from the operator's side.
    position, target = (0.16, -0.30, 0.10), (0.0, 0.0, 0.005)
    spec.body(CARRIAGE).add_camera(
        name="gripper", pos=position, xyaxes=_look_at(position, target), fovy=30
    )


def _add_bench(world: mujoco.MjsBody) -> None:
    (x0, x1), (y0, y1) = _BENCH_X, _BENCH_Y
    inset, top = 0.05, -0.062
    xs, ys = (x0 + inset, x1 - inset), (y0 + inset, 0.0, y1 - inset)
    for y in ys:
        _extrusion(world, (xs[0], y, top - _PROFILE), (xs[1], y, top - _PROFILE))
        for x in xs:
            _extrusion(world, (x, y, FLOOR_Z + 0.05), (x, y, top - 2 * _PROFILE))
            _geom(world, CYLINDER, (0.022, 0.025), (x, y, FLOOR_Z + 0.025), "rubber")
    for x in xs:
        for z in (top - _PROFILE, FLOOR_Z + 0.20):
            _extrusion(world, (x, ys[0] + _PROFILE, z), (x, ys[-1] - _PROFILE, z))
    # Dark edge band around the laminate top.
    middle_x, middle_y = (x0 + x1) / 2, (y0 + y1) / 2
    for y in (y0 - 0.001, y1 + 0.001):
        _geom(world, BOX, ((x1 - x0) / 2, 0.002, 0.03), (middle_x, y, -0.03), "powder_coat")
    for x in (x0 - 0.001, x1 + 0.001):
        _geom(world, BOX, (0.002, (y1 - y0) / 2, 0.03), (x, middle_y, -0.03), "powder_coat")
    # Mounting plate under the robot's base, with its bolts.
    _geom(world, BOX, (0.13, 0.13, 0.001), (-0.03, 0, 0.0), "steel")
    for x, y in ((-0.14, -0.11), (-0.14, 0.11), (0.08, -0.11), (0.08, 0.11)):
        _geom(world, CYLINDER, (0.008, 0.004), (x, y, 0.004), "powder_coat")


def _add_trays(spec: mujoco.MjSpec) -> None:
    world = spec.worldbody
    spec.geom("bench_top").material = "laminate"
    for name in ("pick_tray", "place_tray"):
        geom = spec.geom(name)
        geom.material = "tray"
        x, y, _ = geom.pos.tolist()
        half, height = float(geom.size[0]), 2 * float(geom.size[2])
        # A flat frame around the tray, level with its top so that nothing can hit it.
        for sign in (-1, 1):
            edge = sign * (half + 0.006)
            _geom(
                world,
                BOX,
                (half + 0.012, 0.006, height / 2),
                (x, y + edge, height / 2),
                "aluminium",
            )
            _geom(world, BOX, (0.006, half, height / 2), (x + edge, y, height / 2), "aluminium")
        # Locating marks for the pick and place positions.
        for dx, dy in ((0.10, 0.0), (-0.10, 0.0), (0.0, 0.10), (0.0, -0.10)):
            size = (0.02, 0.0015, 0.0002) if dx else (0.0015, 0.02, 0.0002)
            _geom(world, BOX, size, (x + dx, y + dy, height), "label")
    # Status label: presentation is marked blue, output is marked yellow.
    for y, material in ((-0.365, "blue_plastic"), (0.365, "safety")):
        _geom(world, BOX, (0.05, 0.004, 0.012), (0.50, y, 0.022), material)


def _camera_housing(world: mujoco.MjsBody, x: float, y: float, z: float) -> None:
    """Downward-looking machine-vision camera with a ring light."""
    _geom(world, BOX, (0.022, 0.022, 0.032), (x, y, z), "powder_coat")
    _geom(world, CYLINDER, (0.017, 0.022), (x, y, z - 0.054), "rubber")
    _geom(world, CYLINDER, (0.014, 0.001), (x, y, z - 0.077), "glass")
    _geom(world, CYLINDER, (0.034, 0.004), (x, y, z - 0.045), "label")
    _geom(world, BOX, (0.012, 0.0005, 0.010), (x, y - 0.0225, z), "blue_plastic")


def _add_gantry(world: mujoco.MjsBody) -> None:
    """Frame behind the robot carrying lights and cameras above the trays."""
    x, y = -0.16, 0.80
    for side in (-y, y):
        _extrusion(world, (x, side, 0.0), (x, side, _GANTRY_Z - _PROFILE))
        _extrusion(world, (x - _PROFILE, side, _GANTRY_Z), (0.62, side, _GANTRY_Z))
    for beam in (x, 0.60):
        _extrusion(world, (beam, -y + _PROFILE, _GANTRY_Z), (beam, y - _PROFILE, _GANTRY_Z))
    for side in (-0.22, 0.22):
        _geom(world, BOX, (0.012, 0.022, 0.03), (0.565, side, _GANTRY_Z), "steel")
        _camera_housing(world, 0.53, side, _GANTRY_Z)
    # Work light under the front beam.
    _geom(world, BOX, (0.018, 0.16, 0.012), (0.60, 0.0, _GANTRY_Z - 0.034), "powder_coat")
    _geom(world, BOX, (0.014, 0.15, 0.001), (0.60, 0.0, _GANTRY_Z - 0.047), "label")
    # Signal tower on the rear beam.
    for level, material in enumerate(("housing", "safety", "stop_red")):
        z = _GANTRY_Z + 0.06 + 0.04 * level
        _geom(world, CYLINDER, (0.022, 0.019), (x, -0.70, z), material)
    _geom(world, CYLINDER, (0.012, 0.02), (x, -0.70, _GANTRY_Z + 0.02), "powder_coat")


def _add_guarding(world: mujoco.MjsBody) -> None:
    """Clear guards on three sides. The operator's side (+x) stays open to the camera."""
    (x0, x1), (y0, y1) = _CELL_X, _CELL_Y
    low, top = FLOOR_Z + 0.12, _GUARD_TOP
    middle = (x0 + x1) / 2
    posts = [(x, y) for y in (y0, y1) for x in (x0, middle, x1)] + [(x0, 0.0)]
    for x, y in posts:
        _extrusion(world, (x, y, FLOOR_Z), (x, y, top))
        _geom(world, BOX, (0.05, 0.05, 0.004), (x, y, FLOOR_Z + 0.004), "powder_coat")
    height, z = (top - low) / 2, (top + low) / 2
    for y in (y0, y1):
        for level in (low, top - _PROFILE):
            _extrusion(world, (x0 + _PROFILE, y, level), (x1 - _PROFILE, y, level))
        _geom(world, BOX, ((x1 - x0) / 2, 0.003, height), (middle, y, z), "guard")
    for level in (low, top - _PROFILE):
        _extrusion(world, (x0, y0 + _PROFILE, level), (x0, y1 - _PROFILE, level))
    _geom(world, BOX, (0.003, (y1 - y0) / 2, height), (x0, 0.0, z), "guard")
    # Light curtain across the open side.
    for y in (y0, y1):
        _geom(world, BOX, (0.02, 0.02, 0.75), (x1 + 0.05, y, FLOOR_Z + 0.80), "safety")
        _geom(world, BOX, (0.021, 0.008, 0.70), (x1 + 0.05, y, FLOOR_Z + 0.80), "glass")


def _add_rig(spec: mujoco.MjSpec) -> None:
    """Housing and rod of the disturbance rig, on an adjustable post."""
    rig, rod = spec.body("rig"), spec.body("rig_rod")
    height = float(rig.pos[2])
    # The rod slides out of the housing; its tip starts 100 mm in front of the frame.
    _geom(rod, CYLINDER, (0.006, 0.16), (0.055, 0, 0), "steel", "x")
    _geom(rod, CYLINDER, (0.010, 0.012), (-0.082, 0, 0), "powder_coat", "x")
    _geom(rig, BOX, (0.075, 0.032, 0.032), (0.045, 0, 0), "powder_coat")
    _geom(rig, CYLINDER, (0.018, 0.006), (-0.034, 0, 0), "steel", "x")
    _geom(rig, BOX, (0.040, 0.0005, 0.010), (0.045, -0.0325, 0.012), "label")
    _geom(rig, BOX, (0.0755, 0.0325, 0.003), (0.045, 0, -0.026), "safety")
    _geom(rig, BOX, (0.035, 0.035, 0.006), (0.045, 0, -0.038), "steel")
    _extrusion(rig, (0.045, 0, -height + 0.012), (0.045, 0, -0.044))
    _geom(rig, BOX, (0.06, 0.06, 0.006), (0.045, 0, -height + 0.006), "steel")
    spec.geom("rig_tip").material = "rubber"


def _add_calibration_fixture(world: mujoco.MjsBody) -> None:
    """Reference load cell on a pillar, with a rack of calibration weights."""
    x, y = 0.22, 0.62
    _geom(world, BOX, (0.10, 0.13, 0.006), (x, y, 0.006), "steel")
    _extrusion(world, (x, y + 0.06, 0.012), (x, y + 0.06, 0.18))
    _geom(world, CYLINDER, (0.030, 0.012), (x, y + 0.06, 0.192), "powder_coat")
    _geom(world, CYLINDER, (0.022, 0.006), (x, y + 0.06, 0.210), "steel")
    _geom(world, BOX, (0.004, 0.010, 0.022), (x, y + 0.06, 0.238), "milled")
    for index, radius in enumerate((0.022, 0.019, 0.016, 0.013)):
        place = (x - 0.066 + 0.045 * index, y - 0.075)
        _geom(world, CYLINDER, (radius, radius), (*place, 0.012 + radius), "brass")
        _geom(world, CYLINDER, (radius * 0.35, 0.006), (*place, 0.018 + 2 * radius), "brass")


def _add_controls(world: mujoco.MjsBody) -> None:
    """Emergency stop, arm controller below the bench, and its cable duct."""
    _geom(world, BOX, (0.035, 0.035, 0.025), (0.80, -0.74, 0.025), "safety")
    _geom(world, CYLINDER, (0.012, 0.008), (0.80, -0.74, 0.058), "powder_coat")
    _geom(world, CYLINDER, (0.020, 0.007), (0.80, -0.74, 0.072), "stop_red")
    _geom(world, BOX, (0.18, 0.20, 0.09), (0.05, -0.42, FLOOR_Z + 0.32), "powder_coat")
    _geom(world, BOX, (0.24, 0.25, 0.006), (0.05, -0.42, FLOOR_Z + 0.224), "aluminium")
    _geom(world, BOX, (0.001, 0.05, 0.02), (0.231, -0.42, FLOOR_Z + 0.34), "label")
    _geom(world, BOX, (0.02, 0.30, 0.02), (-0.17, -0.42, 0.02), "powder_coat")


def _paint_object(spec: mujoco.MjSpec, obj: ObjectConfig) -> None:
    body = spec.body(OBJECT)
    name = next(
        (
            n
            for n in _OBJECT_MATERIALS
            if (LIBRARY[n].shape, LIBRARY[n].size_m, LIBRARY[n].parts)
            == (obj.shape, obj.size_m, obj.parts)
        ),
        None,
    )
    count = max(1, len(obj.parts))
    materials = _OBJECT_MATERIALS[name] if name else ("test_object",) * count
    for geom, material in zip(list(body.geoms), materials, strict=True):
        geom.material = material
        geom.rgba = [0.5, 0.5, 0.5, 1]  # MuJoCo's default: the material decides
    if name == "carton":
        width, depth, height = obj.size_m
        for sign in (-1, 1):
            size = (width / 2, 0.012, 0.0002)
            _geom(body, BOX, size, (0, 0, sign * height / 2), "tape")
        for sign in (-1, 1):
            face = sign * (depth / 2)
            _geom(body, BOX, (0.016, 0.0002, 0.011), (0.004, face, 0.012), "label")
