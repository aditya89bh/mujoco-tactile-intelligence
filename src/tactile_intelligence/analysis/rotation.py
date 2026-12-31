"""Analytical references for a grasp that is loaded beside its centre.

Everything is planar: the object may shift along the pads and turn about the closing axis.
``twist`` is that angle, positive from pad y towards pad z. The closed forms describe one
circular patch of independent springs under the parabolic pressure of a curved fingertip.
``OffCentreLift`` integrates the rigid object on such a patch through a lift. None of this
reads MuJoCo.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from tactile_intelligence.analysis.partial_slip import BrushPatch, winkler_contact
from tactile_intelligence.interfaces import FloatArray

GRAVITY = 9.81


def offset_moment(mass_kg: float, lever_m: float, acceleration_m_s2: float = 0.0) -> float:
    """Moment (N m) about the closing axis of a mass whose centre lies ``lever_m`` beside
    the pads, held level or accelerated upwards. Shared by both fingers."""
    return mass_kg * (GRAVITY + acceleration_m_s2) * lever_m


def moment_capacity(normal_n: float, friction: float, radius_m: float) -> float:
    """Largest friction moment (N m) of one circular patch, without any other load.

    ``8/15 mu N a`` for a parabolic pressure. Even pressure would give 2/3 and the
    pressure of an elastic half-space 0.589.
    """
    return 8 / 15 * friction * normal_n * radius_m


def elastic_twist_stiffness(radius_m: float, shear_n_m3: float) -> float:
    """Moment per radian of one patch while all of it sticks: ``pi k a^4 / 2``."""
    return math.pi * shear_n_m3 * radius_m**4 / 2


def twist_scale(
    normal_n: float,
    friction: float,
    curvature_radius_m: float,
    normal_n_m3: float,
    shear_n_m3: float,
) -> float:
    """Angle (rad) at which the elastic shear of the edge would equal the friction limit of
    the centre: ``mu a / 2R * kn / ks``.

    The scale of every rotation before gross slip. The skin's stiffness enters only through
    the patch radius and the ratio of its two stiffnesses.
    """
    radius, _ = winkler_contact(normal_n, curvature_radius_m, normal_n_m3)
    return friction * radius / (2 * curvature_radius_m) * normal_n_m3 / shear_n_m3


def twist_moment(
    twist_rad: float,
    normal_n: float,
    friction: float,
    curvature_radius_m: float,
    normal_n_m3: float,
    shear_n_m3: float,
) -> tuple[float, float]:
    """Moment (N m) of one patch turned from rest, and the share of its area that slides.

    A ring sticks while ``ks theta r <= mu p(r)``, so slip starts at the edge. The sticking
    radius is ``rho a`` with ``b rho = 1 - rho^2`` and ``b = theta / twist_scale``.
    """
    radius, peak = winkler_contact(normal_n, curvature_radius_m, normal_n_m3)
    b = twist_rad * shear_n_m3 * radius / (friction * peak)
    rho = (math.sqrt(b * b + 4) - b) / 2
    sticking = b * rho**4 / 4
    sliding = (1 - rho**3) / 3 - (1 - rho**5) / 5
    moment = 2 * math.pi * friction * peak * radius**3 * (sticking + sliding)
    return moment, 1 - rho**2


def twist_at(
    moment_n_m: float,
    normal_n: float,
    friction: float,
    curvature_radius_m: float,
    normal_n_m3: float,
    shear_n_m3: float,
) -> float:
    """Angle (rad) of one patch under a slowly applied moment; infinite beyond its capacity."""
    radius, _ = winkler_contact(normal_n, curvature_radius_m, normal_n_m3)
    if moment_n_m >= moment_capacity(normal_n, friction, radius):
        return math.inf
    skin = (normal_n, friction, curvature_radius_m, normal_n_m3, shear_n_m3)
    low, high = 0.0, 1e-3
    while twist_moment(high, *skin)[0] < moment_n_m:
        high *= 2
    for _ in range(60):
        middle = (low + high) / 2
        low, high = (
            (middle, high) if twist_moment(middle, *skin)[0] < moment_n_m else (low, middle)
        )
    return high


def elliptic_limit(
    force_n: float, moment_n_m: float, normal_n: float, friction: float, radius_m: float
) -> float:
    """Share of the combined capacity in use, with the usual elliptic limit surface.

    ``(f / mu N)^2 + (m / m_max)^2 = 1`` at the limit. An approximation; it is exact on the axes.
    """
    capacity = moment_capacity(normal_n, friction, radius_m)
    return math.hypot(force_n / (friction * normal_n), moment_n_m / capacity)


def resting_angle(lever_m: float, load_n: float, capacity_n_m: float) -> float:
    """Angle (rad) at which a pivoting object comes to rest if the grip cannot hold it level.

    The lever shrinks with the cosine of the angle until friction carries the moment.
    ``capacity_n_m`` is that of the whole grasp. Swinging past this angle is ignored.
    """
    share = capacity_n_m / (load_n * lever_m)
    return 0.0 if share >= 1 else math.acos(max(0.0, share))


Wrench = Callable[[float], tuple[float, float, float]]


@dataclass(frozen=True)
class HeldObject:
    """Rigid object in the plane of the pads. Positions are in the object's own frame."""

    mass_kg: float
    inertia_kg_m2: float  # about the closing axis, through the centre of mass
    centre_of_mass_m: tuple[float, float] = (0.0, 0.0)
    # Where the pads touch.
    grasp_m: tuple[float, float] = (0.0, 0.0)
    # Corners that can stand on the table.
    half_depth_m: float = 0.025
    half_height_m: float = 0.04


@dataclass(frozen=True)
class LiftRecord:
    time_s: FloatArray
    twist_rad: FloatArray
    shift_m: FloatArray  # (n, 2), of the object's origin relative to the gripper
    force_n: FloatArray  # (n, 2), of one pad on the object
    moment_n_m: FloatArray  # of one pad about its centre
    sliding: FloatArray  # share of the loaded bristles at their friction limit

    @property
    def largest_twist_rad(self) -> float:
        return float(np.abs(self.twist_rad).max())

    @property
    def largest_shift_m(self) -> float:
        return float(np.linalg.norm(self.shift_m, axis=1).max())


@dataclass(frozen=True)
class OffCentreLift:
    """Rigid-body dynamics of an object between two brush patches.

    ``height(t)`` is the height of the gripper above its grasp pose. Without it the object
    starts free and unloaded, and only ``wrench(t)`` acts besides gravity. The patches keep
    the state of every bristle, so partial slip, unloading and swinging are included. The
    pressure stays that of a centred grip. The table acts on the two lower corners.
    """

    held: HeldObject
    patch: BrushPatch
    grip_n: float
    damping_n_s_m: float  # of one bristle, along the pad
    height: Callable[[float], float] | None = None
    wrench: Wrench | None = None
    timestep_s: float = 0.0005
    gravity_m_s2: float = GRAVITY
    table_n_m: float = 5e4
    pads: int = 2

    def run(self, duration_s: float) -> LiftRecord:
        held, dt = self.held, self.timestep_s
        patch = self.patch
        patch.reset()
        patch.update(self.grip_n, np.zeros(2))
        loaded = patch.normal_n > 0
        places, limit = patch.positions_m[loaded], patch._mu * patch.normal_n[loaded]
        stiffness, damping = patch._ks, self.damping_n_s_m
        stretch = np.zeros_like(places)
        grasp, centre = np.array(held.grasp_m), np.array(held.centre_of_mass_m)
        corners = np.array(
            [[-held.half_depth_m, -held.half_height_m], [held.half_depth_m, -held.half_height_m]]
        )
        table_damping = 2 * math.sqrt(self.table_n_m * held.mass_kg)
        # Gripper frame: origin between the pads, not turning, moving with the gripper.
        com, twist = centre - grasp, 0.0
        velocity, rate = np.zeros(2), 0.0
        steps = round(duration_s / dt)
        rows = np.zeros((steps, 7))
        rows_time = dt * np.arange(steps)
        for k in range(steps):
            time = k * dt
            if self.height is None:
                acceleration, rise, height = 0.0, 0.0, 0.0
            else:
                before, height, after = (self.height(time + s * dt) for s in (-1, 0, 1))
                acceleration, rise = (
                    (after - 2 * height + before) / dt**2,
                    (after - before) / (2 * dt),
                )
            arm = places - com
            moving = velocity + rate * np.column_stack([-arm[:, 1], arm[:, 0]])
            # The spring and its damper together cannot pull harder than friction allows. A
            # sliding bristle keeps the stretch at which they do.
            target = stretch + dt * moving
            force = stiffness * target + damping * moving
            size = np.linalg.norm(force, axis=1)
            slides = size > limit
            held_back = force * (limit / np.maximum(size, 1e-300))[:, None]
            followed = (held_back + damping / dt * stretch) / (stiffness + damping / dt)
            stretch = np.where(slides[:, None], followed, target)
            grip = -np.where(slides[:, None], held_back, force)
            total = grip.sum(axis=0)
            about_pad = float(places[:, 0] @ grip[:, 1] - places[:, 1] @ grip[:, 0])

            push_y, push_z, torque = (0.0, 0.0, 0.0) if self.wrench is None else self.wrench(time)
            weight = held.mass_kg * (self.gravity_m_s2 + acceleration)
            net = self.pads * total + np.array([push_y, push_z - weight])
            turning = self.pads * (about_pad - (com[0] * total[1] - com[1] * total[0])) + torque
            cos, sin = math.cos(twist), math.sin(twist)
            turn = np.array([[cos, -sin], [sin, cos]])
            if self.height is not None:
                feet = (corners - centre) @ turn.T
                depth = -(com[1] + feet[:, 1] + height + held.half_height_m + grasp[1])
                sinking = -(velocity[1] + rate * feet[:, 0] + rise)
                push = np.where(
                    depth > 0,
                    np.maximum(0.0, self.table_n_m * depth + table_damping * sinking),
                    0.0,
                )
                net[1] += push.sum()
                turning += float(feet[:, 0] @ push)
            origin = com - turn @ centre
            rows[k] = [twist, *(origin + grasp), *total, about_pad, slides.mean()]
            velocity = velocity + dt * net / held.mass_kg
            rate += dt * turning / held.inertia_kg_m2
            com, twist = com + dt * velocity, twist + dt * rate
            # Away from the pads nothing holds it any more.
            if abs(twist) > math.pi or np.abs(com).max() > 0.1:
                rows, rows_time = rows[: k + 1], rows_time[: k + 1]
                break
        return LiftRecord(
            rows_time, rows[:, 0], rows[:, 1:3], rows[:, 3:5], rows[:, 5], rows[:, 6]
        )
