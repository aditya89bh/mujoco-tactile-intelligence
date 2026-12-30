"""Which contact model could represent incipient slip in Phase 03?

One pad, one object, no arm. The pad is pressed on with 10 N, then a tangential load
rises linearly past the friction limit within a second. For each candidate the study
records the share of contacts that slide at a given load, and compares it with theory.
This is a feasibility check. None of these pads is used in the gripper.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

from tactile_intelligence.analysis.partial_slip import (
    BrushPatch,
    mindlin_slip_fraction,
    winkler_slip_fraction,
)
from tactile_intelligence.config import ContactConfig
from tactile_intelligence.interfaces import FloatArray
from tactile_intelligence.studies.output import Row, write_csv, write_summary

FRICTION = 0.5
NORMAL_N = 10.0
PAD_WIDTH_M = 0.02
CURVATURE_M = 0.04
SETTLE_S, RAMP_S, OVERLOAD = 0.3, 1.0, 1.1
LOADS = (0.25, 0.5, 0.75, 0.9)
SAMPLE_S = 0.005
HOLD_LOAD, HOLD_RAMP_S = 0.7, 0.5
TAXEL_RADIUS_M = 0.0012
NORMAL_STIFFNESS_N_M = 1000.0
SHEAR_STIFFNESS_N_M = 700.0


def _base(timestep_s: float) -> mujoco.MjSpec:
    """The solver settings of the bench, without gravity."""
    spec = mujoco.MjSpec()
    spec.option.timestep = timestep_s
    spec.option.gravity = [0, 0, 0]
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    spec.option.impratio = 10
    spec.option.noslip_iterations = 10
    body = spec.worldbody.add_body(name="object", pos=[0, 0, 0.01])
    body.explicitinertial = True
    body.mass, body.inertia, body.ipos = 0.3, (1e-3, 1e-3, 1e-3), (0.0, 0.0, 0.0)
    slide = mujoco.mjtJoint.mjJNT_SLIDE
    body.add_joint(name="shear", type=slide, axis=[1, 0, 0])
    # Unloaded, but needed: without any motion along y a contact's friction block is
    # singular, and MuJoCo's noslip solver then leaves the contact uncorrected.
    body.add_joint(name="side", type=slide, axis=[0, 1, 0])
    body.add_joint(name="press", type=slide, axis=[0, 0, 1], damping=[20, 0, 0])
    body.add_geom(
        name="object",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[0.03, 0.03, 0.01],
        contype=1,
        conaffinity=0,
        priority=1,
        condim=3,
        friction=[FRICTION, 0.005, 0.0001],
        solref=[0.002, 1],
        solimp=[0.95, 0.99, 0.0005, 0.5, 2],
    )
    return spec


def _use_present_contact(spec: mujoco.MjSpec) -> None:
    """The gripper's validated contact, which is compliant enough not to need springs."""
    contact = ContactConfig()
    spec.geom("object").solref = [contact.time_constant_s, contact.damping_ratio]
    spec.geom("object").solimp = [
        contact.impedance_min,
        contact.impedance_max,
        contact.impedance_width_m,
        0.5,
        2,
    ]


def _taxel_centres(count: int) -> list[tuple[float, float]]:
    axis = ((np.arange(count) - (count - 1) / 2) * PAD_WIDTH_M / count).tolist()
    return [(x, y) for x in axis for y in axis]


def flat_pad(timestep_s: float = 0.001) -> mujoco.MjModel:
    """The present pad: one rigid box, touching at its corners."""
    spec = _base(timestep_s)
    _use_present_contact(spec)
    spec.worldbody.add_geom(
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[PAD_WIDTH_M / 2, PAD_WIDTH_M / 2, 0.004],
        pos=[0, 0, -0.004],
        contype=0,
        conaffinity=1,
    )
    return spec.compile()


def rigid_elements(timestep_s: float = 0.001, taxels: int = 8) -> mujoco.MjModel:
    """Many contact points on one rigid, curved pad."""
    spec = _base(timestep_s)
    _use_present_contact(spec)
    for x, y in _taxel_centres(taxels):
        drop = (x * x + y * y) / (2 * CURVATURE_M)
        spec.worldbody.add_geom(
            type=mujoco.mjtGeom.mjGEOM_SPHERE,
            size=[TAXEL_RADIUS_M, 0, 0],
            pos=[x, y, -drop - TAXEL_RADIUS_M],
            contype=0,
            conaffinity=1,
        )
    return spec.compile()


def taxel_array(
    timestep_s: float = 0.001,
    taxels: int = 8,
    taxel_mass_kg: float = 1e-3,
    curved: bool = True,
) -> mujoco.MjModel:
    """Taxels on springs: each has its own contact and moves in three directions."""
    spec = _base(timestep_s)
    normal_armature = 0.004
    for x, y in _taxel_centres(taxels):
        drop = (x * x + y * y) / (2 * CURVATURE_M) if curved else 0.0
        body = spec.worldbody.add_body(pos=[x, y, -drop - TAXEL_RADIUS_M])
        body.explicitinertial = True
        body.mass, body.inertia, body.ipos = taxel_mass_kg, (1e-9,) * 3, (0.0, 0.0, 0.0)
        for axis, stiffness, armature in (
            ([1, 0, 0], SHEAR_STIFFNESS_N_M, 0.0),
            ([0, 1, 0], SHEAR_STIFFNESS_N_M, 0.0),
            ([0, 0, 1], NORMAL_STIFFNESS_N_M, normal_armature),
        ):
            damping = 2 * (stiffness * (taxel_mass_kg + armature)) ** 0.5
            body.add_joint(
                type=mujoco.mjtJoint.mjJNT_SLIDE,
                axis=axis,
                stiffness=[stiffness, 0, 0],
                damping=[damping, 0, 0],
                armature=armature,
            )
        body.add_geom(
            type=mujoco.mjtGeom.mjGEOM_SPHERE,
            size=[TAXEL_RADIUS_M, 0, 0],
            contype=0,
            conaffinity=1,
        )
    return spec.compile()


def flex_slab(
    timestep_s: float = 0.001, nodes: int = 9, young_pa: float = 1e6, noslip: int = 0
) -> mujoco.MjModel:
    """MuJoCo's deformable solid: a 4 mm slab under a rigid spherical indenter.

    MuJoCo 4.2 integrates flex elasticity only with ``discrete`` or ``Euler``, and
    ``discrete`` rejects the noslip solver the rest of this project depends on.
    """
    spacing = PAD_WIDTH_M / (nodes - 1)
    pins = " ".join(f"{i} {j} 0" for i in range(nodes) for j in range(nodes))
    xml = f"""
    <mujoco>
      <option timestep="{timestep_s}" gravity="0 0 0" cone="elliptic" impratio="10"
              integrator="discrete" noslip_iterations="{noslip}"/>
      <size memory="200M"/>
      <worldbody>
        <body name="object" pos="0 0 {CURVATURE_M + 0.0005}">
          <inertial pos="0 0 0" mass="0.3" diaginertia="1e-3 1e-3 1e-3"/>
          <joint name="shear" type="slide" axis="1 0 0"/>
          <joint name="side" type="slide" axis="0 1 0"/>
          <joint name="press" type="slide" axis="0 0 1" damping="20"/>
          <geom name="object" type="sphere" size="{CURVATURE_M}" contype="1" conaffinity="0"
                priority="1" condim="3" friction="{FRICTION} 0.005 0.0001" solref="0.002 1"
                solimp="0.95 0.99 0.0005"/>
        </body>
        <flexcomp name="slab" type="grid" dim="3" count="{nodes} {nodes} 3" mass="0.02"
                  spacing="{spacing} {spacing} 0.002" radius="0.0005" pos="0 0 -0.002">
          <contact contype="0" conaffinity="1" selfcollide="none" condim="3"/>
          <elasticity young="{young_pa}" poisson="0.45" damping="0.002"/>
          <pin grid="{pins}"/>
        </flexcomp>
      </worldbody>
    </mujoco>"""
    return mujoco.MjModel.from_xml_string(xml)


@dataclass(frozen=True)
class Curve:
    load: FloatArray  # share of the friction limit
    sliding: FloatArray  # share of loaded contacts at their limit
    shift_m: FloatArray
    normal_n: FloatArray
    contacts: FloatArray
    step_time_us: float

    def at(self, load: float) -> float:
        return float(np.interp(load, self.load, self.sliding))


def ramp(model: mujoco.MjModel) -> Curve:
    data = mujoco.MjData(model)
    dt = model.opt.timestep
    shear = int(model.joint("shear").dofadr[0])
    press = int(model.joint("press").dofadr[0])
    every = round(SAMPLE_S / dt)
    rows: list[tuple[float, float, float, float, float]] = []
    wrench, busy = np.zeros(6), 0.0
    steps = round((SETTLE_S + RAMP_S * OVERLOAD) / dt)
    for step in range(steps):
        share = max(0.0, (step * dt - SETTLE_S) / RAMP_S)
        data.qfrc_applied[press] = -NORMAL_N
        data.qfrc_applied[shear] = share * FRICTION * NORMAL_N
        start = time.perf_counter()
        mujoco.mj_step(model, data)
        busy += time.perf_counter() - start
        if share == 0.0 or step % every:
            continue
        loaded = sliding = 0
        normal = 0.0
        for index in range(data.ncon):
            mujoco.mj_contactForce(model, data, index, wrench)
            if wrench[0] <= 1e-6:
                continue
            loaded += 1
            normal += wrench[0]
            sliding += bool(np.hypot(wrench[1], wrench[2]) > 0.995 * FRICTION * wrench[0])
        shift = float(data.qpos[int(model.joint("shear").qposadr[0])])
        rows.append((share, sliding / max(1, loaded), shift, normal, loaded))
    table = np.array(rows)
    load, sliding_share, shift_m, normal_n, count = table.T
    return Curve(load, sliding_share, shift_m, normal_n, count, busy / steps * 1e6)


def creep_rate(model: mujoco.MjModel) -> float:
    """Speed (m/s) of the object under a constant load below the friction limit.

    Friction holds at 70 % of the limit, so a sound model stands still whatever share of
    its contacts has slid. The rate is taken over one second, after half a second at rest.
    """
    data = mujoco.MjData(model)
    dt = model.opt.timestep
    shear = int(model.joint("shear").dofadr[0])
    press = int(model.joint("press").dofadr[0])
    where = int(model.joint("shear").qposadr[0])
    begin = SETTLE_S + HOLD_RAMP_S + 0.5
    before = 0.0
    for step in range(round((begin + 1.0) / dt)):
        share = HOLD_LOAD * min(1.0, max(0.0, step * dt - SETTLE_S) / HOLD_RAMP_S)
        data.qfrc_applied[press] = -NORMAL_N
        data.qfrc_applied[shear] = share * FRICTION * NORMAL_N
        mujoco.mj_step(model, data)
        if step == round(begin / dt):
            before = float(data.qpos[where])
    return float(data.qpos[where]) - before


def brush_curve(taxels: int = 8) -> Curve:
    """The brush patch driven by the same load, as a post-processor would be."""
    patch = BrushPatch(
        taxels,
        PAD_WIDTH_M,
        CURVATURE_M,
        NORMAL_STIFFNESS_N_M,
        FRICTION,
    )
    loads = np.arange(SAMPLE_S, OVERLOAD, SAMPLE_S)
    sliding, start = [], time.perf_counter()
    for load in loads:
        patch.update(NORMAL_N, np.array([load * FRICTION * NORMAL_N, 0.0]))
        sliding.append(patch.slip_fraction)
    elapsed = (time.perf_counter() - start) / loads.size * 1e6
    full = np.full_like(loads, np.nan)
    count = np.full_like(loads, float((patch.normal_n > 0).sum()))
    return Curve(loads, np.array(sliding), full, np.full_like(loads, NORMAL_N), count, elapsed)


def _row(
    name: str,
    curve: Curve,
    dofs: int,
    timestep_s: float,
    theory: str,
    creep_m_s: float | None = None,
) -> Row:
    expected = {"winkler": winkler_slip_fraction, "mindlin": mindlin_slip_fraction}[theory]
    inside = (curve.load > 0.05) & (curve.load < 0.95)
    errors = [
        abs(s - expected(float(q)))
        for q, s in zip(curve.load[inside], curve.sliding[inside], strict=True)
    ]
    complete = np.flatnonzero(curve.sliding > 0.999)
    row: dict[str, Any] = {
        "model": name,
        "timestep_ms": timestep_s * 1e3,
        "degrees_of_freedom": dofs,
        "contacts": float(np.median(curve.contacts)),
        "theory": theory,
    }
    row |= {f"sliding_at_{load}": curve.at(load) for load in LOADS}
    return row | {
        "mean_error": float(np.mean(errors)),
        # First load at which every contact slides; 1 is correct.
        "gross_slip_at": float(curve.load[complete[0]]) if complete.size else None,
        "creep_mm_s": None if creep_m_s is None else creep_m_s * 1e3,
        "shift_at_0.9_mm": float(np.interp(0.9, curve.load, curve.shift_m)) * 1e3,
        "normal_error_n": float(np.abs(curve.normal_n[inside] - NORMAL_N).max()),
        "step_time_us": curve.step_time_us,
        "cost_per_simulated_s": curve.step_time_us * 1e-6 / timestep_s,
    }


Builder = Callable[[], mujoco.MjModel]


def candidates() -> dict[str, tuple[Builder, str]]:
    return {
        "flat rigid pad (present model)": (flat_pad, "winkler"),
        "64 rigid elements, curved": (rigid_elements, "winkler"),
        "8x8 taxels": (taxel_array, "winkler"),
        "8x8 taxels, 0.5 ms": (lambda: taxel_array(0.0005), "winkler"),
        "8x8 taxels, 0.3 g each": (lambda: taxel_array(taxel_mass_kg=3e-4), "winkler"),
        "8x8 taxels, 0.3 g each, 0.5 ms": (
            lambda: taxel_array(0.0005, taxel_mass_kg=3e-4),
            "winkler",
        ),
        "8x8 taxels, flat": (lambda: taxel_array(curved=False), "winkler"),
        "5x5 taxels": (lambda: taxel_array(taxels=5), "winkler"),
        "12x12 taxels": (lambda: taxel_array(taxels=12), "winkler"),
        "flex slab, 1 MPa": (flex_slab, "mindlin"),
        "flex slab, 0.2 MPa": (lambda: flex_slab(young_pa=2e5), "mindlin"),
    }


def run(output: Path, workers: int | None = None) -> None:
    """Runs serially: the step times are part of the result."""
    rows, curves = [], []
    for name, (build, theory) in candidates().items():
        model = build()
        curve = ramp(model)
        rows.append(_row(name, curve, model.nv, model.opt.timestep, theory, creep_rate(model)))
        curves += [
            {"model": name, "load": float(q), "sliding": float(s), "shift_mm": float(x) * 1e3}
            for q, s, x in zip(curve.load, curve.sliding, curve.shift_m, strict=True)
        ]
    curve = brush_curve()
    rows.append(_row("brush patch, post-processed", curve, 0, 0.001, "winkler"))
    write_csv(output / "incipient_slip_models.csv", rows)
    write_csv(output / "incipient_slip_curves.csv", curves)
    write_summary(output / "incipient_slip_summary.json", {"candidates": len(rows)})
