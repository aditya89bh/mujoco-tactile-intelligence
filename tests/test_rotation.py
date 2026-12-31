"""Rotational contact physics: closed forms, the dynamic reference, the rig and the lift."""

from __future__ import annotations

import dataclasses
import math

import numpy as np
import pytest

from tactile_intelligence.analysis.partial_slip import winkler_contact
from tactile_intelligence.analysis.rotation import (
    HeldObject,
    OffCentreLift,
    elastic_twist_stiffness,
    elliptic_limit,
    moment_capacity,
    offset_moment,
    resting_angle,
    twist_at,
    twist_moment,
    twist_scale,
)
from tactile_intelligence.config import FingertipConfig, ObjectConfig, SolverConfig
from tactile_intelligence.environments.fingertip_rig import FingertipRig, RigConfig
from tactile_intelligence.studies.offcentre import (
    TurnCase,
    brush_of,
    factor_cases,
    reference,
    scaled_skin,
    simulate,
    slow_turn,
    taxel_damping,
)
from tactile_intelligence.studies.rotation_gates import DESIGNS
from tactile_intelligence.studies.rotation_rig import TwistCase, brush_capacity, follow_twist

SKIN = (10.0, 0.5, 0.04, 1.6e8, 1.6e8)


def test_moment_of_an_offset_weight() -> None:
    assert offset_moment(0.3, 0.006) == pytest.approx(0.3 * 9.81 * 0.006)
    assert offset_moment(0.3, 0.006, 9.81) == pytest.approx(2 * offset_moment(0.3, 0.006))


def test_moment_capacity_is_the_integral_of_the_parabolic_pressure() -> None:
    radius, peak = winkler_contact(10.0, 0.04, 1.6e8)
    r = np.linspace(0, radius, 20001)
    density = 0.5 * peak * (1 - (r / radius) ** 2) * r * 2 * math.pi * r
    integral = float(np.sum((density[1:] + density[:-1]) / 2 * np.diff(r)))
    assert moment_capacity(10.0, 0.5, radius) == pytest.approx(integral, rel=1e-6)


def test_twist_moment_starts_elastic_and_ends_at_the_capacity() -> None:
    radius, _ = winkler_contact(10.0, 0.04, 1.6e8)
    small, _ = twist_moment(1e-6, *SKIN)
    assert small / 1e-6 == pytest.approx(elastic_twist_stiffness(radius, 1.6e8), rel=1e-3)
    large, sliding = twist_moment(50.0, *SKIN)
    assert large == pytest.approx(moment_capacity(10.0, 0.5, radius), rel=1e-4)
    assert sliding > 0.99
    moments = [twist_moment(t, *SKIN)[0] for t in np.linspace(1e-4, 0.5, 100)]
    assert np.all(np.diff(moments) > 0)


def test_twist_at_inverts_the_moment() -> None:
    moment, _ = twist_moment(0.03, *SKIN)
    assert twist_at(moment, *SKIN) == pytest.approx(0.03, rel=1e-9)
    assert twist_at(1.0, *SKIN) == math.inf


def test_twist_scales_with_the_ratio_of_the_stiffnesses() -> None:
    base = twist_scale(*SKIN)
    assert twist_scale(10.0, 0.5, 0.04, 1.6e8, 0.8e8) == pytest.approx(2 * base)
    # Four times as stiff in all directions changes the patch only: R^-1 a, a ~ k^-1/4.
    assert twist_scale(10.0, 0.5, 0.04, 6.4e8, 6.4e8) == pytest.approx(base / 4**0.25)
    assert twist_scale(10.0, 0.5, 0.08, 1.6e8, 1.6e8) == pytest.approx(base / 2**0.75)


def test_elliptic_limit_is_exact_on_its_axes() -> None:
    assert elliptic_limit(5.0, 0.0, 10.0, 0.5, 0.0075) == pytest.approx(1)
    assert elliptic_limit(0.0, moment_capacity(10, 0.5, 0.0075), 10.0, 0.5, 0.0075) == (
        pytest.approx(1)
    )


def test_resting_angle() -> None:
    assert resting_angle(0.01, 3.0, 0.04) == 0
    assert resting_angle(0.01, 3.0, 0.015) == pytest.approx(math.pi / 3)


def _hanging(lever: float, grip: float) -> OffCentreLift:
    """A weight put on slowly, far below the limit of the grip."""
    skin = FingertipConfig()
    return OffCentreLift(
        HeldObject(0.3, 2.2e-4, (lever, 0.0)),
        brush_of(skin, 0.5),
        grip,
        taxel_damping(skin),
        wrench=lambda t: (0.0, -0.3 * 9.81 * min(1.0, t / 1.5), 0.0),
        gravity_m_s2=0.0,
    )


def test_reference_reaches_equilibrium_and_agrees_with_the_brush_model() -> None:
    record = _hanging(0.006, 10.0).run(2.0)
    lever = 0.006 * math.cos(record.twist_rad[-1])
    assert 2 * record.force_n[-1, 1] == pytest.approx(0.3 * 9.81, rel=1e-3)
    # The pad's centre stays put; the load has moved a little along the pads.
    assert 2 * record.moment_n_m[-1] == pytest.approx(0.3 * 9.81 * lever, rel=0.02)
    case = TurnCase(grip_n=10.0)
    assert abs(record.twist_rad[-1]) == pytest.approx(slow_turn(case), rel=0.05)


def test_reference_does_not_turn_a_centred_object() -> None:
    record = _hanging(0.0, 10.0).run(1.0)
    assert record.largest_twist_rad < 1e-9


def test_reference_converges_with_its_timestep() -> None:
    case = TurnCase()
    coarse, fine = (reference(case, step).largest_twist_rad for step in (0.0005, 0.00025))
    assert coarse == pytest.approx(fine, rel=0.01)


def test_rig_default_is_unchanged_and_refuses_a_moment() -> None:
    rig = FingertipRig(RigConfig(FingertipConfig(), 0.5))
    turning = FingertipRig(RigConfig(FingertipConfig(), 0.5, turns=True))
    assert turning.model.njnt == rig.model.njnt + 1
    assert rig.model.body("probe").inertia[0] == pytest.approx(1e-3)
    with pytest.raises(ValueError, match="cannot turn"):
        rig.step(5.0, torsion_n_m=0.01)
    assert rig.probe_twist_rad == 0.0


def test_patch_twists_like_the_brush_model_and_reads_the_moment() -> None:
    case = TwistCase()
    top = 0.5 * brush_capacity(case)
    found = follow_twist(case, lambda t: (10.0, 0.0, top * min(1.0, t / 0.8)), 1.0)
    assert found["twist_rad"][-1] == pytest.approx(
        slow_moment_angle(case, top),
        rel=0.05,
    )
    assert found["contact_n_m"][-1] == pytest.approx(top, rel=0.01)
    assert found["reading_n_m"][-1] == pytest.approx(top, rel=0.01)
    # Slip begins at the edge of the patch.
    first = np.flatnonzero(found["sliding"] > 0.05)[0]
    assert found["sliding_radius_m"][first] > found["loaded_radius_m"][first]


def slow_moment_angle(case: TwistCase, moment: float) -> float:
    brush = brush_of(case.fingertip, case.friction)
    for share in np.linspace(0, 1, 21):
        assert brush.update(case.normal_n, np.zeros(2), torsion_n_m=share * moment)
    return float(brush.shift[2])


@pytest.mark.parametrize("ratio", [1.0, 1.5])
def test_off_centre_lift_follows_the_reference(ratio: float) -> None:
    """The original failure is reproduced by a model without any MuJoCo in it."""
    case = TurnCase(ratio=ratio, hold_s=0.2)
    _, metrics, warnings = simulate(case)
    assert metrics.max_rotation_rad == pytest.approx(reference(case).largest_twist_rad, rel=0.15)
    assert warnings == 0
    # At the force of the old prediction it turns well past 0.05 rad and is not dropped.
    assert (metrics.max_rotation_rad > 0.2) == (ratio == 1.0)
    assert metrics.outcome == "held"


def test_centred_lift_does_not_turn() -> None:
    _, metrics, _ = simulate(TurnCase(lever_m=0.0, ratio=1.5, hold_s=0.1))
    assert metrics.max_rotation_rad < 1e-4


def test_dynamics_and_not_only_compliance_turn_the_object() -> None:
    case = TurnCase()
    slower = dataclasses.replace(case, lift_s=4.0, grip_n=case.force_n())
    fast, slow = reference(case).largest_twist_rad, reference(slower).largest_twist_rad
    assert fast > 1.8 * slow > 1.8 * slow_turn(case) * 0.95


def test_designs_keep_the_current_one_and_scale_inertia_with_stiffness() -> None:
    assert DESIGNS["6 current"] == FingertipConfig()
    for name, skin in DESIGNS.items():
        assert skin.added_shear_inertia_kg / skin.shear_stiffness_n_m3 == pytest.approx(
            0.32 / 1.6e8
        ), name
    assert scaled_skin(2.0, 0.5).added_normal_inertia_kg == pytest.approx(0.64)


def test_factor_cases_change_one_thing() -> None:
    cases = factor_cases()
    base = cases[0]
    for case in cases[1:]:
        if case.grip_n is None:
            continue
        changed = [
            f.name
            for f in dataclasses.fields(TurnCase)
            if f.name not in ("factor", "level") and getattr(case, f.name) != getattr(base, f.name)
        ]
        assert len(changed) <= 1 or case.algorithm == "PGS", (case.factor, case.level, changed)
    assert base.obj == ObjectConfig() and base.solver == SolverConfig()
