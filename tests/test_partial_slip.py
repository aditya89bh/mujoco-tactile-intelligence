"""Partial-slip theory, the brush patch and the feasibility study's key contrasts."""

from __future__ import annotations

import numpy as np
import pytest

from tactile_intelligence.analysis.partial_slip import (
    BrushPatch,
    mindlin_slip_fraction,
    winkler_contact,
    winkler_shift,
    winkler_slip_fraction,
)
from tactile_intelligence.studies.incipient_slip import (
    creep_rate,
    flat_pad,
    ramp,
    rigid_elements,
    taxel_array,
)


def patch(taxels: int) -> BrushPatch:
    return BrushPatch(taxels, 0.02, 0.04, 1000.0 * 64 / taxels**2, 0.5)


def test_theories_start_at_rest_and_end_in_gross_slip() -> None:
    for theory in (winkler_slip_fraction, mindlin_slip_fraction):
        assert theory(0.0) == 0.0
        assert theory(1.0) == theory(1.5) == 1.0
    assert winkler_slip_fraction(0.75) == pytest.approx(0.5)
    assert mindlin_slip_fraction(0.875) == pytest.approx(0.75)


def test_brush_patch_balances_the_forces() -> None:
    brush = patch(12)
    assert brush.update(10.0, np.array([2.0, 1.0]))
    assert brush.normal_n.sum() == pytest.approx(10.0)
    assert brush.shear_n.sum(axis=0) == pytest.approx([2.0, 1.0])
    assert (np.linalg.norm(brush.shear_n, axis=1) <= 0.5 * brush.normal_n + 1e-12).all()


def test_a_fine_brush_patch_converges_to_theory() -> None:
    brush = patch(80)
    for q in np.linspace(0.02, 0.9, 45):
        brush.update(10.0, np.array([q * 5.0, 0.0]))
    assert brush.slip_fraction == pytest.approx(winkler_slip_fraction(0.9), abs=0.02)
    assert not brush.update(10.0, np.array([5.1, 0.0]))
    assert brush.slip_fraction == 1.0


def test_pressure_and_shift_match_the_analytical_contact() -> None:
    kn, ks, normal = 1.6e8, 1.2e8, 10.0
    cell = (0.02 / 80) ** 2
    brush = BrushPatch(80, 0.02, 0.04, kn * cell, 0.5, ks * cell)
    radius, peak = winkler_contact(normal, 0.04, kn)
    brush.update(normal, np.array([3.0, 0.0]))
    assert brush.normal_n.max() / cell == pytest.approx(peak, rel=0.01)
    reach = np.linalg.norm(brush.positions_m[brush.normal_n > 0], axis=1).max()
    assert reach == pytest.approx(radius, abs=0.02 / 80)
    assert brush.shift[0] == pytest.approx(winkler_shift(0.6, 0.5, peak, ks), rel=0.01)


def test_pressure_follows_the_centre_of_the_load() -> None:
    brush = patch(16)
    brush.update(5.0, np.zeros(2), centre_m=(0.002, -0.001))
    assert brush.normal_n.sum() == pytest.approx(5.0)
    assert brush.centre_m == pytest.approx([0.002, -0.001], abs=1e-9)
    with pytest.raises(ValueError, match="no pressure"):
        patch(16).update(5.0, np.zeros(2), centre_m=(0.02, 0.0))


def test_a_pure_twist_slides_at_the_analytical_moment() -> None:
    """A parabolic patch carries at most 8/15 mu N a about its normal."""
    brush = patch(40)
    radius, _ = winkler_contact(10.0, 0.04, 1.6e8)
    limit = 8 / 15 * 0.5 * 10.0 * radius
    assert brush.update(10.0, np.zeros(2), torsion_n_m=0.97 * limit)
    brush.reset()
    assert not brush.update(10.0, np.zeros(2), torsion_n_m=1.03 * limit)


def test_unloading_leaves_the_history_of_slip() -> None:
    """Continuum result: after q and back, the patch slides back at half the load drop."""
    brush = patch(40)
    for load in (0.0, 4.0, 0.0):
        assert brush.update(10.0, np.array([load, 0.0]))
    _, peak = winkler_contact(10.0, 0.04, 1.6e8)
    full = winkler_shift(1.0, 0.5, peak, 1.6e8)
    # Loading shifts by s(q); unloading by 2 s(q / 2).
    expected = full * (winkler_slip_fraction(0.8) - 2 * winkler_slip_fraction(0.4))
    assert brush.shift[0] == pytest.approx(expected, rel=0.05)
    assert brush.shear_n.sum(axis=0) == pytest.approx([0.0, 0.0], abs=1e-8)
    assert np.abs(brush.shear_n).max() > 0
    assert np.linalg.norm(brush.slip_m, axis=1).max() > 1e-5


def test_the_order_of_small_steps_does_not_matter_while_loading() -> None:
    coarse, fine = patch(16), patch(16)
    coarse.update(10.0, np.array([3.5, 0.0]))
    for load in np.linspace(0.1, 3.5, 40):
        fine.update(10.0, np.array([load, 0.0]))
    assert fine.shift == pytest.approx(coarse.shift, abs=1e-12)
    assert fine.slip_fraction == coarse.slip_fraction


@pytest.mark.physics
def test_the_present_pad_does_not_move_before_gross_slip() -> None:
    curve = ramp(flat_pad())
    assert curve.shift_m[curve.load < 0.99].max() < 1e-9
    assert curve.sliding[curve.load > 1.001].min() == 1.0
    assert curve.shift_m[-1] > 1e-3


@pytest.mark.physics
def test_taxels_slip_from_the_edge_and_do_not_creep() -> None:
    model = taxel_array()
    curve = ramp(model)
    for load in (0.5, 0.75):
        assert curve.at(load) == pytest.approx(winkler_slip_fraction(load), abs=0.1)
    assert abs(creep_rate(model)) < 1e-6


@pytest.mark.physics
def test_rigid_elements_report_sliding_without_any_motion() -> None:
    """Which rigid contacts sit at the limit is the solver's choice, not partial slip."""
    curve = ramp(rigid_elements())
    assert curve.at(0.5) > 0.3
    assert curve.shift_m[curve.load < 0.95].max() < 1e-9


@pytest.mark.physics
def test_the_pads_hold_a_constant_load_without_creep() -> None:
    for build in (flat_pad, rigid_elements):
        assert abs(creep_rate(build())) < 1e-9
