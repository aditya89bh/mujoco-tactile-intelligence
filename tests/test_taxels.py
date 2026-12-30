"""Compliant fingertip: construction, physics on the rig and in the gripper, separation."""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest
from helpers import config_for, grasp_and_lift

from tactile_intelligence.config import ExperimentConfig, FingertipConfig, SolverConfig
from tactile_intelligence.environments.bench import GripperBench
from tactile_intelligence.environments.fingertip_rig import FingertipRig, RigConfig
from tactile_intelligence.interfaces import TactileSource
from tactile_intelligence.simulation.taxels import (
    contact_impedance,
    spring_constants,
    surface_drop,
    taxel_grid,
    taxel_stiffness,
)
from tactile_intelligence.studies.rig_experiments import follow, matching_brush, path, ramp

HALF = (0.01, 0.01)
SMALL = FingertipConfig(taxels=6)


def test_grid_and_stiffness_sample_the_same_skin_at_any_resolution() -> None:
    for taxels in (4, 8, 16):
        grid = taxel_grid(taxels, HALF)
        assert grid.shape == (taxels**2, 2)
        assert grid.mean(axis=0) == pytest.approx([0, 0], abs=1e-15)
        normal, shear = taxel_stiffness(FingertipConfig(taxels=taxels), HALF)
        assert normal * taxels**2 == pytest.approx(1.6e8 * 4e-4)
        assert shear * taxels**2 == pytest.approx(1.6e8 * 4e-4)
    assert surface_drop(np.array([[0.003, 0.004]]), 0.04) == pytest.approx([0.0003125])


def test_spring_and_contact_in_series_have_the_stiffness_of_the_skin() -> None:
    fingertip = FingertipConfig()
    skin, _ = taxel_stiffness(fingertip, HALF)
    spring, _ = spring_constants(fingertip, HALF)
    contact = skin / fingertip.contact_share
    assert 1 / (1 / spring + 1 / contact) == pytest.approx(skin)


def test_configurations_that_cannot_be_represented_are_rejected() -> None:
    with pytest.raises(ValueError, match="contact impedance"):
        contact_impedance(FingertipConfig(added_shear_inertia_kg=50.0), HALF, 0.3)
    with pytest.raises(ValueError, match="contact_share"):
        FingertipConfig(contact_share=1.0)
    with pytest.raises(ValueError, match="elliptic"):
        ExperimentConfig(fingertip=FingertipConfig(), solver=SolverConfig(cone="pyramidal"))


def test_rigid_pads_keep_their_model_and_digest() -> None:
    config = config_for("cuboid")
    assert "fingertip" not in GripperBench(config).model.names.decode()
    assert GripperBench(config).model.nv == 9
    assert config.digest != dataclasses.replace(config, fingertip=SMALL).digest
    assert GripperBench(config).observe().tactile is None


@pytest.mark.physics
def test_rig_and_gripper_scale_the_contact_alike() -> None:
    """Rejected designs passed on a rig whose contacts were 160 times softer."""
    rig = FingertipRig(RigConfig(SMALL)).model
    bench = GripperBench(config_for("cuboid", fingertip=SMALL)).model
    for pad, model in (("pad", rig), ("left_pad", bench)):
        weight = model.body_invweight0[model.body(f"{pad}_taxel_0").id, 0]
        assert weight == pytest.approx(36 / 0.322, rel=0.05)


@pytest.mark.physics
def test_compression_matches_the_skin_stiffness() -> None:
    config = RigConfig(FingertipConfig())
    record = follow(config, lambda _: (10.0, 0.0), 0.4)
    brush = matching_brush(config)
    brush.update(10.0, np.zeros(2))
    truth = record.frames[-1]
    assert truth.normal_n == pytest.approx(brush.normal_n, abs=0.02)
    depth = brush.normal_n.max() / taxel_stiffness(config.fingertip, HALF)[0]
    centre = surface_drop(taxel_grid(8, HALF), 0.04).min()
    assert record.press_m[-1] == pytest.approx(depth + centre, rel=0.03)


@pytest.mark.physics
def test_partial_slip_grows_as_in_the_brush_model_and_ends_at_the_limit() -> None:
    config = RigConfig(FingertipConfig())
    load, record = ramp(config, 10.0)
    brush = matching_brush(config)
    expected = []
    for shear in record.column("shear_n"):
        brush.update(10.0, np.array([shear, 0.0]))
        expected.append(brush.slip_fraction)
    inside = (load > 0.05) & (load < 0.95)
    sliding = record.column("sliding")
    assert np.abs(sliding - expected)[inside].mean() < 0.02
    assert load[sliding > 0.999][0] == pytest.approx(1.0, abs=0.01)
    # No motion below the limit beyond the elastic shift, and free sliding above it.
    shift = record.column("shift_m")
    assert shift[load < 0.98].max() < 1e-3 < shift[-1]
    # Sliding does not raise the normal force.
    assert record.contact_n[-1][0] == pytest.approx(10.0, rel=0.01)


@pytest.mark.physics
def test_unloading_returns_along_the_hysteresis_loop_of_the_brush() -> None:
    config = RigConfig(FingertipConfig())
    limit = 5.0
    loads = path([(0, 0), (0.4, 0.8 * limit), (0.6, 0.8 * limit), (1.0, 0), (1.2, 0)], 10.0)
    record = follow(config, loads, 1.5)
    brush = matching_brush(config)
    for load in (0.0, 0.8 * limit, 0.0):
        brush.update(10.0, np.array([load, 0.0]))
    assert record.shift_m[-1] == pytest.approx(brush.shift[0], rel=0.15)
    assert abs(record.shift_m[-1]) > 2e-5


@pytest.mark.physics
def test_a_held_object_is_balanced_still_and_read_correctly() -> None:
    config = config_for("cuboid", fingertip=SMALL, object={"mass_kg": 0.3})
    states = list(grasp_and_lift(config, 8.0, steps=1500))
    bench, truth = states[-1]
    assert truth.patches is not None
    vertical = sum(float(p.shear_n[:, 1].sum()) for p in truth.patches)
    assert vertical == pytest.approx(0.3 * 9.81, rel=0.01)
    observation = bench.observe()
    assert observation.tactile is not None
    cells = (observation.left, observation.right)
    for frame, cell, patch in zip(observation.tactile, cells, truth.patches, strict=True):
        assert frame.source is TactileSource.TAXEL_ARRAY
        assert frame.total.normal_n == pytest.approx(patch.normal_n.sum(), rel=0.01)
        assert frame.total.normal_n == pytest.approx(cell.normal_n, rel=0.01)
        assert frame.total.shear_n == pytest.approx(patch.shear_n.sum(axis=0), abs=0.02)
    earlier = states[-300][1].object_in_gripper_m
    assert np.linalg.norm(truth.object_in_gripper_m - earlier) < 3e-6


@pytest.mark.physics
def test_the_object_falls_when_the_grip_is_too_weak() -> None:
    config = config_for("cuboid", fingertip=SMALL, object={"mass_kg": 0.3})
    *_, (_, truth) = grasp_and_lift(config, 2.0, steps=1500)
    assert truth.object_in_gripper_m[2] < -0.02


def test_tactile_frames_carry_no_privileged_state() -> None:
    frame = GripperBench(config_for("cuboid", fingertip=SMALL)).observe().tactile
    assert frame is not None
    names = {f.name for f in dataclasses.fields(frame[0])}
    assert not names & {"slip_m", "slip_velocity_m_s", "friction_limit_n", "sliding"}


def test_simulation_is_deterministic() -> None:
    results = []
    for _ in range(2):
        rig = FingertipRig(RigConfig(SMALL))
        for _ in range(120):
            rig.step(5.0, (1.0, 0.5))
        results.append(np.array(rig.data.qpos))
    assert (results[0] == results[1]).all()


@pytest.mark.parametrize("coupling", [0.0, 0.5])
def test_contacts_never_pull(coupling: float) -> None:
    config = RigConfig(FingertipConfig(coupling=coupling))
    rig = FingertipRig(config)
    smallest = 0.0
    for step in range(500):
        rig.step(10.0, (4.5 * max(0, step - 200) / 300, 0.0))
        smallest = min(smallest, float(rig.truth().normal_n.min()))
    assert smallest >= 0
    with pytest.raises(ValueError, match="coupling"):
        FingertipConfig(coupling=1.0)
