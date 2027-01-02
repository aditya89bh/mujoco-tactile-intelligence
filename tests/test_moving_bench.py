"""The gripper that really moves: its loads against rigid-body theory, and its nest."""

from __future__ import annotations

from functools import cache

import mujoco
import numpy as np
import pytest

from tactile_intelligence.config import (
    ExperimentConfig,
    FingertipConfig,
    ObjectConfig,
    ObjectShape,
)
from tactile_intelligence.environments.base import EnvironmentCommand
from tactile_intelligence.environments.moving_bench import MovingBench
from tactile_intelligence.experiments.motion_plan import MotionPlan, Pulse, move
from tactile_intelligence.experiments.motion_scenarios import SEQUENCE, pad_wrench
from tactile_intelligence.interfaces import FloatArray
from tactile_intelligence.simulation.contact_bias import (
    ContactBiasCorrection,
    TurningGripperBias,
)
from tactile_intelligence.simulation.moving import WRIST_M

pytestmark = pytest.mark.physics

LIFT_STEP = 650
MOVES: dict[str, tuple[Pulse, ...]] = {
    "side": move("side", 0.7, 1.0, 9.0, 9.0, 0.05),
    "lift": move("lift", 0.7, 0.7, 9.0, 9.0, 0.05),
    "turn": move("turn", 0.7, 2.5, 17.0, 17.0, 0.3),
    "still": (),
}


def configured(
    shape: ObjectShape = "cuboid", shift: tuple[float, float, float] = (0.0, 0.003, 0.008)
) -> ExperimentConfig:
    size = {"cuboid": (0.05, 0.05, 0.08), "cylinder": (0.05, 0.08), "sphere": (0.05,)}[shape]
    return ExperimentConfig(
        object=ObjectConfig(shape, size, 0.3, 0.6, centre_of_mass_shift_m=shift),
        sequence=SEQUENCE,
        fingertip=FingertipConfig(),
    )


@cache
def carried(
    name: str, shape: ObjectShape = "cuboid", lever: float = 0.003, height: float = 0.008
) -> tuple[MotionPlan, FloatArray, FloatArray]:
    """Constant firm grip. Per ms since the lift: pad wrench, and object pose in the gripper."""
    config = configured(shape, (0.0, lever, height))
    bench, plan = MovingBench(config), MotionPlan(SEQUENCE, MOVES[name], WRIST_M)
    wrench, pose = [], []
    for step in range(LIFT_STEP + 2000):
        if step == 500:
            bench.release_nest()
        since = (step - LIFT_STEP) * 1e-3
        side, lift, turn = plan.command(since) if since >= 0 else (0.0, 0.0, 0.0)
        bench.step(EnvironmentCommand(25.0, lift, side_m=side, turn_rad=turn), np.zeros(6))
        if since < 0:
            continue
        truth = bench.ground_truth()
        assert truth.patches is not None
        total = np.zeros(2)
        centre = bench.data.xpos[bench.model.body("carriage").id]
        for patch in truth.patches:
            force = patch.pad_rotation @ np.array([0.0, *patch.shear_n.sum(axis=0)])
            total += force[1:]
        wrench.append(total)
        offset = truth.object_in_gripper_m
        pose.append((offset[1], offset[2], truth.object_rotation_in_gripper[2, 1], *centre[1:]))
    assert sum(w.number for w in bench.data.warning) == 0
    return plan, np.array(wrench), np.array(pose)


@pytest.mark.parametrize("name", ["side", "lift", "turn"])
def test_the_pads_supply_what_newton_says(name: str) -> None:
    """Measured force of the pads against the force that the scenarios compute."""
    plan, wrench, _ = carried(name)
    time, expected = pad_wrench(configured(), plan)
    # The servos trail their command by 10 ms.
    at = np.round(time * 1e3).astype(int) + 10
    late = (time > 0.6) & (at < len(wrench))
    found = np.array([wrench[i - 5 : i + 6].mean(axis=0) for i in at[late]])
    size = np.abs(expected[late, :2]).max()
    assert np.sqrt(((found - expected[late, :2]) ** 2).mean()) < 0.03 * size
    if name == "side":  # 0.3 kg at 9 m/s^2
        assert np.abs(expected[late, 0]).max() == pytest.approx(2.7, rel=0.02)


def test_motion_follows_the_command() -> None:
    plan, _, pose = carried("turn")
    late = np.arange(1700, 1990)
    # At rest again, the pads are where the plan says.
    assert pose[late, 3] == pytest.approx(plan.pads[late, 0], abs=5e-4)
    assert pose[late, 4] - pose[0, 4] == pytest.approx(plan.pads[late, 1], abs=5e-4)


@pytest.mark.parametrize("name", ["side", "lift", "turn"])
def test_a_firm_grasp_does_not_creep_in_motion(name: str) -> None:
    """After the motion the object is back in its place, as it is without the motion."""
    _, _, moved = carried(name, lever=0.0, height=0.0)
    _, _, still = carried("still", lever=0.0, height=0.0)
    shift = moved[-1, :2] - moved[600, :2]
    if name == "turn":  # gravity now points another way: compare lengths of the sag
        assert np.linalg.norm(shift) < 1e-4
    else:
        reference = still[-1, :2] - still[600, :2]
        assert np.linalg.norm(shift - reference) < 2e-5


def test_closed_form_correction_equals_the_general_one() -> None:
    config = configured("cylinder")
    bench = MovingBench(config)
    plan = MotionPlan(SEQUENCE, (*MOVES["turn"], *MOVES["side"]), WRIST_M)
    model, data = bench.model, bench.data
    ids = {n: int(model.joint(n).id) for n in ("side", "lift", "turn")}
    fast = TurningGripperBias(
        model,
        int(model.body("object").id),
        int(model.body("carriage").id),
        [ids["side"], ids["lift"]],
        ids["turn"],
    )
    general = ContactBiasCorrection(model, {int(model.geom("object").id)})
    largest = 0.0
    for step in range(1550):
        if step == 500:
            bench.release_nest()
        if step > 1350 and step % 20 == 0:
            mujoco.mj_step1(model, data)
            before = np.array(data.efc_aref)
            general.apply(data)
            wanted = np.array(data.efc_aref)
            data.efc_aref[:] = before
            fast.apply(data)
            assert np.array(data.efc_aref) == pytest.approx(wanted, abs=1e-10)
            data.efc_aref[:] = before
            largest = max(largest, float(np.abs(wanted - before).max()))
        since = max(step - LIFT_STEP, 0) * 1e-3
        side, lift, turn = plan.command(since)
        bench.step(EnvironmentCommand(12.0, lift, side_m=side, turn_rad=turn), np.zeros(6))
    assert largest > 0.1  # the correction was not idle


def test_the_nest_holds_an_eccentric_ball_and_then_is_gone() -> None:
    """Phase 05 lost such balls: they rolled away before the fingers arrived."""
    bench = MovingBench(configured("sphere", (0.0, 0.004, 0.0)))
    start = np.array(bench.data.xpos[bench.model.body("object").id])
    for step in range(640):
        if step == 500:
            moved = np.array(bench.data.xpos[bench.model.body("object").id]) - start
            assert np.linalg.norm(moved) < 5e-4
            assert bench.nested
            bench.release_nest()
        bench.step(EnvironmentCommand(10.0, 0.0), np.zeros(6))
    assert not bench.nested
    welds = bench.data.efc_type[: bench.data.nefc] == mujoco.mjtConstraint.mjCNSTR_EQUALITY
    # Only the coupling of the two fingers is left.
    nest = int(bench.model.equality("nest").id)
    assert not (welds & (bench.data.efc_id[: bench.data.nefc] == nest)).any()


def test_without_its_nest_an_open_gripper_drops_the_object() -> None:
    """A released nest carries nothing: lifting an unheld object leaves it on the support."""
    bench = MovingBench(configured())
    bench.release_nest()
    height = float(bench.data.xpos[bench.model.body("object").id][2])
    for step in range(400):
        bench.step(EnvironmentCommand(-5.0, min(step * 2e-4, 0.05)), np.zeros(6))
    assert bench.data.xpos[bench.model.body("object").id][2] == pytest.approx(height, abs=1e-3)
