"""Adaptive grip controllers: signals, laws, limits, faults and what they may see."""

from __future__ import annotations

import ast
import dataclasses
import math
from pathlib import Path

import numpy as np
import pytest

from tactile_intelligence.config import ControllerConfig
from tactile_intelligence.controllers.adaptive import (
    CEILING_N,
    LoadController,
    LoadLaw,
    ScheduledForceController,
    SetpointController,
    StepLaw,
    YokedController,
)
from tactile_intelligence.controllers.load import (
    AGGREGATE,
    DISTRIBUTED,
    LoadEstimator,
    aggregate_demand,
    pattern_demand,
)
from tactile_intelligence.detection.features import LOWEST_FRICTION, PATCH_RADIUS_AT_1N
from tactile_intelligence.experiments.adaptive_batch import (
    C2_AGG,
    C2_DIST,
    CONTROLLERS,
    INNER,
    Laws,
    build,
)
from tactile_intelligence.experiments.adaptive_episodes import ripple, run_adaptive
from tactile_intelligence.experiments.adaptive_scenarios import AdaptiveSet, sample_adaptive
from tactile_intelligence.interfaces import (
    FingertipForce,
    FloatArray,
    GripMode,
    GripRequest,
    Observation,
    TactileFrame,
    TactileSource,
)
from tactile_intelligence.simulation.taxels import taxel_grid
from tactile_intelligence.studies.adaptive_validation import case, frozen_detectors

PLACES = taxel_grid(8, (0.01, 0.01))
CARRY = GripRequest(GripMode.GRIP, 10.0, carrying=True)
GRASP = GripRequest(GripMode.GRIP, 10.0)


def patch(grip_n: float) -> FloatArray:
    """Parabolic pressure on the patch this fingertip has at that force."""
    radius = PATCH_RADIUS_AT_1N * grip_n**0.25
    pressure = np.maximum(1 - (PLACES**2).sum(axis=1) / radius**2, 0.0)
    return np.asarray(grip_n * pressure / pressure.sum())


def frames(
    grip_n: float, shear_n: FloatArray, valid: bool = True
) -> tuple[TactileFrame, TactileFrame]:
    frame = TactileFrame(
        0.0,
        TactileSource.TAXEL_ARRAY,
        PLACES,
        6.25e-6,
        patch(grip_n),
        shear_n,
        np.full(len(PLACES), valid),
    )
    return frame, frame


def sliding(grip_n: float, friction: float, turning: bool) -> FloatArray:
    """Every taxel at its limit: all along z, or around the centre."""
    direction = np.tile([0.0, 1.0], (len(PLACES), 1))
    if turning:
        direction = np.column_stack([-PLACES[:, 1], PLACES[:, 0]])
        direction /= np.linalg.norm(direction, axis=1)[:, None]
    return np.asarray(friction * patch(grip_n)[:, None] * direction)


def seen(grip_n: float, tactile: tuple[TactileFrame, TactileFrame] | None) -> Observation:
    force = FingertipForce(grip_n, (0.0, 0.0))
    return Observation(0.0, 0.05, 0.0, force, force, tactile)


@pytest.mark.parametrize("turning", [False, True])
@pytest.mark.parametrize("grip", [5.0, 20.0])
def test_both_signals_read_the_whole_friction_at_gross_slip(grip: float, turning: bool) -> None:
    values = np.column_stack([patch(grip), sliding(grip, 0.5, turning)])[None]
    from_totals = aggregate_demand(values, PLACES)[0]
    from_pattern, edge = pattern_demand(values, PLACES, np.zeros(1))
    # The elliptic surface assumes a round patch; the grid samples it with 2.5 mm squares.
    assert from_totals == pytest.approx(0.5 * grip, rel=0.12)
    assert from_pattern[0] == pytest.approx(0.5 * grip, rel=0.02)
    assert edge[0] == pytest.approx(0.5, rel=0.02)


def test_only_the_pattern_learns_the_friction() -> None:
    readings = {}
    for choice in (AGGREGATE, DISTRIBUTED):
        estimator = LoadEstimator(choice)
        for _ in range(60):
            estimator.observe(frames(10.0, np.zeros((64, 2))))
        for _ in range(60):
            load = estimator.update(frames(10.0, sliding(10.0, 0.6, False)))
        assert load is not None
        readings[choice] = load
    assert readings[AGGREGATE].friction == LOWEST_FRICTION
    assert readings[AGGREGATE].utilisation == pytest.approx(3.0, rel=0.02)
    assert readings[DISTRIBUTED].friction == pytest.approx(0.6, rel=0.02)
    assert readings[DISTRIBUTED].utilisation == pytest.approx(1.0, rel=0.02)


def test_the_demand_of_a_held_load_does_not_depend_on_the_grip() -> None:
    needs = []
    for grip in (8.0, 20.0):
        estimator = LoadEstimator(AGGREGATE)
        shear = np.outer(patch(grip) / grip, [0.0, 1.5])
        load = estimator.update(frames(grip, shear))
        assert load is not None
        needs.append(load.needed_n)
    assert needs[0] == pytest.approx(needs[1], rel=1e-6)
    assert needs[0] == pytest.approx(1.5 / LOWEST_FRICTION, rel=1e-6)


def controller(target: float = 1.0, law: LoadLaw | None = None) -> LoadController:
    return LoadController(INNER, 60.0, target, law or LoadLaw(5.0, 5.0), AGGREGATE)


def carry(made: SetpointController, observation: Observation, periods: int) -> list[float]:
    values = []
    for _ in range(periods):
        effort = made.update(observation, CARRY)
        assert 0 <= effort <= 60
        values.append(made.setpoint_n)
    return values


def test_the_law_scales_the_need_with_its_target() -> None:
    held = seen(20.0, frames(20.0, np.outer(patch(20.0) / 20.0, [0.0, 2.0])))
    # Shear of 2 N over an assumed friction of 0.2.
    assert carry(controller(1.0), held, 200)[-1] == pytest.approx(10.0, rel=0.01)
    assert carry(controller(0.5), held, 200)[-1] == pytest.approx(20.0, rel=0.01)


def test_setpoint_respects_rate_ceiling_and_floor() -> None:
    made = controller(0.1, LoadLaw(8.0, 3.0, release_s=0.1))
    heavy = seen(20.0, frames(20.0, np.outer(patch(20.0) / 20.0, [0.0, 6.0])))
    rising = carry(made, heavy, 400)
    limit = INNER.force_rate_n_s * INNER.period_s
    assert max(np.diff(rising)) <= limit + 1e-9
    assert rising[-1] == CEILING_N
    # No wind-up: the release begins as soon as the smoothed load is gone.
    calm = seen(20.0, frames(20.0, np.zeros((64, 2))))
    falling = carry(made, calm, 1000)
    assert falling[60] < CEILING_N - 5
    assert falling[-1] == pytest.approx(3.0, abs=0.05)
    assert min(np.diff(falling)) >= -limit - 1e-9


@pytest.mark.parametrize("fault", ["missing", "invalid", "nan"])
def test_a_blind_controller_never_lets_go(fault: str) -> None:
    made = controller(0.5, LoadLaw(8.0, 3.0, release_s=0.1))
    held = seen(20.0, frames(20.0, np.outer(patch(20.0) / 20.0, [0.0, 2.0])))
    before = carry(made, held, 200)[-1]
    lost: dict[str, tuple[TactileFrame, TactileFrame] | None] = {
        "missing": None,
        "invalid": frames(20.0, np.zeros((64, 2)), valid=False),
        "nan": frames(20.0, np.full((64, 2), np.nan)),
    }
    blind = carry(made, seen(20.0, lost[fault]), 300)
    # Lost elements keep their last value for 20 ms; then the grip is kept and raised once.
    assert min(blind) >= before * (1 - 1e-6)
    assert blind[-1] == pytest.approx(min(1.5 * before, CEILING_N), rel=0.01)


def test_yoked_steps_come_at_their_time_whatever_is_felt() -> None:
    schedule = ((0.1, 2.0), (0.3, 3.0))
    made = YokedController(INNER, 60.0, 5.0, StepLaw(0.25, math.inf), schedule)
    values = carry(made, seen(5.0, None), 200)
    assert values[49] == 5.0
    assert values[60] == pytest.approx(7.0)
    assert values[-1] == pytest.approx(10.0)
    np.testing.assert_allclose(made.steps, schedule)
    made.reset()
    assert made.steps == []
    assert carry(made, seen(5.0, None), 60)[-1] == pytest.approx(7.0)


def test_steps_fade_with_their_time_constant() -> None:
    made = YokedController(INNER, 60.0, 5.0, StepLaw(0.25, 0.1), ((0.0, 2.0),))
    values = carry(made, seen(5.0, None), 151)
    assert values[60] == pytest.approx(5 + 2 * math.exp(-1.2), rel=0.01)


def test_a_constant_schedule_is_c1_exactly() -> None:
    from tactile_intelligence.controllers import ForceController

    plain = ForceController(ControllerConfig(kind="c1_force"), 60.0)
    scheduled = ScheduledForceController(INNER, 60.0, 10.0, lambda _: 10.0)
    for step in range(400):
        observation = seen(min(0.05 * step, 9.0), None)
        request = GRASP if step < 300 else CARRY
        assert scheduled.update(observation, request) == plain.update(observation, request)


@pytest.mark.parametrize(
    "wrong",
    [
        lambda: LoadLaw(3.0, 5.0),
        lambda: LoadLaw(release_s=0.0),
        lambda: StepLaw(share=0.0),
        lambda: controller(0.0),
        lambda: ScheduledForceController(INNER, 60.0, 50.0, lambda _: 50.0),
    ],
)
def test_senseless_settings_are_rejected(wrong: object) -> None:
    with pytest.raises(ValueError):
        wrong()  # type: ignore[operator]


def test_controllers_import_no_truth() -> None:
    package = Path(__file__).parents[1] / "src/tactile_intelligence/controllers"
    forbidden = ("mujoco", "simulation", "environments", "experiments", "studies", "analysis")
    for path in package.glob("*.py"):
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.ImportFrom):
                parts = (node.module or "").split(".")
                assert not set(parts) & set(forbidden), f"{path.name}: {node.module}"
            if isinstance(node, ast.Import):
                assert all(a.name.split(".")[0] != "mujoco" for a in node.names)


def test_every_controller_receives_the_same_kind_of_observation() -> None:
    """Privileged values travel through ``build`` for the oracle only."""
    config = sample_adaptive(AdaptiveSet.PILOT, 1).config
    changed = dataclasses.replace(
        config,
        object=dataclasses.replace(config.object, mass_kg=0.1, friction=0.9),
        disturbances=(),
    )
    designs = frozen_detectors()
    calm = seen(9.0, frames(9.0, np.outer(patch(9.0) / 9.0, [0.0, 1.0])))
    for name in CONTROLLERS:
        made = [
            build(name, 1.0 if "C3" in name else 8.0, c, Laws(), designs)
            for c in (config, changed)
        ]
        for one in made:
            for _ in range(30):
                one.update(calm, GripRequest(GripMode.OPEN, 0.0))
            for _ in range(30):
                one.update(calm, GRASP)
        efforts = [[one.update(calm, CARRY) for _ in range(50)] for one in made]
        assert (efforts[0] == efforts[1]) == (name != "Oracle"), name


def test_ripple_measures_only_the_fast_part() -> None:
    time = 0.002 * np.arange(500)
    slow = 10 + time
    assert ripple(slow, 0.002) == pytest.approx(0.0, abs=1e-9)
    assert ripple(slow + 0.1 * np.sin(2 * np.pi * 100 * time), 0.002) == pytest.approx(
        0.1 / math.sqrt(2), rel=0.05
    )


@pytest.mark.physics
def test_continuous_control_holds_what_its_base_force_alone_drops() -> None:
    from tactile_intelligence.config import DisturbanceConfig

    growing = DisturbanceConfig(0.1, 1.1, (0.0, 0.0, -9.0), shape="ramp")
    config = case("cuboid", (growing,))
    fixed = run_adaptive(config, ScheduledForceController(INNER, 60.0, 8.0, lambda _: 8.0))
    made = LoadController(INNER, 60.0, 0.6, LoadLaw(8.0, 8.0), AGGREGATE)
    adaptive = run_adaptive(config, made)
    assert not fixed.outcome["kept_0.05"]
    assert adaptive.outcome["kept_0.05"]
    assert adaptive.series["setpoint_n"].max() <= CEILING_N
    assert adaptive.outcome["warnings"] == 0


@pytest.mark.physics
@pytest.mark.parametrize("name", [C2_DIST, C2_AGG])
def test_an_event_controller_replays_exactly_as_its_yoke(name: str) -> None:
    config = sample_adaptive(AdaptiveSet.PILOT, 4).config
    designs, laws = frozen_detectors(), Laws(step=StepLaw(0.25, 0.5))
    event = run_adaptive(config, build(name, 5.0, config, laws, designs))
    yoke = "Yoked to " + name
    replay = run_adaptive(config, build(yoke, 5.0, config, laws, designs, event.steps))
    np.testing.assert_allclose(replay.series["force_n"], event.series["force_n"], atol=1e-9)


def test_the_separate_cell_changes_totals_as_its_errors_say() -> None:
    from tactile_intelligence.sensors.wrench import WrenchCell, WrenchErrors

    turning = sliding(10.0, 0.5, True)
    ideal = seen(10.0, frames(10.0, turning))
    exact = WrenchCell(WrenchErrors(0, 0, 0, 0, 0, 0), 1)(ideal).tactile
    assert exact is not None
    np.testing.assert_allclose(exact[0].shear_n, turning, atol=1e-15)

    def moment(frame: TactileFrame) -> float:
        y, z = frame.positions_m.T
        return float((y * frame.shear_n[:, 1] - z * frame.shear_n[:, 0]).sum())

    noisy = WrenchCell(WrenchErrors(0, 0, 0, 0.05, 0, 2e-4), 1)
    totals = [f for _ in range(2000) if (f := noisy(ideal).tactile) is not None]
    normal = np.array([t[0].total.normal_n for t in totals])
    moments = np.array([moment(t[0]) for t in totals])
    assert normal.std() == pytest.approx(0.05, rel=0.1)
    assert moments.mean() == pytest.approx(moment(ideal.tactile[0]), abs=2e-5)  # type: ignore[index]
    assert moments.std() == pytest.approx(2e-4, rel=0.1)
