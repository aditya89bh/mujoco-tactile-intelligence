"""Anticipatory controllers: their physics, and what they may and may not know."""

from __future__ import annotations

import dataclasses
import math
from typing import Any

import numpy as np
import pytest

from tactile_intelligence.config import DisturbanceConfig, FingertipConfig, TactileConfig
from tactile_intelligence.controllers.adaptive import LoadLaw
from tactile_intelligence.controllers.anticipation import (
    AnticipatingController,
    AnticipationLaw,
    ObjectEstimate,
    planned_wrench,
)
from tactile_intelligence.experiments.adaptive_batch import C1, C3_AGG, INNER, ORACLE
from tactile_intelligence.experiments.motion_episodes import (
    C4,
    C5,
    C6,
    CONTROLLERS,
    make,
    run_motion,
)
from tactile_intelligence.experiments.motion_plan import MotionPlan, Pulse, move
from tactile_intelligence.experiments.motion_scenarios import (
    FAMILY,
    LARGEST_ACCELERATION,
    LARGEST_RATE,
    LARGEST_TWIST,
    MOTION_SIZE,
    NEED_STEP_S,
    SEQUENCE,
    Kind,
    MotionScenario,
    MotionSet,
    motion_need,
    pad_wrench,
    sample_motion,
)
from tactile_intelligence.interfaces import (
    FingertipForce,
    FloatArray,
    GripMode,
    GripRequest,
    MotionPreview,
    Observation,
    TactileFrame,
    TactileSource,
)
from tactile_intelligence.simulation.moving import WRIST_M
from tactile_intelligence.simulation.objects import principal_inertia
from tactile_intelligence.simulation.taxels import taxel_grid

LAW, PLAN = LoadLaw(6.0, 3.0), AnticipationLaw()
TARGET = 1.0


def first_of(kind: Kind, which: MotionSet = MotionSet.PILOT) -> MotionScenario:
    found = (sample_motion(which, i) for i in range(MOTION_SIZE[which]))
    return next(s for s in found if s.kind is kind)


# --- planned motion ---------------------------------------------------------------------------


def test_position_velocity_and_acceleration_of_a_plan_agree() -> None:
    plan = MotionPlan(SEQUENCE, move("turn", 0.7, 2.0, 15.0, 8.0, 0.1), WRIST_M)
    assert np.diff(plan.position, axis=0) / 1e-3 == pytest.approx(
        (plan.velocity[1:] + plan.velocity[:-1]) / 2, abs=1e-9
    )
    assert np.abs(plan.velocity[-1]).max() < 1e-5
    assert plan.position[-1, 1] == pytest.approx(SEQUENCE.lift_height_m, rel=1e-4)
    # The pads' acceleration in the preview is that of their path.
    path = plan.pads
    second = (path[2:] - 2 * path[1:-1] + path[:-2]) / 1e-6
    shown = np.array([plan.preview(i * 1e-3).rows[0, :2] for i in range(1, 2000)])
    # Ramps of the sampled plan differ from their second difference by up to one sample.
    assert np.abs(second[:1999] - shown).max() < 0.25


@pytest.mark.parametrize("pulse", [(0.0, 0.01), (-0.1, 0.1)])
def test_impossible_pulses_are_rejected(pulse: tuple[float, float]) -> None:
    with pytest.raises(ValueError):
        Pulse("side", pulse[0], pulse[1], 1.0)


def test_a_plan_must_end_at_rest_and_in_time() -> None:
    with pytest.raises(ValueError, match="at rest"):
        MotionPlan(SEQUENCE, (Pulse("side", 0.7, 0.1, 5.0),), WRIST_M)
    with pytest.raises(ValueError, match="within"):
        MotionPlan(SEQUENCE, move("side", 1.9, 1.0, 5.0, 5.0, 0.1), WRIST_M)


# --- scenarios --------------------------------------------------------------------------------


@pytest.mark.parametrize("which", list(MotionSet))
def test_scenarios_keep_the_limits_of_the_protocol(which: MotionSet) -> None:
    for index in range(MOTION_SIZE[which]):
        scenario = sample_motion(which, index)
        plan = scenario.plan
        late = plan.time_s >= SEQUENCE.lift_s
        assert np.abs(plan.acceleration[late, :2]).max() <= LARGEST_ACCELERATION + 0.01
        assert np.abs(plan.acceleration[:, 2]).max() <= LARGEST_TWIST + 0.01
        assert np.abs(plan.velocity[:, 2]).max() <= LARGEST_RATE + 0.01
        assert all(p.start_s >= SEQUENCE.lift_s + 0.2 - 1e-9 for p in scenario.pulses)
        outside = scenario.config.disturbances
        assert all(d.start_s >= 0.2 for d in outside)
        assert bool(outside) == (scenario.family in ("unpredictable", "mixed"))
        assert bool(scenario.pulses) == (scenario.family in ("predictable", "mixed"))
        assert motion_need(scenario.config, plan)[1].max() <= 30.0


def test_every_kind_occurs_and_sets_are_independent() -> None:
    drawn = {w: [sample_motion(w, i) for i in range(54)] for w in MotionSet}
    for scenarios in drawn.values():
        assert {s.kind for s in scenarios} == set(FAMILY)
    masses = [s.config.object.mass_kg for v in drawn.values() for s in v]
    assert len(set(masses)) == len(masses)
    assert sample_motion(MotionSet.TUNE, 7) == drawn[MotionSet.TUNE][7]
    with pytest.raises(ValueError, match="scenarios"):
        sample_motion(MotionSet.PILOT, 54)


# --- the load model ---------------------------------------------------------------------------


@pytest.mark.parametrize("kind", [Kind.UP, Kind.BRAKE, Kind.TWIST, Kind.TILT, Kind.COMBINED])
def test_the_controllers_equations_agree_with_the_scenarios(kind: Kind) -> None:
    """Two derivations: closed form here, path of the centre of mass differentiated there."""
    scenario = first_of(kind)
    obj, plan = scenario.config.object, scenario.plan
    time, truth = pad_wrench(scenario.config, plan)
    rows = np.array([plan.preview(t).rows[0] for t in time.tolist()])
    k = math.sqrt(principal_inertia(obj)[0] / obj.mass_kg)
    y, z, moment = (
        v[0]
        for v in planned_wrench(
            rows,
            np.array([obj.mass_kg]),
            np.array([obj.centre_of_mass_shift_m[1]]),
            np.array([obj.centre_of_mass_shift_m[2]]),
            k,
        )
    )
    sine, cosine = np.sin(rows[:, 2]), np.cos(rows[:, 2])
    world = np.column_stack([cosine * y - sine * z, sine * y + cosine * z])
    assert world[1:] == pytest.approx(truth[1:, :2], abs=0.15)
    assert moment[1:] == pytest.approx(truth[1:, 2], abs=2e-3)


def frames_for(normal: float, y: float, z: float, moment: float) -> tuple[TactileFrame, ...]:
    """Two pads that together exert a force and a moment, given in gripper axes."""
    at = taxel_grid(8, (0.01, 0.01))
    count, spread = len(at), float((at**2).sum())
    made = []
    for way in (1.0, -1.0):  # the right pad sees y and the moment reversed
        twist = way * moment / 2 / spread
        shear = np.column_stack(
            [way * y / 2 / count - twist * at[:, 1], z / 2 / count + twist * at[:, 0]]
        )
        made.append(
            TactileFrame(
                0.0, TactileSource.TAXEL_ARRAY, at, 1e-6,
                np.full(count, normal / count), shear, np.ones(count, dtype=np.bool_),
            )
        )  # fmt: skip
    return tuple(made)


def observed(normal: float, wrench: tuple[float, float, float]) -> Observation:
    left, right = frames_for(normal, *wrench)
    cell = FingertipForce(normal, (0.0, 0.0))
    return Observation(0.0, 0.05, 0.0, cell, cell, (left, right))


STILL = np.zeros((61, 5))


def controller(reactive: bool, law: AnticipationLaw = PLAN, **more: Any) -> AnticipatingController:
    return AnticipatingController(INNER, 80.0, TARGET, LAW, law, reactive=reactive, **more)


def carry(
    made: AnticipatingController, seen: Observation, rows: FloatArray, periods: int
) -> list[float]:
    request = GripRequest(GripMode.GRIP, 6.0, True, MotionPreview(0.01, rows))
    return [(made.update(seen, request), made.setpoint_n)[1] for _ in range(periods)]


def test_mass_and_offset_follow_from_the_sensed_load() -> None:
    made = controller(False)
    weight = 0.4 * 9.81
    carry(made, observed(8.0, (0.0, weight, 0.003 * weight)), STILL, 300)
    assert made.estimate.mass_kg == pytest.approx(0.4, rel=1e-3)
    assert made.estimate.offset_y_m == pytest.approx(0.003, rel=1e-3)
    assert made.estimate.offset_z_m == 0.0  # a level lift does not show it


def test_identification_ends_before_loads_from_outside_may_come() -> None:
    made = controller(False)
    carry(made, observed(8.0, (0.0, 3.0, 0.0)), STILL, 301)
    before = made.estimate
    settled = carry(made, observed(8.0, (0.0, 3.0, 0.0)), STILL, 800)[-1]
    after = carry(made, observed(8.0, (0.0, 9.0, 0.01)), STILL, 200)
    assert made.estimate == before
    assert after[-1] == pytest.approx(settled, rel=1e-3)  # C4 does not react


def step_ahead(seconds: float) -> FloatArray:
    """A preview of sudden 9 m/s^2 sideways in ``seconds``."""
    rows = np.zeros((61, 5))
    rows[round(seconds / 0.01) :, 0] = 9.0
    return rows


def test_the_grip_rises_just_early_enough() -> None:
    known = ObjectEstimate(0.5)
    wanted = 0.5 * 0.5 * math.hypot(9.81, 9.0) / 0.2
    made = controller(False, known=known)
    seen = observed(12.0, (0.0, 4.9, 0.0))
    resting = carry(made, seen, STILL, 1000)[-1]
    assert resting == pytest.approx(0.25 * 9.81 / 0.2, rel=0.01)
    # Needs (wanted - resting) / 200 s and the lead of 0.1 s. Not before that.
    ahead = PLAN.lead_s + (wanted - resting) / 200
    assert carry(made, seen, step_ahead(ahead + 0.03), 1)[-1] == pytest.approx(resting, rel=0.01)
    climbing = [
        carry(made, seen, step_ahead(max(ahead - k * 0.002, 0.0)), 1)[-1] for k in range(80)
    ]
    reached = next(k for k, v in enumerate(climbing) if v >= 0.999 * wanted)
    assert reached * 0.002 <= ahead - PLAN.lead_s + 0.011  # the preview has 10 ms steps
    assert max(np.diff(climbing)) <= 200 * 0.002 + 1e-9


def test_a_hybrid_wants_at_least_what_each_part_wants() -> None:
    light, heavy = observed(10.0, (0.0, 3.0, 0.0)), observed(10.0, (2.0, 8.0, 0.01))
    for rows in (STILL, step_ahead(0.05)):
        wishes = []
        for reactive in (False, True):
            made = controller(reactive)
            carry(made, light, STILL, 400)
            carry(made, heavy, rows, 100)
            wishes.append((made.wanted_n, made.planned_n))
        assert wishes[1][0] >= wishes[0][0] - 1e-9
        assert wishes[1][0] >= wishes[1][1]


def test_a_margin_never_lowers_the_planned_force() -> None:
    seen = observed(8.0, (0.0, 3.0, 0.004))
    wide = dataclasses.replace(
        PLAN, mass_margin=0.1, offset_margin_y_m=0.002, offset_margin_z_m=0.01, lead_margin_s=0.02
    )
    for ahead in (0.05, 0.1, 0.2):
        plain, robust = controller(False), controller(False, wide)
        for made in (plain, robust):
            carry(made, seen, STILL, 300)
            made.update(
                seen, GripRequest(GripMode.GRIP, 6.0, True, MotionPreview(0.01, step_ahead(ahead)))
            )
        assert robust.planned_n > plain.planned_n


@pytest.mark.parametrize("wrong", [{"lead_s": -0.1}, {"identify_s": 0.0}, {"mass_margin": -0.1}])
def test_senseless_laws_are_rejected(wrong: dict[str, float]) -> None:
    with pytest.raises(ValueError):
        AnticipationLaw(**wrong)


def test_a_plan_outlives_the_sensor() -> None:
    """Without tactile frames the grip is kept, and planned motion still raises it."""
    made = controller(True)
    seen = observed(8.0, (0.0, 4.0, 0.0))
    carry(made, seen, STILL, 400)
    held = made.setpoint_n
    blind = dataclasses.replace(seen, tactile=None)
    assert min(carry(made, blind, STILL, 20)) >= held - 1e-9
    assert carry(made, blind, step_ahead(0.0), 20)[-1] > held


# --- information boundary ---------------------------------------------------------------------


def test_a_preview_contains_commanded_motion_only() -> None:
    assert {f.name for f in dataclasses.fields(MotionPreview)} == {"step_s", "rows"}
    scenario = first_of(Kind.MIXED)
    config = scenario.config
    other = dataclasses.replace(
        config,
        object=dataclasses.replace(config.object, mass_kg=0.1, friction=0.9),
        disturbances=(),
    )
    changed = dataclasses.replace(scenario, config=other)
    for t in (0.0, 0.5, 1.2, 2.0):
        assert np.array_equal(scenario.plan.preview(t).rows, changed.plan.preview(t).rows)


def test_hidden_truth_reaches_the_oracle_only() -> None:
    """Same observations and plan, other true object and outside load: same efforts."""
    scenario = first_of(Kind.PULL)
    config = scenario.config
    changed = dataclasses.replace(
        scenario,
        config=dataclasses.replace(
            config,
            object=dataclasses.replace(
                config.object,
                mass_kg=0.11,
                friction=0.9,
                centre_of_mass_shift_m=(0.0, 0.001, 0.0),
            ),
            disturbances=(),
        ),
    )
    for name in CONTROLLERS:
        efforts = []
        for one in (scenario, changed):
            made = make(name, 8.0 if name == C1 else 1.0, one, LAW, PLAN)
            efforts.append(
                [
                    made.update(
                        observed(8.0, (0.0, 3.0, 0.0)),
                        GripRequest(GripMode.GRIP, 6.0, True, scenario.plan.preview(k * 0.002)),
                    )
                    for k in range(500)
                ]
            )
        assert (efforts[0] == efforts[1]) == (name != ORACLE), name


@pytest.mark.physics
def test_no_effort_changes_before_an_outside_load_can_be_felt() -> None:
    """The whole episode: with and without the pull, efforts are identical until it acts."""
    scenario = first_of(Kind.MIXED)
    config = dataclasses.replace(
        scenario.config,
        disturbances=(DisturbanceConfig(0.6, 0.2, (0.0, 0.0, -3.0)),),
    )
    pulled = dataclasses.replace(scenario, config=config)
    free = dataclasses.replace(scenario, config=dataclasses.replace(config, disturbances=()))
    found = [run_motion(s, make(C6, 1.0, s, LAW, PLAN)).series for s in (pulled, free)]
    acts = found[0]["time_s"] <= SEQUENCE.lift_s + 0.6
    assert np.array_equal(
        found[0]["effort_n"][acts], found[1]["effort_n"][acts[: len(found[1]["effort_n"])]]
    )
    assert not np.array_equal(found[0]["effort_n"], found[1]["effort_n"])


@pytest.mark.physics
def test_identification_is_exact_with_an_ideal_sensor() -> None:
    scenario = first_of(Kind.REST)
    ideal = dataclasses.replace(
        scenario,
        config=dataclasses.replace(
            scenario.config, tactile=TactileConfig(), fingertip=FingertipConfig()
        ),
    )
    made = make(C4, 1.0, ideal, LAW, PLAN)
    run_motion(ideal, made)
    obj = scenario.config.object
    assert isinstance(made, AnticipatingController)
    assert made.estimate.mass_kg == pytest.approx(obj.mass_kg, rel=0.01)
    assert made.estimate.offset_y_m == pytest.approx(obj.centre_of_mass_shift_m[1], abs=5e-4)


@pytest.mark.physics
def test_episodes_repeat_exactly_and_rise_before_the_motion() -> None:
    scenario = first_of(Kind.BRAKE)
    once, again = (run_motion(scenario, make(C4, 0.8, scenario, LAW, PLAN)) for _ in range(2))
    assert once.outcome == again.outcome
    assert np.array_equal(once.series["force_n"], again.series["force_n"])
    brake = scenario.pulses[1].start_s
    time, setpoint = once.series["time_s"], once.series["setpoint_n"]
    before = setpoint[np.searchsorted(time, brake)]
    assert before > setpoint[np.searchsorted(time, brake - 0.15)]
    late = run_motion(scenario, make(C3_AGG, 0.8, scenario, LAW, PLAN)).series["setpoint_n"]
    assert before > late[np.searchsorted(time, brake)]


def test_oracle_needs_are_on_the_common_time_grid() -> None:
    scenario = first_of(Kind.UP)
    time, needed = motion_need(scenario.config, scenario.plan)
    assert np.diff(time) == pytest.approx(NEED_STEP_S)
    assert len(time) == len(needed) == round((SEQUENCE.lift_s + SEQUENCE.hold_s) / NEED_STEP_S)
    with pytest.raises(ValueError, match="unknown"):
        make("C7", 1.0, scenario, LAW, PLAN)
    assert C5 in CONTROLLERS
