"""What happens when the robot believes something wrong? Exploratory, on the tuning scenarios.

Every case changes one thing at the frozen laws and settings. C1 is always there, because
some cases make the task itself harder or easier.
"""

from __future__ import annotations

import dataclasses
import itertools
from pathlib import Path

from tactile_intelligence.controllers.adaptive import CEILING_N
from tactile_intelligence.controllers.anticipation import ObjectEstimate
from tactile_intelligence.experiments.adaptive_batch import C1, C3_AGG
from tactile_intelligence.experiments.batch import parallel_map
from tactile_intelligence.experiments.motion_episodes import (
    C4,
    C5,
    C6,
    describe,
    make,
    run_motion,
)
from tactile_intelligence.experiments.motion_plan import MotionPlan
from tactile_intelligence.experiments.motion_scenarios import (
    MOTION_SIZE,
    MotionScenario,
    MotionSet,
    sample_motion,
)
from tactile_intelligence.simulation.moving import WRIST_M
from tactile_intelligence.studies.motion_benchmark import FROZEN, Rules, load_rules
from tactile_intelligence.studies.motion_latency import by_case, middle_settings
from tactile_intelligence.studies.output import Row, write_csv, write_summary

NAMES = (C1, C3_AGG, C4, C5, C6)
PLANNERS = (C4, C5, C6)


@dataclasses.dataclass(frozen=True)
class Case:
    name: str
    # What the robot is told of the object beforehand, relative to the truth; else identified.
    told: bool = False
    mass_factor: float = 1.0
    offset_y_m: float = 0.0
    offset_z_m: float = 0.0
    # The announced motion relative to the executed one.
    announced_size: float = 1.0
    announced_late_s: float = 0.0
    cancelled: bool = False  # announced, but not executed
    # The world.
    friction_factor: float = 1.0
    noise_factor: float = 1.0
    sensor_delay_s: float | None = None
    ceiling_n: float = CEILING_N
    controllers: tuple[str, ...] = NAMES


AS_IS = Case("as it is")
CASES = (
    AS_IS,
    Case("object data known exactly", told=True, controllers=PLANNERS),
    Case("told mass 30 % too low", told=True, mass_factor=0.7, controllers=PLANNERS),
    Case("told mass 30 % too high", told=True, mass_factor=1.3, controllers=PLANNERS),
    Case("told centre 5 mm off sideways", told=True, offset_y_m=0.005, controllers=PLANNERS),
    Case("told centre 10 mm off in height", told=True, offset_z_m=0.01, controllers=PLANNERS),
    Case("announced motion 40 % too weak", announced_size=0.6, controllers=PLANNERS),
    Case("announced motion 40 % too strong", announced_size=1.4, controllers=PLANNERS),
    Case("announced 100 ms too late", announced_late_s=0.1, controllers=PLANNERS),
    Case("announced 100 ms too early", announced_late_s=-0.1, controllers=PLANNERS),
    Case("motion not announced", announced_size=0.0, controllers=PLANNERS),
    Case("announced motion cancelled", cancelled=True),
    Case("friction 40 % lower", friction_factor=0.6),
    Case("sensor noise x 5", noise_factor=5.0),
    Case("sensor delay 30 ms", sensor_delay_s=0.03),
    Case("gripper saturates at 12 N", ceiling_n=12.0),
)


def _announced(made: MotionScenario, case: Case) -> MotionPlan:
    if case.announced_size == 0:
        return MotionPlan(made.config.sequence, (), WRIST_M)
    pulses = tuple(
        dataclasses.replace(
            p, size=p.size * case.announced_size, start_s=p.start_s + case.announced_late_s
        )
        for p in made.pulses
    )
    # A late announcement may run past the end of the episode; the plan is then simply longer.
    sequence = dataclasses.replace(
        made.config.sequence, hold_s=made.config.sequence.hold_s + max(case.announced_late_s, 0)
    )
    return MotionPlan(sequence, pulses, WRIST_M)


def _episode(task: tuple[Case, str, float, int, Rules]) -> Row:
    case, name, setting, index, rules = task
    made = sample_motion(MotionSet.TUNE, index)
    told = _announced(made, case)
    config = made.config
    assert config.tactile is not None
    errors = config.tactile.errors
    errors = dataclasses.replace(
        errors,
        noise_n=errors.noise_n * case.noise_factor,
        delay_s=errors.delay_s if case.sensor_delay_s is None else case.sensor_delay_s,
    )
    obj = config.object
    config = dataclasses.replace(
        config,
        object=dataclasses.replace(obj, friction=obj.friction * case.friction_factor),
        tactile=dataclasses.replace(config.tactile, errors=errors),
    )
    made = dataclasses.replace(made, config=config, pulses=() if case.cancelled else made.pulses)
    known = None
    if case.told:
        _, y, z = obj.centre_of_mass_shift_m
        known = ObjectEstimate(
            obj.mass_kg * case.mass_factor, y + case.offset_y_m, z + case.offset_z_m
        )
    controller = make(
        name, setting, made, rules.law, rules.anticipation, known, ceiling_n=case.ceiling_n
    )
    result = run_motion(made, controller, announced=told)
    return {"case": case.name} | describe(name, setting, index, made, result)


def run(output: Path, workers: int | None = None, frozen: Path = FROZEN) -> None:
    from tactile_intelligence.studies.figures import read

    rules = load_rules(frozen)
    settings = middle_settings(rules, read(frozen.parent / "tuning_settings.csv"))
    rows = parallel_map(
        _episode,
        [
            (case, name, settings[name], i, rules)
            for case, i in itertools.product(CASES, range(MOTION_SIZE[MotionSet.TUNE]))
            for name in case.controllers
        ],
        workers,
    )
    write_csv(output / "sensitivity.csv", by_case(rows, "case", AS_IS.name))
    write_summary(
        output / "sensitivity_summary.json", {"settings": settings, "episodes": len(rows)}
    )
