# Architecture

```
configs/*.toml ─► ExperimentConfig ─► GripperBench (GraspEnvironment)
                                         │            │
                              observe()  │            │ ground_truth()
                                         ▼            ▼
   sequence ─► GripRequest ─► GripController       TraceRecorder ─► metrics ─► studies
                                  │ effort            ▲
                                  └──► step() ────────┘
```

| Package | Responsibility | May import MuJoCo |
| --- | --- | --- |
| `config` | Validated, immutable configuration and its digest | no |
| `interfaces` | `Observation`, `GripRequest`, `GripController` | no |
| `simulation` | Model building, contact extraction, disturbances | yes |
| `sensors` | Simulator signals to observations | yes |
| `controllers` | C0 and C1 | **no** (tested) |
| `environments` | `GraspEnvironment` and the bench | yes |
| `experiments` | Sequence, episode, trace, metrics, splits, statistics | no |
| `analysis` | Analytical friction model | no |
| `studies` | Phase 01 studies and figures | no |

`experiments/provenance.py` imports MuJoCo only to record its version, and
`visualisation.py` uses its viewer and renderer.

## Boundary between observation and truth

`Observation` holds gripper opening, closing speed and one tared three-axis force per
fingertip. A physical gripper with fingertip load cells could supply all of them.
Contacts, object pose, friction and slip live in `GroundTruth`.

Two tests guard this. One parses the controllers' imports. The other pins the fields
of `Observation`, so that adding one is a deliberate decision. The load cell reads a
MuJoCo force sensor at the pad-finger weld, not the contact list, which makes the
comparison between the two a real check.

## Timing

One physics step is 1 ms and one control period 2 ms. After `mj_step`, MuJoCo's
contacts, forces and derived positions describe the state *before* integration. The
trace stores them in the row of that step. A controller therefore sees signals that
are one physics step old.

## Shared environment interface

Phases 02, 06 and 07 add environments that implement `GraspEnvironment`.
`EnvironmentCommand` carries grip effort and a lift height, which is all the bench
needs. Arm-based stations will need a Cartesian target; Phase 02 should extend the
command when the first such caller exists. Controllers, metrics and recording depend
only on the interface and do not change.

## Decisions

| Decision | Reason |
| --- | --- |
| Pads are bodies welded to the fingers | A force sensor at the weld gives a load-cell signal independent of the contact list |
| One effort drives both fingers through a tendon, with an equality constraint | Industrial parallel jaws are mechanically coupled; independent fingers cannot centre an object |
| Drive gain error and dry friction are modelled | With a perfect drive, C0 and C1 would be the same controller |
| Object friction has contact priority | MuJoCo otherwise takes the larger of two coefficients, and the configured value would not be the effective one |
| Euler integration | Implicit integrators apply servo damping after contact forces are solved; the object then lags the gripper by 0.3 mm at 0.3 m/s without slipping |
| Progressive soft pad | A stiff pad chatters while the object slides; see [physics assumptions](physics_assumptions.md) |
| Explicit centre of mass on every body | An unset `MjSpec` inertial position is filled with the body position, which put the object's mass 45 mm above its geometry. The Newton-Euler test caught it |
| TOML and dataclasses | The standard library is enough; no configuration framework |
| Code written afresh | The earlier repositories are tied to one gripper or one workcell. Their practices were reused: provenance, splits, frozen rules, controller isolation |
| No C++ yet | Nothing in Phase 01 needs it. It arrives with the `ros2_control` plugins |
