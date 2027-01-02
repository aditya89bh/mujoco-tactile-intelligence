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

On the arm, `ManipulationConfig` describes the task and `run_manipulation` takes the place
of the bench's fixed sequence:

```
configs/laboratory/*.toml ─► ManipulationConfig ─► plan_task ─► monitored execution ─► trace
                                                    (limits checked      │
                                                     before moving)      ├─ GripController (unchanged)
                                                                         └─ ComputedTorque (arm)
```

| Package | Responsibility | May import MuJoCo |
| --- | --- | --- |
| `config` | Validated, immutable configuration and its digest | no |
| `interfaces` | `Observation`, `GripRequest`, `GripController` | no |
| `simulation` | Model building, contact extraction, disturbances | yes |
| `sensors` | Simulator signals to observations; tactile fingertip and its error stages | yes |
| `controllers` | C0, C1, the adaptive and anticipatory laws above C1, and what the skin says about the load | **no**, nor any truth (tested) |
| `robot` | Panda model, kinematics, trajectories, joint control | yes |
| `environments` | `GraspEnvironment`: the bench and the Panda cell; the fingertip rig | yes |
| `experiments` | Sequence, episode, manipulation tasks, adaptive scenarios and episodes, trace, metrics, splits, statistics | no |
| `analysis` | Friction limits, brush contact patch, tactile estimates, slip labels, closed forms and a dynamic reference for turning objects | no |
| `detection` | Causal filters, slip features, detectors, alarm; event scoring | **no**, nor any truth (tested) |
| `studies` | Studies and figures | only `incipient_slip` and `rig_experiments` |
| `assets` | Vendored third-party models | no |

## Tactile path

```
taxel springs ──┐
load cell ──────┼─► TactileFingertip ─► SensorErrors ─► TactileFrame ─► Observation.tactile
load cell ► brush ┘      (one source)     (off = ideal)        │
                                                               └─► estimate_contact (pressure,
contacts ─► TaxelTruth ─► PatchTruth ─► GroundTruth.patches        area, centre: derived)
                              └─► SlipLabeller ─► label/ channels (never to a controller)
```

`TactileConfig.source` selects the source; consumers see the same `TactileFrame`. Its
`source` field says whether the numbers are a simulated measurement or a model's guess.

`experiments/provenance.py` imports MuJoCo only to record its version, and
`visualisation.py`, `laboratory_media.py` and `tactile_media.py` use its viewer and renderer.

## Boundary between observation and truth

`Observation` holds gripper opening, closing speed, one tared three-axis force per
fingertip and, if configured, one tactile frame per fingertip. A physical gripper with fingertip load cells could supply all of them.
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

`EnvironmentCommand` carries the grip effort plus whatever moves the gripper: a lift
height on the bench, joint references on the arm. Controllers, load cells, metrics and
recording are the same code for both. `GraspProbe` holds what they share.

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
| Torque control of the arm, not Menagerie's servos | The servos lag by a tenth of the speed; torque is also the Panda's own interface |
| Contact correction instead of stiffer contacts | Drift in the hand came from a missing term. A stiffer pad would have hidden it and brought back the chatter |
| Plan completely, then move | An impossible task fails before anything moves |
| Decoration lives in one module | Physics studies compile without it, and a test proves it has no effect |
| Taxels on springs, not a flexible body | Flex does not work with the noslip solver ([feasibility](incipient_slip_feasibility.md)) |
| Contact pairs for taxels | Only pairs can regularise friction differently from the normal direction |
| Slip labels from motion, readings from springs | A detector must not be scored against its own input |
| Adaptive laws only move the set-point of C1 | All controllers then share one loop, one delay and one set of limits, so differences come from the signal ([design](adaptive_controller_design.md)) |
| Planned motion reaches controllers as a `MotionPreview` made from the command | The boundary to outside loads and true object data can then be tested ([protocol](phase_05b_experimental_protocol.md)) |
| No C++ yet | Nothing so far needs it. It arrives with the `ros2_control` plugins |
