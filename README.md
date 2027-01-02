# mujoco-tactile-intelligence

Can tactile and force feedback let a robot detect slip, regulate its grip and hold
objects without dropping or over-squeezing them? This repository studies that question
in [MuJoCo](https://mujoco.org), with strong conventional baselines and negative
results included.

> **Status: Phase 05B of 12, simulation only.** There is a validated gripper bench, a
> Franka Panda in an industrial laboratory cell, two baseline controllers, a compliant
> tactile fingertip that is validated on the bench but not on the arm, slip detectors, none
> of which met its target, and adaptive and anticipatory grip controllers compared on the
> bench. Two further stations and ROS 2 are planned, not implemented. Nothing here has been
> compared with hardware.

![Panda in the tactile laboratory](docs/media/laboratory_overview.png)

Videos: [pick and place](docs/media/pick_and_place.mp4) ·
[push resisted](docs/media/disturbance_held.mp4) ·
[push, drop and recovery](docs/media/disturbance_drop.mp4) ·
[partial to gross slip](docs/media/tactile_gross_slip.mp4) ·
[slip detector](docs/media/slip_detected.mp4) ·
adaptive grip that [holds](docs/media/grip_adaptive_success.mp4) and
[fails](docs/media/grip_adaptive_failure.mp4) ·
gripping ahead of a planned stop [holds](docs/media/anticipation_success.mp4) and
[cannot foresee a pull](docs/media/anticipation_is_blind.mp4) ·
off-centre grasp on [rigid](docs/media/panda_offcentre_rigid.mp4) and
[compliant](docs/media/panda_offcentre_compliant.mp4) pads

## Findings so far

1. **The simulation reproduces Coulomb friction, on the bench and on the arm.** The
   smallest force that holds an object is 0.95-0.99 of the analytical requirement in the
   same 27 cases.
2. **A moving arm needs a correction that MuJoCo leaves out.** Its contacts ignore a
   velocity term of rotating joints. A firmly held object then creeps by up to 2 mm during
   transport, which looks like slip. With the term restored, 3 µm remain.
3. **Closed-loop force control regulates force much better but does not hold measurably
   more objects.** On the arm at 20 N, the fixed-effort baseline kept 227 and the force
   loop 225 of 240 scenarios. The setpoint decides, and neither baseline can adapt it.
4. **Contact settings can fake slip signals.** A stiff pad chatters while an object
   slides, and a pad of many rigid points reports sliding contacts under an object that
   does not move.
5. **An 8 x 8 taxel array on springs represents partial slip**: edge first, then inwards, gross
   slip at the friction limit. It passed 13 gates on the bench and failed one of eight checks on
   the arm (off-centre grips), so rigid pads stay the default there.
6. **Distributed sensing helps where friction is unknown, but not everywhere.** Ideal taxels
   separate partial from gross slip almost completely on a flat object. On a ball that needs a
   feature that removes the tilt of the curved contact.
7. **No slip detector met the target set in advance.** Taxels recognise slip better than total
   force (precision-recall AUC 0.39 against 0.25). Slow overloads can be seen coming, at the price
   of about 11 false alarms per minute. Sudden ones cannot.
8. **A soft fingertip lets an off-centre object turn before it slips.** That is why the arm check
   failed: compliance and the dynamics of lift-off, not a numerical artefact. Rigid pads hide it.
   Seven other fingertip designs were tested; none passes every gate.
9. **Slip warnings come too late for turning.** 122 of 140 lost objects had turned too far before
   gross slip or without it. A measured moment helps more than the taxel pattern.
10. **Adapting the grip to the measured load helps, but little.** At the same mean force it
    keeps 73.6 % of 270 objects, a fixed force 70.0 % (+3.6 points, 95 % interval 0.8 to 6.5).
    10 points were set in advance as the smallest gain that matters.
11. **The taxel pattern has not demonstrated a gain over its own totals, and squeezing on slip
    warnings is worse than the same squeezes at borrowed times.**
12. **Time is what is missing.** An oracle that knows the load 0.2 s ahead keeps 94.8 %. Told
    the same things 50 ms late, it loses most of its advantage (exploratory).
13. **Knowing its own planned motion does not let the robot keep more objects at the same force.**
    Feed-forward and fixed force both keep 72.9 % of 324 objects (difference 0.0 points, 95 %
    interval -2.1 to 2.1).
14. **With a safety margin, anticipation saves force:** 12.0 N instead of 14.0 N to keep 80 %
    (-14 %, interval 7 to 21 %). This is a secondary result that needs confirmation. It recovers
    about a tenth of the oracle's advantage, and nothing against pushes from outside.

![Success against grip force, with and without anticipation](docs/figures/motion_curves.png)

![Success against grip force](docs/figures/adaptive_curves.png)

![Partial slip: what the sensor reports and what the simulator knows](docs/figures/slip_progression.png)

![A detector warns before gross slip](docs/figures/slip_detected.png)

![Why an off-centre grasp needs more force](docs/figures/offcentre_causes.png)

Details: [Phase 05B report](docs/phase_05b_report.md),
[Phase 05 report](docs/phase_05_report.md),
[Phase 04B report](docs/phase_04b_report.md),
[Phase 04A report](docs/phase_04a_report.md),
[Phase 03 report](docs/phase_03_report.md),
[Phase 02 report](docs/phase_02_report.md),
[Phase 01 report](docs/phase_01_report.md).

## Quick start

Needs [uv](https://docs.astral.sh/uv/), which installs Python 3.12 and the locked
dependencies.

```bash
uv sync
```

```bash
uv run tactile-bench run configs/stable_grasp.toml
```

This prints the outcome and writes the trace and a manifest to `runs/`. To watch an
episode on Linux:

```bash
uv run tactile-bench view configs/disturbed_hold.toml
```

Run a task with the Panda, or save it as an annotated video (needs `ffmpeg`; headless
Linux also needs `MUJOCO_GL=egl` and Mesa):

```bash
uv run tactile-bench lab configs/laboratory/pick_and_place.toml
```

```bash
uv run tactile-bench lab configs/laboratory/pick_and_place.toml --video lab.mp4
```

Watch the pressure maps of a tactile fingertip live, or save them as a video with `--video`:

```bash
uv run tactile-bench tactile configs/tactile/gross_slip.toml --view
```

Add a slip detector and sensor errors to that video:

```bash
uv run tactile-bench tactile configs/tactile/gross_slip.toml --moderate-errors \
  --detector "D3 distribution" --video slip.mp4
```

macOS needs MuJoCo's own launcher for the viewer:

```bash
uv run mjpython -m tactile_intelligence view configs/disturbed_hold.toml
```

Run every check:

```bash
scripts/check.sh
```

## Documentation

| Document | Content |
| --- | --- |
| [Research plan](docs/research_plan.md) | Questions, hypotheses, controllers, 12-phase roadmap |
| [Architecture](docs/architecture.md) | Packages, boundaries, technical decisions |
| [Physics assumptions](docs/physics_assumptions.md) | Conventions, solver settings, known artefacts |
| [Experimental protocol](docs/experimental_protocol.md) | Outcomes, splits, statistics, reproduction |
| [Environment design](docs/environment_design.md) | The laboratory, proposed stations, asset licences |
| [ROS 2 plan](docs/ros2_integration_plan.md) | Proposed Jazzy integration |
| [Panda integration](docs/franka_integration.md) | Model, frames, control, failure handling, ROS 2 preparation |
| [Arm physics](docs/dynamic_physics_validation.md) | Validation under motion, the contact correction |
| [Baseline protocol](docs/baseline_evaluation_protocol.md) | Rules fixed before the C0/C1 benchmark |
| [Incipient slip](docs/incipient_slip_feasibility.md) | Which contact models could support it |
| [Tactile literature](docs/tactile_sensor_research.md) | Verified references, models, measured against assumed values |
| [Taxel fingertip](docs/taxel_array_design.md), [its validation](docs/tactile_physics_validation.md) | Design, rejected designs, sensitivity; gates and results |
| [Brush model](docs/contact_patch_model.md) | Reference for partial slip |
| [Calibration](docs/sensor_calibration.md), [sensor errors](docs/sensor_noise_model.md) | What the simulated sensor reports, and how it can go wrong |
| [Slip labels](docs/slip_ground_truth.md) | Definitions, independence, labelled episodes |
| [Tactile ROS 2 interface](docs/tactile_ros2_interface.md) | Proposed messages, not implemented |
| Slip detection: [literature](docs/slip_detection_research.md), [protocol](docs/detector_evaluation_protocol.md) | Verified references; rules fixed before any detector |
| [Detectors](docs/slip_detection_algorithms.md), [features](docs/tactile_feature_analysis.md), [filters](docs/signal_processing.md) | What was built, what helps, what failed |
| [Warning times](docs/detection_latency_analysis.md), [generalisation](docs/detector_generalisation.md) | Time left to react; other sensors, objects and skins |
| [Off-centre grasps](docs/offcentre_grasp_investigation.md), [theory of turning](docs/rotational_contact_physics.md) | Why the arm check failed; closed forms and a dynamic reference |
| [Fingertip designs](docs/fingertip_design_validation.md), [slip by turning](docs/rotational_slip_analysis.md) | Gates and eight designs; signals and detectors under rotation |
| Adaptive grip: [protocol](docs/phase_05_experimental_protocol.md), [controllers](docs/adaptive_controller_design.md), [stability](docs/adaptive_controller_stability.md) | Rules fixed before the comparison; laws and their mathematics; tests |
| Anticipatory grip: [protocol](docs/phase_05b_experimental_protocol.md) | Permitted information, equations, rules and amendments |
| Reports: [01](docs/phase_01_report.md), [02](docs/phase_02_report.md), [03](docs/phase_03_report.md), [04A](docs/phase_04a_report.md), [04B](docs/phase_04b_report.md), [05](docs/phase_05_report.md), [05B](docs/phase_05b_report.md) | Results, limitations, open questions |

## Licence

[MIT](LICENSE). The Franka Panda model is from MuJoCo Menagerie under Apache-2.0; see
[third-party assets](src/tactile_intelligence/assets/README.md).
