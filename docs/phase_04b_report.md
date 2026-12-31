# Phase 04B report

Off-centre grasps and rotational contact. Completed 2026-12-31. Simulation only.

## 1. Summary

- **The off-centre grasp failed because soft skin turns before it slips, and because lift-off is dynamic.** The old prediction contained neither. An independent model that contains
  both reproduces the failure (71 against 75 mrad, 50 allowed). It is not a numerical artefact.
- **No fingertip design passes every gate**, neither the current one nor seven others. **Rigid pads stay the default on the arm, and check A2 stays failed.**
  A nearly flat tip meets A2 as written but fails three bench gates.
- **No detector meets the criterion** on objects that turn. The detectors of Phase 04A do not transfer.
- **For turning, a slip warning comes too late:** 122 of 140 objects were lost before gross slip or without it.
- **The most useful new signal is the contact moment.** Whether taxels add to a cell that measures force and moment is not decided.

### The questions

| Question | Answer |
| --- | --- |
| Why did the original off-centre grasp fail? | Elastic turning with partial slip (20-51 % of the missing force) and lift-off dynamics (46-77 %). At most 8 % is unexplained |
| Physically plausible or a simulation artefact? | **Physically plausible** for skin of this shape and stiffness. Solver, timestep and finer taxel grids change the turn by less than 3 %. Only hardware can confirm the size of the effect |
| Can the compliant fingertip reliably resist rotational loading? | **It carries the moment that theory allows** (0.98-1.00 of the brush model with a light probe), **but not within 0.05 rad at the force that static friction asks for.** It needs 1.15 to 1.56 times as much |
| Does the revised design preserve previously validated physics? | **There is no accepted revision.** Two of seven designs keep all Phase 03 bench gates (8 nearly flat, 13 fine); both fail gates under rotation. The nearly flat one would pass A2 |
| Does rotational loading provide actionable tactile warnings? | **Not reliably.** The moment is visible early and measured well, but the object is lost by turning, not by slipping |
| Are compliant fingertips ready for full-arm experiments? | **No** |
| Event-triggered control, continuous regulation or both? | **Continuous first, event-triggered as a secondary comparison**, on the bench only |

## 2. Root cause

[offcentre_grasp_investigation.md](offcentre_grasp_investigation.md)

![Causes](figures/offcentre_causes.png)

17 suspected causes were changed one at a time. The turn depends on lever, weight, lift time, tip radius and both stiffnesses. It does not depend on solver, timestep or taxel
spacing. Arm and bench agree within 7 %.

On the arm at the same grip: [rigid pads](media/panda_offcentre_rigid.mp4), nothing turns; [compliant pads](media/panda_offcentre_compliant.mp4), 18°. Rigid pads have a moment
limit but no compliance. **They hide the effect.**

## 3. Analytical model

[rotational_contact_physics.md](rotational_contact_physics.md)

Closed forms for the moment of the weight, moment capacity `8/15 μNa`, elastic stiffness, partial slip and combined loading, and a dynamic model of the lift. In 11 cases the simulated
grip force is 1.00-1.02 of what the dynamic model requires. **Both share the friction law and the spring layer**, so this confirms the solution, not the material.

Independent taxels provide enough moment capacity. Missing coupling makes the skin turn up to a third more; equal shear and normal stiffness probably make it turn *less* than rubber would.

## 4. Test matrix

| Part | Content | Cases |
| --- | --- | --- |
| Factors | 17 causes, one at a time, and grip force | 50 |
| Force split | Lever, mass, friction, lift time | 11 |
| Arm | Offsets 0-14 mm, pitch, roll, contact correction, rigid pads | 22 |
| Rig | 8 designs: slow and combined moments, constant moments, creep, load cycles, spinning | all gates |
| Bench lifts | 8 designs, 6 lifts, two timesteps | 96 |
| Signals | Force, moment, both; slow and sudden; 3 shapes | 18 |
| Detection | 9 loadings, 3 shapes | 594 |

## 5. Fingertip designs

[fingertip_design_validation.md](fingertip_design_validation.md)

Gates were fixed first. Every design fails at least three. Of the three failures of the current one, two come from the test rig (a probe too heavy for 2 N) and one is real:
3.8 % sensitivity to the timestep close to the limit, with 2 % allowed. No gate was changed.

![Designs](figures/fingertip_designs.png)

## 6. Checks on the arm

Current design on the Panda, all eight checks repeated:

| Check | Criterion | Result | |
| --- | --- | --- | --- |
| A1 friction limit, 9 cases | 0.93-1.07 | 0.995-1.024 | pass |
| **A2 off-centre limits, 4 cases, as originally written** | 0.90-1.10 | **above 1.25 in all four** | **fail** |
| A3 displacement / drift in fast motion | 100 µm / 10 µm/s | 53 µm / 0.04 µm/s | pass |
| A4 force residual | 1 % | 1e-14 | pass |
| A5 taxel sum, held / moving | 1 % / 2 % | 0.1 % / 0.2 % | pass |
| A6 ripple while sliding | 5 % | 0.4 % | pass |
| A7 timestep | 20 µm | 0.1 µm | pass |
| A8 warnings, non-finite | none | none | pass |
| *A2d, beside A2: limit over the dynamic reference, 8 cases* | *0.90-1.10* | *0.99-1.02* | *met* |

- **Identical to Phase 03:** seven pass, A2 fails.
- **A2d is the strongest evidence for the explanation.** It was written down before it was run, and four of its cases (other masses, friction, levers) were new. It cannot approve a
  fingertip and does not.

**Check A2 for the other designs** (limit over the old prediction):

| Design | 6 mm beside | 14 mm beside | Centre of mass 6 mm off | Bar, pitch 45° |
| --- | --- | --- | --- | --- |
| 6 current | > 1.25 | > 1.25 | > 1.25 | > 1.25 |
| 7 flatter | 1.12 | 1.16 | 1.12 | > 1.25 |
| **8 nearly flat** | **1.04** | **1.07** | **1.04** | **1.09** |
| 9 coupled | 1.23 | > 1.25 | 1.24 | > 1.25 |
| 10 strongly coupled | 1.18 | 1.24 | 1.20 | > 1.25 |
| 11 thin layer | 1.21 | > 1.25 | 1.23 | > 1.25 |
| 12 soft in shear | > 1.25 | > 1.25 | > 1.25 | > 1.25 |
| 13 fine | > 1.25 | > 1.25 | > 1.25 | > 1.25 |

**Design 8 meets A2 as written, but is not accepted.** It fails three gates on the bench (T7 slip progression 0.070 against 0.05, T12 timestep 7.8 % against 2 %, T14 lift 1.33
against 1.20). By the rule fixed beforehand it was therefore not run through A1 and A3-A8. It is the natural starting point if the fingertip is ever wanted on the arm, with a finer
timestep and a new round of gates.

## 7. Tactile signals and detectors

[rotational_slip_analysis.md](rotational_slip_analysis.md)

![Patches](figures/turn_patches.png)

- A moment leaves pressure, contact area and total shear unchanged. Only the pattern of the shear shows it.
- Best at recognising slip: R2, PR-AUC 0.56, against 0.44 for forces and moment. Difference +0.12 [-0.00, 0.24]: **not decided.**
- Adding the moment to the forces: +0.32 [0.24, 0.40].
- Best Phase 04A detector, unchanged: 0.71 of warnable events, but **20.9 false alarms per minute** (2.9 in Phase 04A).
- R2: 0.25 of warnable events at 1.3 false alarms per minute. The criterion is 0.80 at 2.

![Detection](figures/turn_detection.png)

## 8. Computational performance

- R2: 0.7 ms per update, 99 % below 1.1 ms, of a 2 ms period (Python, one core of a cloud machine).
- A bench episode with recording takes about 5 s. Off-centre study 5 minutes, signals 1 minute, detectors half an hour, dataset 50 minutes, designs over an hour, on four cores.

## 9. Engineering

- **461 tests pass**, up from 408; the earlier ones are unchanged. Coverage 83 % (85 % before): the long study runs are only partly covered. Closed forms, reference, rig, scenarios and
  dataset are covered to 90 % or more. Ruff, format and mypy (strict) are clean.
- New tests: closed forms, dynamic reference, twisting patch, off-centre lift, rigid against compliant pads on the arm, rotational features, dataset, targets and verdict of the
  detector study, and the committed results.
- **Contact, solver, sensor and fingertip code is unchanged**, as are all results of Phases 01 to 04A. The fingertip rig gained a rotational axis that is off by default (tested).
- Results come from clean checkouts; each summary names its commit. The off-centre study was run twice, with identical files.
- **The held-out split was not opened.** The new validation set was scored once. No adaptive controller was written.
- 14 commits, one coherent change each.

## 10. Videos

Bench, sensor on the left, truth on the right: [centred](media/offcentre_centred.mp4), [off-centre and weak](media/offcentre_weak.mp4),
[off-centre and firm](media/offcentre_firm.mp4), [slowly rising moment](media/slow_moment.mp4).

## 11. What failed

- **Every fingertip design and every detector**, against their criteria.
- **The training target.** New detectors were trained to announce gross slip, which is the wrong event for turning. Seen after the data were recorded, and not changed.
- **Two gates that test the rig as much as the fingertip** (T2, T3 at 2 N), and three that a coupled skin cannot pass because the reference has no coupling.
- **A planned shear stiffness of 4 times normal** could not be simulated stably. A damping ratio of 1.4 made MuJoCo unstable.
- **More features did not give better warnings:** R2 ranks better than the retrained D5 but warned of 21 points fewer events.
- **Regressions break under dropout** (78-183 false alarms per minute).

## 12. Limitations

1. No hardware. Stiffness, friction and sensor errors are assumed. Real rubber may turn up to 3.5 times as much.
2. The reference shares the friction law and spring layer with the simulation.
3. The arm run was repeated for the last part of the design study after the machine restarted. It used the same commit and the same bench results.
4. 63 warnable events, 12-27 per shape: shares by shape are uncertain by 20-30 points.
5. The mix of loadings was chosen, not observed. Shares of all events depend on it.
6. `turn-validate` has now been seen. New claims need new data.
7. The bench outcome `held` ignores the angle. All 04B studies check it separately, but earlier bench results did not. They used centred grips, where nothing turns.

## 13. Recommended for Phase 05

[phase_05_experimental_protocol.md](phase_05_experimental_protocol.md) is a proposal. **Nothing of it is implemented.**

1. **On the bench only**, with the compliant fingertip. Rigid pads stay on the arm.
2. **Continuous regulation first**, on measured force *and moment*. It acts from the first load on and needs no warning.
3. **Then the same law on taxel signals**, everything else equal: the only fair test of what taxels add.
4. **Event-triggered control as a secondary question**, against the same squeezes at random times.
5. Compare whole curves of success against force, never single points.

To decide before the start: the permitted angle, the force ceiling, and the size of the study.
