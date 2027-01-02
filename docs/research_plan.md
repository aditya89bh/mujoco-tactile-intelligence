# Research plan

## Question

Can tactile and force feedback let a robot detect slip, regulate grip force and keep
a grasp stable without dropping objects or gripping too hard?

Secondary questions:

1. Does tactile feedback beat a well-tuned conventional force controller?
2. Can slip be detected before gross object displacement?
3. Can a controller stay stable while minimising grip force?
4. How robust are tactile controllers to noise, latency, drift and dropout?
5. Does one controller generalise across commercial applications?
6. What can simulated tactile sensing not tell us about hardware?

## Position in the wider roadmap

This project continues two finished simulation studies:

- [CNC tending](https://github.com/aditya89bh/mujoco-experience-aware-cnc-tending):
  persistent memory gave no clear advantage over tuned conventional control (185
  against 184 of 300 episodes).
- [Memory-aware grasping](https://github.com/aditya89bh/memory-aware-grasping):
  memory did not improve reliability over a tuned adaptive controller out of sample.
  Its grippers had no sensor that could confirm an object was still held.

Three lessons carry over. Strong baselines decide the result. Held-out data must stay
closed until the end. Contact settings that look harmless can dominate the outcome;
the CNC project measured 12-30 mm of creep below the friction limit before it enabled
the noslip solver.

## Controllers

| ID | Controller | Input | Phase |
| --- | --- | --- | --- |
| C0 | Fixed effort | none | 01 (done) |
| C1 | Closed-loop force (PI) | normal force | 01 (done) |
| C2 | Reactive slip feedback | slip detector | 05 (done) |
| C3 | Adaptive tactile feedback | shear and normal force | 05 (done) |
| C4 | Multi-signal adaptive | several tactile signals | 05 (as C3 distributed and its two ablations) |
| C4 feed-forward, C5, C6 | Anticipatory: planned motion; with reaction; with a margin | planned motion, shear and normal force | 05B (done) |
| Oracle | Privileged reference | ground truth | 05 (done) |

Reinforcement learning is out of scope.

## Working hypotheses

These are stated before the work so that they can fail.

- **H1.** At equal mean grip force, C3 holds more objects than C1 when mass and
  friction are unknown. C1 cannot adapt its setpoint, so the fair comparison is over
  a range of setpoints, not one.
- **H2.** Risk estimated from the shear-to-normal ratio rises before gross slip when
  the friction coefficient is known, and loses that lead when it is not.
- **H3.** The advantage of C2 disappears once sensing and drive latency together
  exceed the time an object needs to slide 1 mm.

**After Phase 05.** H1 holds, but the gain is small (+3.6 points at the middle force) and turns into a loss
at high force. H2 was answered in Phase 04. H3 found no advantage of C2 to lose: at the tested delay its
warnings came too late, and shorter delays were not tested with it.

**After Phase 05B.** The robot's own plan recovers none of the oracle's advantage at equal force when used plainly (C4), and about
a tenth with a safety margin (C6). C6 needs 14 % less force than C1 at 80 % kept, a secondary result to be confirmed.
From 05B on, "C4" means the feed-forward controller, not the multi-signal one of Phase 05.

## Phases

Commit counts are planning estimates, not quotas.

| Phase | Content | Estimate | Exit criterion |
| --- | --- | --- | --- |
| 01 (done) | Repository, gripper bench, C0 and C1 | 25 | Friction limits match theory; paired baselines |
| 02 (done) | Industrial tactile laboratory with a Franka Panda | 25 | Bench results reproduced on the arm |
| 03 (done) | Tactile sensing and contact physics | 35 | Taxel array validated on the bench; one check on the arm failed |
| 04A (done) | Slip detection and signal processing | 30 with 04B | Detectors scored on labelled episodes; none met the target |
| 04B (done) | Off-centre grasps on the compliant fingertip | | Cause of the failed arm check known; fingertip still not approved there |
| 05 (done) | Adaptive controllers C2-C4 and the oracle, on the bench ([report](phase_05_report.md)) | 35 | Small gain of C3 over C1; none from the taxel pattern or from slip warnings |
| 05B (done, added with approval) | Anticipatory grip: the robot's planned motion as information, on a bench that really moves ([report](phase_05b_report.md)) | 15-20 | Share of the oracle's advantage known: none for plain feed-forward, about a tenth with a margin |
| 06 | Warehouse sorting station | 30 | Repeated sorting cycles |
| 07 | Delicate object handling station | 30 | Force-limited handling |
| 08 | ROS 2 Jazzy integration | 45 | Launch tests pass on Ubuntu 24.04 |
| 09 | Sensor faults and robustness | 25 | Fault matrix |
| 10 | Benchmarks and ablations | 30 | One held-out evaluation |
| 11 | Visualisation and demonstrations | 20 | Videos tied to recorded episodes |
| 12 | Report and publication | 20 | Every claim traceable to an artefact |

## Vocabulary

- **Gross slip**: the object moved more than 1 mm in the gripper's pad plane.
- **Slip risk**: friction utilisation, the tangential force over the friction limit.
- **Partial (incipient) slip**: part of a contact patch slides while the rest sticks. It
  exists only with the compliant fingertip. Rigid pads have no patch mechanics, so no
  claim about it may rest on them. Labels: [slip_ground_truth.md](slip_ground_truth.md).
- **Gross slip (label)**: all loaded taxels of both fingertips slide at the same time. It
  precedes the 1 mm of the first entry, which remains the outcome measure.
