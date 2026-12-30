# Phase 02 report

Industrial tactile research laboratory. Completed 2026-12-30. Simulation only.

## 1. Summary

- A Franka Panda with the instrumented jaw of Phase 01 works in a furnished laboratory
  cell. It approaches, grasps, lifts, holds, transports, turns, places, releases and
  returns home, and it handles failed grasps, drops, unreachable poses and arm faults.
- **The bench's physics carries over to the arm**, after one correction. MuJoCo's contacts
  ignore a velocity term that only matters on rotating joints. Without it, a firmly held
  object crept by up to 2 mm during transport.
- **Neither baseline keeps measurably more objects.** At the target chosen by a rule fixed
  beforehand (20 N for both), C0 kept 227 and C1 225 of 240 scenarios (p = 0.50). This is
  inconclusive, not equivalence.
- **C1 regulates force about a thousand times better**, with ideal load cells.
- Incipient slip cannot exist on the present pads. An array of taxels on springs can
  represent it; flex cannot yet.

## 2. Laboratory

![Overview](media/laboratory_overview.png)

| Gripper with contact forces | Disturbance rig |
| --- | --- |
| ![Gripper](media/gripper_closeup.png) | ![Rig](media/disturbance_rig.png) |

Videos, with contact-force arrows and live plots of grip force and displacement:
[pick and place](media/pick_and_place.mp4),
[8 N push resisted at 20 N grip](media/disturbance_held.mp4),
[the same push at 6 N grip: drop and recovery](media/disturbance_drop.mp4).
They are renderings of the computed episodes. The scene is described in
[environment_design.md](environment_design.md), including which equipment is decoration.

## 3. Robot integration

Menagerie's Panda, unmodified in its files, with custom fingers and torque control. Joint
tracking stays within 1.6 mrad and the arm never saturated. Position, velocity and
acceleration limits are checked on the complete plan before motion. The object is held by
friction alone. Details, frames and ROS 2 preparation:
[franka_integration.md](franka_integration.md).

## 4. Physics validation

![Friction limits](figures/arm_friction_limit.png)

| Check | Result |
| --- | --- |
| 27 friction limits of Phase 01, on the arm | 0.945-0.992 of prediction (bench 0.947-0.984) |
| Off-centre and unbalanced grasps | 0.961-0.977 of the limit analysis |
| Dynamic and rotational loads | 0.85-0.99, as a block slipping 1 mm predicts; one exception at 1.07 |
| Motion in a firm grasp | At most 3.2 µm |
| Normal-force rise during slip | **Persists**, same size as on the bench (up to 40 %) |

**Change to Phase 01 physics.** One: the contact correction. It changes no contact or
solver parameter and leaves bench traces bitwise identical. Reason and evidence:
[dynamic_physics_validation.md](dynamic_physics_validation.md).

## 5. Dynamic manipulation

Seven scenario families, 40 paired scenarios each, development split. Mass 0.2-1.0 kg,
friction 0.2-0.7, uncalibrated drives.

![Objects kept](figures/arm_benchmark.png)

| Family | C0 kept | C1 kept | Only C0 / only C1 |
| --- | --- | --- | --- |
| Static hold | 39/40 | 39/40 | 0 / 0 |
| Transport, smooth | 38/40 | 38/40 | 0 / 0 |
| Transport, abrupt | 38/40 | 38/40 | 0 / 0 |
| Tilted gripper | 40/40 | 40/40 | 0 / 0 |
| Off-centre grasp | 38/40 | 37/40 | 1 / 0 |
| External pull | 40/40 | 40/40 | 0 / 0 |
| Combined | 32/40 | 31/40 | 1 / 0 |

The combined family is the only one that is clearly hard at 20 N. Smooth and abrupt
transport of the same 40 objects ended alike in every case.

## 6. C0 against C1

| At 20 N, 240 pairs (225 kept by both) | C0 | C1 | Difference (95 % interval) |
| --- | --- | --- | --- |
| Kept in place | 94.6 % (91.0-96.8) | 93.8 % (89.9-96.2) | p = 0.50, exact McNemar |
| Force error over the carry (N, RMS) | 1.58 | 0.0014 | -1.57 (-1.72 to -1.42) |
| Peak force (N) | 21.5 | 20.1 | -1.42 (-1.71 to -1.13) |
| Mean force (N) | 19.8 | 20.0 | +0.20 (-0.05 to +0.45) |

- **No difference in success was detected.** Only two pairs disagreed, so the test could
  not have shown one: two discordant pairs give p = 0.5 at best. With so few, no claim
  of equivalence is made either.
- In both, C0 won because its drive was too strong (gain 1.19 and 1.07) and gripped
  harder than commanded. That is luck, not skill.
- C1's lower peak force reduces a damage-risk **proxy**. No damage was modelled.
- C1's advantage in force error rests on ideal load cells and will shrink in Phase 09.

![Success by force](figures/arm_success.png)

Success rises from none at 5 N to all at 40 N, for both controllers alike. The setpoint
decides, not the loop around it. That gap is what an adaptive controller has to use: at
20 N, about one combined scenario in five still fails, while others are held with 10 N.

## 7. How the target was selected

The rule was committed in
[baseline_evaluation_protocol.md](baseline_evaluation_protocol.md) before the first run:
for each controller separately, the smallest of seven targets that keeps at least 90 % of
70 **tuning** scenarios.

| Target (N) | 5 | 10 | 15 | **20** | 25 | 30 | 40 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| C0 kept of 70 | 17 | 45 | 58 | **64** | 69 | 70 | 70 |
| C1 kept of 70 | 22 | 46 | 59 | **64** | 69 | 70 | 70 |

Development data was used once, for evaluation. The held-out split was not opened. The
protocol was not changed after the run.

## 8. Incipient slip

![Slip models](figures/incipient_slip.png)

| Candidate | Verdict |
| --- | --- |
| Many rigid contact points | Rejected: contacts reach their limit while the object does not move |
| Taxels on springs, curved, 8 x 8 | Suitable at 1 ms with 1 g taxels; follows theory within 0.06 on average |
| MuJoCo flex | Not now: creeps by up to 2 mm/s without noslip, which it does not accept; about nine times the cost |
| Brush patch computed after each step | Suitable as a cheap reference, no effect on the motion |

Full assessment: [incipient_slip_feasibility.md](incipient_slip_feasibility.md).

## 9. Tests

259 tests pass (124 in Phase 01). Coverage is 91 % of lines and branches. The
uncovered code is mostly the viewers, the renderers and full study runs, which were
executed by hand, except for the viewers.

## 10. Static checks and CI

Ruff lint, Ruff format and mypy in strict mode pass. The GitHub
Actions workflow passes on Ubuntu 24.04: lint, types, all 259 tests and the package build
([run](https://github.com/aditya89bh/mujoco-tactile-intelligence/actions/runs/52760940210))
on the commit before this report.

## 11. Commits

22 commits since Phase 01, under the configured Git identity, without AI
attribution or rewritten history. Commit `efb97bc` fails one of its own tests; the next
one corrects the test.

## 12. Negative results and failed attempts

- C1 showed no benefit in keeping objects, for the second phase in a row.
- The first transport runs were wrong by up to 2 mm because of the missing contact term.
- Menagerie's position servos lagged a moving reference and were replaced.
- The disturbance rig first stood too far away and moved too slowly to reach the object.
- The bottle's cap touched the palm. The fingers were lengthened by 10 mm.
- A first limit study under normal gravity could not test dynamic loads, because the lift
  always dominated. Cases at 1 m/s² gravity were added.
- The slip study first blamed rigid contacts for creep that its own test rig caused.

## 13. Limitations

- Nothing was compared with hardware. Friction, pad stiffness, masses and taxel stiffness
  are plausible, not measured.
- Phase 01's results were made on macOS (arm64). Repeating 80 of its episodes on Linux
  (x86-64) gave the same outcomes. C0's peak forces agree to 0.003 %, C1's only to
  1.7 %. The platform is the likely cause, but this was **not confirmed** on a Mac.
- Load cells are ideal except for the weight of the pad.
- The arm has no joint friction, elasticity or torque noise. Its model was not compared
  with Franka's own.
- The planner does not check collisions. Contacts are reported during execution.
- Objects are rigid. There is no damage, sloshing or denting.
- The benchmark uses the three test shapes, not the six industrial objects. These are
  tested in single tasks only.
- Pulls in the benchmark are ideal wrenches. The rig is used in tests and videos.

**Not executed or verified:** the interactive viewer for the laboratory (no display
here), video and still rendering in CI, all of ROS 2, and any run on macOS in this phase.

## 14. Open questions

1. Is a static setpoint worth tuning further, or should Phase 05 compare controllers over
   the whole force-success curve? The data favours the curve.
2. Can the taxel array pass the friction-limit check on the arm, where contacts need the
   correction?
3. How stiff is a real fingertip skin in shear? The slip onset depends on it.
4. Should the default motions avoid abrupt acceleration along the closing axis? It cost
   7 % of the grip force.

## 15. Recommended Phase 03

1. Brush patch behind the existing pads: distributed forces and a slip state with known
   truth, without touching the physics.
2. An 8 x 8 taxel array on springs on the bench, which must repeat Phase 01's friction,
   creep and chatter checks before it may replace the pads.
3. A sensor layer that turns either into observations, with noise, hysteresis and delay
   added one at a time.
4. Only then the arm.

Phase 03 has not been started.
