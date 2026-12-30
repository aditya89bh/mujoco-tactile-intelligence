# Phase 01 report

Repository and simulation foundations. Completed 2026-12-30.

## 1. Implementation

- Parallel-jaw bench with cuboid, cylinder and sphere objects; configurable mass,
  size, inertia and friction; drive gain error and dry friction.
- Grasp, lift, hold and release sequence with external force and torque disturbances.
- Contact forces, positions, frames and sliding velocities, object motion and actuator
  forces, recorded at every physics step.
- Tared three-axis fingertip load cells as the only force signal controllers receive.
- C0 (fixed effort) and C1 (PI force control with anti-windup and tapered setpoint).
- Validated TOML configurations, run manifests, seeded data splits, paired statistics.
- Headless runs, an interactive viewer, still rendering and three studies.

## 2. Architecture

New repository, so there are no changes to report. The structure and the interface for
future stations are in [architecture.md](architecture.md).

## 3. Main technical decisions

The full list is in [architecture.md](architecture.md#decisions). Four came from
problems found during the phase:

| Problem found | How | Resolution |
| --- | --- | --- |
| The object's centre of mass sat 45 mm above its geometry | Newton-Euler test residual of 0.01 N, first misread as solver tolerance | Set inertial positions explicitly; regression test |
| A held object moved 0.3 mm during every lift | Displacement tracked lift speed and halved with the timestep | Euler integration; regression test |
| Normal force chattered while sliding | Contact lost milliseconds after slip began | Progressive compliant pad |
| C1 overshot by 10-40 % | No gain set met the selection rule, twice | Tapered setpoint; both rejected sweeps kept |

## 4. Baseline experiments

Development split, 60 scenarios, 960 episodes. Mass 0.1-0.8 kg, friction 0.3-0.9,
random half-sine pulls up to 4 N. "Uncalibrated" drives have a gain drawn from
N(1, 0.1), clipped to 0.75-1.25.

![Objects held and hold-force error](figures/baseline.png)

| Drive | Target (N) | C0 held | C1 held | Only C0 / only C1 | p | C0 error (N) | C1 error (N) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Calibrated | 5 | 40/60 | 40/60 | 1 / 1 | 1.00 | 0.33 | 0.0003 |
| Calibrated | 10 | 56/60 | 55/60 | 1 / 0 | 1.00 | 0.29 | 0.0002 |
| Calibrated | 15 | 60/60 | 60/60 | 0 / 0 | 1.00 | 0.30 | 0.0002 |
| Calibrated | 20 | 60/60 | 60/60 | 0 / 0 | 1.00 | 0.30 | 0.0002 |
| Uncalibrated | 5 | 37/60 | 40/60 | 1 / 4 | 0.38 | 0.53 | 0.0003 |
| Uncalibrated | 10 | 56/60 | 55/60 | 1 / 0 | 1.00 | 0.68 | 0.0002 |
| Uncalibrated | 15 | 60/60 | 60/60 | 0 / 0 | 1.00 | 1.11 | 0.0002 |
| Uncalibrated | 20 | 60/60 | 60/60 | 0 / 0 | 1.00 | 1.51 | 0.0002 |

- **No difference in success was detected.** With 60 pairs, only large differences
  would be. This is not evidence that the controllers are equivalent.
- **C1 regulates force far better** and lowers the mean peak force by 3.0 N at a 20 N
  target (uncalibrated; 95 % interval 2.4 to 3.5 N). The error is this small because
  the load cell is ideal. It will not survive Phase 09.
- **Where only C0 held the object, it gripped harder than commanded**, through a
  strong drive or friction that locked in the closing overshoot. That is luck.
- Every object was held at 15 N and above. Harder scenarios are needed before
  controllers can be separated on success at higher forces.

![Grip force of one episode](figures/grasp_response.png)

C1's gains were selected on eight tuning scenarios. 34 of 54 candidates qualified; the
best few differ by under 3 ms in settling time, so the exact choice is not meaningful.
One controller update takes about 1 µs in Python on an Apple M-series laptop.

## 5. Physics validation

![Friction limit](figures/friction_limit.png)

| Check | Result |
| --- | --- |
| Force and moment balance on the object, every step, three shapes | Residual below 1e-6 N and N m |
| Load cell against summed contact force, static | Within 0.002 N |
| Minimum lifting force, 27 cases | 0.947-0.984 of theory (mean 0.976, resolution ±0.003) |
| Same limit at 0.5, 1 and 2 ms timesteps | Identical within resolution |
| Sideways, downward, upward and diagonal pulls | Limit bracketed at 0.95 and 1.10 |
| Torsion of a sphere | Friction ellipse bracketed at 0.90 and 1.15 |
| Acceleration while sliding | Within 2 % of Coulomb friction at the measured normal force |
| Creep in a 2 s hold at 1.5 times the required force | At most 3.5 µm |
| C1 outcomes against the rigid-body prediction | 470 of 480 agree; the other 10 lie within 3 % of the limit |

Measured limits fall slightly below theory because the lift's peak load lasts too
briefly for 1 mm of slip to build up. An early run showed three cases at 1.07-1.11.
Those were unfinished grasps: sub-newton grips close too slowly for the default 0.7 s.
The study now allows 1.2 s.

## 6. Tests

124 tests pass, 40 of them physics validation. Coverage is 92 % (lines and branches).
The uncovered code is mostly the viewer, the renderer and the full study runs, which
were executed by hand.

## 7. Static checks

Ruff lint, Ruff format and mypy in strict mode pass on all files. There is no C++, so
clang-format and clang-tidy do not apply yet.

## 8. CI

The GitHub Actions workflow passes on Ubuntu 24.04: lint, types, all 124 tests and the
package build ([first run](https://github.com/aditya89bh/mujoco-tactile-intelligence/actions/runs/52745902268)).
The studies and figures were produced on macOS (arm64) and not regenerated on Ubuntu.

## 9. Commits

37 commits up to this report, one coherent change each, under the configured Git identity. History was
not rewritten. In consequence, one controller test fails between the commit that
tapers C1's setpoint and the one that adds the study tests: it assumed the old default
ramp rate.

## 10. Limitations

- Simulation only. Pad stiffness and friction are not calibrated to a material.
- No incipient slip, stick-slip, tangential compliance or object deformation.
- Normal force rises 6-8 % during slow slip and by over a third in a violent one. This
  is a model artefact and must not become a slip cue.
- Load cells are ideal. Drive error is a constant gain plus dry friction; there is no
  latency or backlash.
- Objects are gripped centrally. Off-centre grasps and contact asymmetry are untested.
- Bitwise reproducibility is verified on one platform at a time. Results may differ in
  the last digits between platforms.
- The viewer was tested on macOS only.
- The roadmap spreadsheet could only be read as samples of each tab, so the plan
  follows the assignment and the two earlier repositories.

## 11. Open questions

1. How should C1's setpoint be chosen so that comparison with an adaptive controller
   is fair: best fixed value, or a full force-success curve?
2. Can any point-contact model support incipient slip labels, or does Phase 03 need a
   patch model with many taxel contacts?
3. How large does tangential pad compliance have to be before shear signals look like
   those of a real fingertip?
4. Does the Panda model show the integration artefact found here, and can it be
   removed without destabilising the arm?

## 12. Recommended next phase

Phase 02 as planned, starting with the Panda and its gripper alone. Repeat the
friction-limit and in-hand motion checks on the arm before building the laboratory
around it. If they fail, fixing them matters more than the scenery.
