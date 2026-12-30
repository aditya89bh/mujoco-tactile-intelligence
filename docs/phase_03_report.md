# Phase 03 report

Tactile sensing and contact physics. Completed 2026-12-30. Simulation only.

## 1. Summary

- A compliant 8 x 8 taxel fingertip represents partial slip in MuJoCo: the edge slides first,
  the sliding region closes in on the centre, and gross slip starts at the friction limit. **It
  passed all 13 gates on the bench**, whose criteria were committed before it was built. Five
  earlier designs failed.
- **It failed one of eight checks on the Panda arm**, off-centre grips. Rigid pads therefore stay the
  default there, and integration stopped, as the rules demanded.
- Load cells, a brush model and the taxel array share one tactile interface with eleven optional
  sensor errors. Slip labels come from motion, never from forces.
- **Ideal taxels tell partial from gross slip on flat objects, but hardly on a ball near the limit,
  and much less with assumed sensor errors.**
- No slip detector and no new controller was written.

### The six questions

| Question | Answer |
| --- | --- |
| Can the model represent physically plausible partial slip? | **Yes, as independent springs with Coulomb friction.** Order, amount and hysteresis agree with that theory (share error 0.004), and edge-first slip agrees with published observations. No comparison with an elastomer was made |
| Can observations distinguish partial from gross slip? | **Depends.** Loads above 80 %, no knowledge of friction: separation 0.97 on a flat object with ideal taxels, 0.72 with assumed errors, 0.60 on a ball. A load cell reaches 0.63 (0.5 is chance) |
| How sensitive are results to assumed fingertip properties? | Friction limit and order of slip: not. **Every distance, pressure and area: strongly.** Shift before slip varies from 0.09 to 0.59 mm over a 32-fold range of stiffness |
| Does the artificial normal-force increase persist? | **Reduced, not removed**: at most 2.7 % instead of 24 % on boxes and cylinders. A light ball loses up to 8 % at 60-100 mm/s. Still forbidden as a signal |
| Are labels independent enough to evaluate detectors? | **Of the measurement yes, of the physics no.** They use motion only, but one Coulomb law produces both motion and force. Detectors that invert it will look too good |
| Is it practical for large benchmarks? | **Yes at 8 x 8**: 1 to 2 s per simulated second on the bench and 4 to 7 s on the arm. 240 arm scenarios of 5 s take under an hour on four cores. 16 x 16 costs about twelve times as much per physics step |

## 2. Literature

25 references, all confirmed in Crossref or read in full:
[tactile_sensor_research.md](tactile_sensor_research.md). What mattered:

- Slip starts at the edge of a fingertip, and above a threshold the sticking area falls linearly with
  the load (Delhaye, Lefèvre and Thonnard 2014, human fingers on glass).
- Published stiffness spans orders of magnitude, from a human fingertip (about 1 N/mm in shear)
  to thin gels. **Our default corresponds to a 0.9 mm layer of GelSight-type gel: thin and stiff.**
- No usable value was found for the damping of a robot fingertip. Ours is numerical.

## 3. Brush model

[contact_patch_model.md](contact_patch_model.md)

![Brush](figures/brush_validation.png)

It converges to the closed forms: mean error of the sliding share 0.080 at 8 x 8 and 0.003 at 80 x 80.
Moment limit and unloading match theory within 1 % from 16 x 16. It never touches the dynamics. **Its slip state is a
reference derived from a model, not an observation.** Behind a load cell it adds no information.

## 4. Taxel fingertip

[taxel_array_design.md](taxel_array_design.md),
[tactile_physics_validation.md](tactile_physics_validation.md)

![Taxels](figures/taxel_validation.png)

27 friction limits at 0.966-1.022 of theory, drift at most 2.6 µm in 1 s, no creep in partial slip, the same results at
half the timestep.

## 5. Evidence for and against partial slip

![Progression](figures/slip_progression.png)

**For:** the sliding share follows the brush model through loading and unloading; the shift
follows the closed form over six stiffnesses; sticking taxels do not move; the result does not depend on
timestep, damping or added inertia.

**Against, or open:** the array was built from independent springs and compared with a theory of
independent springs. Coupling neighbours makes the edge slip earlier. Real skin friction depends on
pressure and speed. At 8 x 8 the progression has five steps. Design 6
was found by iterating against the same gates it finally passed; only the arm checks came as a fresh test. **Some partial slip is present in 98 % of a
stable carry**, so its mere presence says nothing.

## 6. Calibration

[sensor_calibration.md](sensor_calibration.md)

![Calibration](figures/calibration.png)

Ideal gain 1.0001, centre of pressure within 0.21 mm. With assumed errors: gain 0.957, 0.60 N
hysteresis at the total, 0.45 N shear offset, 10.8 ms latency.

## 7. Sensor realism and its limits

[sensor_noise_model.md](sensor_noise_model.md). Eleven errors, each characterised alone; ideal mode is
exact. Errors shared by all taxels dominate: 3 % crosstalk costs 0.30 N of total shear, 5 mN of noise
0.04 N. **The magnitudes are round numbers and describe no product.** Combinations are left to Phase 09.

## 8. Resolution

![Resolution](figures/taxel_resolution.png)

4 x 4 shows no partial slip on a flat object. 16 x 16 reduces the error to theory from 0.08 to 0.03 for twelve times the
physics cost. 8 x 8 stays the default.

## 9. Performance

Bench, single process, wall time per simulated second: rigid 0.3 s, 8 x 8 1.4 s, 16 x 16 3.9 s. Arm: 0.8-1.3 s
rigid, 4.4-5.8 s with 8 x 8, four processes at once. Timings on the shared machine varied by up to a factor of two.

## 10. Franka

| Result | |
| --- | --- |
| Friction limits, 9 centred cases | 0.995-1.024 of prediction |
| **Off-centre grips, 4 cases** | **failed: more than 1.25 times the predicted force needed** |
| Object shift in fast motion | 53 µm, elastic; rigid pads 3 to 22 µm |
| Correction for rotating contacts | Still applies. Without it 4.5 to 8.1 mm of creep |
| Nine library objects, combined move with a push at 30 N | All held on both pads. On taxels two turned close to the limit |

The object turns too far when it is lifted off its centre of mass. The prediction left out elastic
rotation, and lift-off overshoots. The patch itself is not at fault: under slowly rising moment it
gives way at 1.01-1.09 of the brush model. That explanation came after the failure and does not undo it.

## 11. Videos

Slowed four times. Sensor observations on the left, privileged state on the right, clearly marked:
[stable](media/tactile_stable.mp4),
[rising load with partial slip](media/tactile_partial_slip.mp4),
[partial to gross slip](media/tactile_gross_slip.mp4),
[drop](media/tactile_drop.mp4).
`tactile-bench tactile <config> --view` shows the pressure maps live.

## 12-13. Tests and checks

321 tests pass (259 after Phase 02). New ones cover the brush against closed forms, the fingertip
on rig, bench and arm, every sensor error, calibration that recovers errors put in, labels that ignore forces,
the separation of observation and truth, and exact repetition of episodes. Coverage is 87 % of lines and
branches (91 % after Phase 02); the study scripts are only partly covered. Ruff,
format and mypy (strict) are clean. CI runs the same script.

## 14. Commits

24, each one coherent change, all by the repository's author, on `main`. The plan estimated 35;
nothing was split to reach it. The acceptance criteria are commits of their own, made before the
models and studies they judge: `3a0b246` (bench) and `a1a9b1a` (arm).

## 15. What failed

- **Five fingertip designs**, listed with their failed gates in the design document.
- **A test rig that misled.** Its contacts were 160 times stiffer than the gripper's at the same settings.
- **The first label of gross slip** came 0.4 s too early in one episode and was replaced.
- **Strong coupling of taxels** made contacts pull, without a warning. Now rejected.
- **Check A2**, above.
- An unstable setting: twice the skin stiffness without matching inertia.

**Changes to earlier physics: none by default.** Without a fingertip, models, digests and regression
results are those of Phase 02. With one, contact pairs, solver tolerance and explicit damping differ, as
listed in [physics_assumptions.md](physics_assumptions.md#the-compliant-fingertip). The way gate G6 is measured was
changed and is reported with both protocols; its criterion was not.

The held-out split was not opened.

## 16. Open questions

1. How should off-centre grips be judged on a compliant fingertip? Needs a prediction with elastic
   rotation and lift-off, and a decision whether 0.05 rad is still the right limit.
2. Which skin should be the reference? A softer one is closer to most sensors, but then 1 mm of motion no
   longer means slip.
3. Does any of this resemble an elastomer? Only hardware can tell.

## 17. Recommended method for Phase 04

1. **Work on the bench with 8 x 8 taxels**, not on the arm, until question 1 is settled.
2. Fix the detection target first: gross slip within a stated lead time. Not "is there partial slip".
3. Report detection rate, false alarms per minute of holding and lead time before 1 mm, each with
   intervals over episodes, not samples.
4. Split episodes by object and friction. The 30 preliminary episodes are for development only; generate
   more, with unseen friction and shapes.
5. **Always include three controls**: total shear over normal force from a load cell; the same detector on
   the brush model, which has no local information; and a detector that sees the normal force only. The
   last one must fail, or it is using the solver's artefact.
6. Evaluate ideal and imperfect sensors, and stiffness x 0.25 and x 4, before claiming anything general.
7. Curved objects need the tilt of the local contact taken into account.
