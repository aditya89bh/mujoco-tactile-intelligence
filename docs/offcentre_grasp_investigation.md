# Off-centre grasps on the compliant fingertip: investigation plan

**Status: explained. Check A2 is still failed, with its original criterion.** Phase 04B ran this investigation. Results come first, the plan written before it follows unchanged.
Tables: `offcentre_*.csv` in `results/phase_04b`. Theory: [rotational_contact_physics.md](rotational_contact_physics.md).

## Results

### Why the off-centre grasp failed

**The fingertip does what compliant skin of this shape and stiffness must do. The prediction it was compared with was incomplete.** Three contributions add up:

1. The old prediction asked for the force at which the patch *gives way*. That is a lower bound.
2. **A compliant patch turns before it gives way**, and its scale of turning is the permitted 0.05 rad itself.
3. **Lift-off is dynamic.** The weight arrives within about 40 ms, the object overshoots, and skin that has slid does not slide back.

A separate model of a rigid object between two brush patches, without MuJoCo, contains all three and reproduces the failure:

![Causes](figures/offcentre_causes.png)

Grip force needed to stay within 1 mm and 0.05 rad, over the old prediction (0.3 kg, friction 0.5, lift in 0.6 s):

| Lever | + elastic turning, slow load | + dynamics (reference) | Simulated | Simulated over reference |
| --- | --- | --- | --- | --- |
| 3 mm | 1.05 | 1.20 | 1.20 | 1.00 |
| 6 mm | 1.09 | 1.32 | 1.33 | 1.01 |
| 10 mm | 1.12 | 1.33 | 1.35 | 1.01 |
| 14 mm | 1.17 | 1.40 | 1.42 | 1.01 |

Over all 11 cases (other masses, friction, lift times), **46-77 % of the missing force is lift-off dynamics, 20-51 % is elastic turning with partial slip, and 0-8 % is not
explained.** With a lift four times slower, the factor at 6 mm falls from 1.33 to 1.18.

![Over time](figures/offcentre_timelines.png)

### Each suspected cause, one at a time

Nominal case: 6 mm beside, 1.2 times the old prediction (8.23 N). The object turns by **75 mrad**; the reference says 71; 50 are allowed.

| Cause | Change | Largest turn (mrad) | Verdict |
| --- | --- | --- | --- |
| Centre of mass offset | 0 / 3 / 10 mm | 0 / 21 / 970 | **Drives it** |
| Gravitational moment | 2 / 5 / 8 m/s² | 8 / 20 / 45 | **Drives it** |
| Lift acceleration | lift in 0.3 / 1.2 / 2.4 s | 380 / 41 / 33 | **Drives it** |
| Contact patch | tip radius 20 / 80 / 160 mm | 283 / 28 / 11 | **Drives it** |
| Shear stiffness, rotational compliance | x 0.33 / 0.5 / 2 | 261 / 160 / 32 | **Drives it** |
| Normal stiffness | x 0.5 / 2 | 27 / 284 | **Drives it**, through the patch size |
| Pressure distribution | cylinder / sphere | 110 / dropped | Smaller patches are worse |
| Rotational inertia | x 0.25 / 4 / 16 | 59 / 88 / 83 | Weak |
| Taxel coupling | 0.25 / 0.5 | 56 / 49 | Moderate; does not remove it |
| Torsional friction of a taxel | 0.42 mm | 46 | Moderate, but counts the same effect twice |
| Damping of the skin | ratio 0.2 / 0.35 | 80 / 79 | Weak |
| Taxel spacing | 3.3 / 1.67 / 1.25 mm | 69 / 75 / 75 | None: 8 x 8 is fine enough |
| Contact solver | PGS, CG, noslip, impratio, time constant | 73-75 | None |
| Timestep | 0.5 / 0.25 ms | 75 / 75 | None |
| Correction for rotating contacts | off, straight lift | 71 on the arm, unchanged | None for turning, but 1.2 mm instead of 0.6 mm of shift |
| Gripper orientation | arm turned by 45°, four grasps | 20-126, reference 20-129 | As predicted; without the correction, off by up to 2.6 times |
| Numerical instability | none in any run above | | A damping ratio of 1.4 does make MuJoCo unstable (one solver warning, object not grasped). The default is 0.7 |

A shear stiffness of four times the normal one was planned but cannot be simulated stably with this inertia, and was left out.

![Factors](figures/offcentre_factors.png)

**On the arm it is the same:** at 1.2 times the old prediction, 71, 73 and 82 mrad for 6, 10 and 14 mm, against 75, 75 and 86 on the bench and 70, 72 and 81 by the reference.

Measured again as in check A2, but against the dynamic reference, the limit on the arm is **0.99-1.02 of the prediction in eight cases**, four of them new
([A2d](fingertip_design_validation.md#on-the-arm)).

### The hypotheses

| | Verdict | Evidence |
| --- | --- | --- |
| H1 rotational compliance | **Confirmed**, 20-51 % of the missing force | Halving the shear stiffness doubles the turn |
| H2 lift-off dynamics | **Confirmed, the largest part** | A lift four times slower more than halves the turn |
| H3 ratcheting under load cycles | **Refuted** | The peak of the 10th load cycle is 0.98 of the first |
| H4 patch geometry | **Confirmed** | 283 to 11 mrad from 20 to 160 mm radius |
| H5 too few taxels | **Refuted** | 12 x 12 and 16 x 16 give the same |
| H6 something about the arm | **Refuted** | Arm and bench agree within 7 % |

### Physical or an artefact?

**Physically plausible, not a numerical artefact.** Solver, timestep and taxel grid do not matter, and an independent calculation gives the same. That does not prove that rubber
behaves so in detail: the reference shares the friction law and the spring layer. Two simplifications are known and pull in opposite directions. Real skin is coupled, which reduces the
turn by up to a third. Real rubber is softer in shear than assumed, which increases it by up to 3.5 times.

**Practical meaning:** to hold an object 6 mm off-centre within 0.05 rad this fingertip needs about a third more force than static friction asks for, or a slower lift.

A warning for reading results: the bench calls a lift `held` when the object has moved by at most 1 mm. It does **not** look at the angle. The object in
[offcentre_weak.mp4](media/offcentre_weak.mp4) counts as held and has turned by 19°.

---

# The plan, as written before Phase 04B

## The failure

With the pads beside the centre of mass, the arm needs more than 1.25 times the force that the brush model
predicts, and the search stopped there. The criterion was 0.90-1.10
([tactile_physics_validation.md](tactile_physics_validation.md#arm-one-check-fails)).

| Case (0.3 kg cuboid, friction 0.5) | Lever | Predicted grip | Measured |
| --- | --- | --- | --- |
| Pads 6 mm beside the centre | 6.0 mm | 6.86 N | above 1.25 times |
| Pads 14 mm beside the centre | 14.0 mm | 11.99 N | above 1.25 times |
| Centre of mass 6 mm off | 6.0 mm | 6.86 N | above 1.25 times |
| 0.5 kg bar, pitch 45° in 0.8 s | 17.3 mm | 19.15 N | above 1.25 times |

The object is not dropped. It **turns** by more than the permitted 0.05 rad (2.9°).

Known, from diagnosis after the failure:

- At 6 mm, the predicted force lets the object turn by 18°, 1.3 times that force by 3.0°, 1.5 times by 1.9°.
- With force and moment raised slowly on a held object, the patch gives way at 1.04-1.09 of the model.
- The brush model itself reaches 2.9° at 1.09-1.15 times the force at which it gives way. The prediction ignored that.

So there are at least two parts: an incomplete prediction and something about lift-off. **Which share belongs
to which has not been measured.**

## Hypotheses

| | Hypothesis | It predicts | It is wrong if |
| --- | --- | --- | --- |
| H1 | **Rotational compliance.** The skin turns elastically before it slips | Rotation at a given moment follows the torsional stiffness of the patch, about `k_t ∫ r² dA`, and reverses on unloading | Rotation remains after unloading, or does not scale with shear stiffness |
| H2 | **Lift-off is dynamic.** The load arrives in about 40 ms and the object overshoots | A lift ten times slower removes most of the excess over the brush model | The excess is the same in a quasi-static lift |
| H3 | **Partial slip ratchets.** The edge that slid does not slide back | Rotation grows in steps with each load cycle at constant peak moment | One cycle and ten cycles end at the same angle |
| H4 | **Patch geometry.** A curved tip has a small patch and little torque capacity | Capacity grows with patch radius (`2/3 μ N r` for even pressure, 0.59 for a parabolic one); flatter tips need less extra force | Tip radius has no effect at equal grip force |
| H5 | **Taxel coupling.** Eight taxels across sample the edge, which carries most of the moment, coarsely | 16 x 16 changes the ratio by more than 5 % | It does not |
| H6 | **The arm matters.** Wrist compliance or tilt adds rotation | The bench with the same lift profile gives a smaller ratio | Bench and arm agree within the bracket |

H1 and H2 together explain the numbers above and are the most likely. H6 comes first in time, because it decides
whether the rest can be done on the bench.

## Experiments

One factor at a time, from the same nominal case (0.3 kg, friction 0.5, lever 6 mm). Outcome in every run: rotation over
time, peak and final rotation, brush-model rotation under the *measured* force and moment, taxel states.

| | Factor | Levels | For |
| --- | --- | --- | --- |
| E1 | Where | Bench and arm, identical lift profile | H6 |
| E2 | Lift acceleration | Lift time 0.2 to 4 s, and quasi-static | H2 |
| E3 | Lever of the centre of mass | 0, 3, 6, 10, 14, 20 mm | H1, H4 |
| E4 | Grip force over predicted | 1.0, 1.1, 1.2, 1.3, 1.5, 2.0 | all |
| E5 | Shear stiffness, inertia matched | x 0.25, 1, 4 | H1 |
| E6 | Tip radius | 20, 40, 80 mm | H4 |
| E7 | Taxels | 8 x 8, 16 x 16 | H5 |
| E8 | Load cycles at constant peak | 1, 3, 10 | H3 |
| E9 | Unloading after the peak | back to zero moment | H1 against H3 |
| E10 | Timestep | 1, 0.5 ms | numerical check |

Torque capacity is measured directly on the rig as well: pure moment at constant normal force, against both closed
forms and the brush model. That separates the patch from everything around it.

About 150 bench and 40 arm episodes: under an hour on four cores.

## The new prediction, and how it will be judged

1. **Predict rotation, not only the limit:** the brush model driven by the force and moment *history* of a rigid
   lift, so that elastic rotation, partial slip and overshoot are inside the prediction.
2. **Write down the new check before running it**, with a band taken from the brush model's own discretisation error.
3. **Report it beside A2, not instead of it.** A2 stays in the tables as failed, with its original criterion of
   0.90-1.10 and 0.05 rad.
4. Judge it on cases that were not used to build it: other levers, masses and friction.

Possible outcomes, all acceptable: the fingertip follows the better prediction and may be proposed for the arm with a
documented grip margin for off-centre objects; it does not, and rigid pads stay; or the fingertip is right and 0.05 rad is
unsuitable for soft skin, which is a decision for the project's owner, not for this analysis.

**What will not be done:** raising stiffness until the check passes, loosening 0.05 rad or the band, dropping the
off-centre cases, or enabling the fingertip on the arm by default.

## Why it matters for slip detection

The utilisation used in Phase 04A covers tangential force, not moment. An object that turns in the grasp slips with
small total shear, so every detector built on force ratios is partly blind to it. The set `shift-twisting` measures
that ([detector_generalisation.md](detector_generalisation.md)).
