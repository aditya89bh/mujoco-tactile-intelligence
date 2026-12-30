# Off-centre grasps on the compliant fingertip: investigation plan

**Status: open.** Check A2 of Phase 03 failed and is still failed. Nothing about the arm, the fingertip or
the criterion was changed in Phase 04A. This is a plan for Phase 04B and starts only after approval.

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
