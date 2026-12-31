# Slip by turning: signals and detectors

## Rules, fixed before the dataset was recorded

The rules of [detector_evaluation_protocol.md](detector_evaluation_protocol.md) apply unchanged: sample labels, alarm, event classes, threshold
rule, moderate errors, episode-level intervals and the **criterion for a candidate** (80 % of warnable events in time, at most 2 false alarms per minute,
60 % for every shape). Additions for rotation:

| Term | Definition |
| --- | --- |
| Mobilised friction | Sum of the taxels' shear magnitudes over the sum of their friction limits. 1 when everything slides, in any direction. Replaces the utilisation, which ignores moments, for "warnable" and "near the limit" |
| Failure `F` | 1 mm of motion, **0.05 rad of turning**, or a drop. The turning can come *before* gross slip `G` |
| Warned before the turn | Second question, descriptive: does the alarm start at least 50 ms before `F`? |

**Data.** New scenarios with their own random stream: 162 to train, 108 to tune, 216 to validate once, and 108 with fingertip design 8. Nine loadings times
three shapes: centred and stable; off-centre and stable; off-centre and too weak; slow, sudden, short and cyclic moments; slow moment with shear; slow shear alone.
The validation set of Phase 04A is not used for any choice.

**Detectors.**

1. All detectors of Phase 04A, moderate design, **unchanged**.
2. D5 designed again by the same rules on the training and tuning sets of both phases: the effect of data alone.
3. **R1**: one index, the estimated mobilised friction, direction-free.
4. **R2**: D5 with rotational features.
5. Controls: aggregate forces; **aggregate forces and moment**, which a six-axis load cell would report without any taxel.

**Contact frame.** Phase 04A removed a plane from the ratio of shear to normal force. A curved surface tilts the contact by a field that is linear in the
position with a *symmetric* matrix (its curvature); turning produces the *antisymmetric* one. Removing only the symmetric part corrects spheres, cylinders
and any smooth surface, and leaves the turning visible.

**Primary comparison:** R2 against aggregate forces and moment, moderate errors, validation set: difference in precision-recall AUC and in warnings in time.

---

# Results

## What a moment looks like to the fingertip

Demonstrations with one grip (10 N), one friction (0.5) and one patch, loaded in proportion up to 1.3 times the limit: as a force, as a moment, and as both.
`turn_series.csv`, `turn_snapshots.csv`, `turn_stages.csv`. Ideal taxels.

![Patches](figures/turn_patches.png)

![Progression](figures/turn_progression.png)

Cuboid, at 50 % and 95 % of the friction in use:

| Quantity | | Force | Both | Moment |
| --- | --- | --- | --- | --- |
| Total shear force (N) | observed | 2.5 → 4.8 | 2.2 → 3.4 | **0.5 → 0.5** |
| Contact moment (mN m) | observed | 0 | 7.5 → 12.7 | 12.5 → 19.8 |
| Mean stretch of the skin (µm) | observed | 79 → 149 | 79 → 148 | 78 → 149 |
| Centre of pressure, loaded taxels | observed | unchanged | unchanged | unchanged |
| Pressure left against right | observed | unchanged | unchanged | unchanged |
| Uniformity (04A) | observed | 0.50 → 0.92 | 0.70 → 0.64 | **0 → 0** |
| Estimated mobilised friction (R1) | observed | 0.50 → 0.95 | 0.50 → 0.81 | 0.50 → 0.94 |
| Share of taxels sliding | truth | 0.39 → 0.88 | 0.44 → 0.88 | 0.50 → 0.97 |
| Turn (mrad) | truth | 0 | 14 → 83 | 25 → 149 |
| Displacement (mm) | truth | 0.10 → 0.27 | 0.10 → 0.41 | 0.03 → 0.10 |

- **Turning leaves the pressure alone.** Centre of pressure, contact area and asymmetry say nothing about a flat object. Everything is in the pattern of the shear.
- **The features of Phase 04A are blind to a pure moment**, because they project the shear on its mean direction. The total force is blind as well.
- **Under force and moment together the old uniformity is misleading**: it falls while slip approaches.
- **Slip starts at the edge in all three cases**, but the last sticking point moves *towards the side where force and moment cancel* if both act.
- Mobilised friction without a direction repairs this for force or moment alone. For both it stays 0.15 too low near the limit: the patch then turns about a point
  off its centre, and the estimate of friction from the edge suffers.
- The moment itself is measured well: 0.1-0.2 % error for slow loads with ideal taxels, about 2 % for sudden ones, 4-11 % with moderate errors.

### Different warning times

Same grasps, single runs, milliseconds:

| Shape | Load | 80 % of friction → gross slip | 80 % of friction → object lost (0.05 rad or 1 mm) | Turn at gross slip |
| --- | --- | --- | --- | --- |
| Cuboid, slow | Force | 274 | 304 | 0 |
| | Both | 210 | 80 | 194 mrad |
| | Moment | 180 | **-88** | 249 mrad |
| Sphere, slow | Force | 392 | 414 | 0 |
| | Moment | 278 | **-266** | 366 mrad |
| Cuboid, sudden | Force | 2 | 8 | 0 |
| | Moment | 16 | 0 | 153 mrad |

**The order is reversed.** A pulled object slips first and is lost shortly afterwards. A turned object passes 0.05 rad 0.1-0.5 s *before* gross slip, even before
80 % of the friction is in use. **For turning, a warning of gross slip comes too late by construction.** What has to be watched is the angle, and it follows from
the moment and the compliance of the skin, not from the approach to a limit.

### In the dataset

Validation set, 216 episodes, 24 per loading. Median milliseconds, from privileged truth (`turn_dataset.csv`):

| Loading | Gross slip | Object lost | 80 % → gross slip | 80 % → lost |
| --- | --- | --- | --- | --- |
| Slow shear | 12 | 11 | 198 | **232** |
| Slow moment and shear | 12 | 14 | 198 | 68 |
| Slow moment | 16 | 24 | 203 | **23** |
| Off-centre, too weak | 19 | 24 | 58 | 8 |
| Sudden moment | 24 | 24 | 34 | 2 |
| Short moment | 16 | 22 | 45 | 4 |
| Cyclic moment | 3 | 15 | 54 | -22 |
| Off-centre, stable by static theory | 2 | 6 | 27 | -2 |
| Centred | 0 | 0 | | |

**122 of 140 objects were lost before or without gross slip**, almost all of them by turning.

## Detectors on turning objects

![Detection](figures/turn_detection.png)

New validation set, moderate sensor errors, strict threshold, scored once. 104 gross slips, 63 of them warnable. 95 % intervals over episodes:

| Detector | PR-AUC | Warned in time, warnable | All | False alarms per minute | Worst shape |
| --- | --- | --- | --- | --- | --- |
| *Criterion* | | *at least 0.80* | | *at most 2* | *at least 0.60* |
| 04A D1, unchanged | 0.13 | 0.02 [0.00, 0.05] | 0.01 | 0.3 | 0 |
| 04A D3, unchanged | 0.20 | 0.05 [0.00, 0.10] | 0.03 | 1.1 | 0 |
| 04A D5, unchanged | 0.37 | 0.71 [0.60, 0.83] | 0.48 | **20.9** [16.7, 25.3] | 0.63 |
| D5, trained with turning | 0.40 | 0.46 [0.34, 0.58] | 0.30 | 2.4 [1.1, 4.0] | 0.38 |
| R1 mobilised friction | 0.45 | 0.27 [0.17, 0.38] | 0.16 | 1.3 [0.3, 2.5] | 0.17 |
| **R2 rotational** | **0.56** | 0.25 [0.15, 0.37] | 0.20 | 1.3 [0.0, 3.8] | 0.22 |
| Forces only | 0.12 | 0 | 0 | 0 | 0 |
| Forces and moment | 0.44 | 0.17 [0.09, 0.27] | 0.13 | 0.8 [0.0, 1.9] | 0 |
| Normal force | 0.09 | 0 | 0 | 0.3 | 0 |
| *True mobilised friction (privileged)* | 0.31 | 0.94 [0.87, 0.99] | 0.58 | 13.1 [10.0, 16.4] | |

**No detector meets the criterion. There is still no candidate for a trusted trigger.**

- **The detectors of Phase 04A do not transfer.** D3 is blind to turning. D5 raises 21 instead of 3 false alarms per minute, because turning is new to it.
- **Primary comparison, R2 against forces and moment: not decided.** PR-AUC +0.12 [-0.00, 0.24]; warnings among warnable events +8 points [0, 16]; among all events +7 [1, 13].
- **What matters most is the moment, not the taxels.** Adding it to the forces raises PR-AUC by 0.32 [0.24, 0.40]. A six-axis load cell would provide it.
- **R2 recognises slip better than the retrained D5** (+0.16 [0.11, 0.19]) **but warns less often in time** (-21 points [-32, -10]) at its threshold. Better ranking did not become better warnings.
- **Even true mobilised friction fails** the criterion with 13 false alarms per minute: many of these grasps are safe above 80 %.

### Does a warning come before the object is lost?

**Hardly ever.** Counting 0.05 rad, 1 mm or gross slip as the end, whichever is first, only 35 of 142 events can be warned of at all. Of all 142, the detectors warn
in time of:

| D5 of 04A | D3 of 04A, risk threshold | D5, trained with turning | R1 | R2 | Forces and moment | True mobilised friction |
| --- | --- | --- | --- | --- | --- | --- |
| 33 %, at 13 false alarms per minute | 14 % | 6 % | 4 % | **0 %** | 0 % | 22 %, at 10 per minute |

The new detectors were trained to announce *gross slip*, and for turning that is the wrong event. This is a fault of the target, not of the sensor. It was fixed before the
data were recorded and was therefore not changed.

### Other conditions

| | D5, trained with turning | R1 | R2 | Forces and moment |
| --- | --- | --- | --- | --- |
| Ideal taxels: warned / false alarms | 0.54 / 3.2 | 0.17 / 0.8 | 0.51 / 3.0 | 0.19 / 1.6 |
| High errors | 0.44 / 10.7 | 0.02 / 0.0 | 0.11 / 2.4 | 0.13 / 0.5 |
| 5 % random dropout | 0.86 / **183** | 0.71 / 3.2 | 0.97 / **78** | 0.19 / 1.1 |
| 6 dead taxels | 0.56 / 3.2 | **0.81 / 3.8** | 0.49 / 2.4 | 0.14 / 1.3 |
| Flatter fingertip (design 8) | 0.50 / 7.1 | 0.17 / 0.0 | 0.43 / 8.5 | 0.27 / 7.6 |

- **Regressions with many features break under dropout.** The single index R1 does not.
- **Thresholds do not transfer to another fingertip**, except that R1 stays silent.

### Shapes and the corrected contact frame

| Strict: warned / false alarms / PR-AUC | Flat | Cylinder | Sphere |
| --- | --- | --- | --- |
| 04A D3 | 0.08 / 0.0 / 0.31 | 0.00 / 0.8 / 0.27 | 0.08 / 2.6 / 0.05 |
| D5, trained with turning | 0.38 / 3.1 / 0.50 | 0.44 / 2.3 / 0.54 | 0.67 / 1.7 / 0.33 |
| R1 | 0.17 / 0.8 / 0.69 | 0.37 / 0.8 / 0.53 | 0.25 / 2.6 / 0.18 |
| R2 | 0.25 / 0.8 / 0.66 | 0.22 / 0.0 / 0.63 | 0.33 / 3.5 / 0.44 |

Removing the symmetric part of the tilt works for flat and cylindrical objects. **Spheres remain the hardest** and cause most false alarms of R1 and R2.
Only 12 to 27 warnable events per shape: these shares are uncertain by 20 to 30 points.

**Cost:** R2 needs 0.7 ms per update (99 % below 1.1 ms) of a 2 ms period.

## Is it actionable?

**Not reliably.** A moment is visible long before gross slip and is measured well. But the object is usually lost by *turning*, which starts at the first load, not at a limit.
Waiting for a slip warning is the wrong strategy for turning. A controller that keeps the grip in proportion to the measured moment from the start does not need the warning.

**What a next attempt should change**, on new data: train for the loss of hold; estimate the *angle* from moment, normal force and a calibrated stiffness; train with dropout.

