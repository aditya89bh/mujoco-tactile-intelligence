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
