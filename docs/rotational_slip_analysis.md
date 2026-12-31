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
