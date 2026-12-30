# Slip labels

Labels are privileged. They are computed in `analysis/slip_labels.py` from `PatchTruth` and
stored in `label/` channels. **No controller or detector may read them.**

## Definitions

"Slipped distance" is the path the object has travelled over a taxel tip, tangentially,
since the end of the grasp. It is integrated from the relative velocity at the contact.

| Term | Definition |
| --- | --- |
| No slip (`STICK`) | No loaded taxel has slipped 10 µm |
| Partial slip (`PARTIAL`) | At least one has, but not gross slip |
| Gross slip (`GROSS`) | All loaded taxels slide **at the same time** and have done so for 10 µm. Lasts until the object has rested (below 0.5 mm/s) for 20 ms |
| `slipped_fraction` | Share of loaded taxels that have slipped 10 µm |
| `active_fraction` | Share of loaded taxels moving faster than 0.05 mm/s now |
| Slip risk (`utilisation`) | Tangential force over the friction limit of the fingertip. A risk, not a slip |
| Displacement slip | Object moved 1 mm in the gripper: the outcome measure of Phases 01 and 02 |
| Grasp failure | The object is dropped (`dropped`), as in Phases 01 and 02 |

A grasp is in gross slip only if both fingertips are.

**A correction made on the way.** The first version called it gross slip when every loaded
taxel had slipped *at some time*. In one episode that was 0.4 s too early: under changing
load different taxels slide one after another while the grasp holds. Hence "at the same time".

## Why 10 µm

It is a hundredth of the displacement limit, and well above the 0.01 µm numerical drift of
a held object. 24 shear ramps past the limit, 5 thresholds:

| Threshold (µm) | Partial slip from (load / limit) | Gross slip from (load / limit) |
| --- | --- | --- |
| 2 | 0.22 | 1.015 |
| 5 | 0.24 | 1.017 |
| **10** | 0.26 | 1.020 |
| 20 | 0.31 | 1.025 |
| 50 | 0.45 | 1.033 |

The onset of **gross slip hardly depends on the threshold. The onset of partial slip does.**
It also depends on the grid. "Partial slip began at t" is a statement about a convention;
use `slipped_fraction` instead.

## Independence

Phase 04 will score detectors that read taxel forces. If labels came from forces, a
detector would be compared with its own input. So:

- labels use positions and velocities only. A test changes all forces and the label stays;
- sensor errors change frames, never labels;
- the friction coefficient does not enter the state. It enters `utilisation`, which is
  therefore a reference for risk, not a label.

**What remains shared.** Forces and motion come from one simulator with one Coulomb law: a
taxel slides exactly when its shear reaches `μ N`. The two criteria agree on 99.8 % of taxels.
Labels are independent of the *measurement*, not of the *physics*. A detector that inverts
Coulomb's law will look better here than on hardware, where friction varies over the patch,
with speed and with time.

## Can observations tell partial from gross slip?

A question about information, not a detector. One feature needs no friction coefficient:
the smallest over the largest shear-to-normal ratio of the well-loaded taxels. In gross slip
all are at the same limit, and it tends to 1. Separation is the chance that a gross-slip
sample scores higher than a partial-slip sample (0.5: no information).

![Separation](figures/slip_observability.png)

| Feature | Flat object | above 80 % load | Ball | above 80 % load |
| --- | --- | --- | --- | --- |
| Evenness, ideal taxels | 0.99 | **0.97** | 0.87 | **0.60** |
| Evenness, assumed sensor errors | 0.89 | 0.72 | 0.87 | 0.65 |
| Evenness, brush behind a load cell | 0.72 | 0.57 | 0.75 | 0.52 |
| Total shear over normal force, ideal | 0.77 | 0.63 | 0.80 | 0.58 |

- **On a flat object, ideal taxels separate the two almost completely.** A load cell does not,
  because the friction coefficient is unknown.
- **On a ball this feature nearly fails near the limit.** The ball tilts the local contact
  normals, so part of the normal force appears as shear.
- **Assumed sensor errors remove most of the advantage** in the region that matters.
- The brush behind a load cell adds nothing, as it must.

The feature was fixed in advance and not tuned. Better ones may exist; finding them is
Phase 04.

**Phase 04A found the cause and a better feature**: 0.96 on the same ball with ideal taxels, 0.84 with errors. See
[tactile_feature_analysis.md](tactile_feature_analysis.md).

## Under fast loads the local label is ambiguous

Checked in Phase 04A on 270 episodes with nine kinds of loading (`tactile-bench study slip-truth`):

| Check | Result |
| --- | --- |
| True friction utilisation at the gross-slip label | median 1.000, 80 % between 0.996 and 1.010 |
| Object displacement at that moment | median 0.29 mm, before failure at 1 mm |
| 20 ms at the limit without a gross-slip label | never |
| Resting taxels found at their friction limit (flat objects) | 3 % |
| **Sliding taxels found at their friction limit (flat objects)** | **81 %**; 92 % in slow overload, 51 % in pulses |

- **The gross-slip label is sound.**
- **The label of a single taxel is not, while the load changes quickly.** The 99.8 % above came from slow ramps. The skin also
  moves elastically, and in a pulse faster than the 0.05 mm/s that counts as sliding. Local results of Phase 04A are therefore a lower bound.
- The share of slipped taxels is lower than in the spring model by a median of 0.07, up to 0.37.
- **These labels belong to the coupled taxels.** The brush model gives a second, independent set of states but shares its assumptions with the first. Neither is a measurement.

## Preliminary episodes

`tactile-bench study labelled-episodes` records 30 bench episodes: three shapes, friction
0.35 and 0.6, five cases. They are a fixed grid and share nothing with the benchmark splits.

| Case | Loading | Outcome |
| --- | --- | --- |
| stable | none | 6 held |
| partial | ramp to 85 % of the spare friction | 6 held |
| overload | ramp to 125 % | 4 slipped, 2 dropped |
| pulse | 0.12 s pulse to 150 % | 4 slipped, 2 dropped |
| weak | grip at 90 % of the need | 6 dropped |

Gross slip is labelled 24 to 73 ms before the object has moved 1 mm. That interval is what an
early detector could win.

**Partial slip is present in every episode**, in 98 % of the carry of a stable grasp: the
lightly loaded edge slides under any load. "Is there partial slip?" is therefore a useless
alarm. How far it has progressed is the useful question.

Channels (`npz`, one row per 2 ms):

| Prefix | Content |
| --- | --- |
| `obs/tactile_` | time, normal, shear, valid: what a controller would get |
| `truth/taxel_` | normal, shear, slipped distance, sliding speed per taxel |
| `truth/` | object pose in the gripper, velocity, external wrench |
| `label/` | state per finger and object, both fractions, utilisation |

Files are written to `runs/tactile_episodes` and not committed (60 MB). The index
`results/phase_03/labelled_episodes.csv` has configuration and trace digests; the same
version of the code on the same platform reproduces them exactly.
