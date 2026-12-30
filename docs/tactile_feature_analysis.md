# Tactile features for slip: what works, what does not, and why a ball was difficult

Command: `tactile-bench study slip-diagnosis`. Tables: `results/phase_04/diagnosis_*.csv`.

## Why did separation fall from 0.97 to 0.72 to 0.60?

The metric of Phase 03, confirmed from its code: the probability that a random gross-slip sample ranks above a random
partial-slip sample taken above 80 % of the friction limit, pooled over 4 friction coefficients and 3 grip forces. That
is the area under the ROC curve; 0.5 is chance. The feature was *evenness*, the smallest over the largest local ratio of
shear to normal force. The same ramps were repeated here with one thing changed at a time.

![Diagnosis](figures/slip_diagnosis.png)

| Feature (ideal taxels) | Flat | Cylinder | Sphere |
| --- | --- | --- | --- |
| Evenness, as in Phase 03 | 0.97 | 0.62 | 0.60 |
| **Evenness, measured along the true contact normals** (privileged) | 0.97 | **0.98** | **0.98** |
| Uniformity, tilt removed, observable | 0.97 | 0.95 | **0.96** |
| Total shear over normal force | 0.63 | 0.61 | 0.58 |

**On a ball the information is there. The feature was wrong.** On a curved object the local contact normal tilts away from the
sensor axis, by up to 0.25-0.35 (slope) here. Part of the pressure then appears as shear, in opposite directions on opposite
sides, and swamps the pattern. The tilt grows linearly across the patch, so it can be estimated from the frame and removed,
without knowing the shape.

What else was tested:

| Factor | Effect | Verdict |
| --- | --- | --- |
| Resolution 16 x 16 | Sphere, evenness: 0.60 → 0.59. Uniformity 0.96 → 0.98, with errors 0.84 → 0.91 | **Not the cause**, but helps the corrected feature |
| Object radius 12 / 50 mm | Sphere, evenness: 0.14 / 0.71 | As tilt predicts. Below 0.5 the feature is misleading, not merely weak |
| Active taxels and patch size | 9 to 48 loaded taxels at 8 x 8 | Matters below about ten: uniformity 0.80 on a sphere with 9 taxels |
| Skin 4 x softer | Ideal: up to 1.00. With errors on a flat object: 0.60 | Softer skin spreads the same force over more taxels, each closer to the noise |
| Skin 4 x stiffer | Flat, evenness 0.74 | Too few taxels to see an edge |
| Fingertip radius 20 / 80 mm | Uniformity 0.91-0.98 ideal, 0.69-0.85 with errors | A flat fingertip is worse with errors, for the same reason as soft skin |
| Sampling at 100, 50, 20 Hz | No loss on these slow ramps | Not the cause here. Bandwidth costs *time*, see [latency](detection_latency_analysis.md) |

**The fall from 0.97 to 0.72 on a flat object is due to several errors, none dominant.** Alone: noise 0.81, hysteresis 0.84,
gain spread 0.87, quantisation 0.94. Bias and crosstalk do nothing (zeroing removes bias), and delay
does no harm to this metric, which ignores time. Leaving out any one of
them recovers at most 0.81. **More noise closes the window**: 10 mN per taxel leaves 0.66 of evenness and 0.71 of uniformity,
20 mN leaves 0.56 and 0.61.

So: mainly a *feature* problem on curved objects, a *signal-to-noise* problem on all, and a *resolution* problem only when
the patch has fewer than about ten taxels.

## The features

Computed online, per fingertip, then averaged over both. None uses friction, shape, mass or any truth.

| Group | Features |
| --- | --- |
| Aggregate | shear over normal force, its rate, its fluctuation |
| Distribution | `limit_use`, `uniformity`, `progress`, `evenness`, edge against centre, scatter and asymmetry of local ratios, moment, active taxels, shift of the centre of pressure |
| Distribution over time | rates of the first three, speed of the centre, who takes the latest shear increase |
| Control only | normal force: change, rate, fluctuation |

- **`uniformity`** compares the local ratios, with tilt removed. It tends to 1 when all taxels share one ratio.
- **`limit_use`** remembers the largest local ratio seen in this grasp. A sliding edge shows the friction coefficient, so this is
  *in-hand friction estimation*; the total ratio over it estimates how much of the limit is used. It assumes at least 0.2 until something slid.
- **`progress`** asks whether shear is proportional to pressure.

All normalised features are ratios. Doubling mass and grip leaves them unchanged.

## What each group adds

PR-AUC of the same logistic regression on the validation set, 95 % intervals over episodes. Chance is 0.055.

![Ablation](figures/detector_ablation.png)

| Inputs | Ideal | Moderate errors |
| --- | --- | --- |
| Aggregate only | 0.30 [0.24, 0.37] | 0.25 [0.19, 0.32] |
| Distribution only | 0.48 [0.40, 0.55] | 0.40 [0.30, 0.50] |
| All | 0.50 [0.43, 0.57] | 0.39 [0.29, 0.49] |
| All without rates of the distribution | 0.49 [0.41, 0.56] | 0.40 [0.30, 0.50] |
| All without `limit_use` | 0.48 [0.40, 0.54] | 0.39 [0.30, 0.47] |
| Control: normal force only | 0.18 [0.14, 0.21] | 0.09 [0.06, 0.12] |

- **Spatial information is what helps.** Rates and aggregate features add nothing measurable to it.
- No single feature is essential; they overlap.
- **The control is not at chance.** Disturbances shake the normal force, so it knows that something happened. It never warned of a
  single slip in time. Holding the normal force constant changes the other detectors hardly at all (PR-AUC 0.39 against 0.39), so
  they do not live off the solver's grip-force artefact.

## Single taxels

`local_limit_use` gives every taxel its share of the estimated limit. Against the true sliding state, tuning set:

| | Ideal | Moderate | High errors |
| --- | --- | --- | --- |
| PR-AUC, flat / cylinder / sphere (chance 0.06-0.09) | 0.50 / 0.52 / 0.36 | 0.25 / 0.28 / 0.24 | 0.14 / 0.18 / 0.18 |
| Precision at a share of 0.9 | 0.46 / 0.53 / 0.48 | 0.26 / 0.31 / 0.29 | 0.18 / 0.21 / 0.21 |

**With assumed errors, single taxels cannot be called sliding or not.** Only the pooled pattern is usable. Part of the shortfall is the
label: see [slip_ground_truth.md](slip_ground_truth.md#under-fast-loads-the-local-label-is-ambiguous).

## Features that failed

- **`progress`** reads "all sliding" after a load is taken away, although the grasp is safe: the skin keeps shear from the peak. PR-AUC
  0.05-0.06 on the tuning set, against a separation of 0.89-1.00 on rising ramps. **A feature tested on loading only is not tested.**
- **`uniformity`** has a milder form of the same weakness. `limit_use` was built to avoid it, yet uniformity was chosen on the
  tuning set.
- **`limit_use`** is blind to twisting and knows nothing before the edge first slides.
- Correcting for tilt with the shear itself instead of the local ratios was worse and was dropped.
- Smoothing over neighbouring taxels removes noise and the pattern with it ([signal_processing.md](signal_processing.md)).
