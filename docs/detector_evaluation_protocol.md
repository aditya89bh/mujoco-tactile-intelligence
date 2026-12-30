# How slip detectors are evaluated

Fixed before the dataset was recorded and before any detector was written. Changes are
listed at the end with their reason; none may be made after a validation result was seen
without saying so.

## What is to be detected

**Target: gross slip, before it starts.** Partial slip is present in 98 % of a stable carry
([slip_ground_truth.md](slip_ground_truth.md)), so an alarm on "some partial slip" is useless.

| Term | Definition, from privileged motion only |
| --- | --- |
| Partial-slip onset `P` | First taxel of the grasp has slipped 10 µm |
| Advanced partial slip `A` | Half of the loaded taxels have slipped 10 µm (mean of both fingertips) |
| Gross-slip onset `G` | First time all loaded taxels of both fingertips slide together (Phase 03 label) |
| Failure `F` | Object moved 1 mm in the pad plane, or was dropped, whichever is first |
| Slip risk | Friction utilisation. **Not a label.** Used only to sort false alarms and to say which events could be warned of |

An episode is scored from the start of the lift to `F`, or to the end of the hold. Only the first
gross slip counts; what follows it is not independent.

## Two levels that must not be mixed

**Samples** (every 2 ms). Positive: gross slip now, or within the next **100 ms**. All other samples are
negative. AUROC, precision-recall AUC, precision, recall, F1, false-positive rate.

**Events.** An alarm starts when the score has been at or above its threshold for 2 samples, and
ends when the score falls below 0.9 of it. Alarms less than 50 ms apart are one.

| Class | Rule |
| --- | --- |
| Warned in time | An alarm starts between `G` - 500 ms and `G` - 50 ms |
| Warned late | It starts within the last 50 ms before `G` |
| Detected after onset | It starts between `G` and `F` |
| Missed | None of these |
| False alarm | An alarm starts before `G` - 500 ms, or anywhere in an episode without gross slip |

An alarm that is already on when the window opens is a false alarm, and does **not** count as a detection.
Otherwise a detector that never switches off would score perfectly. False alarms are
divided by the scored time outside the window. They are also reported split by whether the
true utilisation was at least 0.8 at that moment: a warning close to the limit is wrong here, but harmless.

The required 50 ms and the alternatives 20, 100 and 300 ms are motivated in
[detection_latency_analysis.md](detection_latency_analysis.md). **Some events cannot be warned of**:
an event is *warnable* if the true utilisation passed 0.8 at least 50 ms before `G`. Results are given for all
events and for warnable ones.

## Data

Bench only, compliant fingertip, simulated. Splits are by scenario; each has its own random stream, separate
from the controller splits, of which the held-out part stays closed.

| Set | Episodes | Use |
| --- | --- | --- |
| train | 162 | Fit the statistical detector, study features |
| tune | 108 | Choose filters, constants and thresholds |
| validate | 216 | Same distribution. Used once, for the reported result |
| shift-* | 54 each | One factor outside the training range: friction, mass, skin stiffness, curvature, object size, disturbance profile, friction varying over the patch |

Nine loading cases and three shapes are balanced within every set. The labels come from the simulation, not from the case.

## Sensor conditions

Ideal and **moderate** (the assumed errors of Phase 03) are design conditions: filters, coefficients and thresholds
are chosen for each. All other conditions (low, high, single errors, one combination) are evaluated with the
detector designed for moderate errors, unchanged.

## Choices made on the tuning set, by rule

1. Filters, constants and the penalty of the statistical detector: highest precision-recall AUC on samples.
2. Threshold: the largest share of events warned in time, with at most **2 false alarms per minute**. Ties go to the
   higher threshold. If no threshold satisfies the limit, the one with fewest false alarms is used and the detector is
   reported as not qualified.

## Detectors

| | Input |
| --- | --- |
| D0 | Privileged object motion. Diagnostic reference, not deployable |
| D1 | Total shear over total normal force |
| D2 | Its rate of change |
| D3 | Distribution of shear over the taxels |
| D4 | D3 and its rate of change |
| D5 | Logistic regression on all features; also on aggregate features only, for comparison |
| Control | Logistic regression on the normal force only. It must fail, or a solver artefact is being used |

## Questions decided in advance

- **Primary comparison:** D5 with all features against D5 with aggregate features, moderate errors, validation set:
  difference in precision-recall AUC and in the share of events warned in time. Same training, same rule.
- **A detector is a candidate for Phase 05** if, with moderate errors on the validation set, it warns in time of at
  least 80 % of warnable events, with at most 2 false alarms per minute, and of at least 60 % for every shape.
- Intervals are 95 %, from 2000 resamples of whole episodes; differences resample pairs.
- Everything else is descriptive.

## Known weakness

Labels come from motion and inputs from forces, but one Coulomb law produces both. A feature that tests whether shear
is proportional to pressure is nearly that law. `shift-patchy` (friction varies by ±25 % between taxels)
measures how much depends on it. It cannot replace hardware.

## Changes

**1. A second sample metric, added after looking at the training set and before any validation result.** In a sudden
push the 100 ms before gross slip include time in which the push has not begun. Those samples are
positive, but nothing can detect them, so even a perfect detector stays far from 1. The metric above is kept.
"Visible" results additionally leave out positive samples from before the true utilisation passed 0.8.

**2. Bootstrap intervals of sample metrics use every fifth sample** (10 ms), for speed. Neighbouring samples are nearly
identical. Point estimates use all.

**3. The distribution index of D3 and D4 is one of the constants chosen on the tuning set.** The first index
("progress") was found to fail after unloading, on training episodes. See
[tactile_feature_analysis.md](tactile_feature_analysis.md).

**4. A second operating point, "risk", added after looking at the tuning set and before any validation result.** At
useful thresholds most false alarms were raised while the grasp truly used 80 % or more of its friction, which
the dataset provokes on purpose. For a grip controller that is a wanted warning. "Risk" uses the same threshold rule
but counts only *unjustified* alarms, those raised below 80 %. **The rule above ("strict") stays the primary result and the
only one that decides about Phase 05 candidates.** The true utilisation covers forces, not twisting moments, so
"unjustified" is not meaningful in `shift-twisting`.

## Weaknesses seen in the results

Nothing was changed for these. They are listed for the next protocol.

- **The strict criterion may be out of reach by design.** The dataset holds many grasps safely at 80-95 % of their limit. A reference
  that knows the friction coefficient and warns at 80 % raises 18 false alarms per minute.
- **"Ties go to the higher threshold" leaves no reserve.** Several detectors met 2 false alarms per minute on the tuning set and not on validation.
  With few warnable events (16 in tuning, 39 in validation) thresholds are chosen coarsely.
- **Precision-recall AUC and warnings in time are different goals.** The first rewards recognising slip that has
  begun. It chose detectors that are good at that.
