# Phase 04A report

Slip detection and signal processing, on the bench only. Completed 2026-12-30. Simulation only.

## 1. Summary

- **No detector met the criterion fixed in advance** (at least 80 % of warnable events warned of in time, at most 2 false alarms per
  minute, at least 60 % for every shape). **There is no qualified candidate for Phase 05.**
- **Distributed sensing recognises slip better than total force:** precision-recall AUC 0.39 against 0.25, difference 0.14
  [0.05, 0.23], with assumed sensor errors.
- **Slow overloads can be seen coming, sudden ones cannot.** The most sensitive detector warned of 37 of 40 slow events at least 50 ms ahead, at 11 false
  alarms per minute, and of 1 of 72 others. Most of those give no measurable sign in time.
- **The ball was a feature problem.** Its curvature tilts the local contact. With the tilt removed, separation rises from 0.60 to 0.96.
- 1080 labelled episodes, seven detector families, 17 sensor conditions, 11 shifted sets, all scored by a protocol written first.

### The six questions

| Question | Answer |
| --- | --- |
| Does distributed tactile information improve slip detection over aggregate force measurements? | **Yes for recognising slip, only slightly for useful warnings.** PR-AUC +0.14 [0.05, 0.23]; events warned in time +5 points [2, 10] at the strict threshold, from 0 to 5 % |
| Can partial slip be detected early enough to permit corrective action? | **Only if the load rises slowly, and not yet reliably.** Partial slip itself starts about a second early but is present in safe grasps too. 35 % of gross slips were near the limit for 50 ms before. The best detector caught 36 % of those in time at 4 false alarms per minute, or 92 % at 11 |
| How much does sensor uncertainty reduce performance? | **PR-AUC falls by about a fifth (all features) to a third (distribution)** with moderate errors. High errors or random dropout make the statistical detector useless |
| Why is spherical-object detection difficult? | **The contact normals tilt, so pressure appears as shear.** Not resolution: 16 x 16 taxels did not help the old feature. Remaining: false alarms on spheres are more frequent |
| Can a shared detector generalise across geometries? | **In ranking, mostly. In thresholds, no.** Trained without spheres, D5 loses 0.10 PR-AUC there. One threshold gives 0.7 false alarms per minute on flat objects and 9.4 on spheres |
| Is the evidence sufficient to justify adaptive grip-force experiments? | **Not for a detector that triggers a reaction and is trusted.** It is enough for a *bench experiment* that measures whether imperfect warnings help, with false alarms priced as extra grip force. That is a decision for the project's owner |

## 2. Dataset

[detector_evaluation_protocol.md](detector_evaluation_protocol.md), `slip_dataset.csv`

| Set | Episodes | Gross slip | Warnable | Use |
| --- | --- | --- | --- | --- |
| train | 162 | 82 | 27 | Fit |
| tune | 108 | 53 | 16 | Choose filters, constants, thresholds |
| validate | 216 | 112 | 39 | Reported result, scored once |
| 11 shifted sets | 54 each | 25-47 | 0-10 | One factor outside the training range |

Nine loadings, balanced: stable, partial slip only, marginal, slow overload, pulse, shock, step, load cycles, too weak a grip. Three shapes.
Mass, friction and grip vary continuously. Splits are by scenario with separate random streams. Sensor errors are applied to the same recordings, so conditions are
paired. **The held-out controller split was not opened.**

## 3. Labels

[slip_ground_truth.md](slip_ground_truth.md#under-fast-loads-the-local-label-is-ambiguous)

Gross slip is labelled from motion. At that moment the true friction utilisation, which the label does not use, is 1.000 (median; 80 % between
0.996 and 1.010). **The label of single taxels is ambiguous under fast loads**: 81 % of sliding taxels are at their limit.

**Not independent of the physics:** one Coulomb law produces force and motion. All results are optimistic in that respect.

## 4. Detectors

[slip_detection_algorithms.md](slip_detection_algorithms.md)

D0 object motion (privileged) · D1 force ratio · D2 its rate · D3 shear distribution · D4 distribution and rate · D5 logistic
regression on 18 features · control on the normal force. No detector sees friction, mass, shape or any label.

## 5. Results

![Performance](figures/detector_performance.png)

Validation, moderate errors, 95 % intervals over episodes:

| Detector | AUROC | PR-AUC | Threshold | Warned in time, warnable events | False alarms per minute |
| --- | --- | --- | --- | --- | --- |
| D1 | 0.58 | 0.23 [0.16, 0.31] | strict | 0.03 [0.00, 0.09] | 1.0 [0.0, 2.2] |
| | | | risk | 0.31 [0.16, 0.46] | 3.4 [1.5, 5.6] |
| D2 | 0.67 | 0.15 [0.12, 0.18] | both | 0 | 0.5 |
| **D3** | 0.64 | 0.28 [0.20, 0.36] | strict | **0.36** [0.21, 0.51] | 4.1 [2.3, 6.4] |
| | | | risk | **0.92** [0.83, 1.00] | 11.4 [8.4, 14.6] |
| D4 | 0.65 | 0.21 [0.17, 0.26] | both | 0 | 0.7 |
| **D5 all** | **0.74** | **0.39** [0.29, 0.49] | strict | 0.15 [0.05, 0.29] | 2.9 [0.7, 6.4] |
| | | | risk | 0.44 [0.29, 0.60] | 7.3 [3.7, 11.6] |
| D5 aggregate | 0.62 | 0.25 [0.19, 0.32] | both | 0 | 0 |
| Control | 0.57 | 0.09 [0.06, 0.12] | both | 0 | 0.2 |
| *Known friction (privileged)* | 0.67 | 0.43 [0.36, 0.50] | 80 % | 0.97 [0.92, 1.00] | 22.4 [18.3, 26.5] |

"Strict" counts every false alarm and alone decides about candidates. Precision, recall, F1 and all other metrics are in `detector_validation.csv`.

- **Best at recognising slip: D5**, ideal (0.50) and moderate (0.39). Spatial features alone do as well (0.40).
- **Most useful warnings: D3**, with the most false alarms.
- **Fewest false alarms: the detectors that hardly ever alarm.** That is no merit.
- **Rates of change were worthless as warnings** (D2, D4): they peak when slip begins.
- **D3 is not shown to beat the aggregate regression in PR-AUC** with errors: +0.03 [-0.04, 0.10].
- **Even knowing the friction coefficient does not meet the criterion.** Many grasps here are safe at more than 80 % of their limit.

![Curves](figures/detector_curves.png)

### By shape

| D3 / D5, strict | Warned in time, warnable | False alarms per minute | PR-AUC |
| --- | --- | --- | --- |
| Flat | 0.21 / 0.14 | 0.7 / 0.7 | 0.39 / 0.44 |
| Cylinder | 0.23 / 0.08 | 2.2 / 2.2 | 0.31 / 0.38 |
| Sphere | 0.67 / 0.25 | 9.4 / 5.8 | 0.26 / 0.37 |

12-14 warnable events per shape: the intervals are about ±0.25 wide.

## 6. Time

[detection_latency_analysis.md](detection_latency_analysis.md)

![Example](figures/slip_detected.png)

- 80 % of the limit was passed a median of 170-190 ms before slow gross slips, 6-19 ms before sudden ones.
- The simulated bench needs about 20 ms from alarm to 90 % of a force step. Hardware will need more.
- **Share of all 112 events that leave 50 ms: D3 13 % (strict), 34 % (risk); D5 5 % and 16 %.**
- After onset, detection takes about 10 ms, against 11-52 ms until the object has moved 1 mm.

## 7. Signals, features, robustness

- **Filtering does not help**, and lag costs more than noise. Smoothing over neighbours harms ([signal_processing.md](signal_processing.md)).
- **What helps is the distribution**, not its rate and not the aggregate signals ([tactile_feature_analysis.md](tactile_feature_analysis.md)).
- **Thresholds do not transfer** to rougher objects, stiffer skin or smaller patches ([detector_generalisation.md](detector_generalisation.md)).
- Cost per update: D1 12 µs, D3 and D5 about 0.6 ms of a 2 ms period.

## 8. Videos

With moderate errors and D3 at the risk threshold, on examples made for illustration and not part of any set. Detector output on the left, simulation truth on the right.

- [Slow overload](media/slip_detected.mp4): alarm 242 ms before gross slip.
- [Load held just below the limit](media/slip_near_limit.mp4): alarm although gross slip never comes.
- [Sudden pull](media/slip_sudden.mp4): alarm 12 ms after onset.

## 9. Engineering

- **408 tests pass**, up from 321; the earlier ones are unchanged. Coverage 85 % (it was 87 %; the long study runs are only partly covered), 96 % or more
  for every file in `detection/`. Ruff, format and mypy (strict) are clean.
- New: `detection/` (no privileged import, tested), seven studies, nine documents. No new dependency.
- Tests cover causality of filters, equality of online and batch detection, separation of truth, disjoint splits, deterministic recording, event rules and
  numerical edge cases.
- **Contact, solver, sensor and fingertip code is unchanged**, as are all results of Phases 01 to 03.
- Results come from clean checkouts; each summary file names its commit.
- 26 commits, one coherent change each. That leaves room for Phase 04B within the planned 30 or so.

## 10. What failed

- **The criterion**, by every detector.
- **`progress`**, the first distribution index: near perfect on rising ramps, useless after unloading.
- **D5 with random dropout**: over 200 false alarms per minute.
- **The thresholds of D3 and D5** met 2 false alarms per minute on the tuning set and 4.1 and 2.9 on validation.
- **A video option that did nothing.** The first detector videos showed an ideal sensor although errors had been requested. Found by looking at the frames,
  fixed, tested, rendered again. No study used that path.

**Changes to the protocol:** four before any validation result, all listed there. One analysis was added afterwards, on where false alarms
come from. It changed no detector.

## 11. Limitations

1. Simulation with independent springs and one friction coefficient. No elastomer, no hardware.
2. Sensor errors are assumptions. Conclusions change sign between moderate and high.
3. 39 warnable events: shares are uncertain by ±10 to 15 points, by shape by ±25.
4. The mix of loadings was chosen, not observed in an application. **False alarms per minute and shares of all events depend on it.**
5. The validation set has now been seen. Further development needs a new one.
6. Off-centre and twisting grasps are poorly covered, and the arm check A2 of Phase 03 is still failed.

## 12. Recommended for Phase 04B

[offcentre_grasp_investigation.md](offcentre_grasp_investigation.md): six hypotheses, experiments that separate them, and a new prediction judged beside the failed
check, not instead of it. Not started.

## 13. Recommended for Phase 05, if approved

**Nothing qualifies, so nothing is recommended as a finished detector.** To study whether imperfect warnings are of use:

1. **D3** at the risk threshold: the only one that sees most slow overloads. Its cost is frequent unnecessary tightening.
2. **D5, spatial features only**: 0.7 false alarms per minute, 21 % of warnable events. Not robust to dropout.
3. **D1** as the baseline that any tactile detector must beat, and **known friction** as the reference.

Before that, on new data: a rule for lift-off, a feature that forgets old peaks, dropout in training. **And a grip reserve for sudden loads, since no detector sees
them coming.** The right test is not detection but outcome: objects held per newton of grip, against a constant grip of the same mean force.
