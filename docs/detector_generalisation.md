# Do the detectors generalise?

Every detector keeps its filter, weights and threshold. Tables: `detector_conditions.csv`, `detector_shifts.csv`, `detector_geometry_transfer.csv`.
Each shifted set has 54 episodes with 25-30 gross slips, but **only 4-10 warnable ones**, so shares of those are rough.

## Sensors

![Sensors](figures/detector_sensors.png)

Designed for moderate errors, tested on others. PR-AUC, and false alarms per minute at the strict threshold:

| Condition | D1 | D3 | D5 all |
| --- | --- | --- | --- |
| Ideal | 0.29, 0.2 | 0.38, 6.1 | 0.49, 1.2 |
| Low | 0.26, 1.0 | 0.30, 5.6 | 0.45, 0.7 |
| **Moderate** | 0.23, 1.0 | 0.28, 4.1 | 0.39, 2.9 |
| High | 0.17, 1.5 | 0.21, 0.2 | **0.14, 17.5** |
| Crosstalk alone | 0.28, 2.2 | 0.30, **26.5** | 0.48, 1.5 |
| Dropout 5 % per sample | 0.29, 0.5 | 0.37, 7.1 | **0.18, 233** |
| 6 dead taxels | 0.29, 0.2 | 0.38, 6.3 | 0.50, 1.5 |
| Combined | 0.22, 1.5 | 0.21, 4.6 | **0.11, 305** |

- **Moderate errors cost D5 about a fifth of its PR-AUC** against ideal taxels (0.50 to 0.39, each with its own design), and D3 a third.
- **The statistical detector is brittle.** It is the best where it was designed and collapses below the force ratio with high errors or random
  dropout, giving an alarm several times per second. It never saw a taxel vanish in training.
- Taxels that are dead *from the start* do no harm.
- D3 depends on crosstalk being present: its threshold was set with neighbours blurred together.
- 20 ms of extra delay costs D5 0.08 of PR-AUC; sampling at 50 Hz costs 0.05.
- Holding the normal force constant changes nothing (0.39 and 0.39).

## Physics

![Shifts](figures/detector_shifts.png)

Moderate errors. PR-AUC, and false alarms per minute at the strict threshold:

| Set | D1 | D3 | D5 all |
| --- | --- | --- | --- |
| Validation, for comparison | 0.23, 1.0 | 0.28, 4.1 | 0.39, 2.9 |
| Lower friction | 0.34, 0 | 0.35, 1.0 | **0.61**, 0 |
| **Higher friction** | 0.47, **30.9** | 0.24, 5.8 | 0.38, 15.5 |
| Heavier | 0.20, 0 | 0.32, 1.0 | 0.38, 0 |
| Softer skin | 0.25, 0 | 0.40, 0 | 0.41, 1.0 |
| **Stiffer skin** | 0.20, 0 | 0.20, 10.6 | 0.28, **16.4** |
| Stronger curvature | 0.20, 2.9 | **0.42**, 5.8 | 0.21, 6.8 |
| Blunter fingertip | 0.14, 0 | 0.43, 0 | 0.50, 3.0 |
| **Smaller patch** | 0.22, 1.0 | 0.27, 8.5 | **0.13**, 15.2 |
| Shaking | 0.23, 2.1 | 0.29, 9.2 | 0.24, 3.1 |
| Twisting | 0.16, 0 | 0.09, 3.5 | **0.70**, 6.9 |
| Friction uneven over the patch, ±25 % | 0.10, 4.6 | 0.30, 0 | 0.46, 0 |

- **The threshold of the force ratio is a friction coefficient in disguise.** On rougher objects it alarms in safe grasps 31 times per minute;
  on slippery ones it warned of none.
- **D3 is affected less by friction** (1.0 to 5.8), as intended. Its weak point is skin and patch size.
- **Fewer taxels under load hurt most**: stiffer skin and smaller patches multiply the false alarms of D5 by five.
- **Twisting is seen only by D5.** Neither the total ratio nor `uniformity` responds to a moment; 55 % of these slips were warned of in time, at 6.9 false alarms per minute.
- **At the strict threshold the share warned in time falls to zero** in several shifted sets, also where PR-AUC holds up. Ranking
  transfers better than thresholds.
- Uneven friction, meant to break the common Coulomb law, did not reduce PR-AUC of D3 or D5. With ±25 % that is weak evidence, not proof.

## Shapes: shared or one per shape?

PR-AUC, moderate errors:

| Tested on | Detector | Designed on all shapes | This shape only | **The other two only** |
| --- | --- | --- | --- | --- |
| Flat | D3 | 0.39 | 0.39 | 0.39 |
| | D5 | 0.44 | 0.44 | 0.39 |
| Cylinder | D3 | 0.31 | 0.30 | 0.41 |
| | D5 | 0.38 | 0.34 | 0.43 |
| Sphere | D3 | 0.26 | **0.42** | 0.26 |
| | D5 | 0.37 | 0.30 | 0.27 |

- **One shared detector ranks as well as one per shape**, except D3 on spheres, where the rule picks another index.
  For D5 more data beat matching data.
- **An unseen shape costs D5 up to 0.10**, on spheres. The tilt correction carries over; the calibration of the threshold does not.
- **Thresholds are the problem.** At the shared strict threshold D3 gives 0.7 false alarms per minute on flat objects and 9.4 on spheres.

No intervals were computed for this table; differences below about 0.1 should not be interpreted.
