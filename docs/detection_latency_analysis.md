# How much time does a warning leave?

Tables: `detector_leads.csv`, `detector_margins.csv`, `grip_response.csv`, `false_alarms.csv` in `results/phase_04`. Validation set, 112 gross slips.
**A warning in time is not a prevented drop. Whether a grip controller can use it is a question for Phase 05.**

## What physics allows

Median milliseconds, from privileged truth:

| Loading | First taxel slips → gross | 80 % of limit → gross | Gross → failure (1 mm) |
| --- | --- | --- | --- |
| Overload, slow | 1250 | **170** | 40 |
| Marginal, slow | 1344 | **190** | 52 |
| Sudden step | 750 | **6** | 11 |
| Shock | 791 | **19** | 18 |
| Too weak a grip from the start | 12 | **8** | 28 |

![Precursors](figures/slip_precursors.png)

- **Partial slip starts very early and says little.** Lift-off alone makes the edge slide in nearly every safe grasp. What announces gross slip is
  that it *spreads*, and that happens near the limit.
- **Only 39 of 112 gross slips (35 %) were near the limit for 50 ms beforehand.** For the other 73 nothing useful could be measured in time, by any sensor.
  A sudden pull must be met by a grip reserve or by a reaction after onset, before 1 mm (11-52 ms).

## What a reaction needs

| Step | Time | Source |
| --- | --- | --- |
| Sensor delay | 10 ms | Assumed. Already contained in all results with moderate errors |
| Filter | 0-15 ms | Measured. Already contained |
| Second sample to confirm | 2 ms | By design. Already contained |
| Computation | 0.6 ms, 99 % below 1.2 ms | Measured, Python on one core of a cloud machine |
| Next control update | up to 2 ms | 500 Hz |
| Grip force, 50 % / 90 % of a step | 2-4 / 10-16 ms | Measured **on the simulated bench**, an ideal actuator |

After the alarm, the bench needs about **20 ms**. That is a lower bound for hardware. Hence four requirements: **20 ms** (this bench), **50 ms** (the protocol, a
fast gripper), **100 ms** (a slower drive) and **300 ms** (the order of the 273 ± 83 ms reaction delay reported for a real hand by
Ayral et al. [11 in the review](slip_detection_research.md)). The gripper of the Panda has not been measured here.

## What the detectors leave

Share of events with at least this much time, moderate errors:

| Detector, threshold | 20 ms | 50 ms | 100 ms | 300 ms | False alarms per minute |
| --- | --- | --- | --- | --- | --- |
| D3, strict: all / warnable | 0.29 / 0.79 | 0.13 / 0.36 | 0.03 / 0.08 | 0 / 0 | 4.1 |
| D3, risk | 0.35 / 0.95 | 0.34 / **0.92** | 0.18 / 0.46 | 0.01 / 0.03 | 11.4 |
| D5 all, strict | 0.14 / 0.31 | 0.05 / 0.15 | 0.01 / 0.03 | 0 / 0 | 2.9 |
| D5 all, risk | 0.24 / 0.59 | 0.16 / 0.44 | 0.05 / 0.13 | 0 / 0 | 7.3 |
| D1, risk | 0.15 / 0.41 | 0.12 / 0.31 | 0.04 / 0.10 | 0 / 0 | 3.4 |
| Known friction (privileged) | 0.37 / 0.97 | 0.35 / 0.97 | 0.33 / 0.92 | 0.03 / 0.08 | 22.4 |

![Warning times](figures/warning_times.png)

By loading, D3 at the risk threshold warned in time of **37 of 40 slow** overloads and marginal grasps, **1 of 48 sudden** ones, and
**0 of 24** grips that were too weak from the start.

**Slip that has begun is recognised quickly.** D5 (all) raised its alarm before failure in 65 % (strict) and 83 % (risk) of events, typically within
10 ms of onset. With ideal taxels it is 97-100 %.

**No detector leaves 300 ms**, and neither does physics: a gripper with a reaction time of that order cannot use these warnings.

## Where the false alarms come from

Validation set, moderate errors, counts in about four minutes of scored time:

| | D3 strict | D3 risk | D5 strict | D5 risk |
| --- | --- | --- | --- | --- |
| Truly above 80 % of the limit | 4 | 19 | 3 | 7 |
| **During lift-off** (first 150 ms, below 80 %) | 0 | **15** | 4 | **14** |
| Later, below 80 % | 13 | 13 | 5 | 9 |
| All | 17 | 47 | 12 | 30 |

- **Lift-off is the largest avoidable source** at the risk thresholds: the load arrives within tens of milliseconds and every rate is large.
- Of the 13 later ones of D3 at the strict threshold, 11 are on spheres, 5 of them under load cycles, where the skin keeps the pattern of an earlier peak.
- All 9 later ones of D5 at the risk threshold come from **two episodes** in which the alarm flickers, one of them a stable grasp of a sphere.

This analysis was made after the validation. No detector was changed. The obvious remedies (a separate rule for lift-off,
a feature that forgets a peak) need a **new** validation set.
