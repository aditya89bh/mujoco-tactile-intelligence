# Phase 05 report

Adaptive control of the grip force. Completed 2026-12-31. Simulation only, on the gripper bench with the compliant fingertip.

All forces are **normal force of one finger**. "Kept" means: still held after 1.9 s, moved at most 1 mm and turned at most 0.05 rad (3°).

## 1. Summary

- **Continuous tactile control helps a little.** At the same mean force it keeps 73.6 % of the objects, a fixed force 70.0 %: **+3.6 points [0.8, 6.5]**. This is demonstrated, but it is
  less than the 10 points set in advance as the smallest gain that matters. At high force the sign turns round.
- **The pattern of the taxels has not demonstrated any gain over their totals:** -1.5 points [-3.3, 0.2].
- **Squeezing when a slip detector warns is worse than the same squeezes at borrowed times:** -1.5 points [-2.6, -0.6]. The warnings come when the object has already moved too far.
- **The missing ingredient is time.** An oracle that knows the load 0.2 s ahead keeps 94.8 % at that force and needs about half the force for the same reliability. Told the same
  things 50 ms late, it loses most of its advantage (exploratory).
- **The compliant fingertip and these controllers are not ready for the arm.** No detector is ready for operational safety use.

### The three questions fixed in advance

At 10.89 N, where the fixed force kept 70 % of the tuning set. 270 new scenarios, 10 000 bootstrap samples, p-values corrected for three questions (Holm).

| | Comparison | Kept | Difference [95 %] | p | Demonstrated? | Within ±10 points? |
| --- | --- | --- | --- | --- | --- | --- |
| P1 | C3 aggregate - C1 | 73.6 - 70.0 % | **+3.6 [0.8, 6.5]** | 0.024 | **Yes** | Yes |
| P2 | C3 distributed - C3 aggregate | 72.2 - 73.6 % | -1.5 [-3.3, 0.2] | 0.086 | **No** | Yes |
| P3 | C2 distributed - its yoked control | 68.8 - 70.3 % | **-1.5 [-2.6, -0.6]** | 0.001 | **No, it is worse** | Yes |

"Within ±10 points" means that a difference large enough to matter, as defined beforehand, is excluded at this force. It does not mean that the controllers are equal.

![Success against force](figures/adaptive_curves.png)

## 2. Protocol

[phase_05_experimental_protocol.md](phase_05_experimental_protocol.md), written before any controller was run and frozen in `results/phase_05/frozen.json` before the development set was opened.
The amendments are numbered there, with dates and reasons.

| Set | Scenarios | Episodes | Use |
| --- | --- | --- | --- |
| Pilot | 90 | 2 970 | Checks of the software and range of the settings |
| Tuning | 135 | 3 choices: law, settings, exposure levels | Used up |
| Development | 270 | 20 790 (11 controllers x 7 settings) | The comparison, opened once |
| Held-out | - | none | **Closed until Phase 10** |

One third of the scenarios has no disturbance. The rest are slow and sudden pulls, slow and sudden moments, both together, and lifts beside the centre of mass. Every controller meets the same
scenarios with the same sensor errors.

## 3. Controllers

[adaptive_controller_design.md](adaptive_controller_design.md)

All but C0 command the same inner force loop with the same limits: 40 N, 200 N/s, 2 ms period, 10 ms sensor delay.

| | Idea |
| --- | --- |
| C0, C1 | Fixed motor effort; fixed force |
| C2 | Fixed force, plus 25 % when a frozen Phase 04 detector raises an alarm |
| Yoked | The squeezes of a C2 episode of *another* scenario: same number, unrelated times |
| C3 | Keeps the used share of friction, `u = D / (mu N)`, at a target: `force = D / (mu x target)` |
| Oracle | True need 0.2 s ahead. Privileged; a bound, no candidate |

`D` is the friction force in use, from a pull, a moment or both. *Aggregate* computes it from the total force and moment and assumes `mu = 0.2`. *Distributed* adds the shear of every taxel and
estimates `mu` at the edge of the contact. **Both read the same erroneous taxels**, so this measures the worth of the pattern, not of a different sensor.

## 4. Pilot

2 970 episodes without a solver warning; 990 repeated episodes were identical. It led to one change: wider settings, because three curves did not reach the comparison force.
Before it, a lead term was dropped (section 5) and the base force of C3 was raised to 6-10 N, because heavy objects slipped before any law could react.

## 5. Stability

[adaptive_controller_stability.md](adaptive_controller_stability.md)

| Gate | Found | Limit |
| --- | --- | --- |
| G1 ripple | 0.33 % | 2 % |
| G2 overshoot | 15 % | 25 % |
| G3 growth of ripple | 0.07 % | 1 % |
| G4 no wind-up at 40 N, **redefined** | 32 of 32 | all |
| G5 rate | 200 N/s | 200 N/s |
| G6 more grip lowers the estimated use | 78 of 78 | all |
| G7 missing or invalid data | 48 of 48 | all |

- Tested with 0 to 50 ms delay. Near a steady grasp the loop gain is 0.12 to 0.87, so delay alone cannot build up an oscillation. **That is a local statement** and says nothing about a sliding object.
- **Rejected:** prediction by 50 ms overshot by 35 %.
- **Weak spots that pass the gates:** a sensor stuck at its last value is not noticed. With 30 % of taxels lost at random, C2 distributed squeezed up to 40 N.

![Stability](figures/adaptive_stability.png)

## 6. Results

### Along the whole curve

| | 7.49 N | **10.89 N** | 19.24 N |
| --- | --- | --- | --- |
| P1 C3 aggregate - C1 | none, C3 never below 10 N | **+3.6 [0.8, 6.5]** | **-3.2 [-6.5, -0.1]** |
| P2 C3 distributed - aggregate | none | -1.5 [-3.3, 0.2] | -0.3 [-2.1, 1.5] |
| P3 C2 distributed - yoked | -3.6 [-5.5, -2.0] | **-1.5 [-2.6, -0.6]** | -0.6 [-1.6, 0.0] |
| C3 distributed - C1 | none | +2.2 [-0.3, 4.8] | -3.6 [-6.5, -0.7] |
| Oracle - C1 | +34.9 [30.9, 39.1] | +24.8 [20.6, 29.4] | none, oracle never so high |

Only the middle column of P1-P3 was a planned test. The others are secondary and not corrected. "None": a curve does not reach that force, and nothing was extrapolated.

**Why C3 loses at high force.** Its mean is made of peaks where it feels a load. It pays them after the object has begun to move. A fixed force spends the same amount before the load comes.

![Differences](figures/adaptive_primary.png)

### Force for the same reliability

| Kept | C1 | C3 aggregate | C3 distributed | C2 distributed | Oracle |
| --- | --- | --- | --- | --- | --- |
| 70 % | 10.9 N | 10.2 N | 10.4 N | 11.2 N | 5.7 N |
| 80 % | 13.6 N | 12.5 N | 13.6 N | 13.8 N | 6.3 N |
| 90 % | **17.5 N** | 21.6 N | 21.0 N | 17.6 N | 7.7 N |

**A saving of force by C3 is not demonstrated:** at 80 % it is 1.1 N with an interval from 2.0 less to 0.9 more.

### Force, failure and time, reported separately

Settings nearest to the middle force.

| | C1, 9 N | C1, 13 N | C2 distr., 9 N | C3 aggr., 1.5 | C3 distr., 0.75 | Oracle, 2.2 |
| --- | --- | --- | --- | --- | --- | --- |
| Kept (%) | 62.2 | 78.5 | 62.2 | 73.0 | 69.6 | 94.4 |
| Dropped (%) | 15.9 | 7.8 | 12.2 | 7.4 | 8.5 | 3.7 |
| Mean force over the task (N) | 9.0 | 13.0 | 9.3 | 10.7 | 10.3 | 10.2 |
| ... with zero after a drop | 8.2 | 12.3 | 8.6 | 10.1 | 9.6 | 9.6 |
| ... of kept objects | 9.0 | 13.0 | 9.0 | 10.3 | 10.0 | 10.0 |
| ... before a failure | 8.1 | 10.7 | 8.1 | 8.7 | 8.9 | 2.3 |
| Force x time (N s) | 15.6 | 23.3 | 16.3 | 19.2 | 18.3 | 18.2 |
| Time to failure (s) | 0.80 | 0.72 | 0.80 | 0.70 | 0.76 | 0.28 |
| Mean peak / highest peak (N) | 8.8 / 11 | 12.6 / 14 | 9.5 / 19 | 11.8 / 34 | 10.5 / 21 | 14.4 / 40 |
| Unneeded rises per minute | 0 | 0 | 18 | 23 | 5 | 62 |

- **Peaks are the price of C3.** The highest is 34 N at a mean of 10.7 N. At lower targets C3 reaches the 40 N ceiling, and overshoots it by at most 1.8 N.
- **Scenarios that both keep:** C3 aggregate (1.5) keeps all 168 objects that C1 keeps at 9 N, and 29 more. On the 168 it uses 1.0 N more (median).
  The oracle keeps 87 more and uses 1.9 N *less*.
- A rise counts as unneeded if less than 80 % of the friction was in use. The oracle has many because it squeezes before the load arrives, so the measure is no fault count.

![Force](figures/adaptive_force.png)

### Event-triggered against yoked

Of 270 objects at 9 N, 77 received a warning. **Three of these were kept, and the fixed force alone kept the same three.** Warnings do prevent some complete drops, 12 against 16 %, but only after
the object has moved more than 1 mm or 3°. So at this setting C2 keeps exactly the objects that C1 keeps, at more force. This confirms the warning-time result of Phase 04B in a closed loop.

Donor schedules were each used once and never for their own scenario. 15 to 17 % of them came from episodes that dropped the object, and therefore end early.

### By loading and shape

Kept at 10.89 N, in %. **30 scenarios per loading: indications only, not corrected for the number of comparisons.**

| Loading | C1 | C3 aggregate | C3 distributed | Oracle | C3 aggregate - C1 |
| --- | --- | --- | --- | --- | --- |
| Slow pull | 76 | 91 | 93 | 100 | **+14.5 [4.6, 23.2]** |
| Slow moment | 51 | 62 | 52 | 98 | +10.9 [-0.5, 23.9] |
| Slow pull and moment | 69 | 81 | 80 | 100 | +12.0 [-0.7, 22.6] |
| Sudden pull | 60 | 55 | 54 | 100 | -4.2 [-11.2, 3.4] |
| Sudden moment | 43 | 37 | 37 | 94 | -6.2 [-13.3, 0.8] |
| Lift beside the centre of mass | 31 | 30 | 30 | 42 | -1.2 [-7.8, 5.7] |
| Undisturbed (90) | 100 | 100 | 100 | - | 0 |
| *Cuboid (90)* | 76 | 79 | 76 | 100 | +3.0 [-2.5, 8.3] |
| *Cylinder (90)* | 73 | 77 | 77 | 100 | +3.7 [-0.6, 8.2] |
| *Sphere (90)* | 61 | 68 | 66 | 85 | +6.2 [1.9, 10.7] |

- **Slow loads are where tactile control may matter:** 11 to 15 points. Sudden loads are over before the grip has grown.
- The pattern does worse than the totals for slow moments: -10.2 [-19.0, -1.2]. No loading shows a demonstrated gain from it.

![By loading and shape](figures/adaptive_parts.png)

### What the pattern adds

| Taken from the taxels | Kept at 10.89 N | Against C3 aggregate |
| --- | --- | --- |
| Nothing (aggregate) | 73.6 % | |
| Only the friction estimate | 73.8 % | +0.2 [-1.3, 1.8] |
| Only the demand | 72.0 % | **-1.6 [-2.7, -0.8]** |
| Both (distributed) | 72.2 % | -1.5 [-3.3, 0.2] |

**The demand from the pattern is a slight loss.** A likely reason, seen in the stability tests: shear that stays locked in the skin after a squeeze counts as load, although it cancels in the totals. The friction estimate neither helps nor harms.

### Other angular limits

| Allowed turn | P1 | P2 | P3 |
| --- | --- | --- | --- |
| **0.05 rad** | +3.6 [0.8, 6.5] | -1.5 [-3.3, 0.2] | -1.5 [-2.6, -0.6] |
| 0.1 rad | +4.1 [1.3, 7.0] | -1.1 [-2.9, 0.8] | -1.4 [-2.5, -0.5] |
| 0.2 rad | +5.5 [3.0, 8.2] | -1.4 [-3.5, 0.5] | -0.4 [-1.8, 0.9] |

Signs do not depend on the limit. With 0.2 rad, P3 is no longer distinguishable from zero.

### Two choices of the analysis

Added after the results were seen, as a check. The planned reading stays the result.

| Reading | P1 | P2 | P3 |
| --- | --- | --- | --- |
| As planned | +3.6 [0.8, 6.5] | -1.5 [-3.3, 0.2] | -1.5 [-2.6, -0.6] |
| Exposure ends with a drop | +3.1 [0.3, 5.9] | -2.0 [-3.9, -0.2] | -1.4 [-2.5, -0.5] |
| Without the ten balls of section 10 | +3.6 [0.7, 6.6] | -1.5 [-3.4, 0.2] | -1.6 [-2.7, -0.6] |

## 7. Why is the oracle so much better?

**Mostly because it sees the load coming.** Exploratory: 135 tuning scenarios, planned after the comparison was seen, no intervals. All cases use knowledge that no controller has.

| Case | Kept at 10.89 N | Force for 70 % |
| --- | --- | --- |
| C1 | 70.0 % | 10.9 N |
| Knows the true need 0.2 s ahead (the oracle) | 95.1 % | 5.7 N |
| Knows the true need at the same moment | 82.3 % | 7.8 N |
| Learns the true need 50 ms late | 75.1 % | 9.7 N |
| C3 aggregate, as in the comparison (section 8) | 73.2 % | never below 70 % |
| C3 aggregate, told the true friction | 76.2 % | 10.2 N |
| The same, floor 3 N instead of 10 N | 68.7 % | 11.2 N |

![Oracle](figures/adaptive_limits.png)

- **Half of the oracle's gain (13 of 25 points) goes with the foresight, another 7 with a delay of 50 ms.** Load, friction and lever may be known exactly; if the knowledge comes 50 ms late, 5 points remain.
- **At this force C3 is already within about 2 points of that late but all-knowing controller.** Better estimates from the same late signal therefore promise little here.
- **Knowing the friction does not help reliably.** The gain at the middle force rests on one setting; along the rest of the curve C3 stays close to C1.
- **A lower floor does not help.** The force saved while nothing happens is missing when the load arrives.

## 8. Sensor errors

Three settings on the 135 tuning scenarios. **Indications without intervals.** "Advantage" is the mean gain over C1 at equal force, in points.

| Sensor | C3 aggregate | C3 distributed |
| --- | --- | --- |
| Ideal | +2.5 | +0.9 |
| Moderate, as in the comparison | +2.0 | +0.3 |
| All errors doubled | +1.4 | -1.2 |
| 30 ms delay instead of 10 ms | +1.4 | -0.5 |
| 5 % of samples lost | +2.2 | +0.1 |
| Separate force and torque cell (assumed errors) | +2.4 | |

- **A perfect sensor would not change the picture.** Sensor errors are not what limits these controllers.
- Noise acts mainly as extra force: at a target of 0.6 the aggregate controller uses 17 N with an ideal sensor and 25 N with doubled errors.
- The separate cell describes no product. This is no comparison of sensors on the market.

## 9. Computing time

Python on one core of a cloud machine, period 2 ms.

| | Median | 99 % below | Share of the period |
| --- | --- | --- | --- |
| C1 | 0.006 ms | 0.02 ms | 0.3 % |
| C3 aggregate | 0.10 ms | 0.19 ms | 5 % |
| C3 distributed | 0.30 ms | 0.62 ms | 15 % |
| C2 aggregate | 1.21 ms | 2.52 ms | 61 % |
| C2 distributed | 1.93 ms | 2.91 ms | 96 % |

**Both event-triggered controllers sometimes miss the period** in this form. The simulation waits for them, so the results are not affected, but a real robot would not wait.

## 10. What failed

- **Event-triggered control and the pattern of the taxels**, against their questions.
- **Prediction by 50 ms**, against the overshoot gate.
- **The first test for wind-up.** It expected the wrong behaviour and was redefined after it had failed; both versions are described in the protocol.
- **Ten scenarios of 270 test something else.** Off-centre balls roll away before the fingers arrive, for every controller with a force loop. C0 closes faster and catches them, so **C0 gains up to
  3.7 points over all others.** It was found after the comparison and is unchanged in the results.
- **C1 is not shown to be better than C0.** At 10.89 N the difference is -1.3 points [-3.2, 0.5], and -0.7 [-2.6, 1.1] without the ten balls.
- **A mistake in two tables:** measured values overwrote the names of the controllers. A test on invented data found it before the results were looked at. The tables were written again from the saved episodes.
- **Tuning stopped once with an error** after its last trial; the choice of laws was not affected.

## 11. Engineering

- **523 tests pass**, up from 461; the earlier ones are unchanged. Ruff, format and mypy (strict) are clean.
- Coverage 82 % (83 % before). Laws, load estimates, scenarios, episodes and curve statistics: 96-100 %. The long stability study (17 %), the sensor study and the videos (0 %) are hardly covered
  by tests; they were run in full instead.
- **Contact, solver, sensor, fingertip and detector code is unchanged**, as are all earlier results. Check A2 stays failed, and rigid pads stay the default on the arm.
- Simulation results come from clean checkouts; the summaries name their commit. The comparison ran on `5bd9185`, its tables on `99a3406`.
- **The held-out split was not opened. No adaptive controller was run on the arm.**

## 12. Examples

Scenarios were chosen by a rule, not by looks. Slowed down four times.

- [A sudden load that only tactile control holds](media/grip_adaptive_success.mp4)
- [Tactile control fails too](media/grip_adaptive_failure.mp4): it squeezes to 22 N and saves the object from falling, but too late to keep it in place
- [A turning load that the totals hold and the pattern does not](media/grip_totals_against_pattern.mp4)

![Force and motion](figures/adaptive_examples.png)

## 13. Limitations

1. No hardware. Skin, friction and sensor errors are assumed. The compliant fingertip has failed check A2 on the arm.
2. **The mix of loadings was chosen, not observed.** The overall figures are averages over that mix. With more slow loads C3 would look better, with more sudden ones worse.
3. C3 was limited to a base and floor of 10 N by tuning, so it was not tested below that.
4. Exposure to force is a proxy for the risk of damage. No object can break here.
5. One law per idea was tested. The results speak about these laws, not about all tactile control.
6. The interval of P1 holds for the exposure level fixed beforehand. The gain disappears towards higher force.
7. The detectors were built to warn of gross slip. A detector trained on *leaving the permitted range* was not tested.
8. The development set of adaptive control has now been seen. New claims need new scenarios.

## 14. Recommended next

**Not started. Needs approval.** Time is what is missing, not more taxels. Foresight is not magic: a robot knows its own next move, and people also grip harder just before they lift or accelerate an object.
That covers loads the robot causes itself. It cannot cover a surprise push.

1. **Stay on the bench and test anticipation first.** Compare C1, C3 aggregate, a controller that raises the grip ahead of the *planned* motion, and both together, on new scenarios with the
   robot's own accelerations and with external pushes, reported separately. The question: how much of the oracle's advantage can honest foresight recover?
2. **Shorten the reaction.** Sensor delay, smoothing and the inner loop take several tens of milliseconds together. Measure what each costs before changing any. The stability gates apply again.
3. **Use C3 aggregate as the tactile controller.** Drop event-triggered control and the distributed law as main candidates. They stay as recorded negative results.
4. **Fix the setup flaw:** hold off-centre balls until they are grasped, in the new scenarios only.
5. **No arm experiment and no sorting station yet.** The roadmap names the sorting station as Phase 06. A bench study of anticipation before it is a change of the roadmap and needs a decision.

To decide before the start: whether anticipation comes before the sorting station, which motions the robot makes, and whether 10 points stay the smallest gain that matters.
