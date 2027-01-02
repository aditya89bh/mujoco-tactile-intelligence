# Phase 05B report

Anticipatory grip control. Completed 2027-01-02. Simulation only, on the gripper bench with the compliant fingertip.

All forces are **normal force of one finger**. "Kept" means: still held at the end, moved at most 1 mm and turned at most 0.05 rad (3°). "Exposure" is the mean force over the carry.

## 1. Summary

**Question:** how much of the oracle's advantage can a robot recover with what it really knows, its own planned motion?

**Does anticipation give a practically meaningful benefit with information that a real robot could obtain?**

- **Not in the three questions fixed in advance.** At equal force, knowing the plan keeps no more objects: 72.9 against 72.9 %. All three differences are within ±10 points, so a gain that
  matters is excluded at this force.
- **A promising but unconfirmed "yes" in force, for one controller.** Anticipation *with a safety margin* (C6) needs 12.0 N where a fixed force needs 14.0 N to keep 80 %:
  **14 % less [7, 21]**. That passes the 10 % set in advance. It was a secondary comparison among many and is not corrected for their number. At 90 % the saving (9 %) is not demonstrated.
- **Only for loads the robot causes itself.** Against pushes and twists from outside there is no gain.
- **About a tenth of the oracle's advantage is recovered** by C6 (10.5 % [1.4, 19.4]), 29 % [11, 46] on predictable loads, and none by plain feed-forward (0 % [-8, 8]).

### The three questions fixed in advance

At 11.1 N, where the fixed force kept 70 % of the tuning set. 324 new scenarios, 10 000 bootstrap samples, p-values corrected for three questions (Holm).

| | Comparison | Kept | Difference [95 %] | p | Demonstrated? | Within ±10 points? |
| --- | --- | --- | --- | --- | --- | --- |
| P1 | C4 feed-forward - C1 fixed | 72.9 - 72.9 % | 0.0 [-2.1, 2.1] | 0.97 | **No** | Yes |
| P2 | C5 hybrid - C3 aggregate | 72.3 - 71.2 % | +1.1 [0.1, 2.5] | 0.064 | **No** | Yes |
| P3 | C5 hybrid - C4 feed-forward | 72.3 - 72.9 % | -0.6 [-2.1, 1.1] | 0.96 | **No** | Yes |

The interval of P2 excludes zero, but its p-value does not survive the correction for three questions.

![Success against force](figures/motion_curves.png)

## 2. Protocol

[phase_05b_experimental_protocol.md](phase_05b_experimental_protocol.md), written before any comparison and frozen in `results/phase_05b/frozen.json` before the development set was opened.
Four amendments are listed there with reasons. The last came after the comparison and concerns the extra studies only.

| Set | Scenarios | Episodes | Use |
| --- | --- | --- | --- |
| Pilot | 54 | 972 | Checks of the software; examples |
| Tuning | 108 | about 11 700, plus 9 288 in the extra studies | Used up |
| Development | 324 | 13 608 (6 controllers x 7 settings) | The comparison, opened once. Used up |
| Held-out of Phase 05 | - | none | **Closed** |

Half of the scenarios have only loads from planned motion, 22 % only loads from outside, 17 % both, 11 % none. The gripper **really moves**: loads from motion arise from its acceleration and
are never applied as forces. Motion stays within the published limits of a Franka arm.

Ceiling 40 N, smallest gain that matters 10 points, or 10 % less force at 80 % kept. Both were fixed first. Nothing was extrapolated.

## 3. Controllers and equations

All but the oracle share the force loop, its limits and its sensor with errors and 10 ms delay.

| | Idea |
| --- | --- |
| C1 | Fixed force |
| C3 aggregate | Reacts to the load it feels (Phase 05, unchanged law) |
| C4 feed-forward | Grips ahead of the planned motion; blind to outside loads after the lift |
| C5 hybrid | The larger of C3 and C4 |
| C6 robust hybrid | C5 that plans for the worst case of 10 % more mass, 2 mm and 10 mm offset error and 20 ms |
| Oracle | True need 0.2 s ahead. Privileged; a bound, no candidate |

With planned acceleration `a`, angle `q`, rate `w`, angular acceleration `b`, estimated mass `m` and offset `(cy, cz)`, in gripper axes:

    f  = R(-q) (a + g z)                    gravity and translation
    Fy = m (fy - b cz - w^2 cy)             rotation about the off-centre mass
    Fz = m (fz + b cy - w^2 cz)
    M  = m k^2 b + cy Fz - cz Fy            rotational inertia, k = 25 mm, and lever
    D  = 1/2 sqrt(Fy^2 + Fz^2 + (M / l)^2)  friction one finger must supply
    N(t) = D(t) / (0.2 u)                   0.2: assumed lowest friction; u: swept target
    wanted now = max over the next 0.6 s of  N(t) - 200 N/s * max(t - lead, 0)

The last line starts each rise just early enough for the rate limit and the lag of the loop. Mass and sideways offset come from the first 0.6 s of the lift.

**The trade-off between early and gentle.** The lead was tuned from 0.05, 0.10 and 0.15 s: +3.6, +4.0 and +4.1 points over C1. It hardly matters. Frozen: 0.15 s, 15 N at the lift, never below 10 N after it.

## 4. What the controllers were allowed to know

| Item | Used | Source |
| --- | --- | --- |
| Planned acceleration, angle, rate | yes | the robot's own command, not the measured motion |
| Force and moment, now and before | yes | fingertip sensors with errors and delay |
| Mass, sideways offset | estimated during the lift | the two above |
| Height of the centre of mass | no, taken as zero | a plain lift does not reveal it |
| Mass and offset beforehand | only in a labelled extra study | data sheet |
| Friction | assumed at least 0.2 | assumption |
| True mass, friction and centre, slip, future outside loads, future readings | **no** | oracle and scoring only |

Tests enforce it: controllers import nothing of the simulator; a plan does not change when the object or the outside loads change; changing hidden truth changes no effort before the sensors differ.

**The estimated mass is 16 to 36 % too high** in the pilot, because the simulated sensor mixes grip force into its shear reading. With an ideal sensor the estimate is exact. It was left as it is. The error
happens to be on the safe side, and section 9 shows that this matters.

## 5. Is the bench right?

- Forces at the pads agree with Newton and Euler within 3 % RMS on every axis.
- A firm grasp does not creep in motion. Repeated episodes are bitwise identical. No solver warning in any study.
- **The flaw of Phase 05 is fixed in the new scenarios only:** a nest holds the object until 0.15 s before the lift and is then gone for good, for every controller alike.

## 6. Stability and delays

| Gate | Found | Limit |
| --- | --- | --- |
| Ripple | 0.23 % | 2 % |
| Overshoot | 17 % | 25 % |
| Growth of ripple | 0.12 % | 1 % |
| Rate | 200 N/s | 200 N/s |
| Saturation, no wind-up | 72 of 72, 36 of them at the 40 N ceiling | all |
| Missing or invalid sensor data | 36 of 36 | all |

**Where the time goes after a sudden load** (time until half of the change, mean of two targets):

| Stage | Pull | Moment | Added |
| --- | --- | --- | --- |
| Load on the pads | 2 ms | 19 ms | |
| Sensor frame (sampling and delay) | 16 ms | 34 ms | 14-15 ms |
| Smoothed | 25 ms | 42 ms | 8-9 ms |
| Force wanted (estimation and law) | 27 ms | 50 ms | 2-8 ms |
| Set-point (rate limit) | 44 ms | 57 ms | 7-17 ms |
| **Grip force (inner loop)** | **81 ms** | **95 ms** | **37-38 ms** |

Computing a whole decision takes 0.12 ms (C6, 99 % below 0.19 ms; slowest of all 0.40 ms) of a period of 2 ms.

**No single delay limits the result.** Each was changed alone on 108 tuning scenarios (exploratory): no sensor delay, hardly any smoothing, 1 and 10 ms period, a faster inner loop, four times the rate
limit, computing as long as a period, 10 and 30 % missed deadlines. None changed success by more than 2 points, and all stayed inside the stability limits. Small effects could be missed with this size.

![Delays](figures/motion_latency.png)

## 7. Pilot and tuning

- **Pilot:** complete, repeatable, 0.52 s per episode. Most failures came within 90 ms of the start of the lift, before anything is known about the object. Two laws with a firmer grip at the lift
  were therefore added before tuning, for C3 to C6 alike.
- **Tuning:** of six common laws, 15 N at the lift with a lower bound of 10 N won (+3.8 points over C1; the next one +3.4).
- **Size:** the standard errors of 0.1 to 1.2 points gave more than 99 % power for 10 points, so 324 scenarios were kept.
- **A weakness, recorded before the comparison:** the primary force of 11.1 N lies close to that lower bound. C3, C4 and C5 have little room to differ there. So higher forces are shown next to it.

## 8. Results

### Along the whole curve

Difference in objects kept, in points. Only P1 to P3 at 11.1 N were planned tests; **the rest is secondary and not corrected**.

| | **11.1 N** | 13.9 N | 16.7 N | 22.2 N |
| --- | --- | --- | --- | --- |
| P1 C4 - C1 | **0.0 [-2.1, 2.1]** | +2.7 [0.6, 4.8] | +2.7 [0.4, 5.1] | +0.2 |
| P2 C5 - C3 | **+1.1 [0.1, 2.5]** | +0.8 | -0.1 | +0.1 |
| P3 C5 - C4 | **-0.6 [-2.1, 1.1]** | +1.0 | +1.6 | +0.2 |
| C3 - C1 | -1.7 [-3.8, 0.4] | +2.9 [0.6, 5.2] | +4.4 [1.6, 7.2] | +0.3 |
| C5 - C1 | -0.6 | +3.7 [1.4, 6.1] | +4.3 [1.5, 6.9] | +0.3 |
| C6 - C1 | +2.7 [0.4, 5.1] | **+5.6 [2.9, 8.3]** | +2.9 [0.2, 5.7] | +0.5 |
| Oracle - C1 | +25.9 [21.4, 30.5] | | | |

**No controller reaches 10 points over the fixed force at any of these forces.** With 0.1 or 0.2 rad allowed, P1 to P3 stay between 0 and +1.5 points.

![Differences](figures/motion_effects.png)

### Force for the same reliability

| Kept | C1 | C3 | C4 | C5 | C6 | Oracle |
| --- | --- | --- | --- | --- | --- | --- |
| 80 % | 14.0 N | 13.0 N (-7 %) | 13.1 N (-7 %) | 12.8 N (-9 %) | **12.0 N (-14 %)** | 7.2 N (-49 %) |
| 90 % | 19.2 N | 16.3 N (-15 %) | 17.3 N (-10 %) | 16.5 N (-14 %) | 17.6 N (-9 %, not demonstrated) | 8.2 N (-57 %) |

- The rule was fixed for 80 %: at least 10 % less, interval without zero. **Only C6 meets it:** -2.0 N [-2.9, -1.0].
- At 90 % the order changes, and C3, which anticipates nothing, saves most. **The advantage of C6 therefore holds in the middle of the curve, not everywhere.**
- C6 against C3, which isolates plan and margin from reaction: -1.0 N at 80 % (-8 % [-1.8, -0.3 N]), under the threshold.

### Predictable and unpredictable loads

At 11.1 N, in points.

| | C4 - C1 | C5 - C3 | C5 - C4 | C6 - C1 |
| --- | --- | --- | --- | --- |
| **Predictable** (162) | +1.8 [-1.3, 4.8] | +2.8 [0.6, 5.6] | -1.7 [-3.6, -0.1] | **+5.3 [1.9, 8.9]** |
| **Unpredictable** (72) | -1.8 [-6.2, 2.1] | -0.2 [-0.3, 0.0] | +1.7 [-3.1, 6.0] | **-1.0 [-5.6, 3.1]** |
| Mixed (54) | -3.2 [-9.1, 1.3] | 0.0 | -0.5 | +0.6 [-4.3, 4.7] |
| Undisturbed (36) | 0 (all 100 %) | 0 | 0 | 0 |

- No controller is more than 10 points worse on unpredictable loads, the limit set beforehand. None is better either.
- **At that force about four of ten objects are still lost to outside loads,** whatever the controller. The oracle loses 3 %.
- Single kinds of motion, 18 scenarios each, **indications only**: C4 - C1 is +11 [3, 22] for an abrupt stop, +10 for horizontal acceleration, -3 for repeated cycles. Turning alone loses no object with any controller.

![By kind of load](figures/motion_kinds.png)

### Oracle advantage recovered

`(S - S_ref) / (S_oracle - S_ref)` at 11.1 N, in %.

| | All loads, against C1 | Predictable, against C1 | Unpredictable, against C1 | All loads, against C3 |
| --- | --- | --- | --- | --- |
| C3 aggregate | -6 [-15, 2] | -15 [-32, -2] | 0 [-16, 13] | |
| C4 feed-forward | 0 [-8, 8] | 10 [-7, 27] | -5 [-18, 5] | 6 [-1, 13] |
| C5 hybrid | -2 [-11, 7] | 0 [-18, 20] | 0 [-16, 12] | 4 [1, 9] |
| **C6 robust hybrid** | **11 [1, 19]** | **29 [11, 46]** | -3 [-16, 8] | 16 [7, 24] |

### Force of each controller, reported separately

Settings nearest to the primary force.

| | C1, 11 N | C3, 1.5 | C4, 1.1 | C5, 1.5 | C6, 2.0 | Oracle, 2.2 |
| --- | --- | --- | --- | --- | --- | --- |
| Kept (%) | 72.5 | 71.9 | 76.5 | 74.1 | 78.4 | 98.5 |
| Dropped (%) | 3.7 | 2.8 | 2.8 | 2.5 | 3.4 | 0 |
| Mean force (N) | 11.0 | 11.3 | 11.9 | 11.4 | 11.5 | 10.3 |
| ... with zero after a drop | 10.8 | 11.1 | 11.7 | 11.2 | 11.4 | 10.3 |
| ... of kept objects | 11.0 | 10.7 | 11.4 | 10.8 | 11.3 | 10.3 |
| Force x time (N s) | 22.6 | 23.4 | 24.6 | 23.6 | 23.9 | 21.7 |
| Mean / highest peak (N) | 11.1 / 11 | 15.8 / 34 | 15.6 / 39 | 15.8 / 34 | 15.6 / 29 | 15.3 / 40 |
| Unneeded rises per minute | 0 | 21 | 16 | 21 | 20 | 70 |

The forces differ slightly, so **this table must not be read as a comparison of success**; the curves are for that. **Peaks are the price of every adaptive controller:** the highest are 2.5 to 3.5 times that of the fixed force.

## 9. How wrong may the knowledge be?

108 tuning scenarios, one change at a time, at a common higher force (12.7 to 15.9 N). **Exploratory. Changes are in points, each against the same controller and setting.** A change of knowledge also changes the
force, so a gain here is often just a tighter grip.

| What is wrong | C4 | C5 | C6 |
| --- | --- | --- | --- |
| Told mass 30 % too low | **-13.0 [-19.5, -6.5]** | -1.9 | -1.9 |
| Told mass 30 % too high | +2.8 (+1.6 N) | +5.6 (+0.7 N) | +1.9 (+1.6 N) |
| Told centre 5 mm off sideways | +4.6 (+2.6 N) | +6.5 (+1.4 N) | +4.6 (+2.0 N) |
| Told centre 10 mm off in height | -4.6 | +3.7 | +1.9 |
| Announced motion 40 % too weak / too strong | -1.9 / 0.0 | 0.0 / +3.7 | -0.9 / +1.9 |
| Announced 100 ms too late / too early | 0.0 / 0.0 | 0.0 / 0.0 | -0.9 / +1.9 |
| **Motion not announced at all** | -2.8 [-6.5, 0.0] | -1.9 [-4.6, 0.0] | **-13.9 [-20.4, -7.4]** |
| Object data known exactly beforehand | -4.6 (-1.2 N) | +1.9 | +0.9 |
| **Friction 40 % lower** (C1: -13.9, C3: -22.2) | **-15.7** | **-20.4** | **-17.6** |
| Sensor noise x 5 | +0.9 | 0.0 | +0.9 |
| Sensor delay 30 ms | 0.0 | -1.9 | -0.9 |
| Gripper saturates at 18 N | -1.9 | -1.9 | -1.9 |

- **C6 really uses the plan.** Without the announcement it loses 14 points, on predictable loads 100 to 80 %. Part of that is 1.3 N less force. Read against C1 at the same force, its
  advantage falls from 11 to 2 points.
- **C4 and C5 hardly use it.** At the same force their advantage over C1 stays about the same without it (8 to 8 and 8 to 7 points). So it seems to rest on the firm start, on touch and on the object's weight, not on foresight.
- **Timing is forgiving, weight is not.** 100 ms of wrong timing costs next to nothing. A feed-forward controller that believes the object is too light loses 13 points; with touch added (C5, C6) the loss is small.
- **Friction below the assumed level hurts everybody,** reactive controllers more than the fixed force. No controller here notices it.
- When an announced motion is cancelled nothing is lost; the load simply does not come.

![Wrong knowledge](figures/motion_sensitivity.png)

## 10. Why so little?

1. **Outside loads cannot be announced.** Most of the remaining gap to the oracle lies there. Its advantage is 38 points on unpredictable loads and 18 on predictable ones.
2. **The robot does not know the object when it needs it first.** Among predictable loads, every failure of C6 at a target of 2.0 (12 of 162) was a lift beside the centre of mass, where the object turns before it has been weighed.
3. **A reliable fixed force already covers most planned motion** within an arm's limits. C1 keeps 81 % of the predictable loads at 11.1 N.
4. **The tuned lower bound of 10 N** leaves little to save between loads. The oracle has none and lives on 7 N.

## 11. What failed

- **All three primary questions.** Plain feed-forward and the plain hybrid showed no meaningful gain.
- **The chosen force** turned out to be a poor place to tell the controllers apart (section 7). The rule was kept.
- **C6 at high force:** the margin costs more than it gains. At 90 % kept, C3 needs less force.
- **Tuning hit a time limit** and was continued from stored parts at the same commit.
- **Two mistakes in the extra studies,** found as soon as they started: a steadiness check assumed a 2 ms period, and a low ceiling lay under the grip at the lift. Both were corrected and the studies started again; results at 2 ms are the same.

## 12. Examples

Chosen by a rule from the pilot set, not by looks. Slowed down.

- [A planned stop that feed-forward holds](media/anticipation_success.mp4). It also grips harder throughout, so foresight is not the only reason
- [A pull from outside: feed-forward is blind, touch helps](media/anticipation_is_blind.mp4)
- [Motion and outside load together: the hybrid fails just over the limit, the fixed force holds](media/anticipation_failure.mp4)

![Planned motion and grip force](figures/motion_timelines.png)

## 13. Engineering

- **581 tests pass**, up from 523; the earlier ones are unchanged. Ruff, format and mypy (strict) are clean. Coverage 81 % (82 % before); the long studies and videos were run in full instead.
- New tests cover the physics of the moving bench, the equations, stability, the information boundary, missed deadlines, wrong knowledge and exact repetition.
- Contact, solver, sensor, fingertip and detector settings are unchanged, as are all earlier results. Check A2 stays failed, and rigid pads stay the default on the arm.
- Simulation results come from clean checkouts; the summaries name their commit. The comparison ran on `fb46e2f`, the extra studies on `ece4314`.
- 05B took about 20 commits: protocol, bench, scenarios, controllers, gates, studies, results, figures, report.

## 14. Limitations

1. No hardware. Skin, friction and sensor errors are assumed, and the compliant fingertip is not approved for the arm.
2. **The result of C6 is secondary.** One of many comparisons, uncorrected, and the margin was guessed once, not optimised. It needs confirmation on new scenarios.
3. The mix of loads was chosen, not observed. With more planned motion C6 would look better, with more pushes worse.
4. C6 differs from C5 only by its margin, which acts on the plan *and* adds force. Section 9 separates the two, but on the tuning set and after the results were seen.
5. The bench follows its plan closely. A real arm shakes and deviates; the announced errors of section 9 only imitate that.
6. Motion along the closing direction was not studied. The turn is in one plane.
7. Force is only a proxy for the risk of damage. No object can break here.

## 15. Recommendation for Phase 06

**Not started. Needs approval.**

1. **Go on to the sorting station, and stop refining controllers on the bench.** Another controller is unlikely to close the gap: outside loads cannot be foreseen, and delays are not what limits it.
2. **Use the fixed force C1 as the default and C6 as the only challenger.** Drop C4 and C5; they stay as recorded negative results.
3. **Make one question primary there, fixed in advance:** does C6 need at least 10 % less force than C1 at 80 % kept? That tests the finding of this phase on new scenarios. If it fails, C1 is the answer.
4. **Let the station supply what was missing:** weight and centre of known goods before the lift, and a grasp close to the centre. Here, exact object data alone added little (+0.9 for C6), so this is a hypothesis.
5. **Keep a friction check in mind.** Friction below the assumed level was the worst error of all, and nothing here detects it.

To decide before the start: how the arm measures the load, since rigid pads are its default and C6 was only tested with the compliant fingertip; and whether 10 % less force is worth the added complexity.
