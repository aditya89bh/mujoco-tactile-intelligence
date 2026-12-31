# Phase 05: proposed protocol for adaptive grip control

**A proposal. Nothing here is implemented, and it starts only after approval.** Open points are marked *decide*. Once approved, this page is fixed before the first run.

## Question

At the same exposure to grip force, does tactile feedback keep more objects? And does a *distributed* sensor add anything to
what a force and torque cell already reports?

One success rate at one force cannot answer this: every controller holds more if it squeezes harder. **All claims therefore rest on
whole curves of success against force.**

## Where

**On the bench, with the compliant fingertip.** Rigid pads have no partial slip, and the fingertip is not approved on the arm. The arm keeps rigid pads.

## Controllers

All share one drive, one inner force loop (C1 with its Phase 01 gains), one force ceiling (*decide*: 40 N) and one limit on the rate of change. Only the
set-point differs. None sees mass, friction, shape or any label.

| | Set-point | Swept to draw the curve |
| --- | --- | --- |
| **A. Static** | | |
| C0 | Fixed effort | Effort |
| C1 | Fixed force | Target, 5-40 N |
| **B. Event-triggered** | | |
| C2 | Base force; every alarm adds a step, which decays slowly or stays | Base force |
| C2-yoked | The same steps at the alarm times *of another episode* | Base force |
| **C. Continuous** | | |
| C3-aggregate | Force in proportion to the load a cell measures: shear force and moment, over an assumed low friction | Safety factor |
| C3-distributed | Force regulated so that estimated mobilised friction stays at a set value | Set value |
| **Reference** | | |
| Oracle | The smallest sufficient force from true mass, lever and friction | Safety factor |

- **C2 takes imperfect alarms as they are.** The false alarms are part of the treatment and are paid for in force.
- **C2-yoked answers the obvious objection:** extra squeezes help even at random times. Only the difference to C2 is due to *when* the alarm comes.
- **C3-aggregate is the baseline to beat.** It already reacts to load without any taxel.

## Isolating the value of distributed sensing

1. **Same law, same everything.** C3-aggregate and C3-distributed share gains, filter, delay, rate limit, ceiling and the rule by which they are tuned. Only the signal is exchanged.
2. **Same sensor.** The aggregate signals are sums over the *same erroneous taxels*, not an ideal cell. Otherwise the noise would differ too.
3. **The best aggregate, not a weak one:** force *and* moment, all six components.
4. Two ablations: distributed without its spatial pattern (each taxel's reading replaced by the mean pattern), and the sum of both signals.
5. C2 the same way: alarms of the distributed detector against alarms of the detector that sees forces and moment.

## Scenarios

Bench, compliant fingertip, sampled as in Phase 04A and 04B with **new random streams**: slow overload, sudden step, shock, load cycles, off-centre lift, slow and sudden moment,
combined, and *undisturbed*. A third stay undisturbed, because unnecessary force shows only there.

| Split | Scenarios | Use |
| --- | --- | --- |
| Tuning | 135 | Gains and steps, by one rule for all controllers |
| Development | 270 | The comparison reported |
| Held-out | | **Stays closed until Phase 10** |

With 270 pairs of which a fifth disagree, a difference of 9 points has about 90 % power at the 5 % level.

## Outcomes

- **Success:** two-pad contact to the end, at most 1 mm and at most 0.05 rad. A compliant fingertip turns under off-centre loads, so success with 0.1 and 0.2 rad is reported
  beside it (*decide* which limit an application needs, before the runs).
- **Force exposure:** true mean normal force from lift to the end, over *all* episodes. Dropped objects count up to the drop; an analysis over objects held by both is reported as well.
- **Peak force; share of episodes above the ceiling and above 1.5 times the needed force.**
- **Unnecessary increases:** rises of the set-point by more than 5 % while true mobilised friction is below 0.8, per minute, and the force they cost.
- Time to react; oscillation of the grip force; largest turn and shift.

Excess force remains a *proxy* for the risk of damage.

## Analysis

1. For every controller, success and mean force at 7 settings: the **force-success curve** with intervals over scenarios.
2. **Same exposure:** success read from the curves at three mean forces, fixed as those at which C1 keeps 50, 70 and 90 % on the *tuning* set.
3. **Same reliability:** the mean force at which each controller keeps 70 and 90 %.
4. No extrapolation: a controller that never reaches a level is reported as such.
5. Everything paired by scenario, 95 % bootstrap over scenarios. Holm's correction over the primary comparisons.

**Primary comparisons, at the middle exposure:**

| | Comparison | Asks |
| --- | --- | --- |
| P1 | C3-aggregate against C1 | Does any adaptation help? |
| P2 | C3-distributed against C3-aggregate | Do taxels add to it? |
| P3 | C2 against C2-yoked | Are the warnings worth more than random squeezes? |

Everything else is secondary. Slow and sudden loads are always reported separately: Phase 04 showed that nothing measurable precedes most sudden slips.

## Before comparing anything

- Closed-loop stability of every law: step response, phase margin of the linearised loop, a sweep of the sensor delay from 0 to 50 ms.
- **The grip changes the signal.** More force enlarges the patch and resets the skin's shear. Mobilised friction must *fall* after a squeeze, checked on the bench.
- Detectors stay frozen. They were trained at constant grip; their false alarms while the grip changes are measured first.
- Tuning rule: smallest mean force that keeps 90 % on the tuning set. If none does, the most kept, and say so.

## Stop rules

- P1 fails: adaptation does not pay on this bench. Report it and do not go on to the arm.
- P2 fails: a force and torque cell is enough. That would be a result worth having, since taxels cost more.
- P3 fails: drop the event-triggered controller.

## Cost

7 controllers x 7 settings x 270 scenarios are about 13 000 episodes. At about 5 s per episode and core, that is four to five hours on four cores. *Decide* whether to start with a third of it.
