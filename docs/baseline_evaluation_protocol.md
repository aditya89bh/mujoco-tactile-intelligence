# Baseline evaluation protocol for the arm

Compares C0 (fixed effort) and C1 (closed-loop force) on the Panda. This page was
committed before the first run of the benchmark; the Git history shows the order.
Any later change is listed at the end.

## Question

Does regulating the measured grip force help an arm keep hold of objects whose mass and
friction it does not know, compared with commanding the same effort open loop?

Phase 01 could not answer this well. Every object was held at 15 N and above, so most
conditions had no room for a difference.

## Scenarios

A seed fixes object, drive error, motion and disturbance. Both controllers face the
same scenario. Neither is told the object's properties.

| Property | Range |
| --- | --- |
| Shape | cuboid, cylinder, sphere; 40-65 mm wide |
| Mass | 0.2-1.0 kg |
| Friction | 0.2-0.7 |
| Drive gain | N(1, 0.1), clipped to 0.75-1.25 |
| Drive dry friction | 0-1 N |

This is harder than Phase 01 (0.1-0.8 kg, 0.3-0.9). A static hold alone needs between
1.4 N and 25 N per finger.

| Family | After the lift |
| --- | --- |
| `static` | hold |
| `transport` | 0.10-0.20 m along the closing axis with up to 0.05 m across, minimum-jerk |
| `profile` | the same motions as `transport`, with a trapezoidal speed profile |
| `orientation` | roll or pitch by 15-40 degrees |
| `off_centre` | hold, gripped up to 12 mm beside the centre (cuboids only) |
| `disturbance` | hold with a half-sine pull of 2-8 N in the pad plane |
| `combined` | off-centre grasp (cuboids), transport with either profile, turn, and a pull |

`transport` and `profile` share seeds and motions, so the effect of the speed profile is
also a paired comparison. The other families use separate seeds. The pull acts in world
axes during the first hold, before any turn. All motions were checked against the
planner beforehand; no grip outcome was looked at.

## Success

The object is **kept** if two-pad contact lasts to the end of the last hold, it moves at
most 1 mm in the pad plane and it pivots by at most 0.05 rad (1 mm at a 20 mm lever).
The bench needed no pivot limit because it grasped every object at its centre.

## Choosing the grip target

A fixed target flatters whichever controller it happens to suit. Each controller
therefore gets its own, by one rule:

1. Candidates: 5, 10, 15, 20, 25, 30 and 40 N per finger.
2. Data: 70 scenarios of the **tuning** split, 10 per family.
3. Choose the smallest target that keeps at least 90 % of them.
4. If none does, choose the one that keeps most, the smaller in a tie, and say so.

Smallest, because grip force is the cost: it is the proxy for the risk of damage. C1's
gains stay those of Phase 01. The rule yields a target for unknown objects. It is not a
claim that either controller chooses well for a particular one.

## Evaluation

On the **development** split, 40 scenarios per family:

- **Primary**: kept or not at each controller's selected target, pooled over all
  families except `profile` (240 pairs), exact McNemar test at 5 %. `profile` repeats
  the objects of `transport`, so pooling both would count them twice.
- **Secondary**: the same per family, with Holm's correction over the seven families.
- **Force control**: root-mean-square deviation of the true mean normal force from the
  target over the whole carry, peak force and mean force, only on scenarios both
  controllers kept. Paired 95 % bootstrap intervals.
- **Success against force**: `combined` at every candidate target.

Proportions carry 95 % Wilson intervals.

## Rules

- The held-out split stays closed until Phase 10.
- Development results do not feed back into gains, targets or scenarios.
- A non-significant difference is reported as inconclusive, never as equivalence.
- A scenario whose motion the planner rejects aborts the study. It is not replaced
  silently.

## Known limits

- Load cells are ideal apart from the pad's own weight, which the tare cannot remove in
  a turned gripper. This favours C1. Noise, drift and delay arrive in Phase 09.
- The normal force rises artificially while an object slides
  ([physics assumptions](physics_assumptions.md)). C1 reacts by relaxing its effort,
  which is a real property of force control but is triggered here by an artefact.

## Changes after the first run

None. Results: [Phase 02 report](phase_02_report.md#6-c0-against-c1).
