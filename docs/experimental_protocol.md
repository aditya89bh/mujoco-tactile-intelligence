# Experimental protocol

## Episode

Settle (0.1 s), grasp (0.7 s), lift 0.10 m on a minimum-jerk path (0.6 s), hold
(1.0 s), release (0.4 s). Load cells are tared at the end of settling. Disturbances
act on the object's centre of mass, timed from the start of the hold.

An episode is determined by its configuration alone. Repeating it gives a bitwise
identical trace, also in a new process on the same machine and MuJoCo version. No
claim is made across platforms or versions; manifests record both.

## Outcomes

| Outcome | Definition |
| --- | --- |
| `held` | Two-pad contact to the end of the hold, at most 1 mm of motion in the pad plane |
| `slipped` | Kept to the end, but moved more than 1 mm |
| `dropped` | Two-pad contact lost for 20 ms or more, or missing at the end |
| `not_grasped` | No two-pad contact when the lift began |

Only `held` counts as success. The 1 mm threshold is about 280 times the largest
creep measured at 1.5 times the required force.

On the arm, success also requires that the object pivots by at most 0.05 rad
([protocol](baseline_evaluation_protocol.md)).

## Data splits

| Split | Seeds | Use |
| --- | --- | --- |
| Development | 0-9999 | Building and preliminary comparison |
| Tuning | 10000-19999 | Selecting gains and thresholds |
| Held-out | 20000-29999 | One final evaluation in Phase 10 |

Asking for a held-out seed raises an error unless the caller unlocks it explicitly.

## Comparisons

- Controllers run on the same seeds, so comparisons are paired.
- Proportions carry 95 % Wilson intervals. Discordant pairs are tested with the exact
  McNemar test; paired force differences carry 95 % bootstrap intervals.
- Force metrics are compared only on scenarios both controllers held. A dropped
  object has no meaningful hold force.
- Phase 01 makes eight outcome comparisons without correction. They are exploratory.

## Tuning

A selection rule is written into the study before its first run. If no candidate
qualifies, the result is kept and the design changes. This happened twice with C1.

## Reproduction

```bash
uv run tactile-bench study tuning
```

```bash
uv run tactile-bench study baseline
```

```bash
uv run tactile-bench study physics
```

```bash
uv run tactile-bench figures
```

Each study takes under a minute on a 10-core laptop and overwrites the files in
`results/phase_01/`. The JSON summaries record commit, versions and platform.
