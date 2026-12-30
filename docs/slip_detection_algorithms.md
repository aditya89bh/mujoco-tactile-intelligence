# The slip detectors

`detection/` holds everything a robot would run: filters, features, scores, alarm. It imports `interfaces` and nothing else of the
project, and a test checks that. Design and evaluation are in `studies/slip_detection.py`.

```
tactile frames -> causal filter -> features -> score -> threshold, hysteresis -> alarm
```

| | Score | Free choices | Deployable |
| --- | --- | --- | --- |
| **D0** object motion | True displacement of the object, alarm at 0.5 mm | none | **No**, privileged |
| Reference: known friction | D1 divided by the true friction coefficient, alarm at 0.8 | none | **No**, privileged |
| **D1** force ratio | Total shear over normal force | filter, threshold | Yes, from a load cell too |
| **D2** ratio rate | Its rate of change | filter, threshold | Yes |
| **D3** distribution | `uniformity`, `limit_use` or `progress` | index, filter, threshold | Yes |
| **D4** distribution and rate | D3 extrapolated by 20, 50 or 100 ms | index, lead, filter, threshold | Yes |
| **D5** logistic regression | 18 features, standardised, L2 penalty | penalty, filter, threshold | Yes |

D5 also exists on aggregate features only, on spatial features only, and in two ablations. The control sees only the normal force.

**D1 estimates how close the load is to a limit it does not know. It does not detect slip.** Its threshold is a friction
coefficient in disguise, which the shifted sets expose. D3 with `limit_use` estimates the friction in the hand. Only D3 to D5
look at the slip pattern itself.

## Alarm

Starts at the second sample in a row above the threshold (2 ms), ends below 90 % of it, and joins alarms less than 50 ms apart.
Two thresholds per detector: **strict** counts every false alarm, **risk** forgives those raised while the grasp truly used
80 % or more of its friction. Strict is the primary result.

## Design

Logistic regression is fitted by Newton's method on the training set, 162 episodes. Everything else is chosen on the tuning set by the rules in
[the protocol](detector_evaluation_protocol.md). Chosen with moderate errors:

| | Filter | Constants | Threshold strict / risk |
| --- | --- | --- | --- |
| D1 | Savitzky-Golay 60 ms | | 0.62 / 0.57 |
| D3 | Savitzky-Golay 60 ms | `uniformity` | 0.90 / 0.83 |
| D4 | none | `uniformity`, 20 ms | 1.84 / 1.84 |
| D5 aggregate | moving average 30 ms | penalty 1e-4 | 0.80 / 0.80 |
| D5 all | none | penalty 1e-3 | 0.69 / 0.52 |

All weights are in `detector_weights.csv`, all 440 or so trials in `detector_trials.csv`, the finished detectors in `detector_designs.json`.

## Cost

One update for both fingertips, Python, one core. The control period is 2000 µs.

| | Median | 99th percentile |
| --- | --- | --- |
| D1 alone | 12 µs | 33 µs |
| D3 | 575 µs | 1142 µs |
| D5 | 593 µs | 1095 µs |

D3 computes all features although it needs one, so its cost can be reduced a lot. **Distributed detectors fit into the control period, at about fifty
times the cost of a force ratio.** The regression itself costs nothing noticeable.

## In use

```python
detector = SlipDetector(design)
detection = detector.update(observation, unloaded=..., carrying=...)
```

The task layer says when nothing is held yet and when the lift begins. `load_designs` reads the committed detectors.
A test checks that this gives the same scores as the batch evaluation, and that the future does not matter.

```bash
MUJOCO_GL=egl uv run tactile-bench tactile configs/tactile/gross_slip.toml --moderate-errors \
  --detector "D3 distribution" --video slip.mp4
```
