# Sensor error model

`sensors/errors.py` stands between the simulated element forces and the frame a controller
receives. Every stage is off by default (**ideal mode**, which returns the simulated value
unchanged). Errors never touch the physics; a test compares the traces.

**The magnitudes used in this repository are round numbers for sensitivity studies. They
describe no commercial sensor.**

| Stage | Parameter | Model |
| --- | --- | --- |
| Skin | `gain_error` | Fixed relative gain per element and axis, normal distribution |
| | `crosstalk` | This share of the normal force appears in each shear axis |
| | `hysteresis_n` | Four play operators; the value is the half width of the loop |
| Transducer | `bias_n`, `drift_n_s` | Fixed offset, and offset growing linearly in time, per element |
| | `noise_n` | White, per sample |
| | `saturation_normal_n`, `saturation_shear_n` | Clipping |
| Converter | `resolution_n` | Rounding |
| Bus | `period_s` | Sample and hold |
| | `delay_s` | Constant transport delay. `time_s` stays the time of the sample |
| | `dropout` | An element is lost with this probability per sample: last value, marked invalid |

Stages apply in this order. Draws depend only on the seed and the finger, so a run repeats
exactly. `tare()` subtracts the present reading; done on an unloaded sensor, it removes bias
but not drift, gain or crosstalk.

## Each error alone

`tactile-bench study tactile-calibration`, file `sensor_errors.csv`. One recorded load
history: press to 10 N, shear to 80 % of the limit, hold, release. RMS deviation from the
ideal reading over five seeds:

| Error | One taxel, normal (N) | Total normal (N) | Total shear (N) | Centre (mm) |
| --- | --- | --- | --- | --- |
| Noise 5 mN | 0.005 | 0.04 | 0.04 | 0.02 |
| Resolution 10 mN | 0.003 | 0.04 | 0.06 | 0.00 |
| Bias 10 mN | 0.011 | 0.07 | 0.05 | 0.04 |
| Gain 5 % | 0.022 | 0.12 | 0.02 | 0.05 |
| Crosstalk 3 % | 0 | 0 | **0.30** | 0 |
| Hysteresis 10 mN | 0.002 | 0.06 | **0.27** | 0 |
| Saturation 0.4 N | 0.124 | **1.92** | 0.02 | 0 |
| Dropout 2 % | 0.000 | 0.36 | 0.09 | 0.12 |
| Drift, sampling, delay | at most 0.005 | at most 0.04 | at most 0.07 | at most 0.02 |

The exact settings are `ASSUMED_ERRORS` in `studies/tactile_calibration.py`.

- **Errors that all elements share survive summation; random ones average out.**
  Crosstalk and hysteresis therefore dominate the total shear.
- Dropout hurts sums, not elements: the sum omits an invalid element. A consumer that
  uses the held value or interpolates would do better.

Combinations of faults are Phase 09.

## Not modelled

Temperature, ageing, wear, viscoelastic creep of the skin, coloured noise, noise that
grows with the signal, correlated dropout, jitter, optical or magnetic effects.
