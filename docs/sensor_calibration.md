# Calibration of the simulated fingertip

`tactile-bench study tactile-calibration` runs the same procedure a real fingertip would
get: known loads on the rig, readings against loads. It runs once on the ideal sensor and
once with assumed errors (5 % gain, 3 % crosstalk, 10 mN bias, hysteresis and resolution,
5 mN noise, 10 ms delay; see [the error model](sensor_noise_model.md)).

## Procedure

1. **Zero**: reading with the object lifted off. Subtracted from everything after.
2. **Normal response**: 2, 5, 10, 15, 20 N up and down again, 0.3 s per level; the last
   60 ms are averaged. A line is fitted to the rising part.
3. **Shear response**: -3 to 3 N at 10 N normal force. Slope of the shear reading, and of
   the normal reading as crosstalk.
4. **Repeatability**: 10 N three times, unloaded in between.
5. **Spatial response**: balls of 5 and 15 mm radius pressed on at nine places with 5 N; centre
   of pressure against the contact point known from geometry.
6. **Latency**: a force step; time shift between applied and reported force.

## Results

![Calibration](figures/calibration.png)

| Metric | Ideal | Assumed errors |
| --- | --- | --- |
| Zero, normal / shear (N) | 0 / 0 | 0.015 / 0.135 |
| Normal gain | 1.0001 | 0.957 |
| Normal nonlinearity, rms (N) | 0.0008 | 0.051 |
| Largest difference between loading and unloading (N) | 0.0009 | 0.60 |
| Shear gain | 1.0000 | 0.981 |
| Shear offset at 10 N normal force (N) | 0.0000 | 0.45 |
| Normal force into shear | 0.0000 | 0.015 |
| Shear force into normal | 0.0000 | 0.0000 |
| Repeatability, standard deviation (N) | 0.0002 | 0.15 |
| Centre of pressure, rms / worst error (mm) | 0.12 / 0.21 | 0.14 / 0.24 |
| Latency (ms) | 0 | 10.8 |

- **The ideal sensor reports the contact force.** That is expected: the taxel springs carry
  it. It checks signs, units, frames and summation, not realism.
- **The centre of pressure is limited by the grid, not by noise.** With 2.5 mm pitch the
  error is 0.12 mm without any sensor error.
- Hysteresis adds up over the loaded taxels: 10 mN each becomes 0.6 N in total.
- Of the 10.8 ms latency, 10 ms are the configured delay. The rest comes with the other
  errors, which change the shape of the step.

## Pressure

A frame holds forces, not pressures. `estimate_contact` divides each force by the area of
**its grid cell** (6.25 mm² at 8 x 8) and says so in its result. The true contact in a cell can
be smaller, for example under a small ball, and its pressure then higher. Contact area
counts whole cells above 10 mN.

## Using it

The fitted gain, offset and crosstalk are not applied automatically. Phase 04 has to decide
whether its detectors see calibrated or raw frames, and state it.
