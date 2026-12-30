# Slip detection: questions, prior work, and what follows for this phase

Phase 04A, bench only, simulation only. Every reference was looked up in Crossref or on arXiv. Only the
ones marked * were read beyond their abstract.

## The question

> Can plausible tactile observations warn of gross slip early enough to act, under uncertainty and on
> different shapes, without knowing the friction coefficient?

Early detection counts, not classification after the fact. That shaped four decisions, all made before
any detector was written ([detector_evaluation_protocol.md](detector_evaluation_protocol.md)):

1. **The target is gross slip, ahead of time.** Partial slip is present in nearly every stable grasp here.
2. **Events are scored, not only samples.** A detector with excellent sample statistics can still warn too late.
3. **An alarm that never stops is not a detection.**
4. **False alarms are counted per minute of holding**, because that is what a grip controller pays for.

## What others report

| Work | Sensor and method | Reported | What it means here |
| --- | --- | --- | --- |
| Johansson, Westling 1984 [1], 1987 [2] | People lifting objects | Local slips at the fingertip lead to a higher grip force | The strategy to imitate: react to local slip, before the object moves |
| Francomano et al. 2013 [3], Chen et al. 2018 [4] | Reviews | Methods from friction estimation to vibration and local slip | Slip *detection* and friction *estimation* are different tasks |
| Romano et al. 2011 [5] | Pressure arrays and acceleration on a gripper | Grasp control from tactile events | High-frequency force disturbance as a slip cue. In simulation this cue is suspect, see below |
| Su et al. 2015 [6] | BioTac | Force estimation and slip classification | |
| Veiga et al. 2015 [7] | BioTac, learned | *Predicts* slip ahead | Same target as ours |
| Rigi et al. 2018 [8] | Event camera behind silicone | Incipient slip found with 44.1 ms latency on average | The order of magnitude of a good real system |
| James, Lepora 2021 [9] | Optical tactile hand, classifier | Slip detection used to stabilise grasps | |
| Wang et al. 2023 [10] | PapillArray, learned | 95.6 % detection on recorded data; 96.8 % on another gripper | Transfer to another setup is tested, as it should be |
| Ayral et al. 2026 [11*] | Piezoelectric and piezoresistive layers | Slip onset found after 20.4 ± 6 ms, theoretical grasp response of about 30 ms | Reaction budget, see [detection_latency_analysis.md](detection_latency_analysis.md) |

**These numbers cannot be compared with ours.** They come from hardware, other objects, and other definitions of slip
and of success. Most measure the delay *after* slip began. We ask for a warning *before*.

## Open problems this phase can address

- **How early?** Published latencies start at slip onset. Whether partial slip gives useful warning depends on how
  the load rises, which a simulation can vary at will.
- **Distributed or aggregate?** The same episodes, training and rule with and without spatial information.
- **Curved objects.** Phase 03 found that the simplest spatial feature fails on a ball. The reason decides whether a better
  sensor or a better feature is needed ([tactile_feature_analysis.md](tactile_feature_analysis.md)).
- **Uncertainty.** One recording passed through many simulated sensors gives paired comparisons that hardware cannot.

## What it cannot address

- **Vibration.** Real detectors often listen for stick-slip. MuJoCo's contacts produce ripple of numerical
  origin, so a high-frequency detector would learn the solver. Features stop at the scale of tens of milliseconds, and a
  control detector that sees only the normal force checks for leaks.
- **Real friction**, which varies with pressure, speed, time and humidity. One set lets it vary over the patch by ±25 %.
- **The elastomer.** Taxels here are independent springs.

## Why no neural network

The brief excludes deep learning, and the data would not justify it: labels and inputs come from one Coulomb law. A flexible
model would fit that law and say little about sensing. The most complex detector is a logistic regression whose weights can
be read. On a rare positive class, precision and recall tell more than the ROC curve [12].

## References

1. Johansson, Westling. Roles of glabrous skin receptors and sensorimotor memory in automatic control of precision grip when lifting rougher or more slippery objects. Exp. Brain Res. 56 (1984). doi:10.1007/bf00237997
2. Johansson, Westling. Signals in tactile afferents from the fingers eliciting adaptive motor responses during precision grip. Exp. Brain Res. 66 (1987). doi:10.1007/bf00236210
3. Francomano, Accoto, Guglielmelli. Artificial Sense of Slip: A Review. IEEE Sens. J. 13 (2013). doi:10.1109/jsen.2013.2252890
4. Chen, Khamis, Birznieks, Lepora, Redmond. Tactile Sensors for Friction Estimation and Incipient Slip Detection. IEEE Sens. J. 18 (2018). doi:10.1109/jsen.2018.2868340
5. Romano, Hsiao, Niemeyer, Chitta, Kuchenbecker. Human-Inspired Robotic Grasp Control With Tactile Sensing. IEEE Trans. Robot. 27 (2011). doi:10.1109/tro.2011.2162271
6. Su, Hausman, Chebotar, Molchanov, Loeb, Sukhatme, Schaal. Force estimation and slip detection/classification for grip control using a biomimetic tactile sensor. Humanoids (2015). doi:10.1109/humanoids.2015.7363558
7. Veiga, van Hoof, Peters, Hermans. Stabilizing novel objects by learning to predict tactile slip. IROS (2015). doi:10.1109/iros.2015.7354090
8. Rigi, Baghaei Naeini, Makris, Zweiri. A Novel Event-Based Incipient Slip Detection Using Dynamic Active-Pixel Vision Sensor (DAVIS). Sensors 18 (2018) 333. doi:10.3390/s18020333
9. James, Lepora. Slip Detection for Grasp Stabilization With a Multifingered Tactile Robot Hand. IEEE Trans. Robot. 37 (2021). doi:10.1109/tro.2020.3031245
10. Wang, Martinez Ulloa, Burke, Cordova Bulens, Redmond. Robust Learning-Based Incipient Slip Detection using the PapillArray Optical Tactile Sensor for Improved Robotic Gripping. arXiv:2307.04011 (2023).
11. *Ayral, Aloui, Grossard. Reactive Slip Control in Multifingered Grasping: Hybrid Tactile Sensing and Internal-Force Optimization. arXiv:2602.16127 (2026).
12. Saito, Rehmsmeier. The Precision-Recall Plot Is More Informative than the ROC Plot When Evaluating Binary Classifiers on Imbalanced Datasets. PLOS ONE 10 (2015). doi:10.1371/journal.pone.0118432
13. Savitzky, Golay. Smoothing and Differentiation of Data by Simplified Least Squares Procedures. Anal. Chem. 36 (1964). doi:10.1021/ac60214a047 (used in [signal_processing.md](signal_processing.md))
