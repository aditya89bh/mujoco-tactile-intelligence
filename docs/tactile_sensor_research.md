# Tactile sensing and partial slip: what the literature supports

Scope: only what decides how a fingertip is modelled here. "Measured" means a published
measurement on the named object. "Assumed" means a number we chose. Every reference was
looked up in Crossref or read in full text; the ones read in full are marked *.

## Partial and gross slip

A curved, compliant fingertip pressed on an object has high pressure in the centre and none
at the edge. Under a tangential load the edge reaches its friction limit first and slides
while the centre still sticks. This is partial (incipient) slip. When the sliding region
has reached the centre the object slides as a whole: gross slip.

Measured on human fingers against glass, slip starts at the periphery and closes in on the
centre [1*]. Above a threshold force the
share that sticks fell linearly with the tangential force [1*].
Skin strains reach 50 % while this happens [2*]. GelSight sees the same
order, edge first, in an elastomer pad [3*].

## Models

| Model | Sliding share `s` at load `q = T / (mu N)` | Assumes | Applies to |
| --- | --- | --- | --- |
| Cattaneo-Mindlin [4, 5, 6] | `s = 1 - (1 - q)^(2/3)` (area) | Two elastic half-spaces, sphere contact, slip along the load | Contact much smaller than the body. Approximate: slip in the annulus is not exactly along the load [7*] |
| Independent springs (Winkler, brush) | `s = 1 - (1 - q)^(1/2)` | No coupling between neighbours, parabolic pressure | Thin soft layers on a stiff backing |
| Coulomb point contact | none: sticks until `q = 1` | One friction limit | Rigid pads of Phases 01 and 02 |
| LuGre and its distributed form [8, 9] | needs a distribution over the patch | Bristles with a dynamic friction law | Tyres and joints; adds velocity dependence we have no data for |
| Limit surface [10, 11] | force and moment at gross slip only | Quasi-static | Combined force and torsion |

We use the brush model: fingertip sensors are elastomer layers of 1 to 8 mm on a rigid
backing, closer to independent springs than to a half-space. The two theories differ by at
most 0.11 in `s`, and measurements on fingers follow neither exactly [1*]. A result that
depends on that difference is a property of the model.

Formulas for a tip of curvature `R` with stiffness per area `kn`, `ks`:

- normal force `N = pi kn R d^2` at compression `d`; contact radius `a = sqrt(2 R d)`; peak
  pressure `p0 = kn d`;
- tangential shift `u = s mu p0 / ks`, so `u = mu p0 / ks` at gross slip;
- largest pure moment `8/15 mu N a`.

Mindlin and Deresiewicz [5] showed that the state after unloading depends on the history.
`analysis/partial_slip.py` therefore keeps the shear of every bristle.

## Numbers

| Quantity | Measured in the literature | Used here (assumed) |
| --- | --- | --- |
| Shear stiffness of a fingertip | Human: about 1 N/mm along the finger, 0.5 N/mm across, as quoted in [1*] from [12] | 64 N/mm for a full 20 x 20 mm pad, about 20 to 40 N/mm for typical patches |
| Elastic modulus | Human finger pad, compression: 28 to 69 kPa depending on method [1*, 13*]. GelSight gel: shear modulus 0.145 MPa [3*] | Not a modulus: 1.6e8 N/m^3 in normal and shear, per pad area |
| Friction coefficient | Finger on glass 1.3 to 2.4, falling with load [1*]; `mu = 1.63 W^-0.33` [2*]; finger 0.6 on aluminium, 0.9 on rubber hose [14*] | 0.2 to 1.0, independent of load |
| Layer thickness and hardness | GelSight gels Shore A 5 to 20, softer in fingertips [3*]; uSkin 8 mm of Ecoflex 00-30 [15*] | Not modelled |
| Damping | **No value found that applies to a robot fingertip** | 0.7 of critical, for numerical stability |

How stiff is 1.6e8 N/m^3? A layer of shear modulus `G` and thickness `h` has about
`ks = G / h`. With GelSight's 0.145 MPa that is a layer of 0.9 mm. A 4 mm layer would be
about four times softer, and a human fingertip softer still. **The default skin represents a
thin, stiff elastomer.** It shifts by 0.2 to 0.6 mm before it slips; a softer one shifts
further. `docs/taxel_array_design.md` gives the sensitivity.

Friction that falls with load, viscoelasticity, large strain, moisture and wear are real
[1*, 2*, 3*, 16*] and are not in the model.

## Sensors

| Sensor | What it measures | Published characteristics |
| --- | --- | --- |
| GelSight [3*] | Surface geometry by camera; shear from printed markers | 30 to 100 um resolution on compact devices, 30 Hz camera, force below 0.05 N detectable |
| DIGIT [17*] | The same principle, compact | 20 x 27 x 18 mm, 20 g, 19 x 16 mm field, 640 x 480 at 60 Hz |
| BioTac [18, 19*] | Fluid pressure, vibration, temperature and 19 electrodes | Forces only by a learned or fitted model |
| uSkin [15*] | Three-axis displacement of magnets per taxel | About 1 gf resolution, tested to 1450 gf, 100 Hz in the tests, with hysteresis and crosstalk |

A camera sensor measures displacement; a taxel array measures force per element. Our frames
are of the second kind and stand for no product. Reviews of slip sensing [20, 21, 22] list
force ratios, vibration, marker motion and learned features, and agree that the friction
coefficient is rarely known in advance. Humans use the same local slips to adjust grip [23]
and can perceive partial slip [24].

Calibration practice in these papers: known loads against readings, loading and unloading
separately, crosstalk between axes, response time. `docs/sensor_calibration.md` follows it.

## MuJoCo

Contacts are convex, regularised constraints [25]. A sliding contact then also separates,
in proportion to its speed. Phase 01 saw this as grip force rising during slip. It is an
artefact of the solver, not of friction. `docs/taxel_array_design.md` shows how the
fingertip was built to suppress it.

## References

1. *Delhaye, Lefèvre, Thonnard. Dynamics of fingertip contact during the onset of tangential slip. J. R. Soc. Interface 11 (2014) 20140698. doi:10.1098/rsif.2014.0698
2. *Delhaye, Barrea, Edin, Lefèvre, Thonnard. Surface strain measurements of fingertip skin under shearing. J. R. Soc. Interface 13 (2016) 20150874. doi:10.1098/rsif.2015.0874
3. *Yuan, Dong, Adelson. GelSight: High-Resolution Robot Tactile Sensors for Estimating Geometry and Force. Sensors 17 (2017) 2762. doi:10.3390/s17122762
4. Mindlin. Compliance of Elastic Bodies in Contact. J. Appl. Mech. 16 (1949) 259. doi:10.1115/1.4009973
5. Mindlin, Deresiewicz. Elastic Spheres in Contact Under Varying Oblique Forces. J. Appl. Mech. 20 (1953) 327. doi:10.1115/1.4010702
6. Johnson. Contact Mechanics. Cambridge University Press (1985). doi:10.1017/cbo9781139171731. Experiments: Proc. R. Soc. A 230 (1955) 531. doi:10.1098/rspa.1955.0149
7. *Heß, Li. Tangential contacts of three-dimensional power-law graded elastic solids: A general theory and application to partial slip. arXiv:2207.13166 (2022).
8. Canudas de Wit, Olsson, Åström, Lischinsky. A new model for control of systems with friction. IEEE Trans. Autom. Control 40 (1995) 419. doi:10.1109/9.376053
9. Canudas-de-Wit, Tsiotras, Velenis, Basset, Gissinger. Dynamic Friction Models for Road/Tire Longitudinal Interaction. Veh. Syst. Dyn. 39 (2003) 189. doi:10.1076/vesd.39.3.189.14152
10. Howe, Cutkosky. Practical Force-Motion Models for Sliding Manipulation. Int. J. Robot. Res. 15 (1996) 557. doi:10.1177/027836499601500603
11. Xydas, Kao. Modeling of Contact Mechanics and Friction Limit Surfaces for Soft Fingers in Robotics. Int. J. Robot. Res. 18 (1999) 941. doi:10.1177/02783649922066673
12. Nakazawa, Ikeura, Inooka. Characteristics of human fingertips in the shearing direction. Biol. Cybern. 82 (2000) 207. doi:10.1007/s004220050020
13. *Dzidek, Adams, Andrews, Zhang, Johnson. Contact mechanics of the human finger pad under compressive loads. J. R. Soc. Interface 14 (2017) 20160935. doi:10.1098/rsif.2016.0935
14. *Seo, Armstrong. Friction coefficients in a longitudinal direction between the finger pad and selected materials. Ergonomics 52 (2009) 609. doi:10.1080/00140130802471595
15. *Tomo et al. Design and Characterization of a Three-Axis Hall Effect-Based Soft Skin Sensor. Sensors 16 (2016) 491. doi:10.3390/s16040491
16. *Adams et al. Finger pad friction and its role in grip and touch. J. R. Soc. Interface 10 (2013) 20120467. doi:10.1098/rsif.2012.0467
17. *Lambeta et al. DIGIT. IEEE Robot. Autom. Lett. 5 (2020) 3838. doi:10.1109/lra.2020.2977257
18. Wettels, Santos, Johansson, Loeb. Biomimetic Tactile Sensor Array. Adv. Robot. 22 (2008) 829. doi:10.1163/156855308x314533
19. *Narang, Sundaralingam, Van Wyk, Mousavian, Fox. Interpreting and predicting tactile signals for the SynTouch BioTac. Int. J. Robot. Res. 40 (2021) 1467. doi:10.1177/02783649211047634
20. Chen, Khamis, Birznieks, Lepora, Redmond. Tactile Sensors for Friction Estimation and Incipient Slip Detection. IEEE Sens. J. 18 (2018) 9049. doi:10.1109/jsen.2018.2868340
21. Romeo, Zollo. Methods and Sensors for Slip Detection in Robotics: A Survey. IEEE Access 8 (2020) 73027. doi:10.1109/access.2020.2987849
22. Dahiya, Metta, Valle, Sandini. Tactile Sensing: From Humans to Humanoids. IEEE Trans. Robot. 26 (2010) 1. doi:10.1109/tro.2009.2033627
23. Johansson, Flanagan. Coding and use of tactile signals from the fingertips in object manipulation tasks. Nat. Rev. Neurosci. 10 (2009) 345. doi:10.1038/nrn2621
24. Barrea, Delhaye, Lefèvre, Thonnard. Perception of partial slips under tangential loading of the fingertip. Sci. Rep. 8 (2018) 7032. doi:10.1038/s41598-018-25226-w
25. Todorov. Convex and analytically-invertible dynamics with contacts and constraints. ICRA (2014) 6054. doi:10.1109/icra.2014.6907751
