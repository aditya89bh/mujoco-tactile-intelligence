# Incipient slip: which model could support it?

Exploratory. **No pad of the gripper was changed, and no slip detector exists.**
Reproduce with `tactile-bench study incipient-slip`.

## Question

Incipient slip means that the edge of a contact patch slides while its centre still
sticks and the object has not yet moved as a whole. The present pads touch at a few
points of one rigid body, so all of them stick or none does. Phase 03 needs a pad on
which this state exists, is physically meaningful, and is cheap enough for thousands of
episodes.

## Method

One pad, one object, no arm. The pad is pressed on with 10 N at friction 0.5, then a
tangential load rises past the friction limit within a second. Two references exist:

- **Independent springs under a parabolic pressure**: at load `q` (share of the friction
  limit) a share `1 - sqrt(1 - q)` of the area slides.
- **Cattaneo-Mindlin** for an elastic sphere: `1 - (1 - q)^(2/3)`.

A separate run holds 70 % of the limit for a second and measures creep, which should be
zero.

## Results

![Three pads under a rising load](figures/incipient_slip.png)

@@TABLE@@

"Error" is the mean difference between the sliding share and the matching theory for loads
of 5 to 95 %. Cost is processor time per simulated second for **one pad**, measured
without a GPU on one core of a cloud machine.

## Assessment

| | Rigid elements | Taxels on springs | Flex | Brush patch, post-processed |
| --- | --- | --- | --- | --- |
| Physical plausibility | **No** | Good for a soft skin with independent elements | Best in principle, elements interact | Good, same assumptions as taxels |
| Partial slip | Apparent only | Yes | Yes, coarse | Yes |
| Distributed normal and tangential force | Not unique | Yes | Yes | Yes |
| Local displacement | None | Yes, per taxel | Yes, per node | Yes, computed |
| Stability | Stable | Stable at 1 ms **only with taxels of 1 g** | Creeps | No dynamics |
| Sensor realism | Low | Like a taxel array | Like an elastomer | Like a taxel array |
| Complexity | Low | Medium | High | Low |
| Large runs | Yes | Yes, with care | No | Yes |

**Rigid elements look right and are wrong.** The share of contacts at their limit rises
with the load, much as theory asks. But the object does not move at all before gross slip,
so nothing has slid. A rigid body on many points does not determine how the load is
shared; the solver picks one answer. A detector trained on it would learn the solver.

**Taxels on springs work.** The edge slides first, the sliding share follows theory in
steps because an 8 x 8 grid has few rings, and the object shifts by 0.3 mm at 90 % load.
Curvature is essential: the flat array has equal pressure everywhere and slides all at
once. Two warnings:

- Taxels of 0.3 g slide spontaneously at 37 % of the limit with a 1 ms step. At 0.5 ms
  they behave. Real taxels are lighter still, so their mass is a numerical choice that
  must be verified.
- The noslip solver is required. Without it, the array creeps by 0.7 mm/s.

**Flex is not ready for this.** MuJoCo 4.2 accepts elastic flexes only with its `discrete`
or `Euler` integrators. `Euler` was unstable at every step tried, down to 0.05 ms.
`discrete` rejects the noslip solver, and without it the object creeps by 2 mm/s at 1 MPa.
It also costs about ten times as much as the taxels.

**The brush patch** distributes the total force of an ordinary contact over virtual taxels
after each step. It cannot disturb the dynamics. The price is that it cannot influence
them either: the object does not shift before gross slip.

## Recommendation for Phase 03

1. **Start with the brush patch behind the existing pads.** It gives distributed forces
   and a slip state with a known truth, leaves the validated physics untouched and serves
   as the reference.
2. **Build the 8 x 8 taxel array on springs as the candidate sensor**, on the bench first.
   It must repeat the friction-limit, creep and chatter checks of Phase 01 before it
   replaces the pads. Expect about 390 more degrees of freedom for two fingers.
3. Compare both on the same episodes. Where they agree, the cheap one is enough.
4. Leave flex out until MuJoCo combines it with noslip.

Stop and report if the taxel array fails the friction-limit check. Do not tune its
contact parameters until it passes.

## Limits

- Stiffness (1000 N/m normal, 700 N/m shear per taxel) and curvature (40 mm radius) were
  chosen for plausibility, not measured.
- One normal force, one friction coefficient, one direction, a flat object. No torsion.
- An array on the arm was not tried. The contact correction for rotating joints has not
  been tested with taxels.
- Agreement with a theory of independent springs shows that the array solves its own
  model. It does not show that a real fingertip behaves like independent springs.
- With static equal to sliding friction, some real precursors, such as micro-vibration,
  cannot appear.

## Failed attempts

The first version of this study reported that rigid elements creep. That was wrong: the
test rig lacked a degree of freedom, which switched off the noslip solver
([explanation](physics_assumptions.md#a-condition-of-the-noslip-solver)).
