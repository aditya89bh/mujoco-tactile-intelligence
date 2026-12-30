# Environment design

Station 01 is built (Phase 02). Stations 02 and 03 are proposals; **nothing of them is
implemented**.

## Shared design

- Each station implements `GraspEnvironment` and reuses the sensors, controllers,
  recorder and metrics of the bench.
- Visual meshes and primitive collision geometry are separate. Contacts that decide a
  grasp use primitives, whose behaviour Phase 01 has validated.
- One material set: light grey aluminium extrusion, dark powder-coated steel, neutral
  work surfaces, a single safety accent colour.
- Every station has overview, operator, gripper close-up and top cameras.
- Before use, each arm and gripper must repeat the bench's friction-limit and in-hand
  motion checks.

## Candidate assets

Licences read from [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie)
at commit `0b8773ab` on 2026-12-30.

| Model | Licence | Intended use |
| --- | --- | --- |
| `franka_emika_panda` | Apache-2.0 | Laboratory arm (required) |
| `franka_fr3` | Apache-2.0 | Alternative to the Panda |
| `universal_robots_ur5e` | BSD-3-Clause style, ROS-Industrial | Delicate handling arm |
| `universal_robots_ur10e` | BSD-3-Clause style, ROS-Industrial | Warehouse arm, for reach |
| `kuka_iiwa_14` | BSD-3-Clause (via Drake) | Alternative arm |
| `robotiq_2f85` | BSD-2-Clause, ROS-Industrial | Gripper for the UR arms |

Vendored files keep their licence, upstream commit and checksums, as in the earlier
repositories. Benches, trays, conveyor, bins and packages will be modelled here, which
avoids unclear licences. A model's licence does not grant use of the maker's
trademarks.

The 2F-85 is an underactuated linkage, so its jaw force depends on opening. The bench
does not represent this; the warehouse phase needs its own force calibration.

## Station 01: industrial tactile laboratory (built)

![Laboratory](media/laboratory_overview.png)

`simulation/laboratory.py` holds everything with contacts, `simulation/decoration.py`
everything else. A test compares both versions of the scene: with decoration the
simulated trace is bitwise the same.

| Element | Dimensions | Collision |
| --- | --- | --- |
| Workbench, extrusion frame | 1.10 x 1.80 m, 0.80 m high | Top: box |
| Franka Panda with instrumented jaw | base at the world origin | Menagerie's hulls, box pads |
| Presentation and output trays | 260 x 260 x 50 mm at (0.50, ∓0.22) m | Box; the rims are visual |
| Disturbance rig | 240 mm stroke, up to 40 N, axis at z = 0.30 m | Rounded tip |
| Calibration fixture with reference cell and weights | | **Visual only** |
| Two machine-vision cameras on a gantry | | **Visual only** |
| Guarding on three sides, light curtain, signal tower, emergency stop | 2.3 x 2.7 m | **Visual only** |

The rig pushes a held object at x = 0.55 m on its axis with a controlled force. It
replaces the bench's ideal wrench by a contact.

**What is not functional.** The calibration fixture cannot be touched, the cameras of the
gantry produce no images for the robot, and the safety devices have no logic. They show
where such equipment stands. The arm's distance to the gantry was checked for the example
task only.

Viewpoints: `overview`, `operator`, `task`, `rig`, `robot_side`, `top` and `gripper`,
which moves with the hand.

### Objects

| Object | Size (mm) | Mass (kg) | Friction |
| --- | --- | --- | --- |
| Cuboid, cylinder, sphere | 50 wide | 0.30 | 0.50 |
| Machined part | 50 x 70 x 70 | 0.53 | 0.35 |
| Carton | 60 x 90 x 80 | 0.18 | 0.45 |
| Plastic container | 70 x 84 x 80 | 0.25 | 0.30 |
| Bottle | 62 x 130 | 0.50 | 0.45 |
| Cast bracket, asymmetric | 50 x 80 x 70 | 0.55 | 0.40 |
| Housing with an 18 mm offset centre of mass | 50 x 90 x 80 | 0.40 | 0.50 |

All are rigid. Mass and friction are plausible round numbers, not measurements, and can
be changed in the configuration, as can inertia and geometry. There is no damage model.

### Rendering

Images come from MuJoCo's own renderer. Headless Linux needs `MUJOCO_GL=egl` and Mesa
(`libegl1`, `libgl1-mesa-dri`). Without a GPU one annotated video frame takes about half
a second to a second. CI does not render.

## Station 02: warehouse sorting (Phase 06)

```
   infeed conveyor ═══════►  [pick zone]  ──►  bins A | B | C
                              (UR10e)
```

Cartons, tubs and bottles with varied mass distribution and friction. The main new
physics is inertial load during transport. The conveyor is a velocity-controlled
surface; its contact behaviour needs its own validation.

## Station 03: delicate handling (Phase 07)

```
   [presentation tray]  ──►  (UR5e)  ──►  [packaging cell]
```

Fruit-like compliant objects, glass containers, thin-walled packs. Each object
carries a force limit that serves as a **damage-risk proxy**. Compliant objects need a
deformable or lumped model, which must be validated separately before any result about
compliance is reported.
