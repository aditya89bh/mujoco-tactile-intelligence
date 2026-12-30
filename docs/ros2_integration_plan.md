# ROS 2 Jazzy integration plan

For Phase 08. **No ROS 2 code exists yet and nothing here has been tested.** This
page fixes the boundaries that the code already respects. Names, frames and interfaces
for the Panda are in [franka_integration.md](franka_integration.md#preparation-for-ros-2).

## Principle

Experiments that produce results run headless and deterministic, without ROS 2. The
ROS 2 stack runs the same controllers under real communication and scheduling. The
two are compared, not merged.

| Layer | Deterministic path | ROS 2 path |
| --- | --- | --- |
| Physics | `GripperBench` | MuJoCo in a `ros2_control` hardware component |
| Control | Python `GripController` | C++ controller plugin at 500 Hz |
| Task | `sequence_at` | Grasp, hold and release actions |
| Recording | `TraceRecorder` | rosbag2 |

## What Phase 01 prepared

- Controllers take plain values and return an effort. They hold no simulator handle.
- `Observation` maps directly to hardware state interfaces: finger position and
  velocity, and a six-value force per fingertip of which three are used.
- Controller state is explicit and `reset()` clears it, which fits the activate and
  deactivate transitions of a lifecycle controller.
- Traces of the Python controllers can be replayed into the C++ versions as a
  conformance test.

## Proposed packages

| Package | Content |
| --- | --- |
| `tactile_interfaces` | Tactile array and slip messages; grasp, hold and release actions; calibrate and tare services |
| `tactile_description` | URDF and Xacro, TF2 frames, RViz configuration |
| `tactile_hardware` | MuJoCo `SystemInterface` publishing simulation time |
| `tactile_controllers` | C++ controllers (C0 to C4) and a tactile broadcaster |
| `tactile_orchestration` | Lifecycle action servers, watchdog, diagnostics, fault injection |
| `tactile_bringup` | Launch files and launch tests |

Existing broadcasters cover joint states and fingertip force-torque data. A custom
broadcaster is needed only for taxel arrays. Its messages are drafted in
[tactile_ros2_interface.md](tactile_ros2_interface.md).

## Order of work

1. Description and hardware component, checked with stock controllers.
2. C0 and C1 in C++, checked against recorded Python traces.
3. Actions with cancellation and timeouts; calibration and tare services.
4. Controller switching, watchdog and fallback to a safe grip force.
5. Sensor QoS, executors and callback groups, latency measurement and tracing.
6. Fault injection, rosbag2 replay, diagnostics and launch tests in CI.

## Risks

- **Determinism.** Message timing varies between runs. The earlier grasping project
  saw 1-3 % of repeated trials change outcome. ROS 2 runs need repeats and must not
  be mixed with headless results.
- **Time.** Controllers must use `/clock`. Mixing in wall time breaks latency numbers.
- **Platform.** Development here is on macOS. ROS 2 work needs Ubuntu 24.04, in a
  container or CI.
- **Fallback.** Releasing the grip is not a safe default while holding an object. The
  watchdog should hold the last safe force.
