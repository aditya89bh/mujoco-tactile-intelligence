# Tactile interface for ROS 2 Jazzy

A design for Phase 08. **Documentation only: no message, node or driver exists, and nothing
here has been compiled or run.** It extends [the ROS 2 plan](ros2_integration_plan.md).

## Messages (package `tactile_interfaces`)

```
# TactileFrame.msg: one fingertip, one sample
std_msgs/Header header          # stamp: when the forces were sampled. frame_id: the pad
uint32 sequence                 # +1 per sample, so that gaps are visible
string calibration_id           # which calibration was applied, empty if raw
uint8 source                    # which kind of data this is
uint8 SOURCE_LOAD_CELL=0
uint8 SOURCE_BRUSH_MODEL=1      # model-derived, not a measurement
uint8 SOURCE_TAXEL_ARRAY=2
float32[] normal_n              # row-major, pad y first, then pad z
float32[] shear_y_n
float32[] shear_z_n
uint8[] status                  # per element
uint8 STATUS_OK=0
uint8 STATUS_STALE=1            # last good value repeated
uint8 STATUS_SATURATED=2
uint8 STATUS_FAILED=3
```

```
# TactileLayout.msg: constant geometry, sent once
std_msgs/Header header
uint32 rows
uint32 columns
geometry_msgs/Point32[] positions   # in the pad frame, metres
float32 element_area_m2             # assumed effective area, for pressure estimates
float32 range_normal_n
float32 range_shear_n
float32 nominal_rate_hz
```

```
# TactileCalibration.msg: constant, sent once per calibration
string calibration_id
builtin_interfaces/Time performed_at
float32[] gain_normal
float32[] gain_shear_y
float32[] gain_shear_z
float32[] offset_normal_n
float32[] normal_into_shear_y
float32[] normal_into_shear_z
float32 rms_error_n
```

**No slip label, contact state or friction value is part of these messages.** In simulation,
truth goes to a separate topic under `/simulation/`, so that a controller cannot subscribe
to it by accident. Estimates such as centre of pressure get their own message from the node
that computes them.

Mapping from the code: `TactileFrame.time_s` → `header.stamp`, `normal_n` and `shear_n` →
arrays, `valid = False` → `STATUS_STALE`, `positions_m` and `element_area_m2` → layout.

## Conventions

| Topic | Convention |
| --- | --- |
| Units | SI: newton, metre, second. Pressure only as a derived estimate in pascal |
| Frames | `left_pad`, `right_pad`: x along the inward normal, z along the finger away from the hand (REP 103 right-handed). Published by `robot_state_publisher` |
| Sign | Force the pad applies **to the object**. A drive that reports the reaction must flip it in the hardware component |
| Time stamp | Time of sampling, never of publishing. `/clock` in simulation |
| Order | Element index `i = row · columns + column`, fixed by the layout |

## Topics and QoS

| Topic | Type | Rate | QoS |
| --- | --- | --- | --- |
| `/gripper/left/tactile`, `/right/tactile` | `TactileFrame` | sensor rate, 100 to 500 Hz | best effort, volatile, keep last 1 |
| `.../layout`, `.../calibration` | as above | once | reliable, **transient local**, keep last 1 |
| `/gripper/left/wrench` | `geometry_msgs/WrenchStamped` | 500 Hz | sensor data |
| `/diagnostics` | `diagnostic_msgs/DiagnosticArray` | 1 Hz | reliable |
| `/simulation/contact_truth` | simulation only | 500 Hz | reliable, for recording |

An 8 x 8 frame has 12 bytes of force and 1 of status per element, below 1 kB with its header:
about 0.4 MB/s per finger at 500 Hz. A recorder that must not lose frames subscribes with a
deeper queue.

Diagnostics report the measured rate, age of the last frame, share of failed and saturated
elements, zero drift since the last tare, and the calibration in use.

## `ros2_control`

A controller must not wait for a topic. The hardware component therefore exports state
interfaces, and a broadcaster publishes the messages:

- `left_tactile/normal.0` to `.63`, likewise `shear_y`, `shear_z` and `status`: 256
  interfaces per finger. That works but is unwieldy. If Jazzy's handles turn out to be
  costly at this size, export summed forces, centre of pressure and age, and pass the array
  through a realtime buffer inside one process. This must be measured in Phase 08.
- `left_tactile/age_s`. The controller falls back to force control if it exceeds a limit.
- Tare is a service, refused while anything is held.
- On the arm, sampling and control at 500 Hz share one update cycle, so a frame is at most one
  cycle old plus the sensor's own delay.

## Recording

rosbag2 with MCAP storage: both tactile topics, layout, calibration, wrenches, joint states,
`/tf`, `/tf_static`, commands and `/clock`; in simulation also `/simulation/contact_truth`.
Transient-local topics need matching QoS overrides in the recorder. A converter to the trace
channels of `experiments/trace.py` lets the Python studies read a bag.

## Open points

- Frames above 1 kHz or arrays above 16 x 16 need a different transport.
- Real fingertips report counts or images. Where conversion to newtons happens, and with what
  error, depends on the product.
