# 1. Your first simulation

Two types do all the work, as in MuJoCo:

- **`Model`**: what the robot *is*: bodies, joints, masses, actuators, sensors. Built once.
- **`Data`**: what it is *doing*: positions, velocities, forces. Changes every step.

`step(&model, &mut data)` advances `data` by one timestep.

## A pendulum

A 1 m rod hanging from a hinge. A body's `pos` is where it sits in its parent's frame (here
the hinge, 1 m above the ground); `ipos` is its centre of mass in its own frame.

```rust
use gaitkeeper::prelude::*;

let mut model = Model::new(1e-3); // 1 ms timestep
let rod = model.add_body(
    "rod",
    WORLD,
    BodyDesc {
        pos: [0.0, 0.0, 1.0],
        mass: 1.0,
        ipos: [0.0, 0.0, -0.5],         // the middle of the rod
        inertia: [0.084, 0.084, 0.002], // a thin rod: m l² / 12 about its middle
        ..Default::default()
    },
);
let hinge = model.add_joint(rod, JointKind::Hinge, [0.0, 1.0, 0.0]); // turns about y

let mut data = Data::new(&model);
data.qpos[0] = 1.0; // start 1 rad from hanging straight down

forward(&model, &mut data); // compute everything for the start state
let (kinetic, potential) = gaitkeeper::energy(&model, &data);
let start = kinetic + potential;

for _ in 0..2000 {
    step(&model, &mut data); // 2 seconds
}
let (kinetic, potential) = gaitkeeper::energy(&model, &data);
assert!((data.time - 2.0).abs() < 1e-9);
assert!(((kinetic + potential) - start).abs() < 0.01 * start.abs()); // energy kept
assert!(data.qpos[0].abs() <= 1.0 + 1e-3);                        // never swings higher
# let _ = hinge;
```

What is in `Data`:

| Field | Meaning |
|---|---|
| `qpos`, `qvel` | joint positions and velocities (generalized coordinates) |
| `ctrl` | actuator commands, set by you |
| `xpos`, `xquat` | every body's world position and orientation (after `step`/`forward`) |
| `qacc` | joint accelerations |
| `actuator_force` | what each actuator pushed with |
| `contacts` | contact points and forces |
| `sensordata` | sensor readings |
| `time` | seconds simulated |

A hinge or slide joint has one `qpos` and one `qvel`; a ball joint four and three (a
quaternion and an angular velocity); a free joint seven and six (position + quaternion,
linear + angular velocity). `model.nq()` and `model.nv()` count them, and
`model.joints.qpos_adr[j]` / `model.joints.dof_adr[j]` say where joint `j` starts.

## Motors and servos

Actuators turn `data.ctrl` into forces. The three common ones:

| Builder | `ctrl` means | Force |
|---|---|---|
| `add_motor(joint, gain, limit)` | torque command | `gain · ctrl` |
| `add_position_actuator(joint, kp, kd, limit)` | target angle | `kp (ctrl − q) − kd q̇` |
| `add_velocity_actuator(joint, kv, limit)` | target speed | `kv (ctrl − q̇)` |

All are clamped to ±`limit`. A servo that holds the pendulum out sideways:

```rust
use gaitkeeper::prelude::*;

let mut model = gaitkeeper::models::pendulum_chain(1, 1e-3); // the same rod, ready-made
let servo = model.add_position_actuator(0, 200.0, 20.0, 50.0);

let mut data = Data::new(&model);
data.ctrl[servo] = 0.8; // hold at 0.8 rad
for _ in 0..3000 {
    step(&model, &mut data);
}
// Gravity pulls it a little below the target: kp (0.8 − q) balances m g l/2 sin q.
let q = data.qpos[0];
let sag = 200.0 * (0.8 - q) - 9.81 * 0.5 * q.sin();
assert!(sag.abs() < 0.05, "{q}");
```

Real electric motors lose torque as they speed up. `model.set_torque_speed(actuator, peak,
no_load_speed)` adds that limit (chapter 6 explains why it matters).

## Sensors

A **site** is a named point on a body; **sensors** measure into `data.sensordata` at every
step. Read them by name. The kinds are MuJoCo's: joint and actuator values, frame poses
and velocities, IMU (gyro, accelerometer, velocimeter, magnetometer), force/torque, touch,
rangefinder.

```rust
use gaitkeeper::prelude::*;
use gaitkeeper::physics::sensor::{Frame, SensorKind, SiteShape};

let mut model = gaitkeeper::models::pendulum_chain(1, 1e-3);
let tip = model.add_site("tip", 1, [0.0, 0.0, -1.0], [1.0, 0.0, 0.0, 0.0], SiteShape::Sphere, [0.02; 3]);
model.add_sensor("angle", SensorKind::JointPos(0));
model.add_sensor("tip_pos", SensorKind::FramePos(Frame::Site(tip)));
model.add_sensor("tip_gyro", SensorKind::Gyro(tip));

let mut data = Data::new(&model);
data.qpos[0] = std::f64::consts::FRAC_PI_2; // a quarter turn about +y
forward(&model, &mut data);

let angle = data.sensor(&model, "angle").unwrap()[0];
let tip_pos = data.sensor(&model, "tip_pos").unwrap();
assert_eq!(angle, std::f64::consts::FRAC_PI_2);
assert!((tip_pos[2] - 1.0).abs() < 1e-9); // level with the hinge (at z = 1)
assert!((tip_pos[0] + 1.0).abs() < 1e-9); // 1 m out, towards −x
```

A positive hinge angle turns by the right-hand rule about its axis: about +y, it carries
the tip from −z towards −x. Readings are exact; chapter 6 makes them realistic.

### Cameras

A camera sits on a body and looks along its −z axis (+y is up in the picture), as in
MuJoCo; MJCF `<camera>` elements become cameras too. `depth_image` casts a ray through
each pixel: depth along the optical axis and the body each pixel sees, with no GPU, so it
works inside training. Colour pictures need the `studio` feature
(`ui::camera::ColorCamera`).

```rust
use gaitkeeper::prelude::*;
use gaitkeeper::physics::camera::depth_image;

let mut model = Model::new(0.002);
model.ground = Some(Default::default());
// 2 m up, looking straight down, 60° field of view.
let cam = model.add_camera("top", WORLD, [0.0, 0.0, 2.0], [1.0, 0.0, 0.0, 0.0], 60.0);
let mut data = Data::new(&model);
forward(&model, &mut data);

let img = depth_image(&model, &data, cam, 64, 48);
assert!((img.at(32, 24) - 2.0).abs() < 1e-6); // the floor, 2 m below
```

A 64 × 48 depth image from a camera on the Go2 takes about 0.4 ms on one core (a physics
step takes 0.02 ms): read at a policy's 50 Hz it roughly doubles the cost of simulating,
so keep images small.

## Integrators and solvers

`model.integrator` picks how a step is taken: `Integrator::ImplicitFast` (the default,
stable with damping and servos), `Euler`, `Implicit`, or `RK4` (most accurate for smooth
motion). `model.solver` picks how contacts and limits push back; see chapter 2.

Next: [robots from files](02-robots-from-files.md).
