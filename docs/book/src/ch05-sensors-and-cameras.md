# Sensors and cameras

A controller only knows what its sensors tell it. In simulation the true state is right
there in `Data`, and it is tempting to give a policy all of it. Don't: a policy trained on
what the robot cannot measure will not run on the robot. This chapter is about what a real
robot can measure, and how to read the same thing in the simulator.

## Sites

A **site** is a named frame fixed on a body: where an IMU is bolted, the sole of a foot,
the lens of a camera. Sensors are attached to sites (or joints, actuators, tendons, bodies).

```text
model.add_site(name, body, pos, quat, shape, size) -> site index
```

The shape and size matter only for touch sensors (the volume that counts contacts) and for
drawing.

## The sensor kinds

They are MuJoCo's, each checked against MuJoCo to 1e-13:

| Measures | Kinds |
|---|---|
| joints, tendons, actuators | `JointPos`, `JointVel`, `TendonPos`, `TendonVel`, `ActuatorPos`, `ActuatorVel`, `ActuatorForce`, `JointActuatorForce`, limit position, velocity and force |
| an IMU | `Gyro`, `Accelerometer`, `Velocimeter`, `Magnetometer` (site frame) |
| poses and motion | `FramePos`, `FrameQuat`, `FrameXAxis`…, `FrameLinVel`, `FrameAngVel`, `FrameLinAcc`, `FrameAngAcc` (of a body, site or geom, optionally relative to another frame) |
| force | `Force`, `Torque` (a force/torque sensor between a body and its parent), `Touch` (contact force inside a site's volume) |
| distance | `Rangefinder` (along the site's z axis) |
| the whole robot | `SubtreeCom`, `SubtreeLinVel`, `SubtreeAngMom`, `PotentialEnergy`, `KineticEnergy`, `Clock` |

Every `forward` and `step` writes all of them into `data.sensordata`; read one by name with
`data.sensor(&model, name)`.

## An IMU, a foot switch and a range finder

A 2 kg box resting on the floor, with three sensors written in MJCF:

```rust
use gaitkeeper::prelude::*;
use gaitkeeper::io::mjcf::load_mjcf;

let xml = r#"
<mujoco>
  <worldbody>
    <geom type="plane" size="0 0 0.1"/>
    <body name="box" pos="0 0 0.1">
      <freejoint/>
      <geom type="box" size="0.2 0.2 0.1" mass="2"/>
      <site name="imu"/>
      <site name="sole" pos="0 0 -0.1" type="sphere" size="0.3"/>
      <site name="down" pos="0 0 0.1" euler="180 0 0"/>
    </body>
  </worldbody>
  <sensor>
    <accelerometer name="accel" site="imu"/>
    <gyro name="gyro" site="imu"/>
    <touch name="touch" site="sole"/>
    <rangefinder name="range" site="down"/>
  </sensor>
</mujoco>"#;
let opts = MjcfOptions { constraint_solver: true, ..Default::default() };
let model = load_mjcf(xml, None, &opts)?.model;
let mut data = Data::new(&model);
for _ in 0..500 {
    step(&model, &mut data);
}
let accel = data.sensor(&model, "accel").unwrap();
let gyro = data.sensor(&model, "gyro").unwrap();
let touch = data.sensor(&model, "touch").unwrap()[0];
let range = data.sensor(&model, "range").unwrap()[0];

// At rest an accelerometer feels the floor holding it up: +g, not 0.
assert!((accel[2] - 9.81).abs() < 0.01, "{accel:?}");
assert!(gyro.iter().all(|w| w.abs() < 1e-6));
// The touch sensor's sphere holds all four corners: it feels the whole weight.
assert!((touch - 2.0 * 9.81).abs() < 0.05, "{touch}");
// The range finder looks down from the top (z = 0.2), past its own box, to the floor.
assert!((range - 0.2).abs() < 1e-3, "{range}");
# Ok::<(), Box<dyn std::error::Error>>(())
```

Two things that surprise people:

- An accelerometer reads *specific force*, acceleration minus gravity: +9.81 upward when
  still, 0 in free fall. That is what the real chip reports, and it is how a robot knows
  which way is down.
- A range finder ignores its own body; it reads −1 when it sees nothing.

Readings are exact. Real sensors are noisy, biased, late and sometimes missing; chapter 9
adds all of that (`Realism`) without changing your task code.

## Cameras

A camera sits on a body and looks along its −z axis, with +y up in the picture, as in
MuJoCo; MJCF `<camera>` elements become cameras too. `model.add_camera(name, body, pos,
quat, fovy)` takes the vertical field of view in degrees.

### Depth and segmentation

`depth_image` casts one ray through each pixel. It needs no GPU, so it works inside
training threads, and its distances are exact. Each pixel gets:

- **depth**: the distance along the optical axis (what depth cameras and MuJoCo report),
  `f32::INFINITY` where nothing is seen;
- **body**: which body it sees (`WORLD` for the ground and fixed terrain), `u32::MAX` for
  nothing. That is segmentation for free.

```rust
use gaitkeeper::prelude::*;
use gaitkeeper::physics::camera::depth_image;

let mut model = Model::new(0.002);
model.ground = Some(Default::default());
let crate_ = gaitkeeper::world::add_crate(&mut model, "crate", [0.5, 0.0, 0.1], [0.1; 3], 1.0);
// 2 m up, looking straight down, 60° field of view.
let cam = model.add_camera("top", WORLD, [0.0, 0.0, 2.0], [1.0, 0.0, 0.0, 0.0], 60.0);
let mut data = Data::new(&model);
forward(&model, &mut data);

let img = depth_image(&model, &data, cam, 64, 48);
assert!((img.at(32, 24) - 2.0).abs() < 1e-6); // the floor, 2 m below the centre pixel
let crate_pixels = img.body.iter().filter(|&&b| b == crate_ as u32).count();
assert!(crate_pixels > 0); // the crate is in view, to the right of centre
let (x, y) = (0..64 * 48)
    .filter(|&k| img.body[k] == crate_ as u32)
    .map(|k| (k % 64, k / 64))
    .next()
    .unwrap();
assert!(x > 32 && (y as i32 - 24).abs() < 8, "{x} {y}");
```

Cost is per pixel. A 64 × 48 depth image from a camera on the Go2 takes about 0.4 ms on
one core (a physics step takes 0.02 ms): read at a policy's 50 Hz it roughly doubles the
cost of simulating, so keep images small, and consider a few range finders instead when
they would do.

### Colour

Colour pictures need a GPU renderer, so they come with the `studio` feature:
`ui::camera::ColorCamera` draws what a camera sees off screen, with the same shapes,
colours, floor and shadows as the app.

```rust,ignore
// Needs: features = ["studio"]
use gaitkeeper::ui::camera::ColorCamera;

let mut camera = ColorCamera::new(&model)?; // once: sets up the GPU and the meshes
let img = camera.render(&model, &data, cam, 160, 120);
img.save_png("view.png")?;
let [r, g, b] = img.at(80, 60);
```

The colour picture and the depth image line up pixel for pixel, so a depth image's body
labels mark out objects in the colour picture too.

Next: [The studio app](ch06-studio.md).
