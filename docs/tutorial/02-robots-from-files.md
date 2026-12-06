# 2. Robots from files

Building bodies by hand is fine for a pendulum; real robots come as files. gaitkeeper reads
both common formats into the same `Model`.

## MJCF (MuJoCo's XML)

Robots from [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie) load
as they are, with their meshes, actuators, sensors, tendons and options:
`load_mjcf_file("unitree_go2/scene.xml", &opts)`. The same from a string:

```rust
use gaitkeeper::prelude::*;
use gaitkeeper::io::mjcf::load_mjcf;

let xml = r#"
<mujoco>
  <option timestep="0.002"/>
  <worldbody>
    <geom type="plane" size="5 5 0.1"/>
    <body name="arm" pos="0 0 1">
      <joint name="shoulder" type="hinge" axis="0 1 0" range="-90 90" damping="0.5"/>
      <geom type="capsule" fromto="0 0 0 0.5 0 0" size="0.04" mass="1"/>
    </body>
  </worldbody>
  <actuator>
    <position name="shoulder_servo" joint="shoulder" kp="50"/>
  </actuator>
  <keyframe>
    <key name="home" qpos="0.3" ctrl="0.3"/>
  </keyframe>
</mujoco>"#;

let mj = load_mjcf(xml, None, &MjcfOptions { constraint_solver: true, ..Default::default() })?;
for w in &mj.warnings {
    eprintln!("mjcf: {w}"); // anything in the file that was not used
}
let model = mj.model;
assert_eq!((model.nq(), model.nu()), (1, 1));

// Start from the "home" keyframe.
let home = mj.keyframes.iter().find(|k| k.name == "home").unwrap();
let mut data = Data::new(&model);
data.qpos.copy_from_slice(home.qpos.as_ref().unwrap());
data.ctrl.copy_from_slice(home.ctrl.as_ref().unwrap());
for _ in 0..1000 {
    step(&model, &mut data);
}
// The servo holds the arm near its target, a little lower under gravity.
assert!((data.qpos[0] - 0.3).abs() < 0.15, "{}", data.qpos[0]);
# Ok::<(), Box<dyn std::error::Error>>(())
```

`MjcfOptions { constraint_solver: true }` uses MuJoCo's constraint solver for contacts and
limits, which is what MJCF files are made for. Each Menagerie model is checked against
MuJoCo itself (`examples/menagerie.rs`): positions agree after hundreds of steps, and the
step takes about the same time (0.83× MuJoCo's on average).

## URDF (ROS)

URDF describes links and joints but not actuators, so you say how the joints are driven:

```rust
use gaitkeeper::prelude::*;
use gaitkeeper::io::urdf::Actuation;

let robot = load_urdf_file(
    concat!(env!("CARGO_MANIFEST_DIR"), "/assets/cartpole.urdf"),
    &UrdfOptions {
        timestep: 2e-3,
        actuation: Actuation::Motor { gain: 20.0 }, // or Position { kp, kd }, or None
        // For legged robots:
        // floating_base: true, base_pos: [0.0, 0.0, 0.5], ground: Some(GroundContact::default()),
        ..Default::default()
    },
)?;
let model = robot.model;
let cart = model.joint_id("slider").expect("the cart's joint");
assert_eq!(model.joints.kind[cart], JointKind::Slide);
# Ok::<(), Box<dyn std::error::Error>>(())
```

Collision shapes (spheres, boxes, cylinders, meshes as their convex hull) and visual meshes
are read too; `package://` paths are found through `UrdfOptions::package_paths`.

## Names

Everything has a name and an index; code uses indices, so look them up once:

| Lookup | Gives |
|---|---|
| `model.body_id("trunk")` | body index (`data.xpos[b]`) |
| `model.joint_id("knee")` | joint index (`model.joints.qpos_adr[j]`, `dof_adr[j]`) |
| `model.site_id("imu")` | site index |
| `data.sensor(&model, "gyro")` | a sensor's reading |

## Two contact solvers

`model.solver` says how contacts and joint limits push back:

- **`Solver::Constraint(..)`**: MuJoCo's soft constraints, solved together every step.
  Firm contacts at ordinary timesteps (2 ms), friction cones, every shape pair (boxes,
  capsules, meshes, heightfields). Use this for anything that matters; MJCF files get it
  with `constraint_solver: true`.
- **`Solver::Penalty`**: a spring and damper per contact; the only thing touching is
  collision *spheres* against the ground and boxes. Simple, very fast, and what the GPU
  backend runs; needs smaller timesteps for stiff contact.

```rust
use gaitkeeper::prelude::*;
let mut model = gaitkeeper::models::quadruped(2e-3); // built with penalty contact
model.solver = gaitkeeper::Solver::Constraint(Default::default());
```

Next: [worlds](03-worlds.md).
