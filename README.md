# gaitkeeper

A small rigid-body physics simulator in Rust (MuJoCo-style `Model` / `Data`),
with batched CPU and GPU backends for training, and its own app to watch and steer it.

**New here? Read [the gaitkeeper book](docs/book/src/introduction.md)**: a first
simulation, robots from files, worlds, contact, sensors and cameras, the app, tasks,
training, taking a policy to a real robot, control, and how it all works
(`mdbook serve docs/book` for the web version).

## Coming soon

The plan is a complete port of MuJoCo, then improving on it. Of the 550 functions in
MuJoCo's API, 95 are done, 238 are done the Rust way (memory, math, OpenGL and UI have
Rust equivalents) and 217 are planned, along with the model features still missing (DC
motor, PID and orientation actuators, nine sensor kinds, three transmissions, control
and sensor delays, lights, materials, every `<flag>`). In phases: the rest of the API
(state, the rest of the support functions; Jacobians are done), every model feature, model editing (`mjSpec`) and
saving, the new physics (cables, soft bodies, the discrete integrator, plugins, SDF
shapes, sleeping), then beyond MuJoCo (the constraint solver on the GPU, analytic
derivatives, recordings, Python). Every planned API is already in the crate behind the
`planned` feature: it compiles, and calls panic until each lands. See
[book chapter 13](docs/book/src/ch13-roadmap.md) and the
[API map](docs/book/src/appendix-mujoco-api.md).

## Layout

The code is in layers; each uses only the ones above it. Start with the
[book](docs/book/src/introduction.md).

| Folder | What it holds |
|---|---|
| `src/math.rs` | Vectors, quaternions, small matrices. |
| `src/physics/` | The simulator. `model.rs`: body tree, joints, actuators (fixed once built). `data.rs`: everything that changes while simulating. `kinematics.rs`: poses and velocities. `dynamics.rs`: mass matrix (CRBA), bias forces (RNEA), sparse LᵀDL, `step` (Euler, implicitfast, implicit, RK4). `actuator.rs`: MuJoCo's actuators, muscles, motor torque–speed limits. `tendon.rs`: fixed and spatial tendons. `fluid.rs`: air, water, wind. `constraint.rs`: MuJoCo's constraint solver (PGS, CG, Newton). `noslip.rs`: noslip post-pass. `sensor.rs`: sites and sensors. `ray.rs`: ray casting (`mj_ray`). |
| `src/collision/` | Where things touch. `mod.rs`: colliders, broadphase (sweep and prune), MuJoCo's pair rules. `narrowphase.rs`: planes, spheres, capsules, cylinders, boxes. `ccd.rs`: GJK, EPA, face clipping for the rest. `mesh.rs`: convex meshes (STL/OBJ, hulls, inertia). `hfield.rs`: heightfields. |
| `src/io/` | `mjcf.rs`: MuJoCo's XML (Menagerie robots). `urdf.rs`: URDF robots with meshes. |
| `src/world/` | Around the robot. `mod.rs`: `stairs`, `ramp`, `wall`, `rough_ground`, `add_crate`, `add_ball`. `scene.rs`: the same as text (`ball pos=1,0,0.5`). `sandbox.rs`: a world you change while it runs. |
| `src/models.rs` | Built-in models: pendulum chain, quadruped. |
| `src/train/` | Learning. `batch.rs`: `BatchSim`, `CpuBatch` (all cores). `gpu.rs`: `GpuBatch` (feature `gpu`). `envs.rs`: `Task` + `VecEnv`. `tasks/`: ready-made tasks (`walk`). `randomize.rs`: domain randomization and pushes. `realism.rs`: sensor noise, bias, delay, dropout; late, noisy commands. `rl.rs`: PPO with Burn (feature `rl`). `policy.rs`: the trained policy for a robot, pure Rust or ONNX. |
| `src/ui/` | `studio/`: the `gaitkeeper` app (feature `studio`). `forms.rs`: its forms for adding things. |
| `src/main.rs` | The `gaitkeeper` command. |
| `tests/mujoco_match.rs` | Checks our dynamics against MuJoCo itself (see below). |
| `docs/book/` | The gaitkeeper book (mdBook), every code block compiled by `cargo test`. |

## Commands

```bash
cargo test                                     # physics tests
cargo test --features gpu                      # + GPU vs CPU agreement tests
cargo run --release --example bench -- --phases
cargo run --release --example run_robot             # a quadruped trots with its trained policy (numbers)
cargo run --release --example run_robot --features studio   # ... and in the gaitkeeper app
cargo run --release --example bench --features gpu

# In the gaitkeeper app (plots, rewind, contact forces, a command line)
cargo run --release --example double_pendulum --features studio
cargo run --release --example quadruped --features studio      # drop, stand, trot

# A real robot (Unitree Go2, from its URDF with meshes) in a world with stairs, a ramp,
# rough ground and objects, trotting where you steer it
./scripts/fetch_go2.sh                                          # once: download meshes (26 MB)
cargo run --release --example robot --features studio
cargo run --release --example robot -- --seconds 15 --at "5 left"   # no window: printed

# Any robot file in the app; change the world (see "Scenes" below)
cargo run --release --features studio -- path/to/any_robot.urdf --world playground
cargo run --release --features studio -- assets/robots/go2_description/urdf/go2_description.urdf \
    --add "stairs at=1,0 steps=8 rise=0.05" --add "ball pos=0,0,1.2 radius=0.15 mass=2"

# A MuJoCo Menagerie model (MJCF)
./scripts/fetch_menagerie.sh unitree_go2                        # once
cargo run --release --features studio -- assets/menagerie/unitree_go2/scene.xml
```

## Your own robot and task

`examples/cartpole.rs` is the template: a robot from URDF, a task, training, and playback in
one file (trains in under a minute).

```bash
cargo run --release --example cartpole --features rl,studio
```

**1. The robot.** From a URDF file:

```rust
let robot = load_urdf_file("assets/my_robot.urdf", &UrdfOptions {
    floating_base: true,                                  // legged robots: not bolted down
    base_pos: [0.0, 0.0, 0.5],
    actuation: Actuation::Position { kp: 50.0, kd: 1.0 }, // or Motor { gain }, or None
    ground: Some(GroundContact::default()),
    ..Default::default()
})?;
let model = robot.model; // robot.warnings lists anything in the file that was not used
```

Supported: links with inertia (full tensors are fine), `revolute` / `continuous` / `prismatic`
/ `fixed` joints, joint limits, damping and effort limits, and **sphere** collisions. Only
spheres touch the ground, so give your robot's feet `<sphere>` collisions. `<mesh>`
collisions (STL/OBJ) collide as their convex hull with the constraint solver. Or build a model in code: `Model::add_body`,
`add_joint`, `add_sphere`, `add_position_actuator` / `add_motor` (see `models.rs`).
Look things up by name: `model.joint_id("knee")`, `model.body_id("foot")`.

**2. The task.** Implement `envs::Task`:

| Method | What you decide |
|---|---|
| `obs_size`, `action_size` | Sizes of the policy's input and output. |
| `apply_action` | Actions in [-1, 1] → actuator commands (`ctrl`). |
| `observe` | What the policy sees. |
| `evaluate` | Reward, and whether the episode ended (fell). Can report metrics via `info`. |
| `reset` | Start state of a new episode (randomize it!). |
| `State` | Per-env memory between steps, e.g. how long each foot has been in the air. |

`observe` and `evaluate` get a `Ctx` with the full state, already processed: joint values
(`data.qpos`), body poses (`data.xpos`, `data.xquat`), sphere positions, plus helpers like
`gravity_in_body`, `to_body_frame`, `point_velocity`, `in_contact(sphere)`,
`sphere_velocity`, `actuator_force`, `action` / `prev_action`, `time()`.

**3. Train.**

```rust
let mut env = VecEnv::new(GpuBatch::new(model, 4096)?, my_task, 0); // or CpuBatch
let mut ppo = Ppo::for_env(PpoConfig::default(), &env, Device::default());
rl::train(&mut ppo, &mut env, 500, "policies/mine")?;              // table + CSV + saves
```

GPU physics pays off for bigger robots and thousands of envs; for small ones `CpuBatch` is
simpler and fast. Tips: reward what you want *smoothly* (e.g. `exp(-error²)`), end episodes
on failure, randomize resets, and log your reward terms through `info` to see what the
policy is actually optimizing.

## Reinforcement learning: the quadruped trot

```bash
# Train (physics + networks on the GPU). Progress in the terminal and policies/trot.csv.
cargo run --release --example train --features rl,gpu -- --envs 4096 --iters 1000 --out policies/trot
# Watch it, plus a gait report (time on the ground per foot)
cargo run --release --example play --features rl,studio -- --policy policies/trot
```

The policy outputs 12 joint-angle offsets at 50 Hz; position servos in the simulator
track them at every 1 ms physics step on the GPU. Reward (`tasks::walk`): track 0.5 m/s
forward, stay level and straight, smooth low-torque actions, −2 for a fall; plus gait
shaping: diagonal feet follow a 2 Hz clock, long swings are rewarded at touchdown, and
planted feet must not slide.

## Tendons

A tendon is a length computed from the pose, with a spring, damping, dry friction and
limits along it; actuators can pull on it and equality constraints can couple tendons. A
**fixed** tendon is a weighted sum of joint positions (a differential, joints sharing a
load); a **spatial** tendon is a string through sites on bodies, which wraps around spheres
and cylinders on the way and can run over pulleys (a cable driving a finger, a muscle over
an elbow):

```rust
use gaitkeeper::physics::tendon::{PathElem, WrapShape};
let t = model.add_spatial_tendon("flexor", vec![
    PathElem::Site(on_upper_arm),
    PathElem::Geom { body: forearm, pos: [0.0; 3], quat: [1.0, 0.0, 0.0, 0.0],
                     radius: 0.05, shape: WrapShape::Cylinder, side: Some(above_elbow) },
    PathElem::Site(on_forearm),
]);
model.tendons.stiffness[t] = 5.0;
model.tendons.range[t] = Some([0.3, 0.8]);
model.add_tendon_position_actuator(t, 40.0, 1.0, 100.0); // ctrl: target length
```

`data.ten_length`, `ten_velocity` and `ten_j` (`∂L/∂q`) hold the result, and `ten_path` the
string's path (drawn in the app). Lengths, Jacobians and wrapping are MuJoCo's
(`mj_tendon`, `mju_wrap`) and match it to rounding error. Friction and limits need the
constraint solver; springs, damping and actuators work with either. Not yet: tendon
armature, several wrapping geoms in a row (MuJoCo's wrap chains) and spools. Tendons run on
the CPU only.

## Actuators and integrators

Actuators work as MuJoCo's: on a joint or a tendon with a `gear`, each computes
`force = (g₀ + g₁·l + g₂·l̇)·u + (b₀ + b₁·l + b₂·l̇)` from its length `l` (gear × joint
position or tendon length) and input `u` (`ctrl`, clamped to `ctrlrange`, or its activation
`act`), clamps it to `forcerange`, and applies `gear × force`. Every MJCF kind is a choice
of gains: `motor`, `position` (optionally filtered by `timeconst`, or damped by
`dampratio`), `velocity`, `intvelocity` (an integrated target, limited by `actrange`),
`damper`, `cylinder`, `muscle` (MuJoCo's force–length–velocity curves and activation
dynamics) and `general`. Activation dynamics: `Integrator`, `Filter`, `FilterExact`,
`Muscle`, with `actearly`.

```rust
use gaitkeeper::{ActuatorDesc, ActuatorDyn, Transmission};
// A servo whose target moves smoothly: filtered over 50 ms, torque limited to ±30.
let u = model.add_actuator(Transmission::Joint(knee), ActuatorDesc {
    gain: [40.0, 0.0, 0.0],
    bias: [0.0, -40.0, -1.0],
    dynamics: ActuatorDyn::FilterExact(0.05),
    forcerange: Some([-30.0, 30.0]),
    ..Default::default()
});
```

`model.integrator` picks how `step` advances time, as MuJoCo's `<option integrator>`:

- `ImplicitFast` (the default for models built in code): joint, tendon and actuator damping
  and a free body's gyroscopic torque are taken implicitly, so stiff servos stay stable at
  large timesteps.
- `Euler` (MJCF's default): only joint damping is implicit.
- `Implicit`: as `ImplicitFast`, plus the Coriolis and centrifugal forces of every joint
  taken implicitly (an unsymmetric matrix, factored as LU along the tree): the most
  stable for fast-spinning, many-jointed systems.
- `RK4`: fourth order, for smooth motion without contact (far less energy drift).

The GPU backend runs Euler and ImplicitFast with actuators without dynamics.

## Closed loops, welds and coupled joints

Bodies form a tree, so a linkage that closes on itself, a part fixed to another without a
shared parent, or two joints geared together need **equality constraints**, enforced by
the constraint solver as MuJoCo does:

```rust
model.add_connect(coupler, crank2, [0.4, 0.0, 0.0]);           // a ball joint closing a loop
model.add_weld(arm, gripper_part, None, [0.0; 3], 1.0);          // keep their starting pose
model.add_joint_coupling(finger2, Some(finger1), [0.0, 1.0, 0.0, 0.0, 0.0]); // q2 = q1
```

Each has MuJoCo's `solref`/`solimp` (`model.equalities`) and can be switched off with
`active`. MJCF `<equality>` elements become the same. The penalty solver ignores them.

**Mocap bodies** are moved by you, not by forces: a motion-capture marker, or a hand that
guides a robot or an object through a weld. They push what they touch; children hang from
them with their own joints (MJCF `mocap="true"`, keyframe `mpos`/`mquat`):

```rust
let hand = model.add_body("hand", WORLD, BodyDesc { pos: [0.0, 0.0, 1.0], ..Default::default() });
let id = model.set_mocap(hand);
model.add_weld(held, hand, None, [0.0; 3], 1.0);
// each step:
data.mocap_pos[id] = [0.2 * data.time.sin(), 0.0, 1.0];
```

`tests/fixtures/mocap.xml` (a pusher sweeping a crate, a hand carrying a welded capsule and
a pendulum) matches MuJoCo to 1e-10 over 1000 steps.

## Inverse dynamics

`gaitkeeper::inverse` (MuJoCo's `mj_inverse`) answers the opposite question to `forward`:
given `qpos`, `qvel` and a wanted `qacc`, which joint forces produce it
(`data.qfrc_inverse`)? Contacts, limits and equalities included: with soft constraints the
force each one exerts follows from the acceleration (`data.qfrc_contact`, `data.efc`). Use
it for the torques a motion needs (feedforward, motor sizing) or the contact forces of a
recorded motion.

```rust
data.qacc.copy_from_slice(&wanted);
gaitkeeper::inverse(&model, &mut data);
let torques = &data.qfrc_inverse; // = what the actuators and applied forces must supply
```

It matches MuJoCo's to 1e-12 on seven fixtures (contacts with both cones, equalities, limits,
joint and tendon friction; `scripts/inverse_reference.py`), and undoes `forward`. `qacc` is
continuous time (MuJoCo's `invdiscrete` flag is not supported yet).

## Derivatives of a step

`physics::derivative::transition_fd` (MuJoCo's `mjd_transitionFD`) linearizes one step
around the current state, for planners, model-predictive control (iLQR) and LQR:
`dx' = A dx + B du` and, for the sensors, `dy = C dx + D du`, with `x = [qpos, qvel, act]`
and positions in their tangent space (`2 nv + na` entries):

```rust
use gaitkeeper::physics::derivative::transition_fd;
let t = transition_fd(&model, &data, 1e-6, true); // eps, centered
let a_ij = t.a(i, j);                               // ∂x'_i / ∂x_j
```

By finite differences, as MuJoCo: every perturbed step starts from the same state and warm
start, a control at its limit is differenced from the inside. On seven fixtures (contacts
with both cones, equalities, limits, activations, sensors) it matches MuJoCo's A, B, C, D to
1e-8 (`scripts/derivative_reference.py`), except where MuJoCo's own is wrong: it reports a
kinetic-energy sensor as independent of the velocities (its `mj_step` disagrees; ours gives
`M qvel`). RK4 works too (MuJoCo refuses it). The perturbed steps run in parallel: for the
Go2 on the floor 0.7 ms on 12 cores, 3.4 ms on one, against MuJoCo's 3.7 ms.

## Contact, terrain and objects

Robots touch the world through **collision shapes** on their bodies: spheres
(`model.add_sphere`), and boxes, capsules, cylinders and ellipsoids (`model.add_shape`). The
constraint solver uses the shapes exactly, with MuJoCo's collision functions
(`src/collision/narrowphase.rs`: box on box clips faces, a capsule lying on the ground touches at both
ends, ...) and, for the pairs MuJoCo has no special function for (capsule–cylinder,
cylinder–cylinder, cylinder–box, anything with an ellipsoid), its general convex collision
(`src/collision/ccd.rs`: GJK, EPA, and face clipping for up to 4 points, e.g. a can standing on a
table). The
penalty solver and the GPU know only spheres, so every shape also gets stand-in spheres:
one in each corner of a box, a row along a capsule or cylinder (`model::UsedBy` says which
solver uses what). URDF `<box>` and `<cylinder>` collisions become such shapes.

**Meshes** (`mesh::ConvexMesh`, `model.add_mesh`, MJCF `<mesh>`, URDF `<mesh>`) collide as
their convex hull, compiled as MuJoCo does (vertices, polygons, centre of mass, principal
axes, inertia), with its hill-climbing support and polygon clipping. MuJoCo
**heightfields** (`hfield::HField`, `model.add_hfield`, MJCF `<hfield>`) collide cell by
cell as two triangular prisms each, up to 50 contacts per shape, thinned out as MuJoCo
does. Both are checked against MuJoCo (`tests/fixtures/mesh.xml`, `hfield.xml`). The
penalty solver's heightfield (`model.add_heightfield`) is a different, smooth surface that
stand-in spheres touch at sample points.

The **world** they can touch:
- the ground plane (`model.ground = Some(GroundContact::default())`),
- static boxes for stairs, ramps, walls (`model.add_geom_box(WORLD, ..)`, or `world::stairs` etc.),
- heightfields for rough or hilly ground (`model.add_heightfield`, `world::rough_ground`),
- **objects**: free bodies with a box (`world::add_crate`), which rest on the terrain,
  stack, and get pushed by robots; balls (`world::add_ball`),
- **other bodies**: balls hit each other and robots, robots hit other robots. A robot's own
  parts touch each other only with `model.self_collision = true` (never parent and child;
  MJCF models turn it on, as MuJoCo does, filtered by `contype`/`conaffinity`).

### Tilted planes

The first level `<geom type="plane">` is the ground (`model.ground`). Tilted planes and any
others (a ramp, a wall, a plane on a mocap body) are plane geoms, `GeomShape::Plane`, for
both solvers and for rays: infinite for contacts, finite for rays where they have a size
(as MuJoCo). `tests/fixtures/planes.xml` matches MuJoCo to 2e-13.

### Two contact solvers

`model.solver` picks how contacts and joint limits push back:

- **`Solver::Constraint(ConstraintOptions)`: MuJoCo's soft constraints** (`src/physics/constraint.rs`).
  Every contact, joint limit and joint friction becomes a constraint row, and one convex
  problem gives all the forces each step, solved exactly (Newton with an exact line search,
  the fastest). `method` (MJCF `solver`) also picks MuJoCo's other two: `Method::CG`
  (conjugate gradients, iteration by iteration as MuJoCo's on one robot) and `Method::PGS`
  (projected Gauss-Seidel on the forces, `physics::pgs`: the same shuffle, momentum and
  islands as MuJoCo, so even capped at a few sweeps it gives MuJoCo's forces). Contacts
  come in MuJoCo's order (body pair, then geom order), which PGS depends on.
  Pyramidal or elliptic friction cones (`cone`, `impratio`), condim 1/3/4/6 (sliding,
  twisting, rolling friction), per-surface `solref`/`solimp`/`margin`/`priority`
  (`model::Surface`, mixed as MuJoCo mixes them), per-joint limit parameters and
  `frictionloss`. Contacts are firm at MuJoCo's usual 2 ms timestep. CPU only. MJCF models
  use it by default (`MjcfOptions::constraint_solver`), as does the robot example.
- **`Solver::Penalty`** (the default for models built in code, and what the GPU runs): the
  springs described next.

`tests/mujoco_match.rs` checks the constraint solver against MuJoCo 4.1 on twelve scenes
with contacts: falling and stacked balls; sliding and spinning balls and a leg with joint
friction and limits (pyramidal and elliptic cones); boxes, capsules and cylinders on the
floor, on a table and on each other, and a chain folding onto itself; cylinders on boxes
and on each other, a capsule across a cylinder, ellipsoids on the floor, a box and a ball;
a four-bar linkage, welds and coupled joints (equality constraints); an arm and a
pendulum with tendons (fixed and spatial, wrapping, a pulley, springs, friction, limits,
a tendon coupling and tendon actuators); every actuator type under Euler, implicitfast,
implicit and RK4; fluid forces under each integrator; contacts under implicit; every sensor type with joint springs; and the Menagerie Go2
dropped on the floor. Constraint forces and every row's force agree
to 1e-11–1e-15, 400-step trajectories to 1e-13–1e-15 (stiff elliptic contact to
1e-8–1e-7, as stick/slip switches amplify rounding). The convex scene's trajectory is
compared for 10 steps only: a cylinder resting flat keeps 4 of its 16 rim points by a
greedy search that runs through exact ties, so after that the last bit of the state picks
between equally good contact sets, in MuJoCo as here.

### Penalty contact

Each contact is a spring along the surface normal, plus smoothed Coulomb friction across it
(stiffness, damping, friction from `model.contact_params()`). All dampers (joint damping,
servos, contact, joint limits) are integrated *implicitly* — the solve uses `M + dt·C`
instead of `M` — so stiff friction on light feet doesn't chatter or blow up. Stiffer ground
needs a smaller `timestep`. When both touching bodies move, the damping couples their DOFs;
a few extra solves with the same factorization (`dynamics::couple_contacts`) keep the
impulses equal and opposite, so momentum is conserved.

**Armature** (`model.set_joint_armature`, MJCF `armature`) adds a motor's rotor inertia to the
mass matrix, as MuJoCo does.

**Joint limits** (`model.set_joint_range`, read from URDF `<limit>`) are soft stops: past a
limit, a critically damped spring scaled by the joint's own inertia pushes back, settling in
about `model.limit_timeconst` (0.02 s) for any robot.

## Changing the world while it runs

```bash
cargo run --release --example robot --features studio
```

The app has forms for every kind of item, a throw button with speed/size/mass sliders, the
list of what was added with remove buttons, and save/load. Under Messages, a command line
takes the same as text: `help`; any scene item adds it (`ball pos=0,0,2 radius=0.2`); also
`throw speed=8`, `list`, `remove ball1`, `clear`, `pause`, `play`, `reset`,
`save my.scene` (to start from it next time with `--world my.scene`) and `load my.scene`.

Underneath it is `sandbox::Sandbox` (no extra dependencies): the robot plus a list of scene
items. A change rebuilds the model and carries every body's position and velocity over by
name, so nothing jumps. Drive it from your own code with `sb.command("...")`, or at a set
time with `sb.at(5.0, "...")`.

### Walking

```bash
cargo run --release --example robot --features studio -- --walk --at "5 left" --at "9 straight"
cargo run --release --features studio -- any_quadruped.urdf --walk     # any Unitree-named robot
```

Four-legged robots with Unitree joint names (the Go2, the built-in quadruped) trot:
`walk [speed]`, `stop`, `left`, `right`, `straight` (or the Drive buttons in the app;
`--at "TIME COMMAND"` runs a command at a set simulated time). It is `world::trot::Trot`, a
hand-made open-loop trot (diagonal legs together, knee bent to lift the swinging foot) that
holds its heading from the base's orientation. About 0.4 m/s on flat ground and
it steers; it does **not** reliably handle obstacles: 6 cm stairs and walking into crates trip
it, and whether it gets up an 11° ramp depends on small details. That needs feedback from the
legs or a trained policy (see the RL section).

If it falls over, type `upright` to put it back on its feet where it lies (or Reset).

## Lidar, SLAM and navigation

`gaitkeeper::nav` has what mobile-robot testing in Gazebo is built on:

- 2D and 3D lidars with Gazebo's noise, intensity and dropouts, and rolling scans that
  carry real motion distortion;
- cameras giving RGB, depth, segmentation and normals through real lenses, headless;
- lidar and camera rays on the GPU (feature `gpu`), up to 6–11× faster in large worlds;
- GNSS on a geodetic origin, losing satellites behind buildings;
- an IMU;
- people walking routes, with legs a lidar sees step;
- a differential-drive robot with Gazebo's DiffDrive controller and wheel odometry that
  drifts like a real one;
- a four-legged robot (the Go2) that trots where `cmd_vel` says, turning on the spot,
  with legged odometry from its joints and gyro;
- ground truth;
- worlds from maps (ROS `map_server` files), random mazes or random furnished offices,
  and ground-truth maps of any world;
- ATE/RPE scoring as `evo` computes it, and navigation scores (SPL, collisions,
  clearance, personal space);
- TUM, KITTI, PCD and PLY files.

```
cargo run --release --example nav_maze -- out/ --3d --camera --people 3   # drive a maze, record, score
cargo run --release --example quad_office -- out/ --people 4              # a Go2 tours an office
cargo run --release --example quad_office_viz --features studio -- --people 3   # ... and watch it
```

See the book's chapter "Lidar, SLAM and navigation".

## Sensors

`model.add_site(name, body, pos, quat, shape, size)` puts a named frame on a body;
`model.add_sensor(name, SensorKind::...)` measures something into `data.sensordata` every
`forward`/`step`; read it with `data.sensor(&model, name)`. The kinds are MuJoCo's, and
`tests/mujoco_match.rs` checks every one against MuJoCo 4.1 (to 1e-13):

- joints, tendons and actuators: positions, velocities, actuator forces, and how hard a
  joint or tendon presses against its limit;
- frames (sites, body frames, centres of mass): position, orientation, axes, velocities
  and accelerations, in the world or in another frame
  (`add_sensor_in_frame(name, kind, Frame::Body(torso))`: a foot relative to the torso);
- an IMU: `Gyro`, `Velocimeter`, `Accelerometer` (+9.81 up at rest, 0 in free fall),
  `Magnetometer` (`model.magnetic`);
- `Force` and `Torque`: what a body gets from its parent, as a force/torque sensor at a
  site would measure (contacts, welds, tendons and the body's own motion accounted for);
- `Touch` (normal contact force through a site's volume), `Rangefinder` (distance along a
  site's z axis; also `ray::cast` for your own rays);
- subtree centre of mass, its velocity and angular momentum; potential and kinetic
  energy; clock.

Readings are exact and CPU only; for training, `VecEnv::realism` adds noise, bias, delay and dropouts (book chapter 9). The robot example adds
an IMU on the base (`imu_quat`, `imu_gyro`, `imu_vel`).

### Cameras

`model.add_camera(name, body, pos, quat, fovy)` or MJCF `<camera>` (fixed mode) puts a
camera on a body, looking along its −z axis as MuJoCo's. `physics::camera::depth_image`
gives depth along the optical axis and per-pixel body ids by casting a ray per pixel (no
GPU; each pixel equals MuJoCo's `mj_ray` through it to 6e-8, poses to 2e-16).
`ui::camera::ColorCamera` (feature `studio`) renders colour pictures off screen with the
app's renderer. Sensors can be measured in a camera's frame (`reftype="camera"`).

## Scenes: describing an environment in text

One item per line, `kind key=value ...`; sizes in metres, angles in degrees, `#` comments.
`assets/scenes/playground.scene` is the robot example's default world:

```text
ground friction=1
stairs at=1.2,-0.6 steps=5 rise=0.06 run=0.3 width=1.2
ramp   at=-1,1.2 yaw=180 angle=11.5 length=2 width=1
rough  at=-3.5,-2.5 size=2.5,2 amplitude=0.1 seed=3
wall   at=0,-2 length=4 height=0.4
block  pos=2,1,0.1 size=0.5,0.5,0.2 yaw=30      # a fixed obstacle
crate  pos=0.7,1,0.15 size=0.3,0.3,0.3 mass=2   # pushable
ball   pos=-1.2,1.2,0.5 radius=0.08 mass=0.5
```

All kinds and their keys (with defaults): `--items` on the robot example, or
`scene::help()`. From code: `scene::add(&mut model, "ball pos=0,0,1")`,
`scene::load_file(&mut model, "my.scene")` — e.g. to give an RL task its own world.

## MJCF and matching MuJoCo

`mjcf::load_mjcf_file` reads MuJoCo models: default classes, bodies with any orientation
form, inertials (or mass from geoms), hinge/slide/ball/free joints with ranges, damping,
armature and springs (`stiffness`, `springref`), collision geoms (sphere, box, capsule, cylinder, ellipsoid, convex mesh, heightfield, with
stand-in spheres for the penalty solver), visual meshes and materials, actuators on joints and tendons
(`motor`, `position`, `velocity`, `intvelocity`, `damper`, `cylinder`, `muscle`, `general`,
with their `damping` and `armature`), `<option integrator>`, sites, tendons (fixed and spatial, see
"Tendons"), equality constraints (`connect`, `weld`, `joint`, `tendon`, between bodies,
joints and tendons), sensors (all of the above; cameras, `contact`, `tactile`, `geomdist`
and friends are skipped with a warning), `<option magnetic>`, and keyframes. What is ignored but would change the physics (tendon
armature, several wrapping geoms in a row, ...) is listed in `Mjcf::warnings`. Contact attributes
(`friction`, `condim`, `priority`, `solref`, `solimp`, `margin`), joint `frictionloss`,
`solreflimit`/`solimplimit`/`margin` and `<option cone impratio tolerance iterations>`
are used by the constraint solver.
Fluid forces (`<option density viscosity wind>`, geom `fluidshape="ellipsoid"` and
`fluidcoef`) work as in MuJoCo: each body becomes its inertia-equivalent box, or each
ellipsoid geom gets blunt and slender drag, angular drag, Kutta and Magnus lift and added
mass, with their velocity derivatives in the implicitfast integrator (`src/physics/fluid.rs`;
`tests/fixtures/fluid*.xml` match MuJoCo to 1e-13 with every integrator).
`<contact>` works as in MuJoCo: `<exclude body1 body2>` stops two bodies touching, and
`<pair geom1 geom2>` makes two geoms always touch (whatever their `contype`/`conaffinity`)
with their own `condim`, `friction`, `solref`, `solimp`, `margin` and `gap`, from default
classes or mixed from the geoms (`model.contact_exclude`, `model.contact_pairs`); geom `gap`
detects contacts early but keeps them inactive until `margin`.
`<option noslip_iterations noslip_tolerance>` runs MuJoCo's noslip pass after the solve:
a few sweeps over the friction forces alone (dry joint and tendon friction, pyramidal and
elliptic contact friction) with the constraint softness removed, so objects resting on a
slope or held in a grasp stop creeping (`src/physics/noslip.rs`; `tests/fixtures/noslip*.xml`
match MuJoCo to 1e-10).

`tests/mujoco_match.rs` loads two models (Menagerie's Go2, and `tests/fixtures/features.xml`,
which uses every supported feature) and compares with numbers from MuJoCo 4.1 itself, with
contact and limits off: mass matrix, bias forces, damping and actuator forces at random
states, and a 200-step trajectory. They agree to 1e-14 (rounding error). The contact
fixtures (`contact*.xml`) compare the constraint solver with contacts, limits and joint
friction on (see "Two contact solvers"). To make new reference numbers (needs `uv`, nothing is installed in the project):

```bash
uv run --no-project --with mujoco python scripts/mujoco_reference.py MODEL.xml OUT.json
```

## Speed

The constraint solver is MuJoCo's Newton method, built the same way MuJoCo makes it fast:
each step starts from the last step's answer (warm start); a sparse constraint Jacobian;
the Hessian `M + Jᵀ D J` factored once per step and then updated row by row (rank-1
Cholesky updates) as contacts switch on and off; an exact, allocation-free line search;
MuJoCo's stopping rules (`tolerance`, default 1e-8, relative to the mass matrix's trace);
sweep and prune before narrow-phase collision. Up to 60 DOFs the Hessian is dense; above,
a sparse Cholesky eliminates whole robots and objects in minimum-degree order (better
than MuJoCo's fixed order on piles of objects: less fill-in), each tree leaves first, with
the symbolic analysis reused between steps while the same bodies touch.

Single thread, step time against MuJoCo 4.1 (`python -m mujoco`'s `mj_step`, its
default options; same scenes, same trajectories; best of 5; laptop Ryzen 5 4600H):

| scene | DOFs | contacts | gaitkeeper | MuJoCo |
|---|---:|---:|---:|---:|
| Go2 on the floor (`tests/fixtures/go2_floor.xml`, elliptic cones) | 18 | 7 | 32 µs | 22 µs |
| humanoid falling (`benches/scenes/humanoid.xml`) | 27 | 15 | 43 µs | 28 µs |
| meshes on a mesh (`tests/fixtures/mesh.xml`) | 60 | 29 | 54 µs | 37 µs |
| shapes on heightfields (`tests/fixtures/hfield.xml`) | 48 | 31 | 140 µs | 62 µs |
| 8 humanoids in a heap (`benches/scenes/humanoids8.xml`) | 216 | 83 | 570 µs | 352 µs |
| 64 mixed shapes in a box (`benches/scenes/pile.xml`) | 384 | 200 | 926 µs | 663 µs |

So within 1.4–1.6× of MuJoCo's C on one core, 2.3× on heightfields (before this solver work:
8–115× slower); for
throughput, `CpuBatch` runs many environments over all cores and `GpuBatch` on the GPU.
Reproduce (scenes from `scripts/bench_scenes.py`):

```bash
cargo run --release --example vs_mujoco -- benches/scenes/*.xml tests/fixtures/go2_floor.xml
uv run --no-project --with mujoco python -I scripts/mujoco_bench.py benches/scenes/*.xml tests/fixtures/go2_floor.xml
```

## Visualization

The app (`cargo run --release --features studio -- robot.urdf`) draws each body's
**visuals**: URDF `<visual>` meshes (`.stl`, `.obj`, `.dae`, `.glb`), boxes, spheres and cylinders with their colours, or anything added with
`model.add_visual`. Terrain is drawn as boxes and a height-coloured mesh, the floor as a
checkerboard, contact forces as red arrows and tendons as strings. "collision shapes" under
View shows what collides instead of what is drawn. Tick "plots" for any joint, control,
sensor or energy over the last 30 s; drag the rewind slider (or click a plot) to go back.

## Rules when building a model

- Add a body's joints right after the body (joints must be in body order).
- A `Free` joint's body must be a direct child of the world.
- Every body with a joint needs mass or inertia somewhere below it.
- Set the starting pose with `model.qpos0`; `Data::new` and both batch backends start from it.
- Actuators: see "Actuators and integrators". `add_position_actuator`,
  `add_velocity_actuator` and `add_motor` allow one per joint; `add_actuator` any number.
- `Data::new` sets position servos' `ctrl` (and integrating servos' `act`) to the starting
  pose, so a robot holds still; other controls start at 0.
