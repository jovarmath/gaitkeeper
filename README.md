# gaitkeeper

A small rigid-body physics simulator in Rust (MuJoCo-style `Model` / `Data`),
with batched CPU and GPU backends for training, and Rerun visualization.

## Layout

| File | What it does |
|---|---|
| `src/model.rs` | Body tree and joints (`Free`, `Ball`, `Hinge`, `Slide`). Fixed once built. |
| `src/data.rs` | Everything that changes while simulating. Allocated once. |
| `src/kinematics.rs` | `qpos` → body poses; `qvel` → body velocities. |
| `src/dynamics.rs` | Mass matrix (CRBA), bias forces (RNEA), damping, joint limits, contact forces, implicit sparse LᵀDL solve, `step`. |
| `src/collision.rs` | Where spheres touch the ground plane, boxes and heightfields. |
| `src/world.rs` | Environment builders: `stairs`, `ramp`, `wall`, `rough_ground`, `add_crate`, `add_ball`. |
| `src/batch.rs` | `BatchSim` trait + `CpuBatch` (many envs across all cores with rayon). |
| `src/gpu.rs` | `GpuBatch` (feature `gpu`): WGSL compute shader generated from the model. |
| `src/urdf.rs` | Load a robot from a URDF file: physics, collision shapes, and visual meshes. |
| `src/envs.rs` | `Task` trait (your environment) + `VecEnv` (runs it in thousands of copies on any `BatchSim`). |
| `src/tasks/` | Ready-made tasks: `walk` (quadruped trot with gait rewards). |
| `src/rl.rs` | PPO with Burn (feature `rl`) for any task: actor-critic, GAE, clipped updates, `train` loop, save/load. |
| `src/viz.rs` | Rerun logging (feature `viz`). |
| `src/models.rs` | Test models: pendulum chain, quadruped (feet, ground, standing pose). |

## Commands

```bash
cargo test                                     # physics tests
cargo test --features gpu                      # + GPU vs CPU agreement tests
cargo run --release --example bench -- --phases
cargo run --release --example bench --features gpu

# Visualization (install the viewer once: cargo install rerun-cli --version 0.45.0 --locked)
cargo run --release --example double_pendulum --features viz
cargo run --release --example double_pendulum --features viz -- --save out.rrd
cargo run --release --example quadruped --features viz        # drop, stand, trot

# A real robot (Unitree Go2, from its URDF with meshes) in a world with stairs, a ramp,
# rough ground and objects, live in real time
./scripts/fetch_go2.sh                                          # once: download meshes (26 MB)
cargo run --release --example robot --features viz
cargo run --release --example robot --features viz -- --urdf path/to/any_robot.urdf
```

## Your own robot and task

`examples/cartpole.rs` is the template: a robot from URDF, a task, training, and playback in
one file (trains in under a minute).

```bash
cargo run --release --example cartpole --features rl,viz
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
spheres touch the ground, so give your robot's feet `<sphere>` collisions; box and mesh
collisions are skipped (with a warning). Or build a model in code: `Model::add_body`,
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
cargo run --release --example play --features rl,viz -- --policy policies/trot
```

The policy outputs 12 joint-angle offsets at 50 Hz; position servos in the simulator
track them at every 1 ms physics step on the GPU. Reward (`tasks::walk`): track 0.5 m/s
forward, stay level and straight, smooth low-torque actions, −2 for a fall; plus gait
shaping: diagonal feet follow a 2 Hz clock, long swings are rewarded at touchdown, and
planted feet must not slide.

## Contact, terrain and objects

Robots touch the world through **collision spheres** on their bodies (`model.add_sphere`).
URDF `<box>` and `<cylinder>` collisions become spheres too: one in each corner of a box, a
row along a cylinder (`add_box_points`, `add_capsule_points`).

The **world** they can touch:
- the ground plane (`model.ground = Some(GroundContact::default())`),
- static boxes for stairs, ramps, walls (`model.add_geom_box(WORLD, ..)`, or `world::stairs` etc.),
- heightfields for rough or hilly ground (`model.add_heightfield`, `world::rough_ground`),
- **objects**: free bodies with a box geom and corner spheres (`world::add_crate`), which rest
  on the terrain, stack, and get pushed by robots. Balls (`world::add_ball`) roll on terrain
  and push crates, but sphere–sphere contact is not modelled (no robot self-collision).

Each contact is a spring along the surface normal, plus smoothed Coulomb friction across it
(stiffness, damping, friction from `model.contact_params()`). All dampers (joint damping,
servos, contact, joint limits) are integrated *implicitly* — the solve uses `M + dt·C`
instead of `M` — so stiff friction on light feet doesn't chatter or blow up. Stiffer ground
needs a smaller `timestep`.

**Joint limits** (`model.set_joint_range`, read from URDF `<limit>`) are soft stops: past a
limit, a critically damped spring scaled by the joint's own inertia pushes back, settling in
about `model.limit_timeconst` (0.02 s) for any robot.

## Visualization

The viewer draws each body's **visuals**: URDF `<visual>` meshes (`.stl`, `.obj`, `.dae`,
`.glb`), boxes, spheres and cylinders with their colours, or anything added with
`model.add_visual`. Terrain is drawn as boxes and a height-coloured mesh, the floor as a
checkerboard, and contact forces as red arrows. Bodies without visuals get the debug look
(a ball at the centre of mass, plus a skeleton). Rerun can also open a URDF on its own
(`rerun robot.urdf`) to check that it looks right.

## Rules when building a model

- Add a body's joints right after the body (joints must be in body order).
- A `Free` joint's body must be a direct child of the world.
- Every body with a joint needs mass or inertia somewhere below it.
- Set the starting pose with `model.qpos0`; `Data::new` and both batch backends start from it.
- Actuators: `force = clamp(gain·ctrl − kp·q − kd·q̇, ±limit)`. A position servo is
  `gain = kp`; a motor has `kp = kd = 0`. One actuator per joint.
