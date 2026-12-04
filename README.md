# gaitkeeper

A small rigid-body physics simulator in Rust (MuJoCo-style `Model` / `Data`),
with batched CPU and GPU backends for training, and Rerun visualization.

## Layout

| File | What it does |
|---|---|
| `src/model.rs` | Body tree and joints (`Free`, `Ball`, `Hinge`, `Slide`). Fixed once built. |
| `src/data.rs` | Everything that changes while simulating. Allocated once. |
| `src/kinematics.rs` | `qpos` → body poses; `qvel` → body velocities. |
| `src/dynamics.rs` | Mass matrix (CRBA), bias forces (RNEA), damping, ground contact, implicit sparse LᵀDL solve, `step`. |
| `src/batch.rs` | `BatchSim` trait + `CpuBatch` (many envs across all cores with rayon). |
| `src/gpu.rs` | `GpuBatch` (feature `gpu`): WGSL compute shader generated from the model. |
| `src/envs.rs` | `QuadrupedWalk`: vectorized walking task (observations, reward, resets) on any `BatchSim`. |
| `src/rl.rs` | PPO with Burn (feature `rl`): actor-critic, GAE, clipped updates, save/load. |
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
```

## Reinforcement learning

```bash
# Train (physics + networks on the GPU). Progress in the terminal and policies/walk.csv.
cargo run --release --example train --features rl,gpu -- --envs 4096 --iters 1000 --out policies/walk
# Watch the result
cargo run --release --example play --features rl,viz -- --policy policies/walk
```

The policy outputs 12 joint-angle offsets at 50 Hz; position servos in the simulator
(`model.add_position_actuator`) track them at every 1 ms physics step on the GPU.
Reward: track 0.5 m/s forward, stay level and straight, smooth low-torque actions; −2 for a fall.

## Contact

Spheres (`model.add_sphere`) touch a flat ground (`model.ground = Some(GroundContact::default())`).
Contact is soft: a spring-damper pushes back on penetration, plus smoothed Coulomb friction.
All dampers (joint damping, contact) are integrated *implicitly* — the solve uses
`M + dt·C` instead of `M` — so stiff friction on light feet doesn't chatter or blow up.
Stiffer ground (`stiffness`) needs a smaller `timestep`.

## Rules when building a model

- Add a body's joints right after the body (joints must be in body order).
- A `Free` joint's body must be a direct child of the world.
- Every body with a joint needs mass or inertia somewhere below it.
- Set the starting pose with `model.qpos0`; `Data::new` and both batch backends start from it.
