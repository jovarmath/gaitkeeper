# gaitkeeper tutorial

gaitkeeper is a robot simulator and training stack in Rust. Its physics follows MuJoCo
(and is checked against it); around the physics it has what you need to train a robot
controller and run it on hardware.

Read in order; each chapter builds on the one before.

To see the end result first, run a robot: a quadruped trotting with a trained policy, in
pure Rust (`examples/run_robot.rs`):

```text
cargo run --release --example run_robot                  # prints what it does
cargo run --release --example run_robot --features studio   # and shows it in the app
```

| | Chapter | You learn |
|---|---|---|
| 1 | [Your first simulation](01-first-simulation.md) | `Model` and `Data`, bodies and joints, stepping, motors, sensors |
| 2 | [Robots from files](02-robots-from-files.md) | MJCF and URDF, keyframes, the two contact solvers, looking things up by name |
| 3 | [Worlds](03-worlds.md) | terrain and objects, the scene text format, the live sandbox, the studio app |
| 4 | [Tasks](04-tasks.md) | the `Task` trait, `VecEnv`, testing a task before training |
| 5 | [Training](05-training.md) | PPO, watching and saving policies, the GPU backend |
| 6 | [Sim to real](06-sim-to-real.md) | domain randomization, sensor and motor realism, exporting a policy (Rust, ONNX) |

## Setting up

```toml
[dependencies]
gaitkeeper = { path = "../gaitkeeper" }                     # physics, worlds, tasks
# gaitkeeper = { path = "...", features = ["rl"] }          # + PPO (chapter 5)
```

| Feature | Adds |
|---|---|
| `rl` | PPO training with Burn (`train::rl`) |
| `gpu` | `GpuBatch`: thousands of simple robots stepped on the GPU |
| `studio` | the `gaitkeeper` app (`cargo run --release --features studio`) |
| `viz` | streaming to the Rerun viewer (`ui::viz`) |
| `gui` | a control panel beside Rerun |

Always build with `--release` when simulating: debug builds are 20-50 times slower.

## Where things are

```text
src/physics/    the simulator: Model, Data, step, actuators, constraints, sensors
src/collision/  contacts: broadphase, MuJoCo's narrowphase, meshes, heightfields
src/io/         MJCF and URDF loaders
src/world/      terrain builders, scene text format, live sandbox
src/train/      batched sim, tasks, randomization, realism, PPO, policy export
src/ui/         the studio app, Rerun viewer
examples/       complete programs (cartpole.rs is the best template)
```

The common types are at the crate root, and one import brings in what most programs need:

```rust
use gaitkeeper::prelude::*;
```

Every code block in these chapters is compiled and run by `cargo test`, so they stay
correct as the library changes.
