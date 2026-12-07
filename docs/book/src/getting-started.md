# Getting started

## Adding gaitkeeper to a project

```toml
[dependencies]
gaitkeeper = { path = "../gaitkeeper" }                 # physics, worlds, tasks
# gaitkeeper = { path = "...", features = ["rl"] }      # + PPO training
```

| Feature | Adds |
|---|---|
| (none) | the simulator, MJCF/URDF loading, worlds, sensors, depth cameras, tasks, batched CPU simulation, policy export |
| `rl` | PPO training with [Burn](https://burn.dev) (`train::rl`) |
| `gpu` | `GpuBatch`: thousands of simple robots stepped on the GPU |
| `studio` | the `gaitkeeper` app, and colour cameras (`ui::camera`) |
| `planned` | the API of features still to come (chapter 13); calling them panics for now |

Always build with `--release` when simulating: debug builds are 20–50 times slower.

## A first program

```rust
use gaitkeeper::prelude::*;

let model = gaitkeeper::models::pendulum_chain(2, 1e-3); // a double pendulum, 1 ms steps
let mut data = Data::new(&model);
data.qpos[0] = 0.5; // tilt the first link by 0.5 rad
for _ in 0..1000 {
    step(&model, &mut data); // one second
}
println!("after {:.2} s the links are at {:?}", data.time, data.qpos);
# assert!(data.time > 0.999);
```

`use gaitkeeper::prelude::*` brings in what most programs need: `Model`, `Data`, `step`,
`forward`, the loaders and the training types.

## Seeing it

With the `studio` feature, the same pendulum opens in a window:

```text
cargo run --release --example double_pendulum --features studio
```

## Where things are

```text
src/physics/    the simulator: Model, Data, step, actuators, constraints, sensors, cameras
src/collision/  contacts: broadphase, MuJoCo's narrowphase, meshes, heightfields
src/io/         MJCF and URDF loaders
src/world/      terrain builders, the scene text format, the live sandbox, a trot controller
src/train/      batched simulation, tasks, randomization, realism, PPO, policy export
src/ui/         the studio app and colour cameras
examples/       complete programs (cartpole.rs is the best template)
tests/          the comparison with MuJoCo (mujoco_match.rs)
```

## Reading this book as a website

The book is written for [mdBook](https://rust-lang.github.io/mdBook/), the tool behind
*The Rust Programming Language*:

```text
cargo install mdbook
mdbook serve docs/book --open
```

It reads just as well as plain Markdown on GitHub or in your editor. The API reference is
`cargo doc --open`.

Next: [Your first simulation](ch01-first-simulation.md).
