# The gaitkeeper Book

gaitkeeper is a robot simulator and training stack in Rust. Its physics follows MuJoCo, and
is checked against MuJoCo itself, number for number. Around the physics it has what you
need to build a robot's world, train a controller for it, watch it in an app, and run the
controller on hardware.

This book teaches it from the ground up. Read the chapters in order the first time; each
builds on the ones before. Every piece of Rust code in the book is compiled and run by
`cargo test`, so what you read works with the version you have.

## What you will learn

| Part | Chapters | You will be able to |
|---|---|---|
| Simulating | 1–6 | build robots in code or load them from MJCF and URDF, give them a world, choose how contacts behave, read sensors and cameras, and watch and steer everything in the app |
| Learning | 7–9 | describe a task, train a policy with PPO on CPU or GPU, and make it survive the gap between simulation and a real robot |
| Going further | 10–13 | compute the torques a motion needs and linearize the dynamics for control, understand what happens inside a step, and know exactly where gaitkeeper matches MuJoCo |

## Chapters

| | Chapter | You learn |
|---|---|---|
| 1 | [Your first simulation](ch01-first-simulation.md) | `Model` and `Data`, bodies and joints, stepping, motors, a first sensor |
| 2 | [Robots from files](ch02-robots-from-files.md) | MJCF and URDF, keyframes, names |
| 3 | [Worlds](ch03-worlds.md) | terrain and objects, the scene text format, the live sandbox |
| 4 | [Contact and constraints](ch04-contact.md) | the two contact solvers, friction, limits, equality constraints, mocap |
| 5 | [Sensors and cameras](ch05-sensors-and-cameras.md) | every sensor kind, IMUs, touch, range finders, depth, segmentation and colour images |
| 6 | [The studio app](ch06-studio.md) | watching, plotting, rewinding; controllers |
| 7 | [Tasks](ch07-tasks.md) | the `Task` trait, `VecEnv`, testing a task before training |
| 8 | [Training](ch08-training.md) | PPO, watching and saving policies, the GPU backend |
| 9 | [Sim to real](ch09-sim-to-real.md) | randomization, sensor and motor realism, gear play, exporting a policy |
| 10 | [Control](ch10-control.md) | inverse dynamics, linearizing a step, an LQR controller |
| 11 | [How it works](ch11-how-it-works.md) | what a step does, the constraint solver, speed |
| 12 | [Matching MuJoCo](ch12-mujoco.md) | what is checked against MuJoCo, how closely, what is missing |
| 13 | [Coming soon: the roadmap](ch13-roadmap.md) | what is planned (soft bodies, plugins, GPU constraints, ...) and its API, available now behind the `planned` feature |

## The end result first

A quadruped trotting with a trained policy, in pure Rust:

```text
cargo run --release --example run_robot                     # prints what it does
cargo run --release --example run_robot --features studio   # and shows it in the app
```

## How to read the code

Code blocks are complete programs unless they say otherwise. Lines starting with `#` in
the book's source are hidden setup, compiled but not shown. Results are checked with
`assert!`, so each block also tells you what to expect: if an assertion says the pendulum
keeps its energy to 1%, that was measured.

## Conventions

- Units are SI: metres, kilograms, seconds, newtons, radians. Text formats (MJCF, scenes)
  use degrees where their authors expect them, and say so.
- `z` is up. Gravity is `[0, 0, −9.81]` by default.
- Quaternions are `[w, x, y, z]`.
- "MuJoCo" means MuJoCo 4.1, which the test suite compares against.

Next: [Getting started](getting-started.md).
