# Appendix: commands and features

## Features

| Feature | Adds | Needs |
|---|---|---|
| (none) | simulator, MJCF/URDF, worlds, sensors, depth cameras, tasks, `CpuBatch`, policy export | nothing |
| `rl` | PPO with Burn (`train::rl`) | |
| `gpu` | `GpuBatch` (`train::gpu`) | a Vulkan, Metal or DX12 GPU |
| `studio` | the app (`ui::studio`), colour cameras (`ui::camera`) | a GPU; a display for the window |
| `planned` | the roadmap's API (chapter 13): compiles, panics until implemented | |

## Testing

```text
cargo test                         # unit tests, the MuJoCo comparison, and this book's code
cargo test --features gpu          # + GPU against CPU
cargo test --doc book::            # only this book
cargo clippy --all-features
```

## Examples

| Example | Features | What it shows |
|---|---|---|
| `double_pendulum` | `studio` | a chaotic pendulum in the app: plots, rewind |
| `quadruped` | `studio` | the built-in quadruped: drop, stand, trot |
| `robot` | (`studio`) | the Unitree Go2 from URDF in a world with stairs and objects, steered (`./scripts/fetch_go2.sh` first) |
| `cartpole` | `rl,studio` | the template: a URDF robot, a task, training and playback in one file |
| `train` | `rl,gpu` | PPO for the quadruped trot on the GPU |
| `play` | `rl,studio` | watch a trained policy, with a gait report |
| `run_robot` | (`studio`) | a trained trot in pure Rust, no Burn |
| `export` | `rl` | a policy to ONNX and to a `.policy` file |
| `bench` | (`gpu`) | steps per second, CPU and GPU, phase by phase |
| `vs_mujoco` | | step time against MuJoCo on any MJCF scenes |
| `menagerie` | | every MuJoCo Menagerie robot against MuJoCo (`./scripts/fetch_menagerie.sh`) |
| `nav_maze` | | a robot drives a random maze with lidar, IMU and odometry; writes a SLAM dataset and scores odometry (`[OUT] [--3d] [--seed N]`) |
| `quad_office_viz` | `studio` | the same tour live in a window: 3D view, map as it is built, camera, scores; click the map to send the robot (`[--people N] [--seed N] [--still NAME --at S]`) |
| `quad_office` | | a Go2 walks every room of a random office with lidar, IMU, camera and leg odometry; writes a SLAM dataset and scores the drive, odometry and maps (`[OUT] [--2d] [--camera] [--people N] [--seed N] [--rooms N]`) |

Run with `cargo run --release --example NAME --features FEATURES -- ARGS`.

## The app

```text
cargo run --release --features studio -- [MODEL.xml | MODEL.urdf] [options]
  --world FILE        start with a scene file's items ('playground': the built-in one)
  --add ITEM          add a scene item, e.g. --add "ball pos=1,0,1" (repeatable)
  --items             list the scene items you can add, and exit
  --fixed             URDF: bolt the robot's base to the world (arms)
  --trot, --walk      a hand-made trot for Unitree-style quadrupeds (--walk: start walking)
  --at "T COMMAND"    run a command at simulated time T s (repeatable)
  --paused            start paused
  --screenshot FILE   draw one frame to a PNG and exit; --size WxH (default 1280x800)
```

## Scripts

| Script | Does |
|---|---|
| `scripts/fetch_go2.sh` | download the Go2's meshes |
| `scripts/fetch_menagerie.sh NAME` | download Menagerie robots |
| `scripts/mujoco_reference.py MODEL OUT` | MuJoCo's numbers for a model, for the tests |
| `scripts/mujoco_bench.py SCENES` | MuJoCo's step times |

Python scripts run with `uv run --no-project --with mujoco python SCRIPT`, which installs
nothing into the project.

Next: [Appendix: the MuJoCo API in gaitkeeper](appendix-mujoco-api.md).
