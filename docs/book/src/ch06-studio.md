# The studio app

Numbers in a terminal tell you *whether* something works; watching it tells you *why not*.
`gaitkeeper` is the simulator as an app: a 3D view, panels for the simulation, the
selected body, every actuator's control, adding scene items and physics settings, plots
over time, and a rewind slider. It needs the `studio` feature.

## Opening anything

```text
cargo run --release --features studio                               # the built-in quadruped
cargo run --release --features studio -- path/to/scene.xml          # any MJCF
cargo run --release --features studio -- robot.urdf --fixed         # a URDF arm, bolted down
cargo run --release --features studio -- scene.xml --world playground --add "ball pos=1,0,1"
cargo run --release --features studio -- scene.xml --screenshot shot.png   # no window
```

`--world` takes a scene file (chapter 3) or a built-in name; `--add` adds one scene item;
`--screenshot` draws one frame to a PNG without opening a window, which is handy on a
server or in CI.

## In the window

| Do | To |
|---|---|
| drag | turn the view |
| right-drag, or Shift+drag | slide it |
| scroll | zoom |
| double-click a body | select it (its panel shows pose, velocity, mass, contacts) |
| Ctrl+drag a body | pull it with a spring |
| Space, →, Backspace | play/pause, one step while paused, reset |

Tick **plots** to plot energy, joint positions and velocities, controls, actuator forces,
sensors or tendon lengths over time. The last 30 seconds are kept: the **rewind** slider,
or a click in a plot, puts the whole world back at that moment, and it carries on from
there. The **View** menu shows collision shapes instead of visuals, contact forces as
arrows, and tendons as strings. Under **Messages**, a command line takes the sandbox's
commands (`help` lists them).

## Your own program in the app

The app shows a `Sandbox` (chapter 3): your model plus a list of scene items. Build the
model in code and hand it over:

```rust,ignore
// Needs: features = ["studio"]
use gaitkeeper::ui::studio::{self, Start};
use gaitkeeper::world::sandbox::Sandbox;

fn main() -> Result<(), String> {
    let model = gaitkeeper::models::pendulum_chain(2, 5e-4);
    studio::run(Start {
        sandbox: Sandbox::new(model),
        title: "double pendulum".into(),
        ctrl0: None, // starting controls, e.g. an MJCF keyframe's
    })
}
```

`examples/double_pendulum.rs` is this program; `examples/quadruped.rs` and
`examples/robot.rs` show bigger ones.

## Controllers

A robot in the app is usually driven by something: a hand-written controller, or a
trained policy. Both are a `Controller`: the sandbox calls `control` every `period`
seconds of simulated time, and it sets `data.ctrl`. The same controller runs in the app
and without it, so test it headless first.

```rust
use gaitkeeper::prelude::*;
use gaitkeeper::world::sandbox::{Controller, Drive, Sandbox};

/// Holds the pendulum's motor at a PD target, 100 times a second.
struct Hold {
    target: f64,
}

impl Controller for Hold {
    fn period(&self, _: &Model) -> f64 {
        0.01
    }
    fn control(&mut self, _: &Model, data: &mut Data, _: &Drive) {
        let (q, v) = (data.qpos[0], data.qvel[0]);
        data.ctrl[0] = (40.0 * (self.target - q) - 4.0 * v).clamp(-1.0, 1.0);
    }
    fn name(&self) -> String {
        format!("hold at {}", self.target)
    }
}

let mut model = gaitkeeper::models::pendulum_chain(1, 1e-3);
model.add_motor(0, 10.0, 10.0); // ctrl 1 → 10 N·m
let mut sb = Sandbox::new(model);
sb.set_controller(Box::new(Hold { target: 0.5 }));
sb.at(1.0, "ball pos=0.3,0,2 radius=0.05"); // something happens at t = 1 s
for _ in 0..3000 {
    sb.step();
}
assert!((sb.data.qpos[0] - 0.5).abs() < 0.05, "{}", sb.data.qpos[0]);
```

In the app, the controller's name is shown and it can be switched off to drive the
actuators by hand with their sliders. A controller that follows `walk`, `left`, `stop`
(`takes_drive` returns true) gets Drive buttons; `world::trot::Trot` is one, a hand-made
trot for Unitree-style quadrupeds. Chapter 9 turns a trained policy into a controller
(`train::policy::TaskPolicy`).

Next: [Tasks](ch07-tasks.md).
