# 3. Worlds

A robot needs somewhere to be: a floor, stairs, things to push. Three ways to build one,
from code to text to live.

## Terrain in code

`gaitkeeper::world` adds fixed geometry and loose objects to any model. Positions are
`[x, y]` on the ground, angles in radians.

```rust
use gaitkeeper::prelude::*;
use gaitkeeper::world;

let mut model = gaitkeeper::models::quadruped(2e-3);
model.solver = gaitkeeper::Solver::Constraint(Default::default());

let top = world::stairs(&mut model, [1.0, 0.0], 0.0, 5, 0.06, 0.3, 1.2); // 5 steps of 6 cm
world::ramp(&mut model, [0.0, 2.0], 0.0, 10f64.to_radians(), 2.0, 1.0);
world::rough_ground(&mut model, [-4.0, -2.0], [3.0, 4.0], 0.05, 7); // bumps up to 5 cm
world::add_crate(&mut model, "crate", [0.6, -1.0, 0.2], [0.15; 3], 2.0); // 2 kg, pushable
let ball = world::add_ball(&mut model, "ball", [0.0, -1.5, 1.0], 0.1, 0.5);
assert!((top - 0.30).abs() < 1e-9); // the stairs' top surface

let mut data = Data::new(&model);
for _ in 0..500 {
    step(&model, &mut data); // one second: the ball drops and settles on the floor
}
assert!((data.xpos[ball][2] - 0.1).abs() < 0.01);
```

Loose objects are bodies with a free joint, so they add to `nq` and `nv`: add them after
the robot, and the robot's coordinates keep their place at the front.

## Scenes as text

The same, one item per line, `kind key=value`; sizes in metres, angles in **degrees**.
Good for keeping a world in a file (`scene::load_file`) or typing one in.

```rust
use gaitkeeper::prelude::*;
use gaitkeeper::world::scene;

let mut model = gaitkeeper::models::quadruped(2e-3);
scene::load(&mut model, "
    stairs at=1.2,-0.6 steps=5 rise=0.06 run=0.3 width=1.2
    ramp   at=-1,1.2 yaw=180 angle=11.5 length=2 width=1
    wall   at=0,-2 length=4 height=0.4
    crate  pos=0.7,1,0.15 size=0.3,0.3,0.3 mass=2   # pushable
")?;
let name = scene::add(&mut model, "ball pos=-1.2,1.2,0.5 radius=0.08 mass=0.5")?;
let ball = model.body_id(&name.unwrap()).unwrap(); // loose objects come back named
println!("{}", scene::help()); // every kind and key, with defaults
# let _ = ball;
# Ok::<(), String>(())
```

`assets/scenes/playground.scene` is a ready-made world.

## A world you change while it runs

`world::sandbox::Sandbox` is a robot plus a list of scene items that you change with text
commands while it runs: add, remove, throw, pause, reset, save. Each change rebuilds the
model and carries every body's position and velocity over by name, so nothing jumps.

```rust
use gaitkeeper::prelude::*;
use gaitkeeper::world::sandbox::Sandbox;

let mut sb = Sandbox::new(gaitkeeper::models::quadruped(2e-3));
sb.command("ball pos=1,0,1 radius=0.1")?;
sb.command("throw speed=6")?; // a ball at the robot
for _ in 0..100 {
    sb.step();
}
println!("{}", sb.command("list")?);
sb.command("reset")?;
assert_eq!(sb.data.time, 0.0);
# Ok::<(), String>(())
```

`sb.command("help")` lists the commands.

## The studio app

`gaitkeeper` is the simulator as an app: a 3D view, panels for the simulation, the
selected body, every actuator's control, adding scene items, physics settings.

```text
cargo run --release --features studio                               # built-in quadruped
cargo run --release --features studio -- path/to/scene.xml          # any MJCF
cargo run --release --features studio -- robot.urdf --fixed         # a URDF arm
cargo run --release --features studio -- scene.xml --world playground --add "ball pos=1,0,1"
cargo run --release --features studio -- scene.xml --screenshot shot.png   # no window
```

In the view: drag to turn, right-drag (or Shift+drag) to slide, scroll to zoom, double-click a body to
select it, Ctrl+drag to pull it. Tick **plots** to plot energy, joint positions and
velocities, controls, actuator forces, sensors or tendon lengths over time; the last 30 s
are kept, and the **rewind** slider (or a click in a plot) puts the world back at any
moment of them.

Next: [tasks](04-tasks.md).
