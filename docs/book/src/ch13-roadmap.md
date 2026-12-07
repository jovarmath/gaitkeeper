# Coming soon: the roadmap

What gaitkeeper does not do yet, what it will do, and what the API will be. The goal for
each item is the same as for everything before it: MuJoCo's behaviour, checked against
MuJoCo number for number, at MuJoCo's speed or better.

## The API exists already

Every planned feature that needs new API has it now, behind the `planned` feature, in
the module where it will live:

```toml
gaitkeeper = { path = "...", features = ["planned"] }
```

The functions compile, so you can read them in `cargo doc --features planned`, write code
against them, and say if the shape is wrong before it is built. Calling one panics with
"planned but not implemented yet". As each feature lands, its panic is replaced by the
real thing, it leaves the `planned` feature, and this chapter moves it to a chapter of
its own. Code written against the planned API should keep compiling.

## The plan, in order

| # | Feature | Status | API |
|---|---|---|---|
| 1 | Cables and rods | coming soon | `Model::add_cable`, `physics::flex::CableDesc` |
| 2 | Recordings to file | coming soon | `world::recording::{Recorder, Recording}` |
| 3 | Tracking cameras | coming soon | `physics::camera::CameraMode`, `Model::set_camera_mode` |
| 4 | Tendon armature | coming soon | `Model::set_tendon_armature` |
| 5 | Discrete inverse dynamics | coming soon | `physics::dynamics::inverse_discrete` |
| 6 | Plugins | coming soon | `physics::plugin::Plugin`, `Model::add_plugin` |
| 7 | Soft bodies (flex) | coming soon | `Model::add_flex`, `physics::flex::FlexDesc` |
| 8 | Constraint solver on the GPU | coming soon | `train::gpu::{GpuContact, GpuBatch::with_contact}` |
| 9 | Python bindings | coming soon | a `gaitkeeper` Python package |
| – | MuJoCo details with no new API | coming soon | wrap chains, per-island Newton/CG, `maxhullvert`, `<replicate>` |

Cables come first because they need nothing new underneath (they are bodies and joints)
and they are what robots carry most: hoses, tethers, cable-driven fingers. The GPU solver
is late because it is the largest, and it is worth most once everything else it must
support exists.

## 1. Cables and rods

A chain of rigid segments joined by ball joints, with bending and twisting stiffness from
the material's Young's and shear moduli (discrete elastic rods), as MuJoCo's
`<composite type="cable">`. They are ordinary bodies and joints, so they work with every
solver, sensor and integrator, and on the GPU.

```rust,no_run
use gaitkeeper::{Model, WORLD, physics::flex::{CableDesc, CablePin}};

let mut model = Model::new(0.002);
let rope = model.add_cable("rope", WORLD, CableDesc {
    count: 40,                 // segments
    length: 1.0,               // m
    radius: 0.005,
    mass: 0.1,
    young: 1e6,                // bending stiffness
    shear: 1e6,                // twisting stiffness
    pin: CablePin::First,      // hanging from where it starts
    pos: [0.0, 0.0, 1.0],
    ..Default::default()
});
let tip = *rope.bodies.last().unwrap();
# let _ = tip;
```

## 2. Recordings

Save a run, open it later in the app with plots and rewind, or restore any frame exactly
and carry on from there. Training can record the episodes worth seeing (falls, best
returns).

```rust,no_run
use gaitkeeper::prelude::*;
use gaitkeeper::world::recording::{Recorder, Recording};

let model = gaitkeeper::models::pendulum_chain(2, 1e-3);
let mut data = Data::new(&model);
let mut rec = Recorder::new(&model);
for _ in 0..1000 {
    step(&model, &mut data);
    rec.push(&data);
}
rec.save("swing.gkrec")?;

let back = Recording::load("swing.gkrec")?;
back.restore(500, &mut data); // exactly as it was half a second in
# Ok::<(), String>(())
```

## 3. Tracking cameras

MuJoCo's camera modes: a chase camera that follows a robot without rolling with it, or a
camera that keeps looking at a target body. Depth images, colour pictures and the
camera's sensors follow.

```rust,no_run
use gaitkeeper::{Model, WORLD, physics::camera::CameraMode};
# let mut model = gaitkeeper::models::quadruped(2e-3);
# let trunk = 1;
let cam = model.add_camera("chase", trunk, [-1.5, 0.0, 0.5], [1.0, 0.0, 0.0, 0.0], 60.0);
model.set_camera_mode(cam, CameraMode::Track);
let watcher = model.add_camera("watcher", WORLD, [3.0, 3.0, 1.0], [1.0, 0.0, 0.0, 0.0], 45.0);
model.set_camera_mode(watcher, CameraMode::TargetBody(trunk));
```

## 4. Tendon armature

A motor's rotor inertia felt along a tendon (a spool driving a cable): added to the mass
matrix as `armature · Jᵀ J`, as MuJoCo, so stiff tendon drives stay stable.

```rust,no_run
# let mut model = gaitkeeper::models::pendulum_chain(1, 1e-3);
# let tendon = 0;
model.set_tendon_armature(tendon, 0.05);
```

## 5. Discrete inverse dynamics

`inverse` reads `qacc` as continuous time. `inverse_discrete` reads it as the change one
`step` makes, `(qvel_next − qvel) / h`, under the model's integrator with its implicit
damping, so the forces it gives make `step` land exactly on `qvel_next` (MuJoCo's
`invdiscrete`): what a controller replaying a recorded motion needs.

```rust,no_run
use gaitkeeper::prelude::*;
# let model = gaitkeeper::models::pendulum_chain(1, 1e-3);
# let mut data = Data::new(&model);
# let wanted = vec![0.0];
data.qacc.copy_from_slice(&wanted);
gaitkeeper::physics::dynamics::inverse_discrete(&model, &mut data);
let forces = &data.qfrc_inverse;
# let _ = forces;
```

## 6. Plugins

Your own physics inside the step: passive forces (custom springs, friction, soft-body
elasticity), actuator models (a learned actuator network), sensors. A plugin is a Rust
value, not a shared library; its state lives in `Data`, so rewinding, finite differences
and batched simulation keep working. MuJoCo's own plugins (elasticity, PID actuators, SDF
collisions) come as ready-made ones where the core does not cover them.

```rust,no_run
use gaitkeeper::{Data, Model, physics::plugin::Plugin};
use std::sync::Arc;

/// Air resistance growing with the square of speed, on every DOF.
struct Drag(f64);

impl Plugin for Drag {
    fn name(&self) -> &str {
        "drag"
    }
    fn passive(&self, _: &Model, data: &Data, _: &[f64], qfrc: &mut [f64]) {
        for (f, v) in qfrc.iter_mut().zip(&data.qvel) {
            *f -= self.0 * v * v.abs();
        }
    }
}

let mut model = gaitkeeper::models::pendulum_chain(1, 1e-3);
model.add_plugin(Arc::new(Drag(0.1)));
```

## 7. Soft bodies

Cloth, membranes, sponges, soft grippers: vertices as point masses (as MuJoCo, each a body
with three slide joints), with edges, triangles or tetrahedra between them; linear
elasticity (Young's modulus, Poisson's ratio), shell bending, edge constraints, and
contacts with shapes and with each other. MJCF `<flexcomp>` and `<flex>` read into it.

```rust,no_run
use gaitkeeper::{Model, WORLD, physics::flex::{FlexDesc, FlexDim, flex_vertices}};
# let mut model = Model::new(0.002);
let mut cloth = FlexDesc::grid(FlexDim::Surface, [20, 20, 1], [0.02, 0.02, 0.0]);
cloth.mass = 0.2;
cloth.young = 5e4;
cloth.poisson = 0.3;
cloth.pinned = vec![0, 19]; // two corners
let id = model.add_flex("cloth", WORLD, cloth);
let data = gaitkeeper::Data::new(&model);
let points = flex_vertices(&model, &data, id);
# let _ = points;
```

## 8. The constraint solver on the GPU

Today `GpuBatch` runs penalty contact: spheres against the ground and boxes. The plan is
MuJoCo's constraint solver on the GPU, so policies train on thousands of environments
with the same contacts they will see on the CPU. One workgroup per environment;
collision on the GPU for spheres, capsules, boxes, planes and heightfields (meshes later);
the problem solved by PGS with a fixed budget of sweeps, so environments stay in
lockstep, or Newton for small robots. Checked against the CPU solver step by step, and by
what matters: policies trained on it walk in the CPU simulator.

```rust,ignore
// Needs: features = ["gpu", "planned"]
use gaitkeeper::train::gpu::{GpuBatch, GpuContact};
let batch = GpuBatch::with_contact(model, 4096, GpuContact::Constraint(Default::default()))?;
```

## 9. Python bindings

A `gaitkeeper` Python package (PyO3, NumPy arrays without copies) with MuJoCo's shape of
API, so Python training code and notebooks can use it:

```python
import gaitkeeper as gk
model = gk.load_mjcf("unitree_go2/scene.xml")
data = gk.Data(model)
for _ in range(1000):
    gk.step(model, data)
print(data.qpos)            # a NumPy view of the Rust array
```

Batched environments (`VecEnv`) follow the Gymnasium vector API.

## MuJoCo details with no new API

These change behaviour, not the API, so they need nothing above:

- **wrap chains**: several wrapping geoms in a row on a spatial tendon (the `PathElem`
  list already allows it);
- **per-island Newton and CG**: solving separate groups of touching bodies separately, as
  MuJoCo, for speed on scattered objects and step-by-step agreement;
- **`maxhullvert`**: limiting a mesh's convex hull to N vertices;
- **`<replicate>`**: MJCF's repeated bodies, expanded when loading.

Next: [Appendix: commands and features](appendix-commands.md).
