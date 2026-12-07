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

## The plan: a complete port of MuJoCo, then beyond

The goal is all of MuJoCo first: every function of its API (the appendix "The MuJoCo API
in gaitkeeper" maps all 550) and every kind of thing its models can hold. Then improve on
it. The work comes in five phases, ordered so each builds on the last and the most
useful pieces come early.

**Phase A: the rest of MuJoCo's API (no new physics).** Small pieces that control,
planning and tools need.

| Feature | MuJoCo | gaitkeeper (planned) |
|---|---|---|
| Jacobians of points, bodies, sites, subtrees; `J̇`; angular momentum matrix | `mj_jac*`, `mj_angmomMat` | `physics::jacobian` |
| The mass matrix whole, `M·v`; applied forces; object velocities and accelerations | `mj_fullM`, `mj_mulM`, `mj_applyFT`, `mj_object*` | `physics::support` |
| Distances between geoms, point in site, total mass, length ranges, `setConst` | `mj_geomDistance`, `mj_insideSite`, `mj_*Totalmass`, `mj_setLengthRange`, `mj_setConst` | `physics::support` |
| The split step, partial pipelines, forward/inverse check | `mj_step1/2`, `mj_*Skip`, `mj_compareFwdInv` | `physics::support` |
| Many rays at once; your own contacts | `mj_multiRay`, `mj_addContact` | `physics::support` |
| Per-body applied forces; per-`Data` equality switches | `xfrc_applied`, `eq_active` | `Data::set_xfrc_applied`, `set_eq_active` |
| The state as a vector | `mj_getState`, `mj_setState`, `mjtState` | `physics::state` |
| Keyframes in the model; custom numeric, text, tuple; user data | `mj_resetDataKeyframe`, `<custom>`, `nuserdata` | `physics::custom` |
| Every `<flag>`; contact override; friction and softness mixing | `mjtDisableBit`, `mjtEnableBit`, `fricmix`, `solmix` | `physics::options` |
| Warnings, timers, solver statistics | `mjWARN_*`, `mjTIMER_*`, `mjSolverStat` | `physics::diagnostics` |
| Perturbing bodies by hand | `mjv_applyPerturb*` | `physics::perturb` |
| Inverse-dynamics derivatives; quaternion derivatives; box QP | `mjd_inverseFD`, `mjd_subQuat`, `mjd_quatIntegrate`, `mju_boxQP` | `derivative::inverse_fd`, ..., `math::box_qp` |
| Discrete inverse dynamics | `invdiscrete` | `dynamics::inverse_discrete` |

**Phase B: every kind of thing a model can hold.**

| Feature | MuJoCo | gaitkeeper (planned) |
|---|---|---|
| DC motor, PID and orientation actuators | `dcmotor`, `pid`, `orientation`; `mjDYN_DCMOTOR`, `mjDYN_PID`, `mjGAIN_SO3` | `ActuatorKind::{DcMotor, Pid, Orientation}`, `ActuatorDyn::{DcMotor, Pid, User}` |
| Joint-in-parent, slider-crank and SO3 transmissions | `mjTRN_JOINTINPARENT`, `mjTRN_SLIDERCRANK`, `mjTRN_SO3` | `Transmission::{JointInParent, SliderCrank, So3}` |
| Sensors: camera projection, inside site, geom distance, normal and from-to, contact, tactile, plugin, user | `mjSENS_*` | `SensorKind::{CamProjection, InsideSite, GeomDist, GeomNormal, GeomFromTo, Contact, Tactile, Plugin, User}` |
| Control and sensor delays | actuator `delay`, sensor `delay`/`interval`, `mj_readCtrl` | `physics::history` |
| Tendon armature; several wrapping geoms in a row | tendon `armature`, wrap chains | `Model::set_tendon_armature`; no new API |
| Camera modes, projections, intrinsics, normal and distance images | `mjtCamLight`, `mjtProjection`, `focal`, `mjCAMOUT_*` | `CameraMode`, `Projection`, `Intrinsics`, `camera::normal_image` |
| Lights; textures, materials, skins | `<light>`, `<texture>`, `<material>`, `<skin>` | `physics::light`, `physics::appearance` |
| Mesh hull vertex limit; `<replicate>` | `maxhullvert`, `<replicate>` | no new API |

**Phase C: editing and saving models.**

| Feature | MuJoCo | gaitkeeper (planned) |
|---|---|---|
| Edit a model as a tree, attach models, compile, recompile keeping the state | `mjSpec`, `mjs_*`, `mj_compile`, `mj_recompile`, `mjs_attach` | `io::spec::Spec` |
| Save MJCF; a binary model that loads instantly | `mj_saveXML`, `mj_saveModel`, `mj_loadModel` | `io::save` |
| Models whose files come from memory | `mjVFS`, asset cache, resource providers | `io::assets` |
| A scene to draw, for any renderer; picking | `mjv_updateScene`, `mjv_select` | `ui::scene` |

**Phase D: the new physics.**

| Feature | MuJoCo | gaitkeeper (planned) |
|---|---|---|
| Cables and rods | `<composite type="cable">`, elasticity plugin | `Model::add_cable` |
| Soft bodies: lines, shells, solids; edge and strain constraints; plasticity | `<flexcomp>`, `<flex>`, `mjEQ_FLEX`, `mjEQ_FLEXSTRAIN`, `mjSTATE_PLASTIC` | `Model::add_flex`, `EqualityKind::{Flex, FlexStrain}` |
| The discrete integrator, with IPC contact for flexes | `integrator="discrete"`, `mjENBL_IPC` | `Integrator::Discrete`, `Flags::ipc` |
| Plugins and callbacks; MuJoCo's own plugins | `mjpPlugin`, `mjcb_*`, elasticity/PID/SDF plugins | `physics::plugin::{Plugin, PluginRegistry}` |
| Shapes from signed distance functions | `mjGEOM_SDF` | `GeomShape::Sdf`, `plugin::Sdf` |
| Sleeping bodies; per-island Newton and CG; speculative contacts | `mjENBL_SLEEP`, `mj_island`, `mjENBL_SPECULATIVE` | `physics::sleep`; `Flags` |

**Phase E: beyond MuJoCo.**

| Feature | Compared with | gaitkeeper (planned) |
|---|---|---|
| The constraint solver on the GPU | MJX, MuJoCo Warp | `GpuBatch::with_contact` |
| Analytic derivatives of a step | MJX's autodiff | `derivative::transition_analytic` |
| Recordings: save, replay, resume any frame | (none in MuJoCo) | `world::recording` |
| Python bindings | MuJoCo's Python package | a `gaitkeeper` package |

The detailed plans for the larger items follow (phases D and E, and the Phase B
items that need explaining). A caution for code using the planned
API: a new enum variant (say `SensorKind::Contact`) panics in the functions that handle
it, except where the code already had a catch-all `_` arm, which may treat it as
something else until it is implemented. Don't build models with planned variants yet.

### A first look at phase A

Inverse kinematics with `jac_site`: one damped least-squares step moving a site towards a
target.

```rust,no_run
use gaitkeeper::prelude::*;
use gaitkeeper::physics::jacobian::jac_site;

# let model = gaitkeeper::models::pendulum_chain(3, 1e-3);
# let mut data = Data::new(&model);
# let tip = 0;
let target = [0.5, 0.0, 0.8];
forward(&model, &mut data);
let (jacp, _) = jac_site(&model, &data, tip);
let (_, p, _) = gaitkeeper::physics::sensor::frame_pose(
    &model, &data, gaitkeeper::physics::sensor::Frame::Site(tip));
let err = [target[0] - p[0], target[1] - p[1], target[2] - p[2]];
let nv = model.nv();
// dq = Jᵀ (J Jᵀ + λ I)⁻¹ e, here with a plain transpose step for brevity.
let dq: Vec<f64> = (0..nv)
    .map(|c| (0..3).map(|r| jacp[r * nv + c] * err[r]).sum::<f64>() * 0.5)
    .collect();
gaitkeeper::physics::dynamics::integrate_pos(&model, &mut data.qpos, &dq, 1.0);
```

Saving and restoring part of the state, for a planner's rollouts:

```rust,no_run
use gaitkeeper::prelude::*;
use gaitkeeper::physics::state::{StateSpec, get_state, set_state};
# let model = gaitkeeper::models::pendulum_chain(2, 1e-3);
# let mut data = Data::new(&model);
let start = get_state(&model, &data, StateSpec::INTEGRATION);
for _ in 0..100 {
    step(&model, &mut data); // try something
}
set_state(&model, &mut data, &start, StateSpec::INTEGRATION); // and go back
```

Editing a model, phase C:

```rust,no_run
use gaitkeeper::io::spec::{ObjectKind, Spec};
let mut spec = Spec::from_mjcf_file("unitree_go2/scene.xml")?;
let base = spec.find(ObjectKind::Body, "base").unwrap();
let mast = spec.add_body(base, "mast")?;
spec.set(mast, "pos", "0 0 0.1")?;
let pole = spec.add(mast, ObjectKind::Geom, "pole")?;
spec.set(pole, "type", "cylinder")?;
spec.set(pole, "size", "0.01 0.2")?;
let model = spec.compile()?.model;
# let _ = model;
# Ok::<(), String>(())
```

## Cables and rods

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

## Recordings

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

## Tracking cameras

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

## Tendon armature

A motor's rotor inertia felt along a tendon (a spool driving a cable): added to the mass
matrix as `armature · Jᵀ J`, as MuJoCo, so stiff tendon drives stay stable.

```rust,no_run
# let mut model = gaitkeeper::models::pendulum_chain(1, 1e-3);
# let tendon = 0;
model.set_tendon_armature(tendon, 0.05);
```

## Discrete inverse dynamics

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

## Plugins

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

## Soft bodies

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

## The constraint solver on the GPU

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

## Python bindings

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

## Details with no new API

These change behaviour, not the API, so they need nothing above:

- **wrap chains**: several wrapping geoms in a row on a spatial tendon (the `PathElem`
  list already allows it);
- **per-island Newton and CG**: solving separate groups of touching bodies separately, as
  MuJoCo, for speed on scattered objects and step-by-step agreement;
- **`maxhullvert`**: limiting a mesh's convex hull to N vertices;
- **`<replicate>`**: MJCF's repeated bodies, expanded when loading.

Next: [Appendix: commands and features](appendix-commands.md).
