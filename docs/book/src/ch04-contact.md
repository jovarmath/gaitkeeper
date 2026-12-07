# Contact and constraints

Until now things touched the floor without us asking how. This chapter is about that
"how": what happens when shapes meet, how friction holds or lets go, how joints stop at
their limits, and how to tie bodies together in ways a tree of joints cannot.

## Two contact solvers

`model.solver` says how contacts and joint limits push back:

- **`Solver::Constraint(ConstraintOptions)`**: MuJoCo's soft constraints. Every contact,
  joint limit, dry friction and equality becomes a *constraint row*, and one convex problem
  gives all their forces at once, every step. Firm contacts at ordinary timesteps (2 ms),
  real friction cones, every pair of shapes (boxes, capsules, cylinders, ellipsoids,
  meshes, heightfields, planes). Use it for anything that matters; MJCF files get it with
  `MjcfOptions { constraint_solver: true, .. }`.
- **`Solver::Penalty`**: a spring and damper per contact, and only collision *spheres*
  touch (the ground, boxes, heightfields). Simple, very fast, and what the GPU backend
  runs; stiff contact needs small timesteps. Shapes added with `add_shape` get stand-in
  spheres for it automatically.

```rust
use gaitkeeper::prelude::*;
let mut model = gaitkeeper::models::quadruped(2e-3); // built with penalty contact
model.solver = gaitkeeper::Solver::Constraint(Default::default());
```

The rest of this chapter uses the constraint solver.

## Friction: stick or slide

A box on a 20° slope. Friction holds it if the friction coefficient is above
tan 20° ≈ 0.36, and lets it slide otherwise. MJCF is the shortest way to write the
scene; `{mu}` is filled in from Rust.

```rust
use gaitkeeper::prelude::*;
use gaitkeeper::io::mjcf::load_mjcf;

fn slide_after_one_second(mu: f64) -> f64 {
    // The plane is tilted 20° about y; the box sits on it, turned the same way.
    let xml = format!(r#"
    <mujoco>
      <option timestep="0.002"/>
      <worldbody>
        <geom type="plane" size="0 0 0.1" euler="0 20 0" friction="{mu}"/>
        <body pos="0.0342 0 0.094" euler="0 20 0">
          <freejoint/>
          <geom type="box" size="0.1 0.1 0.1" mass="1" friction="{mu}"/>
        </body>
      </worldbody>
    </mujoco>"#);
    let opts = MjcfOptions { constraint_solver: true, ..Default::default() };
    let model = load_mjcf(&xml, None, &opts).unwrap().model;
    let mut data = Data::new(&model);
    for _ in 0..500 {
        step(&model, &mut data);
    }
    (data.qpos[0].powi(2) + data.qpos[2].powi(2)).sqrt() // how far it went (from the origin)
        - (0.0342f64.powi(2) + 0.094f64.powi(2)).sqrt()
}

let held = slide_after_one_second(0.6);
let slid = slide_after_one_second(0.2);
assert!(held.abs() < 0.005, "{held}");  // stuck: well under a centimetre of creep
assert!(slid > 0.4, "{slid}");          // slid half a metre down
```

MuJoCo's friction is *soft*: a held object can creep very slowly. Where that matters (an
object in a gripper, a robot standing on a slope for minutes), set `noslip_iterations` in
`ConstraintOptions` (MJCF `<option noslip_iterations="5"/>`): a short extra pass that
removes the creep.

## What a contact knows

After a step, `data.contacts` lists every contact with its point, normal, depth, the two
bodies, and the force (world frame, on the second shape). Here is a 2 kg box resting on
the floor: its four corners carry its weight.

```rust
use gaitkeeper::prelude::*;
use gaitkeeper::io::mjcf::load_mjcf;

let xml = r#"
<mujoco>
  <worldbody>
    <geom type="plane" size="0 0 0.1"/>
    <body pos="0 0 0.1"><freejoint/><geom type="box" size="0.2 0.2 0.1" mass="2"/></body>
  </worldbody>
</mujoco>"#;
let opts = MjcfOptions { constraint_solver: true, ..Default::default() };
let model = load_mjcf(xml, None, &opts)?.model;
let mut data = Data::new(&model);
for _ in 0..500 {
    step(&model, &mut data);
}
assert_eq!(data.contacts.len(), 4); // box on plane: one contact per corner
let lift: f64 = data.contacts.iter().map(|c| c.force[2].abs()).sum();
assert!((lift - 2.0 * 9.81).abs() < 0.01, "{lift}"); // they carry its weight
for c in &data.contacts {
    assert!(c.contact.pos[2].abs() < 1e-3); // on the floor
    assert_eq!(c.contact.normal, [0.0, 0.0, 1.0]);
}
# Ok::<(), Box<dyn std::error::Error>>(())
```

## Tuning the solver

`ConstraintOptions` holds MuJoCo's `<option>` settings:

| Field | MJCF | What it does |
|---|---|---|
| `method` | `solver` | `Method::Newton` (default, fastest here), `Method::CG`, `Method::PGS` |
| `cone` | `cone` | `Cone::Pyramidal` (MuJoCo's default) or `Cone::Elliptic` (the true friction cone) |
| `impratio` | `impratio` | how much harder friction is than the normal direction; 10–100 stops feet creeping (elliptic) |
| `iterations`, `tolerance` | same | when to stop |
| `noslip_iterations` | same | the creep-removing pass above |

How each *surface* touches is `model::Surface` (MJCF geom attributes): `friction`
(sliding, twisting, rolling), `condim` (1 frictionless, 3 sliding, 4 + twisting,
6 + rolling), `solref` and `solimp` (how soft: a time constant and damping ratio, and
how impedance grows with depth), `margin`, `priority`, and the `contype`/`conaffinity`
filter bits. Two surfaces in contact are mixed as MuJoCo mixes them.

`solref="0.02 1"` (the default) means a penetration is pushed out with a 20 ms time
constant, critically damped. Make it smaller for harder contact, but keep it above two
timesteps: MuJoCo's rule, and ours.

## Joint limits and dry friction

A joint's `range` becomes a limit row, active only when the joint reaches it; its
`frictionloss` becomes a dry-friction row, which holds still against small loads (a
gearbox that does not backdrive).

```rust
use gaitkeeper::prelude::*;

let mut model = gaitkeeper::models::pendulum_chain(1, 1e-3);
model.solver = gaitkeeper::Solver::Constraint(Default::default());
model.set_joint_range(0, -0.5, 0.5); // ±0.5 rad
let mut data = Data::new(&model);
data.qvel[0] = 5.0; // a hard push
let mut highest: f64 = 0.0;
for _ in 0..1000 {
    step(&model, &mut data);
    highest = highest.max(data.qpos[0]);
}
// It hits the stop and stays (softly) behind it: a few hundredths over at the impact.
assert!(highest < 0.55, "{highest}");
```

## Tying bodies together

Bodies form a tree: each has one parent, and joints connect it to that parent. A
four-bar linkage, a part bolted to two others, or two gears turning together don't fit a
tree. **Equality constraints** add those ties, enforced by the same solver:

| Builder | MJCF | Keeps |
|---|---|---|
| `add_connect(b1, b2, anchor)` | `<connect>` | a point of `b1` on `b2`: a ball joint closing a loop |
| `add_weld(b1, b2, relpose, anchor, torquescale)` | `<weld>` | their relative pose: glued |
| `add_joint_coupling(j1, Some(j2), poly)` | `<joint>` | `q1` a polynomial of `q2`: gears, linked fingers |
| `add_tendon_coupling` | `<tendon>` | the same for tendon lengths |

Two pendulums turning together, coupled 1:1:

```rust
use gaitkeeper::prelude::*;

let mut model = gaitkeeper::models::pendulum_chain(1, 1e-3);
let second = model.add_body("second", WORLD, BodyDesc {
    pos: [0.5, 0.0, 1.0], mass: 1.0, ipos: [0.0, 0.0, -0.5],
    inertia: [0.084, 0.084, 0.002], ..Default::default()
});
let j2 = model.add_joint(second, JointKind::Hinge, [0.0, 1.0, 0.0]);
model.add_joint_coupling(j2, Some(0), [0.0, 1.0, 0.0, 0.0, 0.0]); // q2 = q1
model.solver = gaitkeeper::Solver::Constraint(Default::default());

let mut data = Data::new(&model);
data.qpos[0] = 0.8; // only the first starts tilted...
for _ in 0..2000 {
    step(&model, &mut data);
}
// ...the coupling pulls them together, and they swing as one.
assert!((data.qpos[0] - data.qpos[1]).abs() < 0.01);
```

Each equality has `solref`/`solimp` and an `active` switch in `model.equalities`, so a
gripper can weld to an object when it closes and let go when it opens.

## Moving bodies by hand: mocap

A **mocap** body is moved by you, not by forces: a motion-capture marker, or a hand that
guides a robot. It pushes what it touches, and anything welded to it follows.

```rust
use gaitkeeper::prelude::*;

let mut model = Model::new(2e-3);
model.solver = gaitkeeper::Solver::Constraint(Default::default());
let hand = model.add_body("hand", WORLD, BodyDesc { pos: [0.0, 0.0, 1.0], ..Default::default() });
let id = model.set_mocap(hand);
let ball = model.add_body("ball", WORLD, BodyDesc {
    mass: 0.5, inertia: [1e-3; 3], ..Default::default()
});
model.add_joint(ball, JointKind::Free, [0.0, 0.0, 1.0]);
model.qpos0[2] = 1.0; // the ball starts at the hand
model.add_weld(hand, ball, None, [0.0; 3], 1.0); // held as it starts

let mut data = Data::new(&model);
for _ in 0..1000 {
    data.mocap_pos[id] = [0.3 * data.time, 0.0, 1.0]; // carry it along x at 0.3 m/s
    step(&model, &mut data);
}
let lag = 0.6 - data.xpos[ball][0];
assert!(lag > 0.0 && lag < 0.02, "{lag}"); // it came along, a little behind
assert!((data.xpos[ball][2] - 1.0).abs() < 0.001); // and did not fall
```

The ball trails the hand by 1.3 cm. A weld is a soft constraint like a contact: with the
default `solref` (a 20 ms time constant, critically damped) it lags by about speed × 2 ×
time constant. Halve the time constant (`model.equalities.solref`) to halve the lag.

## Shapes

`model.add_shape(body, pos, quat, GeomShape::…, point_radius)` adds a collision shape:
`Sphere`, `Box`, `Capsule`, `Cylinder`, `Ellipsoid`, `Mesh` (any convex mesh, or a mesh's
convex hull), `Plane` (on the world or a mocap body). Heightfields
(`model.add_hfield`) are terrain. The pairs use MuJoCo's own collision functions, and
GJK/EPA where MuJoCo uses them, so they produce the same contacts: chapter 12 shows how
closely.

Next: [Sensors and cameras](ch05-sensors-and-cameras.md).
