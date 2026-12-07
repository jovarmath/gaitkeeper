# How it works

You can use gaitkeeper without reading this chapter. Read it when a simulation does
something you don't expect, when you need it faster, or when you want to change it.

## Model and Data

The split from chapter 1 is the key to everything else:

- `Model` is fixed while simulating. Its arrays are *structures of arrays*:
  `model.bodies.parent[b]`, `model.joints.kind[j]`, `model.actuators.gain[i]`. Indices
  are plain `usize`s, assigned in the order things were added.
- `Data` holds everything that changes. `Data::new` allocates it all, once, so a step
  never allocates in the common case. Cloning a `Data` copies a complete state, which is
  how rewinding, finite differences and batched simulation all work.

Because a step reads only `&Model`, one model can be shared by many threads, each
stepping its own `Data`: that is `CpuBatch`.

## What a step does

`step` = `forward`, then integrate. `forward` computes, from `qpos`, `qvel`, `ctrl` and
`act`, everything else, in this order:

1. **Position**: each body's world pose, walking the tree from the root (`xpos`,
   `xquat`), sites, the camera frames; centres of mass.
2. **Velocity**: each body's spatial velocity; tendon lengths and their Jacobians.
3. **Mass matrix** `M(q)` by the composite rigid body algorithm (CRBA), plus armature.
4. **Bias forces** `c(q, q̇)` (gravity, Coriolis, centrifugal) by recursive Newton–Euler
   (RNEA).
5. **Passive forces**: joint springs and dampers, tendon springs, fluid drag.
6. **Collision**: sweep and prune over bounding boxes, then the narrow phase for each
   close pair (`collision::`), giving contact points, normals and depths, in MuJoCo's order.
7. **Actuators**: lengths, activation dynamics, forces.
8. **Accelerations**: `M q̈ = τ − c + Jᵀ f`. Without constraints it is one solve with
   `M`'s sparse LᵀDL factor. With the constraint solver, every contact, limit, dry
   friction and equality becomes a row of `J`, and `f` comes from one convex
   optimization (next section).
9. **Sensors**, read at this state.

Then the integrator moves the state on by `timestep`: Euler (semi-implicit: the new
velocity moves the position), implicitfast and implicit (dampers and, for implicit,
Coriolis taken implicitly: `(M + h D) q̈ = …`), or RK4 (four `forward`s per step).

You can check the first half yourself: under Euler with nothing implicit, the next
velocity is exactly `qvel + h·qacc` from `forward`.

```rust
use gaitkeeper::prelude::*;

let mut model = gaitkeeper::models::pendulum_chain(2, 1e-3);
model.integrator = gaitkeeper::Integrator::Euler;
let mut data = Data::new(&model);
data.qpos.copy_from_slice(&[0.7, -0.3]);
forward(&model, &mut data);
let predicted: Vec<f64> = (0..2).map(|i| data.qvel[i] + 1e-3 * data.qacc[i]).collect();
step(&model, &mut data);
for i in 0..2 {
    assert!((data.qvel[i] - predicted[i]).abs() < 1e-12);
}
```

## The constraint solver

MuJoCo's contacts are *soft*: a constraint may be violated a little, and the force it
produces depends on how much and how fast, as set by `solref` and `solimp`. That turns
"find forces that satisfy all contacts, friction cones and limits" (hard, discontinuous)
into "minimize a convex cost" (well behaved): the accelerations that stay closest to the
unconstrained ones in the metric of `M`, plus a quadratic penalty per violated row.

`physics::constraint` builds the rows, then solves by one of three methods:

- **Newton** (default): the exact Hessian `M + Jᵀ D J`, factored once per step and then
  updated row by row (rank-1 Cholesky updates) as rows switch on and off; an exact line
  search. Converges in 1–5 iterations. Dense up to 60 DOFs, sparse above (whole robots
  and objects eliminated in minimum-degree order).
- **CG**: conjugate gradients on the same cost; cheaper per iteration, many more of them.
- **PGS**: projected Gauss–Seidel on the dual (the forces), one row or friction cone at a
  time.

Each step starts from the last one's answer (warm start), which is why consecutive steps
usually take one or two Newton iterations.

## Where time goes

`cargo run --release --example bench -- --phases` breaks a step into its phases for the
built-in models (penalty contact): for the quadruped, poses take 18% and building and
factoring `M + h·C` 34% of a 5.7 µs step. With the constraint solver,
`examples/vs_mujoco.rs` reports step time, contacts, constraint rows and solver
iterations per scene: the Go2 on the floor takes 20 µs a step (7 contacts, 42 rows,
1.3 Newton iterations), a pile of 64 objects 0.8 ms (200 contacts, 800 rows).

Ways to go faster, in order of payoff:

1. **Many environments at once.** `CpuBatch` steps independent copies on all cores;
   `GpuBatch` (feature `gpu`) steps thousands on the GPU with penalty contact.
2. **A larger timestep.** implicitfast is stable with stiff servos at 2–5 ms; contacts
   want `solref` time constants of at least two timesteps.
3. **Fewer contacts.** Collide only what can touch (`contype`/`conaffinity`, `<exclude>`),
   use spheres and capsules rather than meshes for feet.
4. **Looser tolerance.** `ConstraintOptions::tolerance` (default 1e-8) is far tighter than
   learning needs.

## Where the code is

| Module | What it holds |
|---|---|
| `physics::model`, `physics::data` | the two types |
| `physics::kinematics` | poses and velocities |
| `physics::dynamics` | CRBA, RNEA, the factorization, `forward`, `step`, `inverse`, the integrators |
| `physics::constraint`, `pgs`, `noslip` | constraint rows and the three solvers |
| `physics::actuator`, `tendon`, `fluid`, `sensor`, `camera`, `ray`, `derivative` | what their names say |
| `collision` | broadphase, narrowphase, GJK/EPA, meshes, heightfields |
| `train::batch`, `train::gpu` | `CpuBatch`, `GpuBatch` |

Next: [Matching MuJoCo](ch12-mujoco.md).
