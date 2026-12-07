# Matching MuJoCo

gaitkeeper's physics is MuJoCo's, reimplemented in Rust. "Like MuJoCo" is easy to say and
hard to check, so it is checked: `tests/mujoco_match.rs` runs the same models in both and
compares the numbers. This chapter says what that covers, how closely they agree, and what
is not there yet.

## How the comparison works

A Python script runs MuJoCo 4.1 on a model and writes what it computed to JSON: mass
matrices and bias forces at random states, every constraint row and its force, sensor
readings, and whole trajectories. The Rust test loads the same XML, computes the same
things, and compares.

```text
# reference numbers (needs uv; nothing is installed into the project)
uv run --no-project --with mujoco python scripts/mujoco_reference.py MODEL.xml OUT.json
cargo test --test mujoco_match
```

Agreement "to 1e-13" means the largest difference over every number compared, relative
to its size, is below that: rounding error, as two correct programs that add the same
numbers in a different order would differ.

## What agrees, and how closely

| Area | Fixtures | Agreement |
|---|---|---|
| dynamics: mass matrix, bias forces, damping, actuators | Menagerie Go2, `features.xml` | 1e-14; 200-step trajectories too |
| contacts: every shape pair, both cones, condim 1–6 | twelve contact scenes | forces 1e-11–1e-15; 400-step trajectories 1e-13 (stiff elliptic stick/slip 1e-7) |
| Newton, CG, PGS solvers | Go2 on the floor, cone variants | 1e-10 per step; PGS iteration by iteration |
| equality constraints, mocap | four-bar, welds, couplings, `mocap.xml` | 1e-10 over 1000 steps |
| tendons: fixed, spatial, wrapping, pulleys | arm and pendulum fixtures | 1e-13 |
| actuators: every type, every integrator | `actuators*.xml` | 1e-13 |
| fluid forces | `fluid*.xml` | 1e-13 under every integrator |
| sensors: every kind | `sensors.xml` | 1e-13 |
| noslip | `noslip*.xml` | 1e-10 |
| meshes, heightfields, tilted planes | `mesh.xml`, `hfield.xml`, `planes.xml` | 2e-13 |
| inverse dynamics | seven fixtures | 1e-12 |
| Jacobians: points, bodies, sites, geoms, subtrees, `J̇`, angular momentum | five fixtures, every joint kind | 1e-14 |
| support: mass matrix, `M·v`, applied forces, object velocities and accelerations, point in site, total mass | `support.xml` (every site shape) and three more | 1e-12 |
| transition derivatives | seven fixtures | 1e-8 (finite differences) |
| cameras | `cameras.xml` | poses 1e-16, ray depth 6e-8 |

Each Menagerie model is also run side by side for hundreds of steps
(`examples/menagerie.rs`).

## Speed

Single thread, MuJoCo's default options, same scenes and trajectories, best of 5
(laptop Ryzen 5 4600H; `examples/vs_mujoco.rs` and `scripts/mujoco_bench.py`):

| Scene | DOFs | Contacts | gaitkeeper | MuJoCo |
|---|---:|---:|---:|---:|
| Go2 on the floor | 18 | 7 | 20 µs | 22 µs |
| humanoid falling | 27 | 15 | 31 µs | 28 µs |
| 8 humanoids in a heap | 216 | 83 | 436 µs | 352 µs |
| 64 mixed shapes in a box | 384 | 200 | 796 µs | 662 µs |

So about MuJoCo's speed for a robot, 1.2× slower on big piles. Against MuJoCo solving
everything together, as gaitkeeper does, the gap is larger on the pile (MuJoCo takes
520 µs; splitting into islands costs it time there) and the same on the humanoids. Time
goes to the constraint solver (about 60%) and collision (15–30%). The CG and PGS solvers are
1.3–3× slower than MuJoCo's (Newton, the default, is the fast one here).

## Differences you may meet

- **Contacts across ties.** When two contact sets are exactly equally good (a cylinder
  standing flat), which one is chosen depends on the last bit of the state, in MuJoCo as
  here; trajectories then agree for a while and part.
- **Islands.** MuJoCo 4.1 solves each group of touching bodies (an island) separately,
  with every solver; gaitkeeper solves them together. Converged, the answer is the same,
  but the iterates differ, so long trajectories of separate groups part. With MuJoCo's
  `<flag island="disable"/>` they agree: on eight humanoids both build 369.5 rows a step
  and take 4.48 Newton iterations. (`scripts/mujoco_bench.py --no-island` compares that
  way, and counts MuJoCo's iterations over all islands.)
- **A massless body's inertial frame.** MuJoCo gives a body with no mass and no
  `<inertial>` an arbitrary one (its pose in its parent, applied a second time); here it
  is the body's own frame. No physics depends on it; only `Frame::Inertial` of such a
  body (frame sensors on `objtype="body"`, `object_velocity`) differs.
- **Rays and the ground.** `model.ground` is unbounded for rays and cameras; MuJoCo bounds
  a plane by its size.
- **Colour rendering** is the studio's renderer, not MuJoCo's OpenGL one: similar, not
  identical pictures.

## Not supported yet

What MJCF files can contain that gaitkeeper does not do. Unsupported elements and the
bigger features are listed in `Mjcf::warnings` when a file uses them. Many smaller
attributes are not: the parser skips them without a word (`user`, `group`, geom
`surfacevel` and `adhesion`, tendon `actuatorfrcrange`, and others), `multiccd` is
accepted with no effect, and a polynomial `stiffness="k k2 k3"` fails to load. The
appendix "MuJoCo's model in gaitkeeper" lists every attribute the parser does not read.
The big gaps:

- soft bodies: `flex`, `flexcomp`, `composite` cables and cloth, `skin`;
- plugins (and so MuJoCo's elasticity plugins);
- tendon armature, several wrapping geoms in a row, spools;
- `invdiscrete` inverse dynamics, per-island Newton and CG, `maxhullvert`;
- non-fixed camera modes (tracking cameras), `<replicate>`;
- the GPU backend runs penalty contact, not the constraint solver.

These are the big ones. The complete lists are in the appendices: every MuJoCo function
in "The MuJoCo API in gaitkeeper", every MJCF attribute and `mjModel` field in "MuJoCo's
model in gaitkeeper". The plan to port all of it is in chapter 13.

Next: [Coming soon: the roadmap](ch13-roadmap.md).
