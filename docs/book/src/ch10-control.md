# Control: inverse dynamics and derivatives

Learning a policy (chapters 7–9) is one way to control a robot. The other is to use the
model itself: ask it which torques a motion needs, or how the next state depends on this
one, and compute the controls. gaitkeeper answers both questions as MuJoCo does.

## Inverse dynamics: the torques a motion needs

`step` goes forward: forces in, accelerations out. `gaitkeeper::inverse` goes back:
given positions, velocities and the acceleration you *want* (`data.qacc`), it gives the
joint forces that produce it, `data.qfrc_inverse`. Contacts, limits and equalities are
included (soft constraints exert a force that follows from the acceleration).

The simplest use is gravity compensation: the torque that holds an arm still (zero
acceleration) wherever it is.

```rust
use gaitkeeper::prelude::*;

let mut model = gaitkeeper::models::pendulum_chain(1, 1e-3);
let motor = model.add_motor(0, 10.0, 10.0); // ctrl 1 → 10 N·m

let mut data = Data::new(&model);
data.qpos[0] = 0.8; // hold it out at 0.8 rad
data.qvel[0] = 0.0;
data.qacc[0] = 0.0; // and keep it there
gaitkeeper::inverse(&model, &mut data);
let torque = data.qfrc_inverse[0];
// m g (l/2) sin q: the rod's weight at its middle.
assert!((torque - 9.81 * 0.5 * 0.8f64.sin()).abs() < 1e-9);

data.ctrl[motor] = torque / 10.0; // the motor's gain
for _ in 0..1000 {
    step(&model, &mut data);
}
assert!((data.qpos[0] - 0.8).abs() < 1e-6); // held for a second, no feedback needed
```

Real uses: the feedforward torque of a planned motion (feedback then corrects only the
small errors), sizing motors (the peak torque a motion needs), and the contact forces a
recorded motion implies. It matches MuJoCo's `mj_inverse` to 1e-12.

## Jacobians: how joints move a point

A Jacobian answers "if the joints move at `qvel`, how fast does this point move?":
`v = J · qvel`, with `J` a `3 × nv` matrix. `physics::jacobian` has MuJoCo's whole set,
each matching MuJoCo's to rounding:

| Function | Of | MuJoCo |
|---|---|---|
| `jac_point` | any world point fixed to a body | `mj_jac` |
| `jac_body`, `jac_body_com`, `jac_geom`, `jac_site` | a body's frame or centre of mass, a geom, a site | `mj_jacBody`, `mj_jacBodyCom`, `mj_jacGeom`, `mj_jacSite` |
| `jac_subtree_com` | the centre of mass of a body and all below it (balance) | `mj_jacSubtreeCom` |
| `jac_point_axis` | a point, and an axis turning with the body | `mj_jacPointAxis` |
| `jac_dot` | the rate of change of `jac_point` (the `J̇ q̇` of operational-space control) | `mj_jacDot` |
| `angmom_mat` | the angular momentum of a subtree, as a matrix on `qvel` | `mj_angmomMat` |
| `mul_jac_vec`, `mul_jac_t_vec` | products with the constraint Jacobian | `mj_mulJacVec`, `mj_mulJacTVec` |

Each returns `(jacp, jacr)`, the translational and rotational parts, row-major. The
classic use is inverse kinematics: the joint angles that put a point where you want it.
Damped least squares moves the joints by `dq = Jᵀ (J Jᵀ + λ² I)⁻¹ e` towards the error `e`,
and a few iterations converge:

```rust
use gaitkeeper::prelude::*;
use gaitkeeper::physics::jacobian::jac_body_com;

let model = gaitkeeper::models::pendulum_chain(3, 1e-3);
let mut data = Data::new(&model);
let tip = model.nbody() - 1;

// A target the arm can reach: where the tip's centre of mass is at some pose.
data.qpos.copy_from_slice(&[0.4, -0.7, 0.9]);
forward(&model, &mut data);
let target = data.xipos[tip];

// From the straight pose, damped least squares.
data.qpos.fill(0.0);
let nv = model.nv();
for _ in 0..50 {
    forward(&model, &mut data);
    let p = data.xipos[tip];
    let e = [target[0] - p[0], target[1] - p[1], target[2] - p[2]];
    let (jacp, _) = jac_body_com(&model, &data, tip);
    let j = |r: usize, c: usize| jacp[r * nv + c];
    // A = J Jᵀ + λ² I, 3 × 3, solved by Cramer's rule.
    let mut a = [[0.0; 3]; 3];
    for r in 0..3 {
        for s in 0..3 {
            a[r][s] = (0..nv).map(|c| j(r, c) * j(s, c)).sum::<f64>();
        }
        a[r][r] += 1e-4;
    }
    let det = |m: [[f64; 3]; 3]| {
        m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
            - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
            + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
    };
    let y: Vec<f64> = (0..3)
        .map(|k| {
            let mut m = a;
            for r in 0..3 {
                m[r][k] = e[r];
            }
            det(m) / det(a)
        })
        .collect();
    for c in 0..nv {
        data.qpos[c] += (0..3).map(|r| j(r, c) * y[r]).sum::<f64>();
    }
}
forward(&model, &mut data);
let p = data.xipos[tip];
let err = (0..3).map(|k| (p[k] - target[k]).powi(2)).sum::<f64>().sqrt();
assert!(err < 1e-9, "{err}");
```

Three joints for a target in a plane leave a whole family of answers; this one is found,
not necessarily the pose that made the target (and joints may wrap by full turns). Real
IK adds a preference, such as staying near a rest pose, and joint limits. For an arm
with a site at its gripper, `jac_site` is the one to use.

## Pushing, measuring, weighing

`physics::support` has MuJoCo's smaller helpers, each matching MuJoCo's to rounding:

| Function | Does | MuJoCo |
|---|---|---|
| `full_mass_matrix`, `mul_mass` | the mass matrix `M` (`nv × nv`), or `M · v` without forming it | `mj_fullM`, `mj_mulM` |
| `apply_ft` | the joint forces of a force and torque at a point on a body | `mj_applyFT` |
| `object_velocity`, `object_acceleration` | a body's, its centre of mass's or a site's 6D velocity and acceleration, in world or its own axes | `mj_objectVelocity`, `mj_objectAcceleration` |
| `inside_site` | whether a point is inside a site's volume | `mj_insideSite` |
| `total_mass`, `set_total_mass` | the robot's mass, or scaling every body's mass and inertia to a new total | `mj_getTotalmass`, `mj_setTotalmass` |

A push for one step, and what a pushed body feels:

```rust
use gaitkeeper::prelude::*;
use gaitkeeper::physics::sensor::Frame;
use gaitkeeper::physics::support::{apply_ft, object_acceleration, set_total_mass, total_mass};

let mut model = gaitkeeper::models::pendulum_chain(2, 1e-3);
// Domain randomization: the same robot, 10% heavier.
let heavier = 1.1 * total_mass(&model);
set_total_mass(&mut model, heavier);
let mut data = Data::new(&model); // after changing masses
forward(&model, &mut data);

let tip = model.nbody() - 1;
let mut push = vec![0.0; model.nv()];
apply_ft(&model, &data, [5.0, 0.0, 0.0], [0.0; 3], data.xipos[tip], tip, &mut push);
data.qfrc_applied.copy_from_slice(&push);
step(&model, &mut data);
data.qfrc_applied.fill(0.0);

forward(&model, &mut data);
// [angular, linear] at the tip's centre of mass, in its own axes: an accelerometer there.
let a = object_acceleration(&model, &data, Frame::Inertial(tip), true);
# let _ = a;
```

## Derivatives of a step

`physics::derivative::transition_fd` linearizes one step around the current state
(MuJoCo's `mjd_transitionFD`):

```text
dx' = A dx + B du        dy = C dx + D du
```

with `x = [qpos, qvel, act]` (positions in their tangent space: a ball joint is 3 numbers,
not a 4-number quaternion), `u` the controls and `y` the sensors. That is what LQR,
iLQR and model-predictive control need. It works by finite differences, running the
perturbed steps in parallel, so it works with contacts and everything else `step` does.

## LQR: balancing a pendulum upside down

An LQR controller is `u = −K x`, with `K` from the linearized dynamics and two weights:
how much you care about errors (`Q`) and about effort (`R`). Here the pendulum starts 0.2
rad from upright (`q = π`), and LQR, built from `transition_fd`, swings it up and holds it.

```rust
use gaitkeeper::prelude::*;
use gaitkeeper::physics::derivative::transition_fd;

let mut model = gaitkeeper::models::pendulum_chain(1, 1e-3);
model.add_motor(0, 10.0, 10.0);
let up = std::f64::consts::PI;

// Linearize at the upright balance point: x = [q − π, q̇], u = ctrl.
let mut data = Data::new(&model);
data.qpos[0] = up;
let t = transition_fd(&model, &data, 1e-6, true);
let a = [[t.a(0, 0), t.a(0, 1)], [t.a(1, 0), t.a(1, 1)]];
let b = [t.b(0, 0), t.b(1, 0)];

// The discrete Riccati equation, iterated to its fixed point: P, then K.
let (q, r) = ([100.0, 1.0], 0.1); // weights on angle, speed; on control
let mut p = [[q[0], 0.0], [0.0, q[1]]];
let mut k = [0.0; 2];
for _ in 0..20_000 {
    let pb = [p[0][0] * b[0] + p[0][1] * b[1], p[1][0] * b[0] + p[1][1] * b[1]];
    let s = r + b[0] * pb[0] + b[1] * pb[1]; // R + Bᵀ P B
    let pa = |j: usize| (0..2).map(|i| pb[i] * a[i][j]).sum::<f64>(); // (Bᵀ P A)ⱼ
    k = [pa(0) / s, pa(1) / s];
    // P = Q + Aᵀ P (A − B K)
    let abk = |i: usize, j: usize| a[i][j] - b[i] * k[j];
    let mut next = [[0.0; 2]; 2];
    for i in 0..2 {
        for j in 0..2 {
            next[i][j] = (0..2)
                .flat_map(|m| (0..2).map(move |n| (m, n)))
                .map(|(m, n)| a[m][i] * p[m][n] * abk(n, j))
                .sum::<f64>()
                + if i == j { q[i] } else { 0.0 };
        }
    }
    p = next;
}

// Run it, starting 0.2 rad off.
data.qpos[0] = up + 0.2;
for _ in 0..3000 {
    let x = [data.qpos[0] - up, data.qvel[0]];
    data.ctrl[0] = (-(k[0] * x[0] + k[1] * x[1])).clamp(-1.0, 1.0);
    step(&model, &mut data);
}
assert!((data.qpos[0] - up).abs() < 1e-4, "{}", data.qpos[0]); // balanced upright
```

The same recipe holds a legged robot's posture or an arm's pose; for larger systems use a
linear algebra crate (`nalgebra`, `faer`) for the Riccati step. A step is not linear
across a contact switching on or off, so around contacts, prefer short horizons
re-linearized each step (MPC).

Some numbers: for the Go2 standing on the floor (18 velocities, 12 controls), one
centered `transition_fd` takes 0.7 ms on 12 cores and 3.4 ms on one, against MuJoCo's
3.7 ms; the result matches MuJoCo's to 1e-8.

Next: [How it works](ch11-how-it-works.md).
