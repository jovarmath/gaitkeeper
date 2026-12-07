//! Derivatives of a simulation step, by finite differences (MuJoCo's `mjd_transitionFD`).
//!
//! A step maps the state `x = [qpos, qvel, act]` and controls `u` to the next state, and the
//! sensors read `y` on the way. `transition_fd` linearizes that map around the current state:
//!
//! ```text
//! dx' = A dx + B du        dy = C dx + D du
//! ```
//!
//! Positions are perturbed and compared in their tangent space (a quaternion's 3 rotation
//! velocities, not its 4 numbers), so `x` has `2 nv + na` entries. That is what planners,
//! model-predictive control (iLQR, MPPI with gradients) and LQR controllers need.
//!
//! ```
//! use gaitkeeper::{Data, models, physics::derivative::transition_fd};
//! let model = models::pendulum_chain(1, 1e-3);
//! let mut data = Data::new(&model);
//! data.qpos[0] = 0.3;
//! let t = transition_fd(&model, &data, 1e-6, true);
//! // One hinge: x = [angle, angular velocity]. The angle carries on (∂angle'/∂angle ≈ 1)...
//! assert!((t.a(0, 0) - 1.0).abs() < 1e-3);
//! // ...and gravity pulls the velocity back towards hanging down.
//! assert!(t.a(1, 0) < 0.0);
//! ```

use crate::math::*;
use crate::physics::data::Data;
use crate::physics::dynamics::{integrate_pos, step};
use crate::physics::model::{JointKind, Model};

/// The linearized step (row-major matrices): `a` is `n × n`, `b` `n × nu`, `c` `ns × n`
/// and `d` `ns × nu`, with `n = 2 nv + na` and `ns` sensor readings.
#[derive(Debug, Clone, PartialEq)]
pub struct Transition {
    pub n: usize,
    pub nu: usize,
    pub ns: usize,
    pub a: Vec<f64>,
    pub b: Vec<f64>,
    pub c: Vec<f64>,
    pub d: Vec<f64>,
}

impl Transition {
    /// `∂x'_i / ∂x_j`.
    pub fn a(&self, i: usize, j: usize) -> f64 {
        self.a[i * self.n + j]
    }
    /// `∂x'_i / ∂u_j`.
    pub fn b(&self, i: usize, j: usize) -> f64 {
        self.b[i * self.nu + j]
    }
    /// `∂y_i / ∂x_j`.
    pub fn c(&self, i: usize, j: usize) -> f64 {
        self.c[i * self.n + j]
    }
    /// `∂y_i / ∂u_j`.
    pub fn d(&self, i: usize, j: usize) -> f64 {
        self.d[i * self.nu + j]
    }
}

/// The derivatives of one `step` from `data`'s state, by finite differences with step `eps`
/// (forward differences, or centered with `centered`: twice the steps, more accurate). `data`
/// is not changed. Every perturbed step starts from exactly `data` (warm start included), so
/// the constraint solver should converge tightly (`tolerance` near 0) for clean derivatives.
///
/// A control at its `ctrlrange` limit is differenced on the side that stays inside, as
/// MuJoCo does; a control that cannot move inside either way gets zero columns.
pub fn transition_fd(model: &Model, data: &Data, eps: f64, centered: bool) -> Transition {
    let (nv, na, nu) = (model.nv(), data.act.len(), model.nu());
    let n = 2 * nv + na;
    let ns = data.sensordata.len();
    let run = |d: &Data| {
        let mut d = d.clone();
        step(model, &mut d);
        // The sensors are read in the step's forward pass, at the starting state.
        (d.qpos, d.qvel, d.act, d.sensordata)
    };
    let nominal = run(data);
    let mut t = Transition {
        n,
        nu,
        ns,
        a: vec![0.0; n * n],
        b: vec![0.0; n * nu],
        c: vec![0.0; ns * n],
        d: vec![0.0; ns * nu],
    };
    // One column: the next state's and sensors' change per unit of the perturbation.
    let mut column = |plus: Option<Outcome>, minus: Option<Outcome>, col: usize, ctrl: bool| {
        let (lo, hi, h) = match (&plus, &minus) {
            (Some(p), Some(m)) => (m, p, 2.0 * eps),
            (Some(p), None) => (&nominal, p, eps),
            (None, Some(m)) => (m, &nominal, eps),
            (None, None) => return,
        };
        let mut dx = vec![0.0; n];
        differentiate_pos(model, &mut dx[..nv], &lo.0, &hi.0, h);
        for k in 0..nv {
            dx[nv + k] = (hi.1[k] - lo.1[k]) / h;
        }
        for k in 0..na {
            dx[2 * nv + k] = (hi.2[k] - lo.2[k]) / h;
        }
        let (m, cols, sm) = if ctrl {
            (&mut t.b, nu, &mut t.d)
        } else {
            (&mut t.a, n, &mut t.c)
        };
        for (i, v) in dx.iter().enumerate() {
            m[i * cols + col] = *v;
        }
        for i in 0..ns {
            sm[i * cols + col] = (hi.3[i] - lo.3[i]) / h;
        }
    };

    // The perturbed steps, each from `data` on its own: in parallel. A job is a column
    // (a control, or a state entry: position in the tangent space, velocity, activation)
    // and which sides to nudge.
    let mut jobs: Vec<(bool, usize, bool, bool)> = Vec::with_capacity(nu + n);
    for i in 0..nu {
        // Kept inside a limited ctrlrange, where the control would be clamped.
        let u = data.ctrl[i];
        let range = model.actuators.ctrlrange[i];
        let inside = |a: f64, b: f64| range.is_none_or(|[lo, hi]| a >= lo && b <= hi);
        let fwd = inside(u, u + eps);
        let back = (centered || !fwd) && inside(u - eps, u);
        jobs.push((true, i, fwd, back));
    }
    jobs.extend((0..n).map(|j| (false, j, true, centered)));
    let nudged = |ctrl: bool, j: usize, s: f64| {
        let mut d = data.clone();
        if ctrl {
            d.ctrl[j] += s;
        } else if j < nv {
            let mut dq = vec![0.0; nv];
            dq[j] = s;
            integrate_pos(model, &mut d.qpos, &dq, 1.0);
        } else if j < 2 * nv {
            d.qvel[j - nv] += s;
        } else {
            d.act[j - 2 * nv] += s;
        }
        run(&d)
    };
    use rayon::prelude::*;
    let outcomes: Vec<(Option<Outcome>, Option<Outcome>)> = jobs
        .par_iter()
        .map(|&(ctrl, j, fwd, back)| {
            (
                fwd.then(|| nudged(ctrl, j, eps)),
                back.then(|| nudged(ctrl, j, -eps)),
            )
        })
        .collect();
    for ((ctrl, j, _, _), (plus, minus)) in jobs.into_iter().zip(outcomes) {
        column(plus, minus, j, ctrl);
    }
    t
}

/// **Coming soon** (feature `planned`): derivatives of inverse dynamics by finite
/// differences (MuJoCo's `mjd_inverseFD`): `∂qfrc_inverse / ∂(qpos, qvel, qacc)`, and of
/// the sensors, row-major blocks `[DfDq, DfDv, DfDa, DsDq, DsDv, DsDa, DmDq]` (the last:
/// the mass matrix's derivative times `qacc`, optional).
#[cfg(feature = "planned")]
pub fn inverse_fd(model: &Model, data: &Data, eps: f64, flg_actuation: bool) -> Vec<Vec<f64>> {
    let _ = (model, data, eps, flg_actuation);
    crate::planned::not_yet("inverse_fd")
}

/// **Coming soon** (feature `planned`): analytic derivatives of a step, where MuJoCo has
/// them and beyond (`mjd_smooth_vel` and the rest of `engine_derivative`): exact,
/// cheaper than finite differences, and ready for gradient-based optimization.
#[cfg(feature = "planned")]
pub fn transition_analytic(model: &Model, data: &Data) -> Transition {
    let _ = (model, data);
    crate::planned::not_yet("transition_analytic")
}

/// **Coming soon** (feature `planned`): Jacobians of `quat_sub` with respect to each
/// quaternion (`mjd_subQuat`): two `3 × 3` matrices.
#[cfg(feature = "planned")]
pub fn sub_quat_derivative(qa: [f64; 4], qb: [f64; 4]) -> [[f64; 9]; 2] {
    let _ = (qa, qb);
    crate::planned::not_yet("sub_quat_derivative")
}

/// **Coming soon** (feature `planned`): Jacobians of integrating a quaternion by
/// angular velocity `vel` times `scale` (`mjd_quatIntegrate`): with respect to the
/// quaternion and the velocity, `3 × 3` each.
#[cfg(feature = "planned")]
pub fn quat_integrate_derivative(vel: [f64; 3], scale: f64) -> [[f64; 9]; 2] {
    let _ = (vel, scale);
    crate::planned::not_yet("quat_integrate_derivative")
}

type Outcome = (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>);

/// The velocity that takes `q1` to `q2` in time `dt` (MuJoCo's `mj_differentiatePos`):
/// differences of joint positions, rotation vectors for ball and free joints.
pub fn differentiate_pos(model: &Model, v: &mut [f64], q1: &[f64], q2: &[f64], dt: f64) {
    let j = &model.joints;
    let quat_vel = |a: &[f64], b: &[f64]| -> Vec3 {
        // The rotation from a to b, in a's frame: a⁻¹ b as a rotation vector.
        let qa = quat_normalize([a[0], a[1], a[2], a[3]]);
        let qb = quat_normalize([b[0], b[1], b[2], b[3]]);
        let d = quat_mul([qa[0], -qa[1], -qa[2], -qa[3]], qb);
        let axis = [d[1], d[2], d[3]];
        let s = dot(axis, axis).sqrt();
        if s == 0.0 {
            return [0.0; 3];
        }
        let mut angle = 2.0 * s.atan2(d[0]);
        if angle > std::f64::consts::PI {
            angle -= 2.0 * std::f64::consts::PI;
        }
        scale(axis, angle / s / dt)
    };
    for jnt in 0..model.njoints() {
        let (qa, da) = (j.qpos_adr[jnt], j.dof_adr[jnt]);
        match j.kind[jnt] {
            JointKind::Hinge | JointKind::Slide => v[da] = (q2[qa] - q1[qa]) / dt,
            JointKind::Ball => {
                v[da..da + 3].copy_from_slice(&quat_vel(&q1[qa..qa + 4], &q2[qa..qa + 4]))
            }
            JointKind::Free => {
                for k in 0..3 {
                    v[da + k] = (q2[qa + k] - q1[qa + k]) / dt;
                }
                let w = quat_vel(&q1[qa + 3..qa + 7], &q2[qa + 3..qa + 7]);
                v[da + 3..da + 6].copy_from_slice(&w);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn differentiate_undoes_integrate() {
        let model = crate::models::quadruped(1e-3);
        let q1 = model.qpos0.clone();
        let v: Vec<f64> = (0..model.nv())
            .map(|k| 0.1 * (k as f64 + 1.0).sin())
            .collect();
        let mut q2 = q1.clone();
        integrate_pos(&model, &mut q2, &v, 0.5);
        let mut back = vec![0.0; model.nv()];
        differentiate_pos(&model, &mut back, &q1, &q2, 0.5);
        for (a, b) in back.iter().zip(&v) {
            assert!((a - b).abs() < 1e-12, "{a} vs {b}");
        }
    }

    #[test]
    fn a_free_fall_is_linear() {
        for integrator in [crate::Integrator::Euler, crate::Integrator::RK4] {
            free_fall(integrator);
        }
    }

    fn free_fall(integrator: crate::Integrator) {
        // A ball in the air: x' = x + h v', v' = v + h g. A and B exactly.
        let mut model = crate::Model::new(0.01);
        let b = model.add_body(
            "ball",
            crate::WORLD,
            crate::BodyDesc {
                mass: 1.0,
                inertia: [0.1; 3],
                ..Default::default()
            },
        );
        model.add_joint(b, JointKind::Free, [0.0, 0.0, 1.0]);
        model.qpos0[2] = 5.0;
        model.integrator = integrator;
        let data = Data::new(&model);
        let t = transition_fd(&model, &data, 1e-6, true);
        assert_eq!((t.n, t.nu, t.ns), (12, 0, 0));
        for i in 0..12 {
            for j in 0..12 {
                let want = if i == j {
                    1.0
                } else if j == i + 6 {
                    0.01 // position from velocity: h (Euler and RK4 alike)
                } else {
                    0.0
                };
                assert!(
                    (t.a(i, j) - want).abs() < 1e-7,
                    "A[{i}][{j}] = {}",
                    t.a(i, j)
                );
            }
        }
    }
}
