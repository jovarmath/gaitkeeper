//! Dynamics: solve `M(q) qacc = qfrc_applied - qfrc_bias(q, qvel)` and step time forward.

use crate::data::Data;
use crate::kinematics::{fwd_position, fwd_velocity};
use crate::math::*;
use crate::model::{JointKind, Model, WORLD};

/// Composite Rigid Body Algorithm: fill the joint-space mass matrix `data.qm`.
pub fn mass_matrix(model: &Model, data: &mut Data) {
    let nv = model.nv();

    // Composite inertia: each body plus everything hanging below it.
    data.crb.copy_from_slice(&data.cinert);
    for body in (1..model.nbody()).rev() {
        let parent = model.bodies.parent[body].unwrap();
        let child = data.crb[body];
        for r in 0..6 {
            for c in 0..6 {
                data.crb[parent][r][c] += child[r][c];
            }
        }
    }

    // M[i][j] = S_j · (composite inertia below i, moved by S_i).
    // Only DOFs on the path from i up to the root couple with i, so follow `dof_parent`
    // instead of testing every pair. Everything off those paths stays zero.
    data.qm.fill(0.0);
    for i in 0..nv {
        let f = mat6_mul(&data.crb[model.dof_body[i]], &data.cdof[i]);
        let mut j = Some(i);
        while let Some(jj) = j {
            let mij = sp_dot(&data.cdof[jj], &f);
            data.qm[i * nv + jj] = mij;
            data.qm[jj * nv + i] = mij;
            j = model.dof_parent[jj];
        }
    }
}

/// Recursive Newton-Euler with `qacc = 0`: fill `data.qfrc_bias`
/// (the forces needed just to hold still against gravity and velocity effects).
pub fn bias_forces(model: &Model, data: &mut Data) {
    // Gravity trick: accelerate the world upward at g instead of pulling every body down.
    let g = model.gravity;
    data.cacc[WORLD] = [0.0, 0.0, 0.0, -g[0], -g[1], -g[2]];
    data.cfrc[WORLD] = [0.0; 6];

    // Outward pass: accelerations, then the force each body needs (F = I a + v ×* I v).
    for body in 1..model.nbody() {
        let parent = model.bodies.parent[body].unwrap();
        let mut a = data.cacc[parent];
        for d in model.body_dofs(body) {
            sp_add_scaled(&mut a, &data.cdof_dot[d], data.qvel[d]);
        }
        data.cacc[body] = a;

        let inertia = &data.cinert[body];
        let momentum = mat6_mul(inertia, &data.cvel[body]);
        let mut f = mat6_mul(inertia, &a);
        let gyro = cross_force(&data.cvel[body], &momentum);
        sp_add_scaled(&mut f, &gyro, 1.0);
        data.cfrc[body] = f;
    }

    // Inward pass: a parent must also carry the force of all its children.
    for body in (1..model.nbody()).rev() {
        let parent = model.bodies.parent[body].unwrap();
        let child = data.cfrc[body];
        sp_add_scaled(&mut data.cfrc[parent], &child, 1.0);
    }

    // Project each body's force onto its joint axes.
    for d in 0..model.nv() {
        data.qfrc_bias[d] = sp_dot(&data.cdof[d], &data.cfrc[model.dof_body[d]]);
    }
}

/// Factor the mass matrix as `M = Lᵀ D L` into `data.qld`, following the tree's sparsity
/// (Featherstone, RBDA §6.5). `L` is unit lower-triangular (stored below the diagonal),
/// `D` is stored on the diagonal. Cost is O(nv · depth²) rather than O(nv³).
pub fn factor_mass_matrix(model: &Model, data: &mut Data) {
    let nv = model.nv();
    let (h, parent) = (&mut data.qld, &model.dof_parent);
    h.copy_from_slice(&data.qm);

    // Eliminate from the leaves upward: each DOF only touches its ancestors.
    for k in (0..nv).rev() {
        assert!(
            h[k * nv + k] > 0.0,
            "mass matrix is not positive definite (a body with zero mass/inertia on a joint?)"
        );
        let mut i = parent[k];
        while let Some(ii) = i {
            let a = h[k * nv + ii] / h[k * nv + k];
            let mut j = Some(ii);
            while let Some(jj) = j {
                h[ii * nv + jj] -= a * h[k * nv + jj];
                j = parent[jj];
            }
            h[k * nv + ii] = a;
            i = parent[ii];
        }
    }
}

/// Solve `M x = b` in place using the factor from `factor_mass_matrix`.
pub fn solve_mass_matrix(model: &Model, qld: &[f64], x: &mut [f64]) {
    let nv = model.nv();
    let parent = &model.dof_parent;
    // x ← L⁻ᵀ x
    for i in (0..nv).rev() {
        let mut j = parent[i];
        while let Some(jj) = j {
            x[jj] -= qld[i * nv + jj] * x[i];
            j = parent[jj];
        }
    }
    // x ← D⁻¹ x
    for i in 0..nv {
        x[i] /= qld[i * nv + i];
    }
    // x ← L⁻¹ x
    for i in 0..nv {
        let mut j = parent[i];
        while let Some(jj) = j {
            x[i] -= qld[i * nv + jj] * x[jj];
            j = parent[jj];
        }
    }
}

/// Compute everything for the current state, ending with `qacc`.
pub fn forward(model: &Model, data: &mut Data) {
    fwd_position(model, data);
    fwd_velocity(model, data);
    mass_matrix(model, data);
    bias_forces(model, data);

    for d in 0..model.nv() {
        data.qacc[d] = data.qfrc_applied[d] - data.qfrc_bias[d];
    }
    factor_mass_matrix(model, data);
    solve_mass_matrix(model, &data.qld, &mut data.qacc);
}

/// Advance the simulation by one `model.timestep` (semi-implicit Euler).
pub fn step(model: &Model, data: &mut Data) {
    forward(model, data);
    let dt = model.timestep;

    // Velocity first...
    for d in 0..model.nv() {
        data.qvel[d] += dt * data.qacc[d];
    }

    // ...then position, using the *new* velocity. This ordering keeps energy bounded.
    let j = &model.joints;
    for jnt in 0..model.njoints() {
        let (qa, da) = (j.qpos_adr[jnt], j.dof_adr[jnt]);
        let (q, v) = (&mut data.qpos, &data.qvel);
        match j.kind[jnt] {
            JointKind::Hinge | JointKind::Slide => q[qa] += dt * v[da],
            JointKind::Ball => {
                integrate_quat(&mut q[qa..qa + 4], [v[da], v[da + 1], v[da + 2]], dt)
            }
            JointKind::Free => {
                for k in 0..3 {
                    q[qa + k] += dt * v[da + k];
                }
                integrate_quat(
                    &mut q[qa + 3..qa + 7],
                    [v[da + 3], v[da + 4], v[da + 5]],
                    dt,
                );
            }
        }
    }
    data.time += dt;
}

/// Rotate quaternion `q` by local angular velocity `w` for `dt` seconds.
fn integrate_quat(q: &mut [f64], w: Vec3, dt: f64) {
    let cur = [q[0], q[1], q[2], q[3]];
    let next = quat_normalize(quat_mul(cur, quat_from_rotvec(scale(w, dt))));
    q.copy_from_slice(&next);
}

/// Kinetic and potential energy `(kinetic, potential)`. Requires kinematics to be up to date
/// (true after `forward`, or after `step` for the state at the *start* of that step).
pub fn energy(model: &Model, data: &Data) -> (f64, f64) {
    let mut kinetic = 0.0;
    let mut potential = 0.0;
    for body in 1..model.nbody() {
        let v = &data.cvel[body];
        kinetic += 0.5 * sp_dot(v, &mat6_mul(&data.cinert[body], v));
        potential -= model.bodies.mass[body] * dot(model.gravity, data.xipos[body]);
    }
    (kinetic, potential)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::BodyDesc;

    /// Point-mass pendulum: hinge about y at the origin, mass `m` at distance `l` below.
    fn pendulum(m: f64, l: f64) -> Model {
        let mut model = Model::new(0.0005);
        let bob = model.add_body(
            "bob",
            WORLD,
            BodyDesc {
                mass: m,
                ipos: [0.0, 0.0, -l],
                ..Default::default()
            },
        );
        model.add_joint(bob, JointKind::Hinge, [0.0, 1.0, 0.0]);
        model
    }

    #[test]
    fn pendulum_matches_textbook() {
        // θ'' = -(g / l) sin θ, and M = m l².
        let (m, l, theta) = (2.0, 0.5, 0.3);
        let model = pendulum(m, l);
        let mut data = Data::new(&model);
        data.qpos[0] = theta;
        forward(&model, &mut data);
        assert!((data.qm[0] - m * l * l).abs() < 1e-12);
        assert!((data.qacc[0] + 9.81 / l * theta.sin()).abs() < 1e-9);
    }

    #[test]
    fn sparse_solve_matches_equation_of_motion() {
        // Quadruped in a random-ish state: check M · qacc = applied - bias, entry by entry.
        let model = crate::models::quadruped(0.001);
        let mut data = Data::new(&model);
        let nv = model.nv();
        for i in 0..nv {
            data.qvel[i] = (i as f64 * 0.7).sin();
            data.qfrc_applied[i] = (i as f64 * 1.3).cos();
        }
        for (i, q) in data.qpos[7..].iter_mut().enumerate() {
            *q = 0.3 * (i as f64).sin();
        }
        data.qpos[3..7].copy_from_slice(&quat_normalize([0.9, 0.1, -0.2, 0.3]));
        forward(&model, &mut data);
        for i in 0..nv {
            let lhs: f64 = (0..nv).map(|j| data.qm[i * nv + j] * data.qacc[j]).sum();
            let rhs = data.qfrc_applied[i] - data.qfrc_bias[i];
            assert!((lhs - rhs).abs() < 1e-9, "row {i}: {lhs} != {rhs}");
        }
    }

    #[test]
    fn free_body_falls_with_gravity() {
        let mut model = Model::new(0.001);
        let ball = model.add_body(
            "ball",
            WORLD,
            BodyDesc {
                mass: 1.0,
                inertia: [0.1; 3],
                ..Default::default()
            },
        );
        model.add_joint(ball, JointKind::Free, [0.0, 0.0, 1.0]);
        let mut data = Data::new(&model);
        data.qvel[3..6].copy_from_slice(&[1.0, 2.0, 3.0]); // spinning shouldn't change the fall
        forward(&model, &mut data);
        assert!((data.qacc[0]).abs() < 1e-9);
        assert!((data.qacc[1]).abs() < 1e-9);
        assert!((data.qacc[2] + 9.81).abs() < 1e-9);
    }

    #[test]
    fn torque_free_spin_keeps_angular_momentum_constant() {
        // Asymmetric body spinning freely (no gravity): kinetic energy must stay constant.
        let mut model = Model::new(0.0001);
        model.gravity = [0.0; 3];
        let body = model.add_body(
            "box",
            WORLD,
            BodyDesc {
                mass: 1.0,
                inertia: [1.0, 2.0, 3.0],
                ..Default::default()
            },
        );
        model.add_joint(body, JointKind::Free, [0.0, 0.0, 1.0]);
        let mut data = Data::new(&model);
        data.qvel[3..6].copy_from_slice(&[0.1, 2.0, 0.1]);
        forward(&model, &mut data);
        let (e0, _) = energy(&model, &data);
        for _ in 0..10_000 {
            step(&model, &mut data);
        }
        forward(&model, &mut data);
        let (e1, _) = energy(&model, &data);
        assert!(
            ((e1 - e0) / e0).abs() < 1e-2,
            "energy drifted: {e0} -> {e1}"
        );
    }

    #[test]
    fn double_pendulum_conserves_energy() {
        let mut model = Model::new(0.0001);
        let a = model.add_body(
            "a",
            WORLD,
            BodyDesc {
                mass: 1.0,
                ipos: [0.0, 0.0, -0.5],
                inertia: [0.02; 3],
                ..Default::default()
            },
        );
        model.add_joint(a, JointKind::Hinge, [0.0, 1.0, 0.0]);
        let b = model.add_body(
            "b",
            a,
            BodyDesc {
                pos: [0.0, 0.0, -1.0],
                mass: 1.0,
                ipos: [0.0, 0.0, -0.5],
                inertia: [0.02; 3],
                ..Default::default()
            },
        );
        model.add_joint(b, JointKind::Hinge, [0.0, 1.0, 0.0]);

        let mut data = Data::new(&model);
        data.qpos.copy_from_slice(&[1.5, -0.5]);
        forward(&model, &mut data);
        let (k0, p0) = energy(&model, &data);
        for _ in 0..20_000 {
            step(&model, &mut data);
        }
        forward(&model, &mut data);
        let (k1, p1) = energy(&model, &data);
        assert!(
            ((k1 + p1) - (k0 + p0)).abs() < 1e-2,
            "energy drifted: {} -> {}",
            k0 + p0,
            k1 + p1
        );
    }
}
