//! Dynamics: solve `M qacc = applied + passive + contact - bias` and step time forward.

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

/// Velocity of contact point `c` caused by a unit velocity of DOF `d`: one column of `J`.
fn point_jacobian(cdof: &Spatial, c: Vec3) -> Vec3 {
    add(
        [cdof[3], cdof[4], cdof[5]],
        cross([cdof[0], cdof[1], cdof[2]], c),
    )
}

/// Fill `data.qld` with `M + dt·C`, where `C` holds every damper (joints and contacts).
///
/// Why: a damper `F = -c·v` integrated explicitly blows up once `c·dt/m > 2`, and contact
/// friction on a light foot easily gets there. Evaluating dampers at the *next* velocity
/// (implicit) turns `M qacc = f` into `(M + dt·C) qacc = f`, which is stable for any `c`.
/// A contact only couples the DOFs on its body's path to the root, which are already
/// non-zero in `M`, so the sparse factorization works unchanged.
pub fn implicit_mass_matrix(model: &Model, data: &mut Data) {
    let nv = model.nv();
    let dt = model.timestep;
    data.qld.copy_from_slice(&data.qm);
    for d in 0..nv {
        data.qld[d * nv + d] += dt * model.dof_damping[d];
    }
    // Servo damping, only while the motor isn't at its force limit (then it's a constant force).
    let a = &model.actuators;
    for i in 0..model.nu() {
        if data.actuator_force[i].abs() < a.force_limit[i] {
            let d = model.joints.dof_adr[a.joint[i]];
            data.qld[d * nv + d] += dt * a.kd[i];
        }
    }

    let Some(g) = model.ground else { return };
    for s in 0..model.spheres.body.len() {
        let [ct, cn] = data.sphere_damping[s];
        if ct == 0.0 && cn == 0.0 {
            continue;
        }
        let x = data.sphere_xpos[s];
        let c = [x[0], x[1], g.height];
        // C += Jᵀ diag(ct, ct, cn) J, only for DOF pairs on the path to the root.
        let mut i = model.body_last_dof(model.spheres.body[s]);
        while let Some(ii) = i {
            let ji = point_jacobian(&data.cdof[ii], c);
            let mut j = Some(ii);
            while let Some(jj) = j {
                let jj_vec = point_jacobian(&data.cdof[jj], c);
                let cij = ct * (ji[0] * jj_vec[0] + ji[1] * jj_vec[1]) + cn * ji[2] * jj_vec[2];
                data.qld[ii * nv + jj] += dt * cij;
                j = model.dof_parent[jj];
            }
            i = model.dof_parent[ii];
        }
    }
}

/// Factor `data.qld` in place as `Lᵀ D L`, following the tree's sparsity
/// (Featherstone, RBDA §6.5). `L` is unit lower-triangular (stored below the diagonal),
/// `D` is stored on the diagonal. Cost is O(nv · depth²) rather than O(nv³).
/// Only the lower triangle (DOF and its ancestors) is read.
pub fn factor_mass_matrix(model: &Model, data: &mut Data) {
    let nv = model.nv();
    let (h, parent) = (&mut data.qld, &model.dof_parent);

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

/// Joint damping: `qfrc_passive = -damping * qvel`.
pub fn passive_forces(model: &Model, data: &mut Data) {
    for d in 0..model.nv() {
        data.qfrc_passive[d] = -model.dof_damping[d] * data.qvel[d];
    }
}

/// Actuators: `qfrc_actuator` from `ctrl` (formula in `model::Actuators`). The `kd` part is a damper, so it also
/// goes into the implicit matrix (see `implicit_mass_matrix`) while the motor isn't saturated.
pub fn actuator_forces(model: &Model, data: &mut Data) {
    data.qfrc_actuator.fill(0.0);
    let a = &model.actuators;
    for i in 0..model.nu() {
        let jnt = a.joint[i];
        let (q, v) = (
            data.qpos[model.joints.qpos_adr[jnt]],
            data.qvel[model.joints.dof_adr[jnt]],
        );
        let torque = (a.gain[i] * data.ctrl[i] - a.kp[i] * q - a.kd[i] * v)
            .clamp(-a.force_limit[i], a.force_limit[i]);
        data.actuator_force[i] = torque;
        data.qfrc_actuator[model.joints.dof_adr[jnt]] += torque;
    }
}

/// Ground contact: fill `sphere_xpos`, `sphere_force` and `qfrc_contact`.
/// Requires `fwd_position` and `fwd_velocity`.
pub fn contact_forces(model: &Model, data: &mut Data) {
    data.qfrc_contact.fill(0.0);
    let sp = &model.spheres;
    for s in 0..sp.body.len() {
        let body = sp.body[s];
        let center = add(data.xpos[body], quat_rotate(data.xquat[body], sp.pos[s]));
        data.sphere_xpos[s] = center;
        data.sphere_force[s] = [0.0; 3];
        data.sphere_damping[s] = [0.0; 2];

        let Some(g) = model.ground else { continue };
        let depth = g.height - (center[2] - sp.radius[s]);
        if depth <= 0.0 {
            continue; // not touching
        }

        // Contact point: where the sphere meets the ground. Its velocity: v0 + ω × c.
        let c = [center[0], center[1], g.height];
        let v = &data.cvel[body];
        let vel = add([v[3], v[4], v[5]], cross([v[0], v[1], v[2]], c));

        // Normal: spring + damper, but the ground can only push.
        let normal = (g.stiffness * depth - g.damping * vel[2]).max(0.0);
        // Friction: opposes sliding, magnitude → μ·normal once sliding faster than slip_velocity.
        let slip = (vel[0] * vel[0] + vel[1] * vel[1] + g.slip_velocity * g.slip_velocity).sqrt();
        let force = [
            -g.friction * normal * vel[0] / slip,
            -g.friction * normal * vel[1] / slip,
            normal,
        ];
        data.sphere_force[s] = force;
        // Damping coefficients for the implicit solve: force / velocity of each part.
        data.sphere_damping[s] = [
            g.friction * normal / slip,
            if normal > 0.0 { g.damping } else { 0.0 },
        ];

        // A force F at point c is the spatial force [c × F; F]. Each DOF that moves
        // the body feels its projection onto that DOF's axis.
        let n = cross(c, force);
        let f = [n[0], n[1], n[2], force[0], force[1], force[2]];
        let mut d = model.body_last_dof(body);
        while let Some(dd) = d {
            data.qfrc_contact[dd] += sp_dot(&data.cdof[dd], &f);
            d = model.dof_parent[dd];
        }
    }
}

/// Compute everything for the current state, ending with `qacc`.
pub fn forward(model: &Model, data: &mut Data) {
    fwd_position(model, data);
    fwd_velocity(model, data);
    mass_matrix(model, data);
    bias_forces(model, data);
    passive_forces(model, data);
    actuator_forces(model, data);
    contact_forces(model, data);

    for d in 0..model.nv() {
        data.qacc[d] = data.qfrc_applied[d]
            + data.qfrc_passive[d]
            + data.qfrc_actuator[d]
            + data.qfrc_contact[d]
            - data.qfrc_bias[d];
    }
    implicit_mass_matrix(model, data);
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
        // No damping, servos or ground here: those change the matrix to M + dt·C (tested separately).
        let mut model = crate::models::quadruped(0.001);
        model.ground = None;
        model.dof_damping.fill(0.0);
        model.actuators = Default::default();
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
            let rhs = data.qfrc_applied[i] + data.qfrc_passive[i] + data.qfrc_contact[i]
                - data.qfrc_bias[i];
            assert!((lhs - rhs).abs() < 1e-9, "row {i}: {lhs} != {rhs}");
        }
    }

    /// A solid 1 kg ball of radius 0.1 on a free joint, above a ground plane.
    fn ball(friction: f64) -> Model {
        let mut model = Model::new(1e-4);
        let (m, r) = (1.0, 0.1);
        let i = 0.4 * m * r * r; // solid sphere: 2/5 m r²
        let ball = model.add_body(
            "ball",
            WORLD,
            BodyDesc {
                mass: m,
                inertia: [i; 3],
                ..Default::default()
            },
        );
        model.add_joint(ball, JointKind::Free, [0.0, 0.0, 1.0]);
        model.add_sphere(ball, [0.0; 3], r);
        model.ground = Some(crate::GroundContact {
            friction,
            ..Default::default()
        });
        model
    }

    #[test]
    fn dropped_ball_comes_to_rest_on_the_ground() {
        let model = ball(1.0);
        let mut data = Data::new(&model);
        data.qpos[2] = 0.5;
        for _ in 0..30_000 {
            step(&model, &mut data);
        }
        // Resting where the spring holds the weight: depth = m g / k.
        let k = model.ground.unwrap().stiffness;
        let expected = 0.1 - 9.81 / k;
        assert!(
            (data.qpos[2] - expected).abs() < 1e-5,
            "z = {}, expected {expected}",
            data.qpos[2]
        );
        assert!(
            data.qvel.iter().all(|v| v.abs() < 1e-3),
            "still moving: {:?}",
            data.qvel
        );
    }

    #[test]
    fn sliding_ball_starts_rolling_at_five_sevenths_speed() {
        // Friction turns sliding into rolling; momentum about the contact point is conserved,
        // so a solid sphere ends up rolling at 5/7 of its starting speed.
        let model = ball(0.5);
        let mut data = Data::new(&model);
        data.qpos[2] = 0.1 - 9.81 / model.ground.unwrap().stiffness;
        data.qvel[0] = 2.0;
        for _ in 0..20_000 {
            step(&model, &mut data);
        }
        let expected = 2.0 * 5.0 / 7.0;
        assert!(
            (data.qvel[0] - expected).abs() < 0.02,
            "vx = {}, expected {expected}",
            data.qvel[0]
        );
        // Rolling without slipping: v = ω r (ω about +y for motion along +x, in local frame).
        let spin = data.qvel[3..6].iter().map(|w| w * w).sum::<f64>().sqrt();
        assert!(
            (spin * 0.1 - data.qvel[0]).abs() < 0.02,
            "not rolling: ω r = {}",
            spin * 0.1
        );
    }

    #[test]
    fn frictionless_ball_keeps_sliding() {
        let model = ball(0.0);
        let mut data = Data::new(&model);
        data.qpos[2] = 0.1 - 9.81 / model.ground.unwrap().stiffness;
        data.qvel[0] = 2.0;
        for _ in 0..20_000 {
            step(&model, &mut data);
        }
        assert!((data.qvel[0] - 2.0).abs() < 1e-6);
    }

    #[test]
    fn quadruped_stands_on_its_servos() {
        // Drop the quadruped; its servos start out holding the standing pose (ctrl = qpos0).
        let model = crate::models::quadruped(2e-4);
        let mut data = Data::new(&model);
        assert_eq!(data.ctrl, crate::models::QUADRUPED_STAND);
        for _ in 0..10_000 {
            step(&model, &mut data);
        }
        // After 2 s: resting on its feet, level, not moving.
        let height = data.qpos[2];
        let tilt = data.qpos[4].hypot(data.qpos[5]); // quaternion x, y parts
        assert!((0.28..0.36).contains(&height), "torso height {height}");
        assert!(tilt < 0.05, "torso tilted: {tilt}");
        assert!(
            data.qvel.iter().all(|v| v.abs() < 0.05),
            "still moving: {:?}",
            data.qvel
        );
        assert!(
            data.sphere_force.iter().all(|f| f[2] > 10.0),
            "a foot is not carrying weight"
        );
        // Standing still, the feet carry exactly the robot's weight.
        let weight: f64 = model.bodies.mass.iter().sum::<f64>() * 9.81;
        let support: f64 = data.sphere_force.iter().map(|f| f[2]).sum();
        assert!(
            (support - weight).abs() < 0.01 * weight,
            "feet carry {support} N, weight {weight} N"
        );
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
