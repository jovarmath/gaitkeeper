//! Dynamics: solve `M qacc = applied + passive + contact - bias` and step time forward.

use crate::data::{ContactForce, Data};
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
        data.qm[i * nv + i] += model.dof_armature[i];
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
        // (Tendon servos' damping stays explicit: it couples the joints along the tendon.)
        if a.tendon[i].is_none() && data.actuator_force[i].abs() < a.force_limit[i] {
            let d = model.joints.dof_adr[a.joint[i]];
            data.qld[d * nv + d] += dt * a.kd[i];
        }
    }

    for d in 0..nv {
        data.qld[d * nv + d] += dt * data.limit_damping[d];
    }

    // Contacts: C += Jᵀ D J with D = ct (I − n nᵀ) + cn n nᵀ (damping across / along the
    // normal), for the DOFs moving the sphere's body, and separately for those moving the
    // touched body. (Cross terms between the two are left out: they would couple separate
    // branches of the tree and break the sparse solve. What is kept still damps each side.)
    for k in 0..data.contacts.len() {
        let cf = data.contacts[k];
        let (c, n) = (cf.contact.pos, cf.contact.normal);
        let [ct, cn] = cf.damping;
        if ct == 0.0 && cn == 0.0 {
            continue;
        }
        let bodies = cf.contact.body;
        for body in bodies {
            let mut i = model.body_last_dof(body);
            while let Some(ii) = i {
                let ji = point_jacobian(&data.cdof[ii], c);
                let jin = dot(ji, n);
                let mut j = Some(ii);
                while let Some(jj) = j {
                    let jj_vec = point_jacobian(&data.cdof[jj], c);
                    let cij = ct * dot(ji, jj_vec) + (cn - ct) * jin * dot(jj_vec, n);
                    data.qld[ii * nv + jj] += dt * cij;
                    j = model.dof_parent[jj];
                }
                i = model.dof_parent[ii];
            }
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

/// Joint damping (`-damping · qvel`), plus joint limits. Requires `mass_matrix`.
///
/// A joint past its `range` gets a critically damped spring pushing it back. Its stiffness
/// is scaled by the joint's own inertia `M_jj`, so every joint, light or heavy, comes back
/// within about `limit_timeconst` seconds, and the same setting is stable for any robot.
pub fn passive_forces(model: &Model, data: &mut Data) {
    let nv = model.nv();
    for d in 0..nv {
        data.qfrc_passive[d] = -model.dof_damping[d] * data.qvel[d];
        data.limit_damping[d] = 0.0;
    }
    crate::tendon::passive(model, data);
    if matches!(model.solver, crate::model::Solver::Constraint(_)) {
        return; // limits are constraints there
    }
    let w = limit_rate(model);
    let j = &model.joints;
    for jnt in 0..model.njoints() {
        let Some([lo, hi]) = j.range[jnt] else {
            continue;
        };
        if !matches!(j.kind[jnt], JointKind::Hinge | JointKind::Slide) {
            continue;
        }
        let (q, d) = (data.qpos[j.qpos_adr[jnt]], j.dof_adr[jnt]);
        let v = data.qvel[d];
        let m = data.qm[d * nv + d];
        // Signed distance past the limit, and the direction to push back.
        let (past, dir) = if q < lo {
            (lo - q, 1.0)
        } else if q > hi {
            (q - hi, -1.0)
        } else {
            continue;
        };
        let force = (m * w * w * past - m * 2.0 * w * v * dir).max(0.0);
        if force > 0.0 {
            data.qfrc_passive[d] += dir * force;
            data.limit_damping[d] = m * 2.0 * w;
        }
    }
}

/// Joint-limit spring rate ω (1/s): `1 / limit_timeconst`, kept slow enough for the timestep.
pub fn limit_rate(model: &Model) -> f64 {
    (1.0 / model.limit_timeconst).min(0.3 / model.timestep)
}

/// Actuators: `qfrc_actuator` from `ctrl` (formula in `model::Actuators`). The `kd` part is a damper, so it also
/// goes into the implicit matrix (see `implicit_mass_matrix`) while the motor isn't saturated.
pub fn actuator_forces(model: &Model, data: &mut Data) {
    data.qfrc_actuator.fill(0.0);
    let a = &model.actuators;
    for i in 0..model.nu() {
        if let Some(t) = a.tendon[i] {
            let (q, v) = (data.ten_length[t], data.ten_velocity[t]);
            let force = (a.gain[i] * data.ctrl[i] - a.kp[i] * q - a.kd[i] * v)
                .clamp(-a.force_limit[i], a.force_limit[i]);
            data.actuator_force[i] = force;
            for (d, j) in data.ten_j[t].iter().enumerate() {
                data.qfrc_actuator[d] += j * force;
            }
            continue;
        }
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

/// Collision detection only: fill `sphere_xpos` and `contacts` (forces zero), clear
/// `qfrc_contact`. Requires `fwd_position`.
pub fn find_contacts(model: &Model, data: &mut Data) {
    data.qfrc_contact.fill(0.0);
    data.contacts.clear();
    let sp = &model.spheres;
    for s in 0..sp.body.len() {
        let body = sp.body[s];
        data.sphere_xpos[s] = add(data.xpos[body], quat_rotate(data.xquat[body], sp.pos[s]));
        data.sphere_force[s] = [0.0; 3];
        data.sphere_damping[s] = [0.0; 2];
        let mut found = std::mem::take(&mut data.contacts);
        crate::collision::sphere_contacts(model, data, s, |c| {
            found.push(ContactForce {
                contact: c,
                force: [0.0; 3],
                damping: [0.0; 2],
            })
        });
        data.contacts = found;
    }
    // Sphere against sphere (balls, robots against each other).
    for (i, j) in crate::collision::sphere_pairs(model) {
        let (ci, cj) = (data.sphere_xpos[i], data.sphere_xpos[j]);
        let margin = sp.surface[i].margin + sp.surface[j].margin;
        if let Some((pos, normal, depth)) =
            crate::collision::sphere_sphere(ci, sp.radius[i] + margin, cj, sp.radius[j])
        {
            use crate::collision::Collider;
            data.contacts.push(ContactForce {
                contact: crate::collision::Contact {
                    pair: [Collider::Sphere(j), Collider::Sphere(i)],
                    body: [sp.body[j], sp.body[i]],
                    pos,
                    normal,
                    depth,
                    margin,
                    tangent: [0.0; 3],
                },
                force: [0.0; 3],
                damping: [0.0; 2],
            });
        }
    }
}

/// Contact: fill `sphere_xpos`, `sphere_force`, `contacts` and `qfrc_contact`.
/// Requires `fwd_position` and `fwd_velocity`.
///
/// Each contact is a spring-damper along the surface normal (it can only push), plus
/// friction across it that opposes sliding, smoothly reaching `μ × normal force`. Speeds are
/// *relative* to the touched body, which gets the equal and opposite force.
pub fn contact_forces(model: &Model, data: &mut Data) {
    find_contacts(model, data);
    let p = model.contact_params();
    for k in 0..data.contacts.len() {
        let c = data.contacts[k].contact;
        let s = c.sphere();
        let (a, b, n) = (c.body[1], c.body[0], c.normal);
        // Velocity of the contact point on the sphere's body, relative to the other body.
        let vel = sub(
            point_velocity(&data.cvel[a], c.pos),
            point_velocity(&data.cvel[b], c.pos),
        );
        let vn = dot(vel, n);
        let normal = (p.stiffness * c.depth - p.damping * vn).max(0.0);
        let vt = sub(vel, scale(n, vn)); // sliding velocity
        let slip = (dot(vt, vt) + p.slip_velocity * p.slip_velocity).sqrt();
        let force = sub(scale(n, normal), scale(vt, p.friction * normal / slip));
        let damping = [
            p.friction * normal / slip,
            if normal > 0.0 { p.damping } else { 0.0 },
        ];
        data.contacts[k].force = force;
        data.contacts[k].damping = damping;
        data.sphere_force[s] = add(data.sphere_force[s], force);
        let sd = &mut data.sphere_damping[s];
        sd[0] += damping[0];
        sd[1] += damping[1];
        if let crate::collision::Collider::Sphere(j) = c.pair[0] {
            data.sphere_force[j] = sub(data.sphere_force[j], force);
            data.sphere_damping[j][0] += damping[0];
            data.sphere_damping[j][1] += damping[1];
        }

        // A force F at point c is the spatial force [c × F; F]. Each DOF moving a body feels
        // its projection on that DOF's axis: + on the sphere's body, − on the other one.
        let m = cross(c.pos, force);
        let f = [m[0], m[1], m[2], force[0], force[1], force[2]];
        for (body, sign) in [(a, 1.0), (b, -1.0)] {
            let mut d = model.body_last_dof(body);
            while let Some(dd) = d {
                data.qfrc_contact[dd] += sign * sp_dot(&data.cdof[dd], &f);
                d = model.dof_parent[dd];
            }
        }
    }
}

/// Velocity of the world point `p` moving with a body whose spatial velocity is `v`.
fn point_velocity(v: &Spatial, p: Vec3) -> Vec3 {
    add([v[3], v[4], v[5]], cross([v[0], v[1], v[2]], p))
}

/// Compute everything for the current state, ending with `qacc`.
pub fn forward(model: &Model, data: &mut Data) {
    fwd_position(model, data);
    fwd_velocity(model, data);
    crate::tendon::tendon_kinematics(model, data);
    mass_matrix(model, data);
    bias_forces(model, data);
    passive_forces(model, data);
    actuator_forces(model, data);
    match model.solver {
        crate::model::Solver::Penalty => contact_forces(model, data),
        crate::model::Solver::Constraint(opts) => constraint_forces(model, data, &opts),
    }

    for d in 0..model.nv() {
        data.qfrc_total[d] = data.qfrc_applied[d]
            + data.qfrc_passive[d]
            + data.qfrc_actuator[d]
            + data.qfrc_contact[d]
            - data.qfrc_bias[d];
    }
    data.qacc.copy_from_slice(&data.qfrc_total);
    implicit_mass_matrix(model, data);
    factor_mass_matrix(model, data);
    solve_mass_matrix(model, &data.qld, &mut data.qacc);
    couple_contacts(model, data);
    crate::sensor::compute_sensors(model, data);
}

/// Contacts and joint limits as MuJoCo-style constraints (see `constraint`): fills
/// `qfrc_contact` (contacts and limits), `efc`, `qacc_smooth`, and each contact's force.
fn constraint_forces(model: &Model, data: &mut Data, opts: &crate::constraint::ConstraintOptions) {
    data.qfrc_contact.fill(0.0);
    let sp = &model.spheres;
    for s in 0..sp.body.len() {
        let body = sp.body[s];
        data.sphere_xpos[s] = add(data.xpos[body], quat_rotate(data.xquat[body], sp.pos[s]));
        data.sphere_damping[s] = [0.0; 2];
    }
    let mut found = Vec::new();
    crate::collision::shape_contacts(model, data, &mut found);
    data.contacts.clear();
    data.contacts
        .extend(found.into_iter().map(|contact| ContactForce {
            contact,
            force: [0.0; 3],
            damping: [0.0; 2],
        }));
    let nv = model.nv();
    // Acceleration without constraints, with the plain mass matrix (as MuJoCo).
    let mut a0: Vec<f64> = (0..nv)
        .map(|d| {
            data.qfrc_applied[d] + data.qfrc_passive[d] + data.qfrc_actuator[d] - data.qfrc_bias[d]
        })
        .collect();
    data.qld.copy_from_slice(&data.qm);
    factor_mass_matrix(model, data);
    solve_mass_matrix(model, &data.qld, &mut a0);
    let mut rows = crate::constraint::make_rows(model, data, opts);
    data.qfrc_contact = crate::constraint::solve(model, data, &mut rows, &a0, opts.iterations);
    data.qacc_smooth = a0;
    data.sphere_force.fill([0.0; 3]);
    for k in 0..data.contacts.len() {
        use crate::collision::Collider;
        let f = crate::constraint::contact_force(&rows, k);
        let c = data.contacts[k].contact;
        data.contacts[k].force = f;
        if let Collider::Sphere(s) = c.pair[1] {
            data.sphere_force[s] = add(data.sphere_force[s], f);
        }
        if let Collider::Sphere(s) = c.pair[0] {
            data.sphere_force[s] = sub(data.sphere_force[s], f);
        }
    }
    data.efc = rows;
}

/// Correction passes for contacts between two moving bodies (see `couple_contacts`).
pub const COUPLING_PASSES: usize = 3;

/// Contact damping between two *moving* bodies damps their relative velocity, which couples
/// the two bodies' DOFs: `C = (Ja − Jb)ᵀ D (Ja − Jb)`. `implicit_mass_matrix` keeps only
/// `JaᵀDJa + JbᵀDJb` (the cross terms would break the tree-sparse factorization), which on its
/// own treats each side as if the other stood still, so unequal bodies don't get equal and
/// opposite impulses (two colliding balls of 1 and 3 kg gained 8% momentum).
///
/// Here the dropped cross terms go to the right-hand side and the system is solved again with
/// the same factors (block Jacobi): `(M + dt C_kept) x' = f + dt (JaᵀDJb + JbᵀDJa) x`. This
/// always converges to the exact coupled solution, because `M + dt Σ (Ja+Jb)ᵀD(Ja+Jb)` is
/// positive definite; each pass costs one sparse solve. Contacts with the world need none.
pub fn couple_contacts(model: &Model, data: &mut Data) {
    let moving = |b: usize| model.body_last_dof(b).is_some();
    let two_body = |c: &ContactForce| {
        let k = &c.contact;
        (c.damping[0] != 0.0 || c.damping[1] != 0.0) && moving(k.body[0]) && moving(k.body[1])
    };
    if !data.contacts.iter().any(two_body) {
        return;
    }
    let dt = model.timestep;
    for _ in 0..COUPLING_PASSES {
        let rhs = &mut data.qfrc_coupling;
        rhs.copy_from_slice(&data.qfrc_total);
        for cf in data.contacts.iter().filter(|c| two_body(c)) {
            let (c, n) = (cf.contact.pos, cf.contact.normal);
            let [ct, cn] = cf.damping;
            let (a, b) = (cf.contact.body[1], cf.contact.body[0]);
            // Acceleration of the contact point on each body, from the current solution.
            let point_acc = |body: usize| {
                let mut p = [0.0; 3];
                let mut d = model.body_last_dof(body);
                while let Some(dd) = d {
                    p = add(p, scale(point_jacobian(&data.cdof[dd], c), data.qacc[dd]));
                    d = model.dof_parent[dd];
                }
                p
            };
            let damp = |v: Vec3| {
                let vn = dot(v, n);
                scale(add(scale(sub(v, scale(n, vn)), ct), scale(n, cn * vn)), dt)
            };
            // Each side is pushed by the damping of the *other* side's motion.
            for (body, force) in [(a, damp(point_acc(b))), (b, damp(point_acc(a)))] {
                let mut d = model.body_last_dof(body);
                while let Some(dd) = d {
                    rhs[dd] += dot(point_jacobian(&data.cdof[dd], c), force);
                    d = model.dof_parent[dd];
                }
            }
        }
        data.qacc.copy_from_slice(&data.qfrc_coupling);
        solve_mass_matrix(model, &data.qld, &mut data.qacc);
    }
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

    /// A free 1 kg box of half size 0.1 with corner points (it can rest on things) and a
    /// box geom (other spheres can hit it).
    fn add_free_box(model: &mut Model, name: &str, pos: Vec3) -> usize {
        let i = 1.0 / 12.0 * 1.0 * (0.2f64.powi(2) * 2.0);
        let b = model.add_body(
            name,
            WORLD,
            BodyDesc {
                mass: 1.0,
                inertia: [i; 3],
                ..Default::default()
            },
        );
        model.add_joint(b, JointKind::Free, [0.0, 0.0, 1.0]);
        let jnt = model.njoints() - 1;
        let qa = model.joints.qpos_adr[jnt];
        model.qpos0[qa..qa + 3].copy_from_slice(&pos);
        model.add_box_points(b, [0.0; 3], [1.0, 0.0, 0.0, 0.0], [0.1; 3], 0.005);
        model.add_geom_box(b, [0.0; 3], [1.0, 0.0, 0.0, 0.0], [0.1; 3]);
        b
    }

    #[test]
    fn ball_rests_on_a_static_platform() {
        let mut model = ball(1.0);
        model.add_geom_box(
            WORLD,
            [0.0, 0.0, 0.25],
            [1.0, 0.0, 0.0, 0.0],
            [0.5, 0.5, 0.25],
        );
        let mut data = Data::new(&model);
        data.qpos[2] = 0.7;
        for _ in 0..30_000 {
            step(&model, &mut data);
        }
        // On top of the 0.5 m platform, sunk in by its weight / stiffness.
        let expected = 0.5 + 0.1 - 9.81 / model.contact_params().stiffness;
        assert!(
            (data.qpos[2] - expected).abs() < 1e-4,
            "z = {}",
            data.qpos[2]
        );
    }

    /// A box on a ramp tilted by `deg`: (start x, x after 1 s).
    fn box_on_ramp(deg: f64, friction: f64) -> (f64, f64) {
        let mut model = Model::new(2e-4);
        model.ground = None;
        let p = crate::GroundContact {
            friction,
            ..Default::default()
        };
        model.ground = Some(crate::GroundContact { height: -10.0, ..p });
        let tilt = deg.to_radians();
        // Ramp: a long thin box rotated about y; its top surface goes down along +x.
        model.add_geom_box(
            WORLD,
            [0.0; 3],
            quat_from_axis_angle([0.0, 1.0, 0.0], tilt),
            [3.0, 1.0, 0.1],
        );
        add_free_box(&mut model, "crate", [0.0; 3]);
        let mut data = Data::new(&model);
        // Place the box resting on the ramp surface, tilted with it.
        let n = quat_rotate(quat_from_axis_angle([0.0, 1.0, 0.0], tilt), [0.0, 0.0, 1.0]);
        data.qpos[0..3].copy_from_slice(&scale(n, 0.2));
        data.qpos[3..7].copy_from_slice(&quat_from_axis_angle([0.0, 1.0, 0.0], tilt));
        for _ in 0..2500 {
            step(&model, &mut data); // settle for 0.5 s
        }
        let x0 = data.qpos[0];
        for _ in 0..5000 {
            step(&model, &mut data);
        }
        (x0, data.qpos[0])
    }

    #[test]
    fn box_sticks_on_a_gentle_ramp_and_slides_on_a_steep_one() {
        // μ = 0.5: holds if tan(tilt) < 0.5 (26.6°).
        let (x0, x1) = box_on_ramp(15.0, 0.5);
        assert!((x1 - x0).abs() < 0.01, "should stick, moved {}", x1 - x0);
        // At 35°: a = g (sin θ − μ cos θ) = 1.61 m/s² down the slope. It already slides
        // during the 0.5 s settle (v = 0.5 a), so in the next second: 0.5 a + a / 2 = a.
        let (x0, x1) = box_on_ramp(35.0, 0.5);
        let slide = (x1 - x0) / 35f64.to_radians().cos();
        let t = 35f64.to_radians();
        let a = 9.81 * (t.sin() - 0.5 * t.cos());
        assert!(
            (slide - a).abs() < 0.05,
            "slid {slide} m along the ramp, expected {a}"
        );
    }

    #[test]
    fn a_thrown_ball_pushes_a_box() {
        let mut model = ball(0.5);
        let crate_body = add_free_box(&mut model, "crate", [0.5, 0.0, 0.1]);
        let mut data = Data::new(&model);
        let nq_ball = 7;
        data.qpos[2] = 0.1;
        data.qvel[0] = 3.0; // ball rolls/slides towards the box at 3 m/s
        for _ in 0..5000 {
            step(&model, &mut data); // 0.5 s
        }
        let crate_x = data.qpos[nq_ball];
        assert!(crate_x > 0.55, "box should be pushed: x = {crate_x}");
        assert!(
            data.qvel[0] < 2.0,
            "ball should slow down: {}",
            data.qvel[0]
        );
        assert_eq!(model.bodies.name[crate_body], "crate");
        assert!(data.qpos.iter().all(|x| x.is_finite()));
    }

    #[test]
    fn ball_rolls_down_a_hill() {
        // Heightfield sloping down along +x: h = 0.5 − 0.2 x, over 0..2.5 m.
        let mut model = ball(1.0);
        let (nx, ny, cell) = (11, 5, 0.25);
        let heights = (0..ny)
            .flat_map(|_| (0..nx).map(|i| 0.5 - 0.2 * 0.25 * i as f64))
            .collect();
        model.add_heightfield([0.0, -0.5, 0.0], cell, nx, ny, heights);
        let mut data = Data::new(&model);
        data.qpos[0] = 0.5;
        data.qpos[2] = 0.5 - 0.1 + 0.1 * (1.0 + 0.04f64).sqrt() + 0.01;
        for _ in 0..5000 {
            step(&model, &mut data); // 0.5 s
        }
        // Rolling down a slope of angle θ: a = (5/7) g sin θ; v = a t ≈ 0.69 m/s.
        let a = 5.0 / 7.0 * 9.81 * (0.2f64.atan()).sin();
        assert!(
            (data.qvel[0] - a * 0.5).abs() < 0.1,
            "vx = {}, expected ≈ {}",
            data.qvel[0],
            a * 0.5
        );
    }

    #[test]
    fn joint_limits_stop_a_pendulum() {
        // A hanging pendulum, released at 0.8 rad but limited to [0.3, 1.0]: gravity pulls it
        // towards 0, the limit stops it at 0.3 (minus a small sag of the soft stop).
        let mut model = crate::models::pendulum_chain(1, 1e-3);
        model.set_joint_range(0, 0.3, 1.0);
        let mut data = Data::new(&model);
        data.qpos[0] = 0.8;
        let mut lowest = f64::MAX;
        for _ in 0..3000 {
            step(&model, &mut data);
            lowest = lowest.min(data.qpos[0]);
        }
        assert!(
            (data.qpos[0] - 0.3).abs() < 0.01,
            "rests at {}",
            data.qpos[0]
        );
        assert!(lowest > 0.25, "overshoot to {lowest}");
        assert!(data.qvel[0].abs() < 1e-3);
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
