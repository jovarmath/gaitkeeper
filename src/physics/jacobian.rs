//! Jacobians of points, bodies and sites (MuJoCo's `mj_jac*`), and products with them.
//! What inverse kinematics, operational-space control and end-effector tasks are built
//! on. Each matches MuJoCo's to rounding (`tests/mujoco_match.rs`).
//!
//! Each returns `(jacp, jacr)`: the translational and rotational Jacobians, `3 × nv` each,
//! row-major, in the world frame, so that a point's velocity is `jacp · qvel` and the
//! body's angular velocity is `jacr · qvel`. They read the poses and DOF axes of the last
//! `forward` (or `kinematics::fwd_position`); `jac_dot` also the velocities.
//!
//! ```
//! use gaitkeeper::prelude::*;
//! use gaitkeeper::physics::jacobian::jac_body;
//! let model = gaitkeeper::models::pendulum_chain(2, 1e-3);
//! let mut data = Data::new(&model);
//! data.qpos.copy_from_slice(&[0.3, -0.5]);
//! data.qvel.copy_from_slice(&[1.0, 2.0]);
//! forward(&model, &mut data);
//! let tip = model.nbody() - 1;
//! let (jacp, _jacr) = jac_body(&model, &data, tip);
//! let nv = model.nv();
//! // The body's velocity, from the Jacobian and from the simulation's own velocities.
//! let v: Vec<f64> = (0..3)
//!     .map(|r| (0..nv).map(|c| jacp[r * nv + c] * data.qvel[c]).sum())
//!     .collect();
//! let cv = data.cvel[tip];
//! let p = data.xpos[tip];
//! let expected = [
//!     cv[3] + cv[1] * p[2] - cv[2] * p[1],
//!     cv[4] + cv[2] * p[0] - cv[0] * p[2],
//!     cv[5] + cv[0] * p[1] - cv[1] * p[0],
//! ];
//! for k in 0..3 {
//!     assert!((v[k] - expected[k]).abs() < 1e-12);
//! }
//! ```

use crate::collision::narrowphase::quat_to_mat;
use crate::math::{Vec3, add, cross, cross_motion, quat_mul, sub};
use crate::physics::data::Data;
use crate::physics::model::{JointKind, Model};

/// Translational and rotational Jacobians, `3 × nv` each, row-major.
pub type Jacobian = (Vec<f64>, Vec<f64>);

/// The DOFs that move `body`, from its last one up to the root.
fn chain(model: &Model, body: usize) -> impl Iterator<Item = usize> + '_ {
    std::iter::successors(model.body_last_dof(body), |&d| model.dof_parent[d])
}

/// At world point `point`, attached to `body` (MuJoCo's `mj_jac`).
pub fn jac_point(model: &Model, data: &Data, point: Vec3, body: usize) -> Jacobian {
    let nv = model.nv();
    let (mut jacp, mut jacr) = (vec![0.0; 3 * nv], vec![0.0; 3 * nv]);
    for i in chain(model, body) {
        let c = &data.cdof[i];
        // `cdof` is about the world origin: its linear part moved to `point`.
        let t = add([c[3], c[4], c[5]], cross([c[0], c[1], c[2]], point));
        for k in 0..3 {
            jacr[k * nv + i] = c[k];
            jacp[k * nv + i] = t[k];
        }
    }
    (jacp, jacr)
}

/// At a body's frame origin (`mj_jacBody`; MuJoCo's `xpos`, which can differ from
/// `data.xpos`: see `Bodies::origin`).
pub fn jac_body(model: &Model, data: &Data, body: usize) -> Jacobian {
    use crate::physics::sensor::{Frame, frame_pose};
    let (_, pos, _) = frame_pose(model, data, Frame::Body(body));
    jac_point(model, data, pos, body)
}

/// At a body's centre of mass (`mj_jacBodyCom`).
pub fn jac_body_com(model: &Model, data: &Data, body: usize) -> Jacobian {
    jac_point(model, data, data.xipos[body], body)
}

/// Whether `b` is `root` or below it.
fn in_subtree(model: &Model, mut b: usize, root: usize) -> bool {
    loop {
        if b == root {
            return true;
        }
        match model.bodies.parent[b] {
            Some(p) => b = p,
            None => return false,
        }
    }
}

/// The bodies of `body`'s subtree, in model order.
fn subtree(model: &Model, body: usize) -> impl Iterator<Item = usize> + '_ {
    (body..model.nbody()).filter(move |&b| in_subtree(model, b, body))
}

/// The centre of mass of a body and everything below it, and their mass.
fn subtree_com(model: &Model, data: &Data, body: usize) -> (Vec3, f64) {
    let (mut c, mut m) = ([0.0; 3], 0.0);
    for b in subtree(model, body) {
        let mb = model.bodies.mass[b];
        for k in 0..3 {
            c[k] += mb * data.xipos[b][k];
        }
        m += mb;
    }
    if m > 0.0 {
        c = c.map(|x| x / m);
    }
    (c, m)
}

/// Of the centre of mass of a body and everything below it (`mj_jacSubtreeCom`);
/// translational only, `3 × nv`.
pub fn jac_subtree_com(model: &Model, data: &Data, body: usize) -> Vec<f64> {
    let nv = model.nv();
    let mut jac = vec![0.0; 3 * nv];
    let mut mass = 0.0;
    for b in subtree(model, body) {
        let mb = model.bodies.mass[b];
        let (jp, _) = jac_body_com(model, data, b);
        for (o, x) in jac.iter_mut().zip(&jp) {
            *o += mb * x;
        }
        mass += mb;
    }
    if mass > 0.0 {
        jac.iter_mut().for_each(|x| *x /= mass);
    }
    jac
}

/// At a geom's centre (`mj_jacGeom`).
pub fn jac_geom(model: &Model, data: &Data, geom: usize) -> Jacobian {
    let (pos, _) = crate::collision::geom_pose(model, data, geom);
    jac_point(model, data, pos, model.geoms.body[geom])
}

/// At a site (`mj_jacSite`).
pub fn jac_site(model: &Model, data: &Data, site: usize) -> Jacobian {
    use crate::physics::sensor::{Frame, frame_pose};
    let (body, pos, _) = frame_pose(model, data, Frame::Site(site));
    jac_point(model, data, pos, body)
}

/// Of a point, and of a world axis turning with `body` (`mj_jacPointAxis`):
/// `(jac_point, jac_axis)`, where `jac_axis · qvel` is the axis's rate of change.
pub fn jac_point_axis(
    model: &Model,
    data: &Data,
    point: Vec3,
    axis: Vec3,
    body: usize,
) -> Jacobian {
    let nv = model.nv();
    let (jacp, jacr) = jac_point(model, data, point, body);
    let mut jaxis = vec![0.0; 3 * nv];
    for i in 0..nv {
        let w = [jacr[i], jacr[nv + i], jacr[2 * nv + i]];
        let c = cross(w, axis);
        for k in 0..3 {
            jaxis[k * nv + i] = c[k];
        }
    }
    (jacp, jaxis)
}

/// The time derivative of `jac_point` (`mj_jacDot`), for the `J̇ q̇` term of
/// operational-space control.
pub fn jac_dot(model: &Model, data: &Data, point: Vec3, body: usize) -> Jacobian {
    let nv = model.nv();
    let (mut jacp, mut jacr) = (vec![0.0; 3 * nv], vec![0.0; 3 * nv]);
    // The point's own velocity, moving with `body`.
    let cv = &data.cvel[body];
    let pvel = add([cv[3], cv[4], cv[5]], cross([cv[0], cv[1], cv[2]], point));
    for i in chain(model, body) {
        let b = model.dof_body[i];
        // Quaternion DOFs (ball, a free joint's rotation) turn with their body.
        let quat = model.body_joints(b).any(|j| {
            let adr = model.joints.dof_adr[j];
            match model.joints.kind[j] {
                JointKind::Ball => (adr..adr + 3).contains(&i),
                JointKind::Free => (adr + 3..adr + 6).contains(&i),
                _ => false,
            }
        });
        let cd = if quat {
            cross_motion(&data.cvel[b], &data.cdof[i])
        } else {
            data.cdof_dot[i]
        };
        let c = &data.cdof[i];
        let ang = [cd[0], cd[1], cd[2]];
        let t = add(
            add([cd[3], cd[4], cd[5]], cross(ang, point)),
            cross([c[0], c[1], c[2]], pvel),
        );
        for k in 0..3 {
            jacr[k * nv + i] = ang[k];
            jacp[k * nv + i] = t[k];
        }
    }
    (jacp, jacr)
}

/// The `3 × nv` matrix taking `qvel` to the angular momentum of a body's subtree about
/// its centre of mass (`mj_angmomMat`).
pub fn angmom_mat(model: &Model, data: &Data, body: usize) -> Vec<f64> {
    let nv = model.nv();
    let mut mat = vec![0.0; 3 * nv];
    let (com, _) = subtree_com(model, data, body);
    for b in subtree(model, body) {
        let (jacp, jacr) = jac_body_com(model, data, b);
        // World inertia R I Rᵀ of the body, R its inertial frame.
        let r = quat_to_mat(quat_mul(data.xquat[b], model.bodies.iquat[b]));
        let inertia = model.bodies.inertia[b];
        let mut world = [[0.0; 3]; 3];
        for i in 0..3 {
            for j in 0..3 {
                world[i][j] = (0..3)
                    .map(|k| r[i * 3 + k] * inertia[k] * r[j * 3 + k])
                    .sum();
            }
        }
        // Spin about its own centre of mass, plus the moment of its linear momentum.
        let d = sub(data.xipos[b], com);
        let m = model.bodies.mass[b];
        for col in 0..nv {
            let w = [jacr[col], jacr[nv + col], jacr[2 * nv + col]];
            let v = [jacp[col], jacp[nv + col], jacp[2 * nv + col]];
            let l = cross(d, v);
            for i in 0..3 {
                let spin: f64 = (0..3).map(|j| world[i][j] * w[j]).sum();
                mat[i * nv + col] += spin + m * l[i];
            }
        }
    }
    mat
}

/// `J · v` for the constraint Jacobian of the last step's rows, `data.efc`
/// (`mj_mulJacVec`): one value per row.
pub fn mul_jac_vec(model: &Model, data: &Data, v: &[f64]) -> Vec<f64> {
    assert_eq!(v.len(), model.nv(), "mul_jac_vec: v needs nv values");
    let mut out = vec![0.0; data.efc.len()];
    data.efc.mul(v, &mut out);
    out
}

/// `Jᵀ · f` for the constraint Jacobian of `data.efc` (`mj_mulJacTVec`): one value per
/// DOF.
pub fn mul_jac_t_vec(model: &Model, data: &Data, f: &[f64]) -> Vec<f64> {
    assert_eq!(
        f.len(),
        data.efc.len(),
        "mul_jac_t_vec: f needs a value per row"
    );
    let mut out = vec![0.0; model.nv()];
    data.efc.mul_t_add(f, &mut out);
    out
}
