//! **Coming soon** (feature `planned`): Jacobians of points, bodies and sites (MuJoCo's
//! `mj_jac*`), and products with them. What inverse kinematics, operational-space control
//! and end-effector tasks are built on.
//!
//! Each returns `(jacp, jacr)`: the translational and rotational Jacobians, `3 × nv` each,
//! row-major, in the world frame, so that a point's velocity is `jacp · qvel` and the
//! body's angular velocity is `jacr · qvel`.
//!
//! ```no_run
//! use gaitkeeper::prelude::*;
//! use gaitkeeper::physics::jacobian::jac_site;
//! # let model = gaitkeeper::models::pendulum_chain(2, 1e-3);
//! # let mut data = Data::new(&model);
//! # let tip = 0;
//! forward(&model, &mut data);
//! let (jacp, _jacr) = jac_site(&model, &data, tip);
//! let nv = model.nv();
//! let tip_velocity: Vec<f64> = (0..3)
//!     .map(|r| (0..nv).map(|c| jacp[r * nv + c] * data.qvel[c]).sum())
//!     .collect();
//! # let _ = tip_velocity;
//! ```

use crate::math::Vec3;
use crate::physics::data::Data;
use crate::physics::model::Model;

/// Translational and rotational Jacobians, `3 × nv` each, row-major.
pub type Jacobian = (Vec<f64>, Vec<f64>);

/// **Coming soon.** At world point `point`, attached to `body` (MuJoCo's `mj_jac`).
pub fn jac_point(model: &Model, data: &Data, point: Vec3, body: usize) -> Jacobian {
    let _ = (model, data, point, body);
    crate::planned::not_yet("jac_point")
}

/// **Coming soon.** At a body's frame origin (`mj_jacBody`).
pub fn jac_body(model: &Model, data: &Data, body: usize) -> Jacobian {
    let _ = (model, data, body);
    crate::planned::not_yet("jac_body")
}

/// **Coming soon.** At a body's centre of mass (`mj_jacBodyCom`).
pub fn jac_body_com(model: &Model, data: &Data, body: usize) -> Jacobian {
    let _ = (model, data, body);
    crate::planned::not_yet("jac_body_com")
}

/// **Coming soon.** Of the centre of mass of a body and everything below it
/// (`mj_jacSubtreeCom`); translational only, `3 × nv`.
pub fn jac_subtree_com(model: &Model, data: &Data, body: usize) -> Vec<f64> {
    let _ = (model, data, body);
    crate::planned::not_yet("jac_subtree_com")
}

/// **Coming soon.** At a geom's centre (`mj_jacGeom`).
pub fn jac_geom(model: &Model, data: &Data, geom: usize) -> Jacobian {
    let _ = (model, data, geom);
    crate::planned::not_yet("jac_geom")
}

/// **Coming soon.** At a site (`mj_jacSite`).
pub fn jac_site(model: &Model, data: &Data, site: usize) -> Jacobian {
    let _ = (model, data, site);
    crate::planned::not_yet("jac_site")
}

/// **Coming soon.** Of a point, and of a world axis turning with `body`
/// (`mj_jacPointAxis`): `(jac_point, jac_axis)`.
pub fn jac_point_axis(model: &Model, data: &Data, point: Vec3, axis: Vec3, body: usize) -> Jacobian {
    let _ = (model, data, point, axis, body);
    crate::planned::not_yet("jac_point_axis")
}

/// **Coming soon.** The time derivative of `jac_point` (`mj_jacDot`), for the `J̇ q̇` term
/// of operational-space control.
pub fn jac_dot(model: &Model, data: &Data, point: Vec3, body: usize) -> Jacobian {
    let _ = (model, data, point, body);
    crate::planned::not_yet("jac_dot")
}

/// **Coming soon.** The `3 × nv` matrix taking `qvel` to the angular momentum of a body's
/// subtree about its centre of mass (`mj_angmomMat`).
pub fn angmom_mat(model: &Model, data: &Data, body: usize) -> Vec<f64> {
    let _ = (model, data, body);
    crate::planned::not_yet("angmom_mat")
}

/// **Coming soon.** `J · v` for the constraint Jacobian of `data.efc` (`mj_mulJacVec`).
pub fn mul_jac_vec(model: &Model, data: &Data, v: &[f64]) -> Vec<f64> {
    let _ = (model, data, v);
    crate::planned::not_yet("mul_jac_vec")
}

/// **Coming soon.** `Jᵀ · f` (`mj_mulJacTVec`).
pub fn mul_jac_t_vec(model: &Model, data: &Data, f: &[f64]) -> Vec<f64> {
    let _ = (model, data, f);
    crate::planned::not_yet("mul_jac_t_vec")
}
