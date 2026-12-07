//! MuJoCo's support functions (`mujoco.h` "Support"): the mass matrix as a whole,
//! applied forces, object velocities and accelerations, masses, whether a point is in a
//! site. Each matches MuJoCo's to rounding (`tests/mujoco_match.rs`).
//!
//! **Coming soon** (feature `planned`): contact forces in the contact frame, distances
//! between geoms, the split step, partial pipelines, many rays at once.
//!
//! ```
//! use gaitkeeper::prelude::*;
//! use gaitkeeper::physics::support::{apply_ft, mul_mass};
//! let model = gaitkeeper::models::pendulum_chain(2, 1e-3);
//! let mut data = Data::new(&model);
//! forward(&model, &mut data);
//! // Push the tip sideways with 1 N: the generalized force that makes.
//! let tip = model.nbody() - 1;
//! let mut qfrc = vec![0.0; model.nv()];
//! apply_ft(&model, &data, [1.0, 0.0, 0.0], [0.0; 3], data.xipos[tip], tip, &mut qfrc);
//! // The kinetic energy ½ vᵀ M v of the current motion.
//! let energy = 0.5 * mul_mass(&model, &data, &data.qvel)
//!     .iter().zip(&data.qvel).map(|(a, b)| a * b).sum::<f64>();
//! # let _ = (qfrc, energy);
//! ```

use crate::collision::narrowphase::quat_to_mat;
use crate::math::{Vec3, add, cross, dot, sub};
use crate::physics::data::Data;
use crate::physics::model::Model;
use crate::physics::sensor::{Frame, SiteShape, frame_pose};

/// The dense `nv × nv` mass matrix, row-major, armature included (`mj_fullM`).
pub fn full_mass_matrix(model: &Model, data: &Data) -> Vec<f64> {
    let _ = model;
    data.qm.clone()
}

/// `M · v`, over the mass matrix's nonzeros only (`mj_mulM`).
pub fn mul_mass(model: &Model, data: &Data, v: &[f64]) -> Vec<f64> {
    assert_eq!(v.len(), model.nv(), "mul_mass: v needs nv values");
    let mut out = vec![0.0; model.nv()];
    crate::physics::dynamics::mul_mass_matrix(model, &data.qm, v, &mut out);
    out
}

/// Add the generalized force of a world force and torque applied at world point `point`
/// on `body` into `qfrc` (`mj_applyFT`): `Jpᵀ force + Jrᵀ torque`. Put it in
/// `data.qfrc_applied` to push the body for a step.
pub fn apply_ft(
    model: &Model,
    data: &Data,
    force: Vec3,
    torque: Vec3,
    point: Vec3,
    body: usize,
    qfrc: &mut [f64],
) {
    assert_eq!(qfrc.len(), model.nv(), "apply_ft: qfrc needs nv values");
    let mut dof = model.body_last_dof(body);
    while let Some(i) = dof {
        let c = &data.cdof[i];
        let w = [c[0], c[1], c[2]];
        let jp = add([c[3], c[4], c[5]], cross(w, point));
        qfrc[i] += dot(jp, force) + dot(w, torque);
        dof = model.dof_parent[i];
    }
}

/// `v` in the frame `r` (its transpose applied), or as is.
fn rotate_into(r: Option<&[f64; 9]>, v: Vec3) -> Vec3 {
    match r {
        Some(m) => [
            m[0] * v[0] + m[3] * v[1] + m[6] * v[2],
            m[1] * v[0] + m[4] * v[1] + m[7] * v[2],
            m[2] * v[0] + m[5] * v[1] + m[8] * v[2],
        ],
        None => v,
    }
}

/// A frame's 6D velocity `[angular, linear]` at its origin, in world axes or its own
/// (`local`) (`mj_objectVelocity`; `Frame::Body` is MuJoCo's `xbody`, `Frame::Inertial`
/// its `body`).
pub fn object_velocity(model: &Model, data: &Data, frame: Frame, local: bool) -> [f64; 6] {
    let (b, p, q) = frame_pose(model, data, frame);
    let r = local.then(|| quat_to_mat(q));
    let cv = &data.cvel[b];
    let w = [cv[0], cv[1], cv[2]];
    let v = add([cv[3], cv[4], cv[5]], cross(w, p));
    let (w, v) = (rotate_into(r.as_ref(), w), rotate_into(r.as_ref(), v));
    [w[0], w[1], w[2], v[0], v[1], v[2]]
}

/// A frame's 6D acceleration `[angular, linear]` at its origin, gravity included as an
/// upward acceleration (what an accelerometer there reads), in world axes or its own
/// (`mj_objectAcceleration`, after `mj_rnePostConstraint`). Reads `forward`'s result.
pub fn object_acceleration(model: &Model, data: &Data, frame: Frame, local: bool) -> [f64; 6] {
    let (b, p, q) = frame_pose(model, data, frame);
    let a = crate::physics::sensor::body_accelerations(model, data)[b];
    let cv = &data.cvel[b];
    let w = [cv[0], cv[1], cv[2]];
    let v = add([cv[3], cv[4], cv[5]], cross(w, p));
    let alpha = [a[0], a[1], a[2]];
    // The point's acceleration: the spatial one moved to p, plus ω × v (it moves).
    let lin = add(add([a[3], a[4], a[5]], cross(alpha, p)), cross(w, v));
    let r = local.then(|| quat_to_mat(q));
    let (alpha, lin) = (rotate_into(r.as_ref(), alpha), rotate_into(r.as_ref(), lin));
    [alpha[0], alpha[1], alpha[2], lin[0], lin[1], lin[2]]
}

/// Whether a world point is inside a site's volume, its surface excluded
/// (`mj_insideSite`).
pub fn inside_site(model: &Model, data: &Data, point: Vec3, site: usize) -> bool {
    let (_, p, q) = frame_pose(model, data, Frame::Site(site));
    let (shape, s) = (model.sites.shape[site], model.sites.size[site]);
    let x = rotate_into(Some(&quat_to_mat(q)), sub(point, p));
    let sq = |v: f64| v * v;
    match shape {
        SiteShape::Sphere => dot(x, x) < sq(s[0]),
        SiteShape::Capsule => {
            let z = x[2].clamp(-s[1], s[1]);
            sq(x[0]) + sq(x[1]) + sq(x[2] - z) < sq(s[0])
        }
        SiteShape::Ellipsoid => (0..3).map(|k| sq(x[k]) / sq(s[k])).sum::<f64>() < 1.0,
        SiteShape::Cylinder => x[2].abs() < s[1] && sq(x[0]) + sq(x[1]) < sq(s[0]),
        SiteShape::Box => (0..3).all(|k| x[k].abs() < s[k]),
    }
}

/// Total mass of every body (`mj_getTotalmass`).
pub fn total_mass(model: &Model) -> f64 {
    model.bodies.mass.iter().skip(1).sum()
}

/// Scale every body's mass and inertia so the total is `mass` (`mj_setTotalmass`).
/// Make a new `Data` afterwards: it holds weights computed from the masses.
pub fn set_total_mass(model: &mut Model, mass: f64) {
    const MIN: f64 = 1e-15; // MuJoCo's mjMINVAL
    let scale = (mass / total_mass(model).max(MIN)).max(MIN);
    for b in 1..model.nbody() {
        model.bodies.mass[b] *= scale;
        model.bodies.inertia[b] = model.bodies.inertia[b].map(|x| x * scale);
    }
}

/// **Coming soon.** Signed distance between two geoms up to `cutoff`, and the closest
/// points (`mj_geomDistance`).
#[cfg(feature = "planned")]
pub fn geom_distance(
    model: &Model,
    data: &Data,
    geom1: usize,
    geom2: usize,
    cutoff: f64,
) -> (f64, [Vec3; 2]) {
    let _ = (model, data, geom1, geom2, cutoff);
    crate::planned::not_yet("geom_distance")
}

/// **Coming soon.** Find actuators' length ranges by simulating (`mj_setLengthRange`),
/// what muscles need when the file does not give `lengthrange`.
#[cfg(feature = "planned")]
pub fn set_length_range(model: &mut Model, actuator: usize) -> Result<(), String> {
    let _ = (model, actuator);
    crate::planned::not_yet("set_length_range")
}

/// **Coming soon.** Recompute what the model derives from its parameters, after you change
/// them (`mj_setConst`): `qpos0`-dependent lengths, `acc0`, equality reference poses.
#[cfg(feature = "planned")]
pub fn set_const(model: &mut Model) {
    let _ = model;
    crate::planned::not_yet("set_const")
}

/// **Coming soon.** The first half of `step`: everything up to the forces that depend on
/// controls (`mj_step1`). Set `ctrl` from the state, then call `step2`: one step, with
/// the controller reading the state the step uses.
#[cfg(feature = "planned")]
pub fn step1(model: &Model, data: &mut Data) {
    let _ = (model, data);
    crate::planned::not_yet("step1")
}

/// **Coming soon.** The rest of the step (`mj_step2`; Euler and implicit integrators).
#[cfg(feature = "planned")]
pub fn step2(model: &Model, data: &mut Data) {
    let _ = (model, data);
    crate::planned::not_yet("step2")
}

/// The stages of the pipeline (MuJoCo's `mjtStage`).
#[cfg(feature = "planned")]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Stage {
    None,
    Position,
    Velocity,
    Acceleration,
}

/// **Coming soon.** `forward` skipping the stages up to `skip`, whose results are already
/// in `data`, and optionally the sensors (`mj_forwardSkip`): cheap re-evaluation after
/// changing only velocities or controls.
#[cfg(feature = "planned")]
pub fn forward_skip(model: &Model, data: &mut Data, skip: Stage, skip_sensor: bool) {
    let _ = (model, data, skip, skip_sensor);
    crate::planned::not_yet("forward_skip")
}

/// **Coming soon.** The same for `inverse` (`mj_inverseSkip`).
#[cfg(feature = "planned")]
pub fn inverse_skip(model: &Model, data: &mut Data, skip: Stage, skip_sensor: bool) {
    let _ = (model, data, skip, skip_sensor);
    crate::planned::not_yet("inverse_skip")
}

/// **Coming soon.** Run `inverse` on `forward`'s result and report how far apart they are
/// (`mj_compareFwdInv`; MuJoCo's `fwdinv` flag): a check of the solver's accuracy.
#[cfg(feature = "planned")]
pub fn compare_fwd_inv(model: &Model, data: &mut Data) -> [f64; 2] {
    let _ = (model, data);
    crate::planned::not_yet("compare_fwd_inv")
}

/// **Coming soon.** Many rays from one point at once, sharing the scene (`mj_multiRay`):
/// `(distance, geom)` per direction, `None` where nothing is hit within `cutoff`.
#[cfg(feature = "planned")]
pub fn multi_ray(
    model: &Model,
    data: &Data,
    origin: Vec3,
    dirs: &[Vec3],
    exclude_body: Option<usize>,
    cutoff: f64,
) -> Vec<Option<(f64, usize)>> {
    let _ = (model, data, origin, dirs, exclude_body, cutoff);
    crate::planned::not_yet("multi_ray")
}

/// **Coming soon.** Add a contact by hand before the solve (`mj_addContact`), for contacts
/// found by your own collision code.
#[cfg(feature = "planned")]
pub fn add_contact(model: &Model, data: &mut Data, contact: crate::collision::Contact) {
    let _ = (model, data, contact);
    crate::planned::not_yet("add_contact")
}

#[cfg(feature = "planned")]
impl Data {
    /// **Coming soon.** A force and torque (world frame, at the body's centre of mass) applied
    /// to `body` every step until changed (MuJoCo's `xfrc_applied`): pushes, wind on one
    /// body, a perturbation from a GUI. `wrench` is `[force, torque]`.
    pub fn set_xfrc_applied(&mut self, body: usize, wrench: [f64; 6]) {
        let _ = (body, wrench);
        crate::planned::not_yet("Data::set_xfrc_applied")
    }

    #[cfg(feature = "planned")]
    /// **Coming soon.** Switch equality constraint `eq` on or off for this `Data` only
    /// (MuJoCo's `eq_active`, part of the state), e.g. a gripper welding to what it holds.
    pub fn set_eq_active(&mut self, eq: usize, active: bool) {
        let _ = (eq, active);
        crate::planned::not_yet("Data::set_eq_active")
    }
}
