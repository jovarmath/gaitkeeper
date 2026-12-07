//! **Coming soon** (feature `planned`): MuJoCo's support functions (`mujoco.h`
//! "Support"): the mass matrix as a whole, applied forces, object velocities, contact
//! forces in the contact frame, distances between geoms, masses, the split step, and
//! partial pipelines.

use crate::math::Vec3;
use crate::physics::data::Data;
use crate::physics::model::Model;
use crate::physics::sensor::Frame;

/// **Coming soon.** The dense `nv × nv` mass matrix, row-major (`mj_fullM`).
pub fn full_mass_matrix(model: &Model, data: &Data) -> Vec<f64> {
    let _ = (model, data);
    crate::planned::not_yet("full_mass_matrix")
}

/// **Coming soon.** `M · v` without forming `M` (`mj_mulM`).
pub fn mul_mass(model: &Model, data: &Data, v: &[f64]) -> Vec<f64> {
    let _ = (model, data, v);
    crate::planned::not_yet("mul_mass")
}

/// **Coming soon.** Add the generalized force of a world force and torque applied at
/// `point` on `body` into `qfrc` (`mj_applyFT`).
pub fn apply_ft(
    model: &Model,
    data: &Data,
    force: Vec3,
    torque: Vec3,
    point: Vec3,
    body: usize,
    qfrc: &mut [f64],
) {
    let _ = (model, data, force, torque, point, body, qfrc);
    crate::planned::not_yet("apply_ft")
}

/// **Coming soon.** A frame's 6D velocity `[angular, linear]`, in the world frame or its
/// own (`local`) (`mj_objectVelocity`).
pub fn object_velocity(model: &Model, data: &Data, frame: Frame, local: bool) -> [f64; 6] {
    let _ = (model, data, frame, local);
    crate::planned::not_yet("object_velocity")
}

/// **Coming soon.** Its 6D acceleration (`mj_objectAcceleration`; needs `forward`).
pub fn object_acceleration(model: &Model, data: &Data, frame: Frame, local: bool) -> [f64; 6] {
    let _ = (model, data, frame, local);
    crate::planned::not_yet("object_acceleration")
}

/// **Coming soon.** Signed distance between two geoms up to `cutoff`, and the closest
/// points (`mj_geomDistance`).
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

/// **Coming soon.** Whether a world point is inside a site's volume (`mj_insideSite`).
pub fn inside_site(model: &Model, data: &Data, point: Vec3, site: usize) -> bool {
    let _ = (model, data, point, site);
    crate::planned::not_yet("inside_site")
}

/// **Coming soon.** Total mass (`mj_getTotalmass`).
pub fn total_mass(model: &Model) -> f64 {
    let _ = model;
    crate::planned::not_yet("total_mass")
}

/// **Coming soon.** Scale every body's mass and inertia to a total (`mj_setTotalmass`).
pub fn set_total_mass(model: &mut Model, mass: f64) {
    let _ = (model, mass);
    crate::planned::not_yet("set_total_mass")
}

/// **Coming soon.** Find actuators' length ranges by simulating (`mj_setLengthRange`),
/// what muscles need when the file does not give `lengthrange`.
pub fn set_length_range(model: &mut Model, actuator: usize) -> Result<(), String> {
    let _ = (model, actuator);
    crate::planned::not_yet("set_length_range")
}

/// **Coming soon.** Recompute what the model derives from its parameters, after you change
/// them (`mj_setConst`): `qpos0`-dependent lengths, `acc0`, equality reference poses.
pub fn set_const(model: &mut Model) {
    let _ = model;
    crate::planned::not_yet("set_const")
}

/// **Coming soon.** The first half of `step`: everything up to the forces that depend on
/// controls (`mj_step1`). Set `ctrl` from the state, then call `step2`: one step, with
/// the controller reading the state the step uses.
pub fn step1(model: &Model, data: &mut Data) {
    let _ = (model, data);
    crate::planned::not_yet("step1")
}

/// **Coming soon.** The rest of the step (`mj_step2`; Euler and implicit integrators).
pub fn step2(model: &Model, data: &mut Data) {
    let _ = (model, data);
    crate::planned::not_yet("step2")
}

/// The stages of the pipeline (MuJoCo's `mjtStage`).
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
pub fn forward_skip(model: &Model, data: &mut Data, skip: Stage, skip_sensor: bool) {
    let _ = (model, data, skip, skip_sensor);
    crate::planned::not_yet("forward_skip")
}

/// **Coming soon.** The same for `inverse` (`mj_inverseSkip`).
pub fn inverse_skip(model: &Model, data: &mut Data, skip: Stage, skip_sensor: bool) {
    let _ = (model, data, skip, skip_sensor);
    crate::planned::not_yet("inverse_skip")
}

/// **Coming soon.** Run `inverse` on `forward`'s result and report how far apart they are
/// (`mj_compareFwdInv`; MuJoCo's `fwdinv` flag): a check of the solver's accuracy.
pub fn compare_fwd_inv(model: &Model, data: &mut Data) -> [f64; 2] {
    let _ = (model, data);
    crate::planned::not_yet("compare_fwd_inv")
}

/// **Coming soon.** Many rays from one point at once, sharing the scene (`mj_multiRay`):
/// `(distance, geom)` per direction, `None` where nothing is hit within `cutoff`.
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
pub fn add_contact(model: &Model, data: &mut Data, contact: crate::collision::Contact) {
    let _ = (model, data, contact);
    crate::planned::not_yet("add_contact")
}

impl Data {
    /// **Coming soon.** A force and torque (world frame, at the body's centre of mass) applied
    /// to `body` every step until changed (MuJoCo's `xfrc_applied`): pushes, wind on one
    /// body, a perturbation from a GUI. `wrench` is `[force, torque]`.
    pub fn set_xfrc_applied(&mut self, body: usize, wrench: [f64; 6]) {
        let _ = (body, wrench);
        crate::planned::not_yet("Data::set_xfrc_applied")
    }

    /// **Coming soon.** Switch equality constraint `eq` on or off for this `Data` only
    /// (MuJoCo's `eq_active`, part of the state), e.g. a gripper welding to what it holds.
    pub fn set_eq_active(&mut self, eq: usize, active: bool) {
        let _ = (eq, active);
        crate::planned::not_yet("Data::set_eq_active")
    }
}
