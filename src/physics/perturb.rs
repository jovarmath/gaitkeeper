//! **Coming soon** (feature `planned`): pushing and dragging bodies by hand, as MuJoCo's
//! viewer does (`mjvPerturb`, `mjv_applyPerturbForce`, `mjv_applyPerturbPose`), as a
//! library API: the studio's Ctrl+drag, for your own tools.

use crate::math::Vec3;
use crate::physics::data::Data;
use crate::physics::model::Model;

/// A body pulled towards a reference pose by a spring scaled by its mass.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Perturb {
    pub body: usize,
    /// Where it is pulled to, and how it is turned.
    pub ref_pos: Vec3,
    pub ref_quat: [f64; 4],
    /// The grabbed point, in the body's frame.
    pub local_pos: Vec3,
    pub translate: bool,
    pub rotate: bool,
    /// Spring scale (1: MuJoCo's).
    pub scale: f64,
}

/// **Coming soon.** Put the perturbation's spring force into `data.xfrc_applied`.
pub fn apply_perturb_force(model: &Model, data: &mut Data, p: &Perturb) {
    let _ = (model, data, p);
    crate::planned::not_yet("apply_perturb_force")
}

/// **Coming soon.** Move a mocap or free body straight to the reference pose (paused
/// editing).
pub fn apply_perturb_pose(model: &Model, data: &mut Data, p: &Perturb, paused: bool) {
    let _ = (model, data, p, paused);
    crate::planned::not_yet("apply_perturb_pose")
}
