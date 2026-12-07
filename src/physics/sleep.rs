//! **Coming soon** (feature `planned`): sleeping (MuJoCo's `sleep` flag and
//! `mjtSleepPolicy`). Trees of bodies at rest stop being simulated until something touches
//! them, so a scene with many resting objects costs what its moving parts cost.

use crate::physics::data::Data;
use crate::physics::model::Model;

/// May a tree sleep (MuJoCo's `mjtSleepPolicy`, user choices).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SleepPolicy {
    /// Decided by the model (trees with actuators or tendons to moving trees never sleep).
    #[default]
    Auto,
    Never,
    Allowed,
    /// Starts asleep.
    Init,
}

/// Whether a tree is moving (MuJoCo's `mjtSleepState`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SleepState {
    Static,
    Asleep,
    Awake,
}

impl Model {
    /// **Coming soon.** The sleep policy of the tree `body` belongs to.
    pub fn set_sleep_policy(&mut self, body: usize, policy: SleepPolicy) {
        let _ = (body, policy);
        crate::planned::not_yet("Model::set_sleep_policy")
    }
    /// **Coming soon.** Speed below which a tree may fall asleep (MuJoCo's `sleep_tolerance`).
    pub fn set_sleep_tolerance(&mut self, tolerance: f64) {
        let _ = tolerance;
        crate::planned::not_yet("Model::set_sleep_tolerance")
    }
}

/// **Coming soon.** Whether `body`'s tree is asleep.
pub fn sleep_state(model: &Model, data: &Data, body: usize) -> SleepState {
    let _ = (model, data, body);
    crate::planned::not_yet("sleep_state")
}

/// **Coming soon.** Wake `body`'s tree.
pub fn wake(model: &Model, data: &mut Data, body: usize) {
    let _ = (model, data, body);
    crate::planned::not_yet("wake")
}
