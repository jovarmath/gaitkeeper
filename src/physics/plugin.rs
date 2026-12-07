//! **Coming soon** (feature `planned`): plugins, your own physics inside the step (MuJoCo's
//! engine plugins).
//!
//! Plan: a plugin is a Rust value implementing `Plugin`, added to the model. At fixed points
//! of every `forward` it may add passive forces (springs, custom friction, soft-body
//! elasticity), compute an actuator's force (a motor model, a learned actuator network) or
//! write a sensor's reading. It has its own state in `Data` (`plugin_state`), saved and
//! restored with everything else, so rewinding, finite differences and batches work.
//! Plugins are plain Rust (no dynamic libraries): share one across models with `Arc`.
//! MuJoCo's built-in ones (elasticity, actuator PID, SDF collisions) come as ready-made
//! plugins where the core does not already cover them.
//!
//! ```no_run
//! use gaitkeeper::{Data, Model, physics::plugin::Plugin};
//! use std::sync::Arc;
//!
//! /// Air resistance growing with the square of speed, on every DOF.
//! struct Drag(f64);
//!
//! impl Plugin for Drag {
//!     fn name(&self) -> &str { "drag" }
//!     fn passive(&self, _: &Model, data: &Data, _: &[f64], qfrc: &mut [f64]) {
//!         for (f, v) in qfrc.iter_mut().zip(&data.qvel) {
//!             *f -= self.0 * v * v.abs();
//!         }
//!     }
//! }
//!
//! let mut model = gaitkeeper::models::pendulum_chain(1, 1e-3);
//! model.add_plugin(Arc::new(Drag(0.1)));
//! ```

use crate::physics::data::Data;
use crate::physics::model::Model;

/// Your own physics, called during `forward`. Every method has a default that does nothing.
pub trait Plugin: Send + Sync {
    fn name(&self) -> &str;
    /// Numbers of state this plugin keeps in `Data` (integrated or set by `advance`).
    fn state_size(&self) -> usize {
        0
    }
    /// Initial state.
    fn reset(&self, _model: &Model, _state: &mut [f64]) {}
    /// Add passive forces (generalized coordinates) into `qfrc`, after positions and
    /// velocities are known.
    fn passive(&self, _model: &Model, _data: &Data, _state: &[f64], _qfrc: &mut [f64]) {}
    /// The force of actuator `actuator`, for actuators that name this plugin.
    fn actuator_force(
        &self,
        _model: &Model,
        _data: &Data,
        _state: &[f64],
        _actuator: usize,
    ) -> f64 {
        0.0
    }
    /// Write sensor `sensor`'s reading, for sensors that name this plugin.
    fn sensor(
        &self,
        _model: &Model,
        _data: &Data,
        _state: &[f64],
        _sensor: usize,
        _out: &mut [f64],
    ) {
    }
    /// Move the state on by one step (after the integrator).
    fn advance(&self, _model: &Model, _data: &Data, _state: &mut [f64]) {}
    /// Set controls inside the step (MuJoCo's `mjcb_control`), after positions and
    /// velocities are known and before actuation.
    fn control(&self, _model: &Model, _data: &Data, _state: &[f64], _ctrl: &mut [f64]) {}
    /// Activation dynamics, gain and bias of actuators of type `ActuatorDyn::User`
    /// (MuJoCo's `mjcb_act_dyn`, `mjcb_act_gain`, `mjcb_act_bias`).
    fn act_dyn(&self, _model: &Model, _data: &Data, _actuator: usize) -> f64 {
        0.0
    }
    fn act_gain(&self, _model: &Model, _data: &Data, _actuator: usize) -> f64 {
        0.0
    }
    fn act_bias(&self, _model: &Model, _data: &Data, _actuator: usize) -> f64 {
        0.0
    }
    /// Reject contacts before they are solved (MuJoCo's `mjcb_contactfilter`): false drops it.
    fn contact_filter(
        &self,
        _model: &Model,
        _data: &Data,
        _contact: &crate::collision::Contact,
    ) -> bool {
        true
    }
}

/// A shape given by its signed distance function (MuJoCo's SDF plugins, `GeomShape::Sdf`):
/// negative inside. Collided by MuJoCo's gradient descent; rays march along it.
pub trait Sdf: Send + Sync {
    /// Signed distance at `p` (the geom's frame).
    fn distance(&self, p: [f64; 3]) -> f64;
    /// Its gradient at `p` (default: central differences).
    fn gradient(&self, p: [f64; 3]) -> [f64; 3] {
        let h = 1e-6;
        let mut g = [0.0; 3];
        for (k, gk) in g.iter_mut().enumerate() {
            let (mut a, mut b) = (p, p);
            a[k] += h;
            b[k] -= h;
            *gk = (self.distance(a) - self.distance(b)) / (2.0 * h);
        }
        g
    }
    /// A box `[min, max]` around the shape.
    fn aabb(&self) -> [[f64; 3]; 2];
}

/// What builds plugins from MJCF: `<extension><plugin plugin="name">` and `<plugin
/// instance>` elements look up `name` here, with the element's `<config>` attributes.
#[derive(Default)]
pub struct PluginRegistry {
    #[allow(clippy::type_complexity)]
    makers: Vec<(
        String,
        Box<
            dyn Fn(&[(String, String)]) -> Result<std::sync::Arc<dyn Plugin>, String> + Send + Sync,
        >,
    )>,
}

impl PluginRegistry {
    /// **Coming soon.** Make `name` buildable from MJCF.
    pub fn register(
        &mut self,
        name: &str,
        make: impl Fn(&[(String, String)]) -> Result<std::sync::Arc<dyn Plugin>, String>
        + Send
        + Sync
        + 'static,
    ) {
        let _ = (name, make, &self.makers);
        crate::planned::not_yet("PluginRegistry::register")
    }

    /// **Coming soon.** MuJoCo's own plugins (elasticity: cable, shell, solid, membrane;
    /// actuator: pid; sensor: touch grid; sdf: torus, bolt, nut, bowl, gear), ported.
    pub fn mujoco() -> Self {
        crate::planned::not_yet("PluginRegistry::mujoco")
    }
}

impl Model {
    /// **Coming soon.** Add a signed-distance shape for `GeomShape::Sdf`. Returns its index.
    pub fn add_sdf(&mut self, sdf: std::sync::Arc<dyn Sdf>) -> usize {
        let _ = sdf;
        crate::planned::not_yet("Model::add_sdf")
    }
}

impl Model {
    /// **Coming soon.** Add a plugin; it runs every `forward`. Returns its index.
    pub fn add_plugin(&mut self, plugin: std::sync::Arc<dyn Plugin>) -> usize {
        let _ = plugin;
        crate::planned::not_yet("Model::add_plugin")
    }
}
