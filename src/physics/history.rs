//! **Coming soon** (feature `planned`): delays inside the model (MuJoCo 4's control and
//! sensor history: actuator `delay`, sensor `delay`/`interval`, `mj_readCtrl`,
//! `mj_readSensor`). A command reaches the motor `delay` seconds after it is set; a sensor
//! reports what it measured `delay` seconds ago, refreshed every `interval`. Part of the
//! state (`StateSpec::history`), so rewinding and derivatives see it.
//!
//! `train::realism` already delays and corrupts observations and commands around a
//! policy; this puts the same delays in the physics, where MJCF files declare them.

use crate::physics::data::Data;
use crate::physics::model::Model;

/// How a delayed value between samples is read.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Interp {
    /// The latest sample at or before the time.
    #[default]
    Hold,
    Linear,
}

impl Model {
    /// **Coming soon.** Delay actuator `i`'s control by `delay` seconds.
    pub fn set_actuator_delay(&mut self, i: usize, delay: f64, interp: Interp) {
        let _ = (i, delay, interp);
        crate::planned::not_yet("Model::set_actuator_delay")
    }
    /// **Coming soon.** Delay sensor `s` by `delay` seconds and refresh it every `interval`
    /// seconds (0: every step).
    pub fn set_sensor_delay(&mut self, s: usize, delay: f64, interval: f64) {
        let _ = (s, delay, interval);
        crate::planned::not_yet("Model::set_sensor_delay")
    }
}

/// **Coming soon.** The control actuator `i` sees now (`mj_readCtrl`).
pub fn read_ctrl(model: &Model, data: &Data, i: usize) -> f64 {
    let _ = (model, data, i);
    crate::planned::not_yet("read_ctrl")
}

/// **Coming soon.** Sensor `s`'s reading as reported now (`mj_readSensor`).
pub fn read_sensor(model: &Model, data: &Data, s: usize) -> Vec<f64> {
    let _ = (model, data, s);
    crate::planned::not_yet("read_sensor")
}
