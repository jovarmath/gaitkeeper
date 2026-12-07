//! **Coming soon** (feature `planned`): the state as one vector (MuJoCo's `mj_getState`,
//! `mj_setState`, `mjtState`). Pick which parts with a `StateSpec`; save, restore and copy
//! them without cloning a whole `Data`. What planners, rollouts and recordings use.

use crate::physics::data::Data;
use crate::physics::model::Model;

/// Which parts of the state (MuJoCo's `mjtState` bits).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct StateSpec {
    pub time: bool,
    pub qpos: bool,
    pub qvel: bool,
    pub act: bool,
    /// Control and sensor delay buffers (`physics::history`).
    pub history: bool,
    /// The constraint solver's warm start.
    pub warmstart: bool,
    pub ctrl: bool,
    pub qfrc_applied: bool,
    pub xfrc_applied: bool,
    pub eq_active: bool,
    pub mocap_pos: bool,
    pub mocap_quat: bool,
    pub userdata: bool,
    pub plugin: bool,
    /// Plastic deformation of flexes.
    pub plastic: bool,
}

impl StateSpec {
    /// What evolves by itself: time, qpos, qvel, act, history, plugin and plastic state
    /// (MuJoCo's `mjSTATE_FULLPHYSICS`).
    pub const PHYSICS: Self = Self {
        time: true,
        qpos: true,
        qvel: true,
        act: true,
        history: true,
        warmstart: false,
        ctrl: false,
        qfrc_applied: false,
        xfrc_applied: false,
        eq_active: false,
        mocap_pos: false,
        mocap_quat: false,
        userdata: false,
        plugin: true,
        plastic: true,
    };
    /// What you set: controls, applied forces, active equalities, mocap poses, user data
    /// (MuJoCo's `mjSTATE_USER`).
    pub const INPUTS: Self = Self {
        time: false,
        qpos: false,
        qvel: false,
        act: false,
        history: false,
        warmstart: false,
        ctrl: true,
        qfrc_applied: true,
        xfrc_applied: true,
        eq_active: true,
        mocap_pos: true,
        mocap_quat: true,
        userdata: true,
        plugin: false,
        plastic: false,
    };
    /// Everything `step` reads: the result of a step from it is exactly reproducible
    /// (MuJoCo's `mjSTATE_INTEGRATION`).
    pub const INTEGRATION: Self = Self {
        time: true,
        qpos: true,
        qvel: true,
        act: true,
        history: true,
        warmstart: true,
        ctrl: true,
        qfrc_applied: true,
        xfrc_applied: true,
        eq_active: true,
        mocap_pos: true,
        mocap_quat: true,
        userdata: true,
        plugin: true,
        plastic: true,
    };
}

/// **Coming soon.** How many numbers `spec` takes (`mj_stateSize`).
pub fn state_size(model: &Model, spec: StateSpec) -> usize {
    let _ = (model, spec);
    crate::planned::not_yet("state_size")
}

/// **Coming soon.** Read the state (`mj_getState`).
pub fn get_state(model: &Model, data: &Data, spec: StateSpec) -> Vec<f64> {
    let _ = (model, data, spec);
    crate::planned::not_yet("get_state")
}

/// **Coming soon.** Write it back (`mj_setState`).
pub fn set_state(model: &Model, data: &mut Data, state: &[f64], spec: StateSpec) {
    let _ = (model, data, state, spec);
    crate::planned::not_yet("set_state")
}

/// **Coming soon.** Copy part of one `Data` into another (`mj_copyState`).
pub fn copy_state(model: &Model, from: &Data, to: &mut Data, spec: StateSpec) {
    let _ = (model, from, to, spec);
    crate::planned::not_yet("copy_state")
}
