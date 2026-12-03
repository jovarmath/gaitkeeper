use crate::model::{JointKind, Model};

/// Everything that changes while a simulation runs.
/// Crate one with `Data::new(&model)`; all memory is allocated here, once.
///

#[derive(Debug, Clone, PartialEq)]
pub struct Data {
    /// Simulation time in seconds.
    pub time: f64,

    /// Joint positions, length `model.nq`
    pub qpos: Vec<f64>,
    pub qvel: Vec<f64>,
    pub qacc: Vec<f64>,
    pub xpos: Vec<[f64; 3]>,
    pub xquat: Vec<[f64; 4]>,
}
