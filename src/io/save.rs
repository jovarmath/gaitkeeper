//! **Coming soon** (feature `planned`): writing models (MuJoCo's `mj_saveXML`,
//! `mj_saveModel`, `mj_loadModel`). MJCF out, readable by MuJoCo and by gaitkeeper; and a
//! binary form that loads without parsing or compiling, for fast startup of many
//! training processes.

use crate::physics::model::Model;

/// **Coming soon.** The model as MJCF text.
pub fn save_mjcf(model: &Model) -> Result<String, String> {
    let _ = model;
    crate::planned::not_yet("save_mjcf")
}

/// **Coming soon.** The model, compiled, as bytes.
pub fn save_binary(model: &Model) -> Vec<u8> {
    let _ = model;
    crate::planned::not_yet("save_binary")
}

/// **Coming soon.**
pub fn load_binary(bytes: &[u8]) -> Result<Model, String> {
    let _ = bytes;
    crate::planned::not_yet("load_binary")
}
