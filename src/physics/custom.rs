//! **Coming soon** (feature `planned`): what a model carries for your own code (MuJoCo's
//! `<custom>` numeric, text and tuple; `nuserdata`, `body_user` and friends), and
//! keyframes owned by the model (`mj_resetDataKeyframe`, `mj_setKeyframe`). Today the MJCF
//! loader returns keyframes beside the model (`Mjcf::keyframes`).

use crate::io::mjcf::Keyframe;
use crate::physics::data::Data;
use crate::physics::model::Model;

impl Model {
    /// **Coming soon.** A named array of numbers (`<numeric>`).
    pub fn add_numeric(&mut self, name: &str, values: Vec<f64>) -> usize {
        let _ = (name, values);
        crate::planned::not_yet("Model::add_numeric")
    }
    /// **Coming soon.** A named string (`<text>`).
    pub fn add_text(&mut self, name: &str, text: &str) -> usize {
        let _ = (name, text);
        crate::planned::not_yet("Model::add_text")
    }
    /// **Coming soon.** A named list of (object kind, object index, number) (`<tuple>`).
    pub fn add_tuple(
        &mut self,
        name: &str,
        items: Vec<(crate::io::spec::ObjectKind, usize, f64)>,
    ) -> usize {
        let _ = (name, items);
        crate::planned::not_yet("Model::add_tuple")
    }
    /// **Coming soon.** Numbers per `Data` for your own use (`nuserdata`), part of the state.
    pub fn set_userdata_size(&mut self, n: usize) {
        let _ = n;
        crate::planned::not_yet("Model::set_userdata_size")
    }
    /// **Coming soon.** Add a keyframe to the model. Returns its index.
    pub fn add_keyframe(&mut self, key: Keyframe) -> usize {
        let _ = key;
        crate::planned::not_yet("Model::add_keyframe")
    }
}

/// **Coming soon.** Reset `data` to keyframe `key` (`mj_resetDataKeyframe`).
pub fn reset_to_keyframe(model: &Model, data: &mut Data, key: usize) {
    let _ = (model, data, key);
    crate::planned::not_yet("reset_to_keyframe")
}

/// **Coming soon.** Store `data`'s state as keyframe `key` (`mj_setKeyframe`).
pub fn set_keyframe(model: &mut Model, data: &Data, key: usize) {
    let _ = (model, data, key);
    crate::planned::not_yet("set_keyframe")
}
