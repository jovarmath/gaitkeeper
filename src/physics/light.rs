//! **Coming soon** (feature `planned`): lights (MuJoCo's `<light>`): spot, directional,
//! point and image-based, on bodies, with MuJoCo's camera modes (`CameraMode`), used by
//! colour rendering and the studio.

use crate::math::Vec3;
use crate::physics::model::Model;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum LightKind {
    #[default]
    Spot,
    Directional,
    Point,
    /// Lighting from an environment texture.
    Image,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Light {
    pub kind: LightKind,
    /// In the body's frame.
    pub pos: Vec3,
    pub dir: Vec3,
    pub diffuse: [f32; 3],
    pub specular: [f32; 3],
    pub ambient: [f32; 3],
    /// Attenuation: constant, linear, quadratic.
    pub attenuation: [f32; 3],
    /// Spot cutoff (degrees) and exponent.
    pub cutoff: f32,
    pub exponent: f32,
    pub cast_shadow: bool,
    /// Range of influence (m), 0 for unlimited.
    pub range: f32,
    pub intensity: f32,
}

impl Default for Light {
    fn default() -> Self {
        Self {
            kind: LightKind::Spot,
            pos: [0.0, 0.0, 0.0],
            dir: [0.0, 0.0, -1.0],
            diffuse: [0.7; 3],
            specular: [0.3; 3],
            ambient: [0.0; 3],
            attenuation: [1.0, 0.0, 0.0],
            cutoff: 45.0,
            exponent: 10.0,
            cast_shadow: true,
            range: 0.0,
            intensity: 0.0,
        }
    }
}

impl Model {
    /// **Coming soon.** Add a light on `body`. Returns its index.
    pub fn add_light(&mut self, name: &str, body: usize, light: Light) -> usize {
        let _ = (name, body, light);
        crate::planned::not_yet("Model::add_light")
    }
}
