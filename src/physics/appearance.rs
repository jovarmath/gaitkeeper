//! **Coming soon** (feature `planned`): how things look, as MuJoCo describes it: textures
//! (2D, cube, skybox; from files or built in: checker, gradient, flat), materials (PBR:
//! colour, metallic, roughness, emission, normal maps), and skins (meshes deformed by
//! bones, drawn over bodies). Used by the studio and colour cameras; MJCF `<texture>`,
//! `<material>` and `<skin>` read into them.

use crate::physics::model::Model;

#[derive(Debug, Clone, PartialEq)]
pub enum TextureSource {
    /// An image file (PNG, or six for a cube).
    File(String),
    /// MuJoCo's built-in patterns.
    Checker {
        rgb1: [f32; 3],
        rgb2: [f32; 3],
        size: [u32; 2],
    },
    Gradient {
        rgb1: [f32; 3],
        rgb2: [f32; 3],
        size: [u32; 2],
    },
    Flat {
        rgb1: [f32; 3],
        size: [u32; 2],
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TextureKind {
    TwoD,
    Cube,
    Skybox,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Material {
    pub rgba: [f32; 4],
    pub texture: Option<usize>,
    pub texrepeat: [f32; 2],
    pub emission: f32,
    pub specular: f32,
    pub shininess: f32,
    pub reflectance: f32,
    pub metallic: f32,
    pub roughness: f32,
    pub normal_map: Option<usize>,
}

/// A skin bone: the body it follows, its bind pose (position, quaternion), and the
/// vertices it moves with their weights.
#[derive(Debug, Clone, PartialEq)]
pub struct Bone {
    pub body: usize,
    pub bind_pos: [f64; 3],
    pub bind_quat: [f64; 4],
    pub weights: Vec<(u32, f32)>,
}

impl Model {
    /// **Coming soon.**
    pub fn add_texture(&mut self, name: &str, kind: TextureKind, source: TextureSource) -> usize {
        let _ = (name, kind, source);
        crate::planned::not_yet("Model::add_texture")
    }
    /// **Coming soon.**
    pub fn add_material(&mut self, name: &str, material: Material) -> usize {
        let _ = (name, material);
        crate::planned::not_yet("Model::add_material")
    }
    /// **Coming soon.** A skin: `vertices` and `faces`, each vertex moved by bones.
    pub fn add_skin(
        &mut self,
        name: &str,
        vertices: Vec<[f32; 3]>,
        faces: Vec<[u32; 3]>,
        bones: Vec<Bone>,
    ) -> usize {
        let _ = (name, vertices, faces, bones);
        crate::planned::not_yet("Model::add_skin")
    }
}
