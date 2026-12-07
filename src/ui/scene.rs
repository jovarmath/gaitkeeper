//! **Coming soon** (feature `planned`): what to draw, without drawing it (MuJoCo's
//! `mjvScene`, `mjv_updateScene`). A flat list of shapes with poses and colours (bodies,
//! and optionally contact points and forces, frames, centres of mass, inertia boxes,
//! joints, actuators, tendons, flexes, skins, lights, cameras), for your own renderer,
//! a web viewer, or a file. The studio will use it too.

use crate::physics::data::Data;
use crate::physics::model::Model;

/// Shapes a scene can hold (MuJoCo's `mjtGeom`, decorations included).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SceneShape {
    Plane,
    HField,
    Sphere,
    Capsule,
    Ellipsoid,
    Cylinder,
    Box,
    Mesh(usize),
    Sdf(usize),
    Arrow,
    Arrow1,
    Arrow2,
    Line,
    LineBox,
    Flex(usize),
    Skin(usize),
    Label,
    Triangle,
    Disc,
}

#[derive(Debug, Clone, PartialEq)]
pub struct SceneGeom {
    pub shape: SceneShape,
    pub size: [f32; 3],
    pub pos: [f32; 3],
    /// Rotation, row-major.
    pub mat: [f32; 9],
    pub rgba: [f32; 4],
    pub material: Option<usize>,
    /// The body it belongs to, for selection.
    pub body: Option<usize>,
    pub label: Option<String>,
}

/// What to include besides the bodies (MuJoCo's `mjvOption` flags).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct SceneOptions {
    pub contact_points: bool,
    pub contact_forces: bool,
    pub frames: bool,
    pub com: bool,
    pub inertia: bool,
    pub joints: bool,
    pub actuators: bool,
    pub tendons: bool,
    pub flexes: bool,
    pub skins: bool,
    pub lights: bool,
    pub cameras: bool,
    pub collision_shapes: bool,
    /// Hide geoms of these groups (MuJoCo's geom `group`, 0–5).
    pub hidden_groups: [bool; 6],
}

/// **Coming soon.** Everything to draw at `data`'s state.
pub fn build_scene(model: &Model, data: &Data, opts: &SceneOptions) -> Vec<SceneGeom> {
    let _ = (model, data, opts);
    crate::planned::not_yet("build_scene")
}

/// **Coming soon.** Which body a ray from `origin` along `dir` hits first in the drawn
/// scene, and where (MuJoCo's `mjv_select`).
pub fn select(
    model: &Model,
    data: &Data,
    opts: &SceneOptions,
    origin: [f64; 3],
    dir: [f64; 3],
) -> Option<(usize, [f64; 3])> {
    let _ = (model, data, opts, origin, dir);
    crate::planned::not_yet("select")
}
