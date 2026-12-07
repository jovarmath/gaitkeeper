//! Cameras on the model (MuJoCo's `<camera>`), and the images they see.
//!
//! A camera is a site (it moves with its body) with a vertical field of view. As in MuJoCo
//! it looks along its frame's −z axis, with +y up in the picture.
//!
//! `depth_image` needs no GPU: it casts one ray per pixel (`ray::Scene`), so it runs
//! anywhere, in parallel training threads too, and its distances are exact. It gives the
//! depth along the optical axis (what depth cameras and MuJoCo's depth rendering report)
//! and which body each pixel sees (segmentation). Colour pictures come from the studio's
//! renderer (`ui::camera`, feature `studio`).
//!
//! The level ground (`model.ground`) is unbounded for cameras and rays; MuJoCo bounds a
//! plane by its size there (only `size="0 0 …"` planes are unbounded in both).
//!
//! ```
//! use gaitkeeper::{Data, Model, forward, physics::camera};
//! let mut model = Model::new(0.002);
//! model.ground = Some(Default::default());
//! // 1 m up, looking straight down (the default orientation looks along −z).
//! let cam = model.add_camera("down", gaitkeeper::WORLD, [0.0, 0.0, 1.0], [1.0, 0.0, 0.0, 0.0], 60.0);
//! let mut data = Data::new(&model);
//! forward(&model, &mut data);
//! let img = camera::depth_image(&model, &data, cam, 32, 24);
//! assert_eq!(img.depth.len(), 32 * 24);
//! // Every pixel sees the floor 1 m away along the optical axis.
//! assert!(img.depth.iter().all(|d| (d - 1.0).abs() < 1e-6));
//! ```

use crate::math::*;
use crate::physics::data::Data;
use crate::physics::model::Model;
use crate::physics::ray::Scene;
use crate::physics::sensor::{Frame, frame_pose};

/// The model's cameras (see `Model::add_camera`).
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Cameras {
    pub name: Vec<String>,
    /// The site that carries each camera.
    pub site: Vec<usize>,
    /// Vertical field of view, degrees.
    pub fovy: Vec<f64>,
}

impl Cameras {
    pub fn len(&self) -> usize {
        self.name.len()
    }

    pub fn is_empty(&self) -> bool {
        self.name.is_empty()
    }
}

impl Model {
    /// Add a camera on `body` at `pos`/`quat` (body frame), looking along its −z axis with
    /// +y up, `fovy` degrees of vertical field of view. Returns its index.
    pub fn add_camera(
        &mut self,
        name: &str,
        body: usize,
        pos: Vec3,
        quat: [f64; 4],
        fovy: f64,
    ) -> usize {
        assert!(
            fovy > 0.0 && fovy < 180.0,
            "camera '{name}': fovy must be between 0 and 180 degrees"
        );
        let site = self.add_site(
            &format!("camera:{name}"),
            body,
            pos,
            quat,
            crate::physics::sensor::SiteShape::Box,
            [0.01, 0.01, 0.01],
        );
        let c = &mut self.cameras;
        c.name.push(name.to_string());
        c.site.push(site);
        c.fovy.push(fovy);
        c.len() - 1
    }

    /// The camera called `name`.
    pub fn camera_id(&self, name: &str) -> Option<usize> {
        self.cameras.name.iter().position(|n| n == name)
    }
}

/// **Coming soon** (feature `planned`): how a camera moves (MuJoCo's camera `mode`). Now
/// every camera is `Fixed` to its body.
///
/// Plan: the camera's pose is computed in `forward` from its mode, so sensors on its site,
/// `depth_image` and colour rendering all follow; MJCF `mode` and `target` read into it.
#[cfg(feature = "planned")]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum CameraMode {
    /// Moves and turns with its body.
    #[default]
    Fixed,
    /// Keeps its offset from the body in the world frame, without turning (a chase camera).
    Track,
    /// As `Track`, following the centre of mass of the body's subtree.
    TrackCom,
    /// Stays on its body, turned to look at another body.
    TargetBody(usize),
    /// As `TargetBody`, looking at that body's subtree's centre of mass.
    TargetBodyCom(usize),
}

/// **Coming soon** (feature `planned`): how a camera maps the world to its picture
/// (MuJoCo's `mjtProjection`).
#[cfg(feature = "planned")]
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub enum Projection {
    #[default]
    Perspective,
    /// Parallel rays; `fovy` is then the picture's height in metres.
    Orthographic,
    /// A fisheye lens (Kannala-Brandt model, coefficients `k`).
    Fisheye { k: [f64; 4] },
}

/// **Coming soon** (feature `planned`): a camera's lens as a real camera's datasheet gives
/// it (MuJoCo's `focal`, `principal`, `sensorsize`, `resolution`), instead of `fovy`.
#[cfg(feature = "planned")]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Intrinsics {
    /// Focal length (m), x and y.
    pub focal: [f64; 2],
    /// Principal point offset (m).
    pub principal: [f64; 2],
    /// Sensor size (m).
    pub sensor_size: [f64; 2],
    /// Pixels.
    pub resolution: [usize; 2],
}

/// **Coming soon** (feature `planned`): each pixel's surface normal (camera frame) and
/// distance along its ray (not along the axis), as MuJoCo 4's camera outputs `normal` and
/// `dist`.
#[cfg(feature = "planned")]
pub fn normal_image(
    model: &Model,
    data: &Data,
    cam: usize,
    width: usize,
    height: usize,
) -> (Vec<[f32; 3]>, Vec<f32>) {
    let _ = (model, data, cam, width, height);
    crate::planned::not_yet("normal_image")
}

#[cfg(feature = "planned")]
impl Model {
    /// **Coming soon.**
    pub fn set_camera_projection(&mut self, cam: usize, projection: Projection) {
        let _ = (cam, projection);
        crate::planned::not_yet("Model::set_camera_projection")
    }

    /// **Coming soon.**
    pub fn set_camera_intrinsics(&mut self, cam: usize, intrinsics: Intrinsics) {
        let _ = (cam, intrinsics);
        crate::planned::not_yet("Model::set_camera_intrinsics")
    }

    /// **Coming soon.** Set how camera `cam` moves.
    pub fn set_camera_mode(&mut self, cam: usize, mode: CameraMode) {
        let _ = (cam, mode);
        crate::planned::not_yet("Model::set_camera_mode")
    }
}

/// Where camera `cam` is (world frame) and how it is turned, at `data`'s positions:
/// `(position, orientation)`; it looks along the orientation's −z, +y up.
pub fn camera_pose(model: &Model, data: &Data, cam: usize) -> (Vec3, [f64; 4]) {
    let (_, pos, quat) = frame_pose(model, data, Frame::Site(model.cameras.site[cam]));
    (pos, quat)
}

/// What a camera sees without colour: rows top to bottom, `width × height` pixels.
#[derive(Debug, Clone, PartialEq)]
pub struct DepthImage {
    pub width: usize,
    pub height: usize,
    /// Distance along the optical axis (m) to what each pixel sees; `f32::INFINITY` where
    /// it sees nothing.
    pub depth: Vec<f32>,
    /// The body each pixel sees (`WORLD` for the ground and static terrain); `u32::MAX`
    /// where it sees nothing.
    pub body: Vec<u32>,
}

impl DepthImage {
    /// The depth at column `x`, row `y` (0 = top).
    pub fn at(&self, x: usize, y: usize) -> f32 {
        self.depth[y * self.width + x]
    }
}

/// The depth image of camera `cam` (`width × height`, square pixels), at `data`'s
/// positions (after `forward` or `step`). The camera's own body is not seen (as a
/// rangefinder ignores its own). Rows run in parallel.
pub fn depth_image(
    model: &Model,
    data: &Data,
    cam: usize,
    width: usize,
    height: usize,
) -> DepthImage {
    use rayon::prelude::*;
    let (pos, quat) = camera_pose(model, data, cam);
    let body = model.sites.body[model.cameras.site[cam]];
    let exclude = (body != crate::WORLD).then_some(body);
    let scene = Scene::new(model, data, exclude);
    let (w, h) = (width as f64, height as f64);
    let ty = (0.5 * model.cameras.fovy[cam].to_radians()).tan();
    let tx = ty * w / h;
    let mut depth = vec![f32::INFINITY; width * height];
    let mut seen = vec![u32::MAX; width * height];
    depth
        .par_chunks_mut(width.max(1))
        .zip(seen.par_chunks_mut(width.max(1)))
        .enumerate()
        .for_each(|(y, (drow, brow))| {
            let v = (1.0 - 2.0 * (y as f64 + 0.5) / h) * ty;
            for x in 0..width {
                let u = (2.0 * (x as f64 + 0.5) / w - 1.0) * tx;
                // In the camera frame (u, v, −1): a hit's distance along this vector is
                // its depth along the optical axis.
                let dir = quat_rotate(quat, [u, v, -1.0]);
                if let Some(hit) = scene.cast(model, pos, dir) {
                    drow[x] = hit.dist as f32;
                    brow[x] = hit.body as u32;
                }
            }
        });
    DepthImage {
        width,
        height,
        depth,
        body: seen,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{BodyDesc, JointKind, WORLD, forward};

    #[test]
    fn a_camera_sees_a_box_on_the_floor_where_it_is() {
        // A camera 2 m up looking down; a 0.2 m cube on the floor, 0.5 m to the camera's
        // right (+x is right in the picture for this orientation).
        let mut model = Model::new(0.002);
        model.ground = Some(Default::default());
        let b = model.add_body(
            "box",
            WORLD,
            BodyDesc {
                mass: 1.0,
                inertia: [0.01; 3],
                ..Default::default()
            },
        );
        model.add_joint(b, JointKind::Free, [0.0, 0.0, 1.0]);
        model.add_geom_box(b, [0.0; 3], [1.0, 0.0, 0.0, 0.0], [0.1; 3]);
        model.qpos0[..3].copy_from_slice(&[0.5, 0.0, 0.1]);
        let cam = model.add_camera("top", WORLD, [0.0, 0.0, 2.0], [1.0, 0.0, 0.0, 0.0], 90.0);
        let mut data = Data::new(&model);
        forward(&model, &mut data);
        let img = depth_image(&model, &data, cam, 80, 80);
        // 90° field of view from 2 m up: the picture spans ±2 m on the floor, 25 px/m.
        // The centre pixel sees the floor; the cube top (1.8 m away) is at x ≈ 40 + 12.5.
        assert!((img.at(40, 40) - 2.0).abs() < 1e-5);
        assert_eq!(img.body[40 * 80 + 40], WORLD as u32);
        assert!((img.at(52, 40) - 1.8).abs() < 1e-5, "{}", img.at(52, 40));
        assert_eq!(img.body[40 * 80 + 52], b as u32);
        // Up in the picture is +y: the cube is not seen above or below its own rows.
        assert!((img.at(52, 30) - 2.0).abs() < 1e-5);
        // As many cube pixels as its 0.2 m top spans: at 1.8 m the picture is 3.6 m
        // across 80 px, so 4.4 px a side, about 20 pixels (plus a sliver of a side face).
        let n = img.body.iter().filter(|&&x| x == b as u32).count();
        assert!((16..=26).contains(&n), "{n} pixels");
    }

    #[test]
    fn a_camera_on_a_moving_body_moves_with_it_and_ignores_its_body() {
        let mut model = Model::new(0.002);
        model.ground = Some(Default::default());
        let b = model.add_body(
            "head",
            WORLD,
            BodyDesc {
                mass: 1.0,
                inertia: [0.01; 3],
                ..Default::default()
            },
        );
        model.add_joint(b, JointKind::Slide, [0.0, 0.0, 1.0]);
        model.add_geom_box(b, [0.0; 3], [1.0, 0.0, 0.0, 0.0], [0.2; 3]);
        // Inside its own box, looking down: the box is not seen, the floor is.
        let cam = model.add_camera("eye", b, [0.0; 3], [1.0, 0.0, 0.0, 0.0], 30.0);
        let mut data = Data::new(&model);
        data.qpos[0] = 1.5;
        forward(&model, &mut data);
        assert_eq!(model.camera_id("eye"), Some(cam));
        let img = depth_image(&model, &data, cam, 9, 9);
        assert!((img.at(4, 4) - 1.5).abs() < 1e-5, "{}", img.at(4, 4));
        data.qpos[0] = 0.7;
        forward(&model, &mut data);
        let img = depth_image(&model, &data, cam, 9, 9);
        assert!((img.at(4, 4) - 0.7).abs() < 1e-5);
    }
}
