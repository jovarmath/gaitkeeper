//! Cameras as a robot's sensors: RGB, depth, segmentation and surface normals from the
//! same rays, so they line up pixel for pixel, through a real lens (OpenCV's and Gazebo's
//! distortion models, or a fisheye), with Gazebo's per-pixel noise and a frame rate.
//!
//! Pictures are ray traced on the CPU (all cores), with sunlight, shadows, a sky and a
//! checkered ground; no GPU or window needed, so they run on servers and in CI. (The
//! studio's GPU renderer, `ui::camera::ColorCamera`, draws faster pictures without a lens.)
//!
//! Frames follow ROS: the camera's site has x forward, y left, z up (Gazebo's camera
//! convention; `Axes::MuJoCo` for MuJoCo's cameras, which look along −z); normals and
//! intrinsics are in the optical frame (x right, y down, z forward). Depth is along the
//! optical axis, in metres, as ROS depth images (`write_depth_png`: 16-bit millimetres).
//!
//! ```
//! use gaitkeeper::prelude::*;
//! use gaitkeeper::nav::camera::{Camera, CameraSensor};
//! use gaitkeeper::nav::drive::{DiffDriveDesc, add_diff_drive};
//!
//! let mut model = Model::new(0.002);
//! model.ground = Some(Default::default());
//! let robot = add_diff_drive(&mut model, "bot", [0.0, 0.0], 0.0, &DiffDriveDesc::default());
//! let mut data = Data::new(&model);
//! let mut cam = CameraSensor::new(Camera::new(robot.lidar_site, 64, 48, 90.0), 1);
//! let img = cam.capture(&model, &mut data);
//! // Looking ahead: the ground below the horizon, sky above.
//! assert!(img.depth[47 * 64 + 32].is_finite() && img.depth[32].is_infinite());
//! ```

use crate::math::{Quat, Vec3, add, dot, quat_rotate, scale};
use crate::nav::noise::{Noise, NoiseChannel};
use crate::physics::data::Data;
use crate::physics::model::Model;
use crate::physics::ray::SurfaceHit;
use crate::physics::sensor::{Frame, frame_pose};

/// How a pixel maps to a ray: a lens.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Lens {
    /// A pinhole with Brown–Conrady distortion (OpenCV's `plumb_bob`, Gazebo's
    /// `<distortion>`): focal lengths and principal point in pixels, radial `k1 k2 k3`,
    /// tangential `p1 p2`.
    Pinhole {
        fx: f64,
        fy: f64,
        cx: f64,
        cy: f64,
        k: [f64; 3],
        p: [f64; 2],
    },
    /// A fisheye (Kannala–Brandt, OpenCV's `fisheye` and ROS's `equidistant`): the image
    /// radius is `f·θ_d` with `θ_d = θ(1 + k1θ² + k2θ⁴ + k3θ⁶ + k4θ⁸)` of the angle `θ` off
    /// the axis. Sees beyond 90° off axis.
    Fisheye {
        fx: f64,
        fy: f64,
        cx: f64,
        cy: f64,
        k: [f64; 4],
    },
}

impl Lens {
    /// A distortion-free pinhole with this horizontal field of view (degrees), principal
    /// point centred (Gazebo's `<horizontal_fov>`).
    pub fn pinhole(width: usize, height: usize, hfov: f64) -> Self {
        let f = 0.5 * width as f64 / (0.5 * hfov.to_radians()).tan();
        Lens::Pinhole {
            fx: f,
            fy: f,
            cx: 0.5 * width as f64,
            cy: 0.5 * height as f64,
            k: [0.0; 3],
            p: [0.0; 2],
        }
    }

    /// An equidistant fisheye with this field of view (degrees, across the width; may be
    /// over 180).
    pub fn fisheye(width: usize, height: usize, fov: f64) -> Self {
        let f = 0.5 * width as f64 / (0.5 * fov.to_radians());
        Lens::Fisheye {
            fx: f,
            fy: f,
            cx: 0.5 * width as f64,
            cy: 0.5 * height as f64,
            k: [0.0; 4],
        }
    }

    /// Where a direction in the optical frame lands in the image (pixels), if it does.
    pub fn project(&self, d: Vec3) -> Option<[f64; 2]> {
        match *self {
            Lens::Pinhole {
                fx,
                fy,
                cx,
                cy,
                k,
                p,
            } => {
                if d[2] <= 0.0 {
                    return None;
                }
                let (x, y) = (d[0] / d[2], d[1] / d[2]);
                let (xd, yd) = distort(x, y, k, p);
                Some([fx * xd + cx, fy * yd + cy])
            }
            Lens::Fisheye { fx, fy, cx, cy, k } => {
                let r = d[0].hypot(d[1]);
                let th = r.atan2(d[2]);
                let th_d = fisheye_theta_d(th, k);
                let s = if r > 1e-12 { th_d / r } else { 1.0 / d[2] };
                Some([fx * d[0] * s + cx, fy * d[1] * s + cy])
            }
        }
    }

    /// The ray (optical frame, not normalized: z = 1 for a pinhole) that pixel position
    /// `(u, v)` sees, or `None` where the lens sees nothing.
    pub fn unproject(&self, u: f64, v: f64) -> Option<Vec3> {
        match *self {
            Lens::Pinhole {
                fx,
                fy,
                cx,
                cy,
                k,
                p,
            } => {
                let (xd, yd) = ((u - cx) / fx, (v - cy) / fy);
                // Undistort by fixed-point iteration (as OpenCV's undistortPoints).
                let (mut x, mut y) = (xd, yd);
                for _ in 0..20 {
                    let r2 = x * x + y * y;
                    let radial = 1.0 + r2 * (k[0] + r2 * (k[1] + r2 * k[2]));
                    let dx = 2.0 * p[0] * x * y + p[1] * (r2 + 2.0 * x * x);
                    let dy = p[0] * (r2 + 2.0 * y * y) + 2.0 * p[1] * x * y;
                    x = (xd - dx) / radial;
                    y = (yd - dy) / radial;
                }
                Some([x, y, 1.0])
            }
            Lens::Fisheye { fx, fy, cx, cy, k } => {
                let (a, b) = ((u - cx) / fx, (v - cy) / fy);
                let th_d = a.hypot(b);
                if th_d < 1e-12 {
                    return Some([0.0, 0.0, 1.0]);
                }
                // Newton for θ from θ_d.
                let mut th = th_d;
                for _ in 0..20 {
                    let f = fisheye_theta_d(th, k) - th_d;
                    let t2 = th * th;
                    let df = 1.0
                        + t2 * (3.0 * k[0]
                            + t2 * (5.0 * k[1] + t2 * (7.0 * k[2] + 9.0 * k[3] * t2)));
                    th -= f / df;
                }
                if !(0.0..std::f64::consts::PI).contains(&th) {
                    return None;
                }
                let s = th.sin() / th_d;
                Some([a * s, b * s, th.cos()])
            }
        }
    }
}

fn distort(x: f64, y: f64, k: [f64; 3], p: [f64; 2]) -> (f64, f64) {
    let r2 = x * x + y * y;
    let radial = 1.0 + r2 * (k[0] + r2 * (k[1] + r2 * k[2]));
    (
        x * radial + 2.0 * p[0] * x * y + p[1] * (r2 + 2.0 * x * x),
        y * radial + p[0] * (r2 + 2.0 * y * y) + 2.0 * p[1] * x * y,
    )
}

fn fisheye_theta_d(th: f64, k: [f64; 4]) -> f64 {
    let t2 = th * th;
    th * (1.0 + t2 * (k[0] + t2 * (k[1] + t2 * (k[2] + t2 * k[3]))))
}

/// Which way the camera's site looks.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Axes {
    /// x forward, y left, z up (Gazebo's cameras and ROS's body frames).
    #[default]
    XForward,
    /// −z forward, x right, y up (MuJoCo's cameras, `Model::add_camera`).
    MuJoCo,
}

/// How the scene is lit.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Lighting {
    /// Towards the sun (world frame; normalized when used).
    pub sun: Vec3,
    pub sun_strength: f64,
    /// Light from the whole sky, on every surface.
    pub ambient: f64,
    pub shadows: bool,
    /// Sky colour at the horizon and overhead (linear 0..1).
    pub horizon: [f64; 3],
    pub zenith: [f64; 3],
    /// The ground's tiles (m) and their two greys; 0 for a plain ground.
    pub tile: f64,
    pub ground: [f64; 2],
}

impl Default for Lighting {
    fn default() -> Self {
        Self {
            sun: [0.4, 0.25, 1.0],
            sun_strength: 0.75,
            ambient: 0.35,
            shadows: true,
            horizon: [0.75, 0.82, 0.9],
            zenith: [0.35, 0.55, 0.85],
            tile: 1.0,
            ground: [0.42, 0.52],
        }
    }
}

/// A camera sensor.
#[derive(Debug, Clone, PartialEq)]
pub struct Camera {
    /// Where it is.
    pub site: usize,
    pub axes: Axes,
    pub width: usize,
    pub height: usize,
    pub lens: Lens,
    /// Gazebo's camera noise, on each colour channel (0..1 units), per pixel.
    pub noise: Noise,
    /// Noise on depth (m), per pixel.
    pub depth_noise: Noise,
    /// Depth is reported between these (m); outside: `+∞` (too far) or `−∞` (too near),
    /// as ROS depth images (REP 117).
    pub range: [f64; 2],
    /// Frames per second.
    pub rate: f64,
    pub lighting: Lighting,
    /// The body the camera sees through: by default the site's own.
    pub exclude: Option<usize>,
}

impl Camera {
    /// A camera at `site` (x forward), `width × height` pixels, `hfov` degrees across,
    /// distortion-free, noiseless, 0.05 to 100 m, 30 frames a second.
    pub fn new(site: usize, width: usize, height: usize, hfov: f64) -> Self {
        Self {
            site,
            axes: Axes::XForward,
            width,
            height,
            lens: Lens::pinhole(width, height, hfov),
            noise: Noise::NONE,
            depth_noise: Noise::NONE,
            range: [0.05, 100.0],
            rate: 30.0,
            lighting: Lighting::default(),
            exclude: None,
        }
    }

    /// The model's camera `cam` (`Model::add_camera`), with its vertical field of view.
    pub fn from_model(model: &Model, cam: usize, width: usize, height: usize) -> Self {
        let fy = 0.5 * height as f64 / (0.5 * model.cameras.fovy[cam].to_radians()).tan();
        let mut c = Self::new(model.cameras.site[cam], width, height, 90.0);
        c.axes = Axes::MuJoCo;
        c.lens = Lens::Pinhole {
            fx: fy,
            fy,
            cx: 0.5 * width as f64,
            cy: 0.5 * height as f64,
            k: [0.0; 3],
            p: [0.0; 2],
        };
        c
    }

    /// An Intel RealSense D435-like RGB-D camera: 640 × 480, 69° across, 0.1 to 10 m,
    /// depth noise growing with distance squared (about 2 mm at 1 m, 2% at 4 m is typical
    /// of stereo; modelled here at its 2 m value, 8 mm), slight colour noise, 30 Hz.
    pub fn rgbd(site: usize) -> Self {
        let mut c = Self::new(site, 640, 480, 69.0);
        c.range = [0.1, 10.0];
        c.noise = Noise::gaussian(0.007);
        c.depth_noise = Noise::gaussian(0.008);
        c
    }

    /// The optical frame's directions in the site's frame.
    fn to_site(&self, o: Vec3) -> Vec3 {
        match self.axes {
            Axes::XForward => [o[2], -o[0], -o[1]],
            Axes::MuJoCo => [o[0], -o[1], -o[2]],
        }
    }

    /// The site frame's directions in the optical frame.
    fn to_optical(&self, s: Vec3) -> Vec3 {
        match self.axes {
            Axes::XForward => [-s[1], -s[2], s[0]],
            Axes::MuJoCo => [s[0], -s[1], -s[2]],
        }
    }

    /// The pinhole intrinsics matrix K (row-major), as ROS's `CameraInfo.k`.
    pub fn k(&self) -> [f64; 9] {
        let (fx, fy, cx, cy) = match self.lens {
            Lens::Pinhole { fx, fy, cx, cy, .. } | Lens::Fisheye { fx, fy, cx, cy, .. } => {
                (fx, fy, cx, cy)
            }
        };
        [fx, 0.0, cx, 0.0, fy, cy, 0.0, 0.0, 1.0]
    }
}

/// What a camera saw: every layer lines up, rows top to bottom.
#[derive(Debug, Clone, PartialEq)]
pub struct CameraImage {
    pub time: f64,
    pub width: usize,
    pub height: usize,
    /// 3 bytes per pixel.
    pub rgb: Vec<u8>,
    /// Depth along the optical axis (m); `+∞` nothing within range, `−∞` too near.
    pub depth: Vec<f32>,
    /// The body each pixel sees (`WORLD` for the ground and static world), `u32::MAX`
    /// for sky: instance segmentation by body.
    pub body: Vec<u32>,
    /// The geom each pixel sees, `u32::MAX` for sky and the ground: by geom.
    pub geom: Vec<u32>,
    /// Surface normals in the optical frame (zero for sky).
    pub normal: Vec<[f32; 3]>,
    /// The camera's world pose when the picture was taken.
    pub pose: (Vec3, Quat),
}

impl CameraImage {
    /// The colour at column `x`, row `y`.
    pub fn rgb_at(&self, x: usize, y: usize) -> [u8; 3] {
        let k = 3 * (y * self.width + x);
        [self.rgb[k], self.rgb[k + 1], self.rgb[k + 2]]
    }

    /// The picture as a PNG.
    pub fn write_png(&self, path: impl AsRef<std::path::Path>) -> std::io::Result<()> {
        write_png(
            path,
            self.width,
            self.height,
            png::ColorType::Rgb,
            png::BitDepth::Eight,
            &self.rgb,
        )
    }

    /// Depth as a 16-bit PNG in millimetres (ROS's `16UC1`, TUM RGB-D's at `scale` 1000
    /// with 5000: give the counts per metre); 0 where there is no depth.
    pub fn write_depth_png(
        &self,
        path: impl AsRef<std::path::Path>,
        scale: f64,
    ) -> std::io::Result<()> {
        let mut bytes = Vec::with_capacity(2 * self.depth.len());
        for &d in &self.depth {
            let v = if d.is_finite() {
                (d as f64 * scale).round().clamp(0.0, 65535.0) as u16
            } else {
                0
            };
            bytes.extend_from_slice(&v.to_be_bytes());
        }
        write_png(
            path,
            self.width,
            self.height,
            png::ColorType::Grayscale,
            png::BitDepth::Sixteen,
            &bytes,
        )
    }

    /// Instance segmentation as a colour PNG: each geom its own colour, the ground grey,
    /// sky black (as Gazebo's segmentation camera's coloured output). The labels
    /// themselves are `geom` and `body`.
    pub fn write_segmentation_png(&self, path: impl AsRef<std::path::Path>) -> std::io::Result<()> {
        let mut bytes = Vec::with_capacity(3 * self.body.len());
        for (&g, &b) in self.geom.iter().zip(&self.body) {
            let c = match (g, b) {
                (u32::MAX, u32::MAX) => [0; 3],
                (u32::MAX, _) => [128; 3],
                _ => label_colour(g),
            };
            bytes.extend_from_slice(&c);
        }
        write_png(
            path,
            self.width,
            self.height,
            png::ColorType::Rgb,
            png::BitDepth::Eight,
            &bytes,
        )
    }

    /// The depth image as points in the optical frame (x right, y down, z forward).
    pub fn points(&self, lens: &Lens) -> Vec<Vec3> {
        let mut out = Vec::new();
        for y in 0..self.height {
            for x in 0..self.width {
                let d = self.depth[y * self.width + x];
                if d.is_finite()
                    && let Some(r) = lens.unproject(x as f64 + 0.5, y as f64 + 0.5)
                    && r[2] > 0.0
                {
                    out.push(scale(r, d as f64 / r[2]));
                }
            }
        }
        out
    }
}

/// A distinct colour for label `l` (black for `u32::MAX`).
pub fn label_colour(l: u32) -> [u8; 3] {
    if l == u32::MAX {
        return [0; 3];
    }
    let h = (l as u64 + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    [
        (h >> 40) as u8 | 0x30,
        (h >> 48) as u8 | 0x30,
        (h >> 56) as u8 | 0x30,
    ]
}

fn write_png(
    path: impl AsRef<std::path::Path>,
    w: usize,
    h: usize,
    colour: png::ColorType,
    depth: png::BitDepth,
    bytes: &[u8],
) -> std::io::Result<()> {
    let f = std::fs::File::create(path)?;
    let mut enc = png::Encoder::new(std::io::BufWriter::new(f), w as u32, h as u32);
    enc.set_color(colour);
    enc.set_depth(depth);
    enc.write_header()
        .and_then(|mut wr| wr.write_image_data(bytes))
        .map_err(std::io::Error::other)
}

/// What a camera's pixel rays depend on.
type LensKey = (Lens, usize, usize, Axes);

/// A working camera.
#[derive(Debug, Clone)]
pub struct CameraSensor {
    pub camera: Camera,
    /// Where its rays are cast: all CPU cores, or the GPU (`nav::rays`).
    pub caster: crate::nav::rays::Caster,
    colour: NoiseChannel,
    depth: NoiseChannel,
    /// Each pixel's ray in the optical frame, for this lens and size.
    optical: Option<(LensKey, Vec<Option<Vec3>>)>,
    next: Option<f64>,
}

impl CameraSensor {
    /// The same `seed` gives the same noise.
    pub fn new(camera: Camera, seed: u64) -> Self {
        Self {
            colour: NoiseChannel::new(camera.noise, seed.wrapping_mul(2)),
            depth: NoiseChannel::new(camera.depth_noise, seed.wrapping_mul(2) + 1),
            caster: Default::default(),
            optical: None,
            camera,
            next: None,
        }
    }

    /// A picture now.
    pub fn capture(&mut self, model: &Model, data: &mut Data) -> CameraImage {
        use rayon::prelude::*;
        crate::nav::lidar::sync(model, data);
        let c = &self.camera;
        let (body, pos, quat) = frame_pose(model, data, Frame::Site(c.site));
        let exclude = c.exclude.or((body != crate::WORLD).then_some(body));
        let exclude = exclude.as_slice();
        let n = c.width * c.height;
        let l = &c.lighting;
        let sun = {
            let s = l.sun;
            scale(s, 1.0 / dot(s, s).sqrt())
        };
        // One ray per pixel, through its centre: the lens's rays, worked out once.
        let key = (c.lens, c.width, c.height, c.axes);
        if self.optical.as_ref().is_none_or(|(k, _)| *k != key) {
            let rays: Vec<Option<Vec3>> = (0..n)
                .into_par_iter()
                .map(|i| {
                    let (x, y) = ((i % c.width) as f64 + 0.5, (i / c.width) as f64 + 0.5);
                    c.lens.unproject(x, y).map(|o| (o, c.to_site(o)))
                })
                .map(|r| r.map(|(o, _)| o))
                .collect();
            self.optical = Some((key, rays));
        }
        let optical = &self.optical.as_ref().unwrap().1;
        let every = optical.iter().all(Option::is_some);
        let seen: Vec<usize> = if every {
            Vec::new()
        } else {
            (0..n).filter(|&i| optical[i].is_some()).collect()
        };
        let rays: Vec<(Vec3, Vec3)> = if every {
            optical
                .par_iter()
                .map(|o| (pos, quat_rotate(quat, c.to_site(o.unwrap()))))
                .collect()
        } else {
            seen.par_iter()
                .map(|&i| (pos, quat_rotate(quat, c.to_site(optical[i].unwrap()))))
                .collect()
        };
        let cast = self.caster.cast(model, data, exclude, &rays);
        drop(rays);
        let hit: Vec<Option<SurfaceHit>> = if every {
            cast
        } else {
            let mut hit = vec![None; n];
            for (k, h) in cast.into_iter().enumerate() {
                hit[seen[k]] = h;
            }
            hit
        };
        // Then one shadow ray towards the sun from every sunlit surface.
        let mut lit = vec![false; n];
        let facing: Vec<usize> = (0..n)
            .filter(|&i| hit[i].is_some_and(|h| dot(h.normal, sun) > 0.0))
            .collect();
        if l.shadows {
            let shadow: Vec<(Vec3, Vec3)> = facing
                .iter()
                .map(|&i| {
                    let h = hit[i].unwrap();
                    // Off the surface by more than single precision's rounding.
                    (
                        add(h.point, scale(h.normal, 1e-4 * (1.0 + norm(h.point)))),
                        sun,
                    )
                })
                .collect();
            for (k, h) in self
                .caster
                .cast(model, data, exclude, &shadow)
                .into_iter()
                .enumerate()
            {
                lit[facing[k]] = h.is_none();
            }
        } else {
            for &i in &facing {
                lit[i] = true;
            }
        }
        let colours: Vec<[f64; 3]> = (0..n)
            .into_par_iter()
            .map(|i| {
                let Some(o) = optical[i] else {
                    return [0.0; 3];
                };
                match &hit[i] {
                    None => sky(l, quat_rotate(quat, c.to_site(o))),
                    Some(h) => shade(model, l, sun, h, lit[i]),
                }
            })
            .collect();
        let mut img = CameraImage {
            time: data.time,
            width: c.width,
            height: c.height,
            rgb: vec![0; 3 * n],
            depth: vec![f32::INFINITY; n],
            body: vec![u32::MAX; n],
            geom: vec![u32::MAX; n],
            normal: vec![[0.0; 3]; n],
            pose: (pos, quat),
        };
        let dt = 1.0 / c.rate;
        let inv = conj(quat);
        // Noise in a fixed order (reproducible), only where there is any.
        let colour_noise: Option<Vec<f64>> = (c.noise != Noise::NONE)
            .then(|| (0..3 * n).map(|_| self.colour.apply(0.0, dt)).collect());
        let depth_noise: Option<Vec<f64>> = (c.depth_noise != Noise::NONE).then(|| {
            (0..n)
                .map(|i| match (&hit[i], optical[i]) {
                    (Some(h), Some(o)) => self.depth.apply(h.dist * o[2], dt) - h.dist * o[2],
                    _ => 0.0,
                })
                .collect()
        });
        // Displays expect sRGB: a gamma of 2.2 on the linear light (by table).
        let gamma: Vec<u8> = (0..=GAMMA_STEPS)
            .map(|k| ((k as f64 / GAMMA_STEPS as f64).powf(1.0 / 2.2) * 255.0).round() as u8)
            .collect();
        img.rgb
            .par_chunks_mut(3)
            .zip(img.depth.par_iter_mut())
            .zip(img.body.par_iter_mut())
            .zip(img.geom.par_iter_mut())
            .zip(img.normal.par_iter_mut())
            .enumerate()
            .for_each(|(i, ((((rgb, depth), body), geom), normal))| {
                let (hit, o, colour) = (&hit[i], optical[i].unwrap_or_default(), &colours[i]);
                for k in 0..3 {
                    let v = colour[k] + colour_noise.as_ref().map_or(0.0, |e| e[3 * i + k]);
                    rgb[k] = gamma[(v.clamp(0.0, 1.0) * GAMMA_STEPS as f64).round() as usize];
                }
                if let Some(h) = hit {
                    // `dir` is `o` turned, so the hit is `dist · o` in the optical frame.
                    let d = h.dist * o[2] + depth_noise.as_ref().map_or(0.0, |e| e[i]);
                    *depth = if d < c.range[0] {
                        f32::NEG_INFINITY
                    } else if d > c.range[1] {
                        f32::INFINITY
                    } else {
                        d as f32
                    };
                    *body = h.body as u32;
                    *geom = h.geom.map_or(u32::MAX, |g| g as u32);
                    *normal = c.to_optical(quat_rotate(inv, h.normal)).map(|v| v as f32);
                }
            });
        img
    }

    /// Call after every step: a picture `rate` times a second.
    pub fn update(&mut self, model: &Model, data: &mut Data) -> Option<CameraImage> {
        let next = *self.next.get_or_insert(data.time);
        if data.time + 1e-9 < next {
            return None;
        }
        self.next = Some(next + 1.0 / self.camera.rate);
        Some(self.capture(model, data))
    }
}

/// Steps of the linear-to-sRGB table: fine enough that 8-bit output is exact but for
/// rounding at a step's edge.
const GAMMA_STEPS: usize = 1 << 14;

fn norm(v: Vec3) -> f64 {
    dot(v, v).sqrt()
}

fn conj(q: Quat) -> Quat {
    [q[0], -q[1], -q[2], -q[3]]
}

fn sky(l: &Lighting, dir: Vec3) -> [f64; 3] {
    let t = (dir[2] / norm(dir)).clamp(0.0, 1.0).sqrt();
    [0, 1, 2].map(|k| l.horizon[k] + t * (l.zenith[k] - l.horizon[k]))
}

/// The light leaving a surface towards the camera: albedo × (ambient + sun if lit).
fn shade(model: &Model, l: &Lighting, sun: Vec3, h: &SurfaceHit, lit: bool) -> [f64; 3] {
    let albedo = match h.geom {
        Some(g) => {
            let [r, gr, b, _] = model.geoms.rgba[g];
            // Colours are given in sRGB; light adds up linearly.
            [r, gr, b].map(|c| (c as f64).powf(2.2))
        }
        None if l.tile > 0.0 => {
            let (i, j) = ((h.point[0] / l.tile).floor(), (h.point[1] / l.tile).floor());
            let g = l.ground[((i + j).rem_euclid(2.0)) as usize];
            [g; 3].map(|c: f64| c.powf(2.2))
        }
        None => [l.ground[0].powf(2.2); 3],
    };
    let cos = dot(h.normal, sun);
    let mut light = l.ambient * (0.75 + 0.25 * h.normal[2]); // a little darker underneath
    if cos > 0.0 && lit {
        light += l.sun_strength * cos;
    }
    albedo.map(|a| a * light)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::physics::model::GeomShape;
    use crate::physics::model::UsedBy;
    use crate::physics::sensor::SiteShape;
    use crate::{WORLD, forward};

    /// A camera 1 m up at the origin looking along +x; a red 0.5 m cube 3 m ahead on the
    /// ground and a blue sphere to the left.
    fn scene() -> (Model, usize) {
        let mut m = Model::new(0.002);
        m.ground = Some(Default::default());
        let b = m.add_geom(
            WORLD,
            [3.0, 0.0, 0.25],
            [1.0, 0.0, 0.0, 0.0],
            GeomShape::Box { half: [0.25; 3] },
            UsedBy::Constraint,
        );
        m.geoms.rgba[b] = [0.9, 0.1, 0.1, 1.0];
        let s = m.add_geom(
            WORLD,
            [3.0, 1.5, 0.5],
            [1.0, 0.0, 0.0, 0.0],
            GeomShape::Sphere { radius: 0.4 },
            UsedBy::Constraint,
        );
        m.geoms.rgba[s] = [0.1, 0.2, 0.9, 1.0];
        let site = m.add_site(
            "cam",
            WORLD,
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 0.0, 0.0],
            SiteShape::Sphere,
            [0.01; 3],
        );
        (m, site)
    }

    fn image(m: &Model, cam: Camera) -> CameraImage {
        let mut d = Data::new(m);
        forward(m, &mut d);
        CameraSensor::new(cam, 1).capture(m, &mut d)
    }

    #[test]
    fn pixels_see_what_the_lens_says_and_layers_line_up() {
        let (m, site) = scene();
        let cam = Camera::new(site, 160, 120, 90.0);
        let img = image(&m, cam.clone());
        // The cube's front face (x = 2.75) projects where the lens puts it.
        let px = cam.lens.project([0.0, 1.0 - 0.25, 2.75]).unwrap(); // optical: y down
        let (x, y) = (px[0] as usize, px[1] as usize);
        let i = y * 160 + x;
        assert!((img.depth[i] - 2.75).abs() < 1e-4, "{}", img.depth[i]);
        assert_eq!(img.geom[i], 0);
        // Facing the camera: normal −z in the optical frame.
        assert!((img.normal[i][2] + 1.0).abs() < 1e-5, "{:?}", img.normal[i]);
        // Red, and lit (the sun is in front-ish above).
        let [r, g, b] = img.rgb_at(x, y);
        assert!(r > 100 && r > 3 * g && r > 3 * b, "{r} {g} {b}");
        // The sphere is left of centre (y left is image x smaller), blue.
        let ps = cam.lens.project([-1.5, 0.5, 3.0]).unwrap();
        let j = ps[1] as usize * 160 + ps[0] as usize;
        assert_eq!(img.geom[j], 1);
        let [r, _, b] = img.rgb_at(ps[0] as usize, ps[1] as usize);
        assert!(b > 2 * r);
        // Sky at the top, ground at the bottom, ground depth by geometry: the bottom row's
        // centre looks down at atan(cy/fy) ≈ 45° → depth = 1 / tan(angle).
        assert_eq!(img.body[80], u32::MAX);
        let k = 119 * 160 + 80;
        let Lens::Pinhole { fy, cy, .. } = cam.lens else {
            unreachable!()
        };
        let tan = (119.5 - cy) / fy;
        assert!((img.depth[k] as f64 - 1.0 / tan).abs() < 1e-4);
        assert_eq!((img.body[k], img.geom[k]), (WORLD as u32, u32::MAX));
        // Points from depth are where the geometry is.
        let pts = img.points(&cam.lens);
        assert!(
            pts.iter()
                .any(|p| (p[2] - 2.75).abs() < 1e-4 && p[0].abs() < 0.2)
        );
    }

    #[test]
    fn the_cube_casts_a_shadow() {
        let (m, site) = scene();
        let mut cam = Camera::new(site, 200, 150, 100.0);
        // The sun low behind the camera's left: the shadow falls ahead, to the right.
        cam.lighting.sun = [-1.0, 1.0, 1.0];
        cam.lighting.tile = 0.0;
        // The ground at world (x, y): its red channel.
        let at = |img: &CameraImage, x: f64, y: f64| {
            let q = cam.lens.project([-y, 1.0, x]).unwrap();
            img.rgb_at(q[0] as usize, q[1] as usize)[0]
        };
        // (3.6, −0.6) is in the cube's shadow, (3.6, −1.5) in nobody's.
        let img = image(&m, cam.clone());
        let (shadow, lit) = (at(&img, 3.6, -0.6), at(&img, 3.6, -1.5));
        // Lit: ambient + sun·cos; in shadow ambient alone; displayed with gamma 1/2.2.
        let l = cam.lighting;
        let want = ((l.ambient + l.sun_strength / 3f64.sqrt()) / l.ambient).powf(1.0 / 2.2);
        assert!(
            (lit as f64 / shadow as f64 - want).abs() < 0.04,
            "{shadow} {lit} {want}"
        );
        // Without shadows the two are alike.
        cam.lighting.shadows = false;
        let img = image(&m, cam.clone());
        let (a, b) = (at(&img, 3.6, -0.6), at(&img, 3.6, -1.5));
        assert!((a as i32 - b as i32).abs() < 3, "{a} {b}");
    }

    #[test]
    fn lenses_round_trip_and_distortion_moves_pixels_as_opencv() {
        let l = Lens::Pinhole {
            fx: 500.0,
            fy: 480.0,
            cx: 320.0,
            cy: 240.0,
            k: [-0.28, 0.07, 0.0],
            p: [1e-3, -5e-4],
        };
        for d in [[0.1, -0.2, 1.0], [0.4, 0.3, 1.0], [0.0, 0.0, 1.0]] {
            let px = l.project(d).unwrap();
            let r = l.unproject(px[0], px[1]).unwrap();
            assert!(
                (r[0] - d[0]).abs() < 1e-9 && (r[1] - d[1]).abs() < 1e-9,
                "{d:?} {r:?}"
            );
        }
        // OpenCV's projectPoints for (0.4, 0.3): x' = x(1 + k1 r² + k2 r⁴) + 2p1xy + p2(r²+2x²).
        let (x, y, r2) = (0.4f64, 0.3f64, 0.25f64);
        let rad = 1.0 - 0.28 * r2 + 0.07 * r2 * r2;
        let xd = x * rad + 2.0 * 1e-3 * x * y + -5e-4 * (r2 + 2.0 * x * x);
        assert!((l.project([x, y, 1.0]).unwrap()[0] - (500.0 * xd + 320.0)).abs() < 1e-9);
        // A 200° fisheye sees behind its plane.
        let f = Lens::fisheye(400, 400, 200.0);
        let edge = f.unproject(0.5, 200.0).unwrap();
        assert!(edge[2] < 0.0, "{edge:?}");
        for d in [[0.3, 0.1, 1.0], [1.0, 0.5, -0.2]] {
            let px = f.project(d).unwrap();
            let r = f.unproject(px[0], px[1]).unwrap();
            let n = norm(d);
            assert!(
                (0..3).all(|k| (r[k] - d[k] / n).abs() < 1e-9),
                "{d:?} {r:?}"
            );
        }
    }

    #[test]
    fn noise_and_ranges_follow_gazebo_and_ros() {
        let (m, site) = scene();
        let mut cam = Camera::new(site, 40, 30, 90.0);
        cam.depth_noise = Noise::gaussian(0.01);
        cam.range = [0.05, 2.0];
        let img = image(&m, cam.clone());
        // The cube at 2.75 is beyond range: +∞; the near ground is in range.
        let px = cam.lens.project([0.0, 0.75, 2.75]).unwrap();
        assert_eq!(
            img.depth[px[1] as usize * 40 + px[0] as usize],
            f32::INFINITY
        );
        assert!(img.depth[29 * 40 + 20].is_finite());
        // Colour noise: a flat region varies.
        cam.noise = Noise::gaussian(0.05);
        cam.range = [0.05, 100.0];
        let a = image(&m, cam.clone());
        let row: Vec<u8> = (0..40).map(|x| a.rgb_at(x, 0)[2]).collect();
        assert!(row.iter().any(|&v| v != row[0]));
    }

    #[test]
    fn a_model_camera_looks_along_minus_z() {
        let (mut m, _) = scene();
        // Looking along +x with +y up: −z to +x (−90° about y), then y to z (90° about x).
        use crate::math::{quat_from_axis_angle, quat_mul};
        let h = std::f64::consts::FRAC_PI_2;
        let q = quat_mul(
            quat_from_axis_angle([1.0, 0.0, 0.0], h),
            quat_from_axis_angle([0.0, 1.0, 0.0], -h),
        );
        let cam = m.add_camera("front", WORLD, [0.0, 0.0, 1.0], q, 60.0);
        let c = Camera::from_model(&m, cam, 80, 60);
        let img = image(&m, c.clone());
        let px = c.lens.project([0.0, 0.75, 2.75]).unwrap();
        assert_eq!(img.geom[px[1] as usize * 80 + px[0] as usize], 0);
        // And agrees with the existing depth image.
        let mut d = Data::new(&m);
        forward(&m, &mut d);
        let di = crate::physics::camera::depth_image(&m, &d, cam, 80, 60);
        for i in 0..80 * 60 {
            let (a, b) = (img.depth[i], di.depth[i]);
            assert!(
                a == b || (a - b).abs() < 1e-4 || (a.is_infinite() && b > 100.0),
                "{i} {a} {b}"
            );
        }
    }
}
