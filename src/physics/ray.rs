//! Ray casting, as MuJoCo's `mj_ray`: where a ray first hits the model's shapes. Used by
//! rangefinder and touch sensors, and handy on its own (line of sight, a foot's clearance).
//!
//! ```
//! use gaitkeeper::{Data, Model, forward, physics::ray};
//! let mut model = Model::new(0.002);
//! model.ground = Some(Default::default());
//! let mut data = Data::new(&model);
//! forward(&model, &mut data);
//! // Straight down from 1 m: the ground is 1 m away.
//! let hit = ray::cast(&model, &data, [0.0, 0.0, 1.0], [0.0, 0.0, -1.0], None).unwrap();
//! assert!((hit.dist - 1.0).abs() < 1e-12);
//! ```

use crate::collision::geom_pose;
use crate::collision::narrowphase::quat_to_mat;
use crate::math::*;
use crate::physics::data::Data;
use crate::physics::model::{GeomShape, Model};

const MINVAL: f64 = 1e-15;

/// A shape a ray can hit, in its own frame (z is the axis of capsules and cylinders;
/// sizes as MuJoCo's: radius, half-length, half-sizes).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum RayShape {
    /// The plane z = 0, seen from above; `half` limits it to a rectangle (0: unlimited).
    Plane {
        half: [f64; 2],
    },
    Sphere(f64),
    Capsule(f64, f64),
    Ellipsoid([f64; 3]),
    Cylinder(f64, f64),
    Box([f64; 3]),
}

/// What a ray hit.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RayHit {
    /// Distance along the ray, in units of the direction vector's length.
    pub dist: f64,
    /// The body hit (`WORLD` for the ground and terrain).
    pub body: usize,
}

/// The first thing the ray from `pnt` along `vec` hits, ignoring body `exclude`: the
/// ground, collision spheres and geoms, meshes and MuJoCo heightfields (the penalty
/// solver's `Heightfield` is not hit yet).
pub fn cast(
    model: &Model,
    data: &Data,
    pnt: Vec3,
    vec: Vec3,
    exclude: Option<usize>,
) -> Option<RayHit> {
    Scene::new(model, data, exclude).cast(model, pnt, vec)
}

/// The shapes rays can hit, posed once: for casting many rays at one moment (camera
/// images, height scans). Gives the same hits as `cast`.
pub struct Scene {
    pub(crate) items: Vec<Item>,
}

pub(crate) struct Item {
    pub(crate) what: What,
    pub(crate) pos: Vec3,
    pub(crate) mat: [f64; 9],
    pub(crate) body: usize,
    /// The geom it is (`None`: the ground or a collision sphere).
    pub(crate) geom: Option<usize>,
    /// Bounding sphere radius around `pos` (infinite: always tested).
    pub(crate) rbound: f64,
}

#[derive(Clone, Copy)]
pub(crate) enum What {
    Shape(RayShape),
    Mesh(usize),
    HField(usize),
}

impl Scene {
    /// Everything at `data`'s positions (after `forward`), except body `exclude`'s shapes.
    pub fn new(model: &Model, data: &Data, exclude: Option<usize>) -> Self {
        Self::excluding(model, data, exclude.as_slice())
    }

    /// Everything except these bodies' shapes (a whole robot, say).
    pub fn excluding(model: &Model, data: &Data, exclude: &[usize]) -> Self {
        let mut items = Vec::new();
        let identity = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
        if let Some(g) = model.ground
            && !exclude.contains(&crate::WORLD)
        {
            items.push(Item {
                what: What::Shape(RayShape::Plane { half: [0.0; 2] }),
                pos: [0.0, 0.0, g.height],
                mat: identity,
                body: crate::WORLD,
                geom: None,
                rbound: f64::INFINITY,
            });
        }
        let sp = &model.spheres;
        for s in 0..sp.body.len() {
            let b = sp.body[s];
            if !sp.used_by[s].constraint() || exclude.contains(&b) {
                continue;
            }
            items.push(Item {
                what: What::Shape(RayShape::Sphere(sp.radius[s])),
                pos: add(data.xpos[b], quat_rotate(data.xquat[b], sp.pos[s])),
                mat: identity,
                body: b,
                geom: None,
                rbound: sp.radius[s],
            });
        }
        let gm = &model.geoms;
        for g in 0..gm.body.len() {
            let b = gm.body[g];
            if !gm.used_by[g].constraint() || exclude.contains(&b) {
                continue;
            }
            let (what, rbound) = match gm.shape[g] {
                GeomShape::Box { half } => (What::Shape(RayShape::Box(half)), norm(half)),
                // Finite where its size says so, as MuJoCo's ray casting.
                GeomShape::Plane { half } => (What::Shape(RayShape::Plane { half }), f64::INFINITY),
                GeomShape::Sphere { radius } => (What::Shape(RayShape::Sphere(radius)), radius),
                GeomShape::Capsule {
                    radius,
                    half_length,
                } => (
                    What::Shape(RayShape::Capsule(radius, half_length)),
                    radius + half_length,
                ),
                GeomShape::Cylinder {
                    radius,
                    half_length,
                } => (
                    What::Shape(RayShape::Cylinder(radius, half_length)),
                    (radius * radius + half_length * half_length).sqrt(),
                ),
                GeomShape::Ellipsoid { radii } => (
                    What::Shape(RayShape::Ellipsoid(radii)),
                    radii[0].max(radii[1]).max(radii[2]),
                ),
                GeomShape::Mesh(_) => (What::Mesh(g), f64::INFINITY),
                GeomShape::HField(_) => (What::HField(g), f64::INFINITY),
                _ => continue,
            };
            let (pos, quat) = geom_pose(model, data, g);
            items.push(Item {
                what,
                pos,
                mat: quat_to_mat(quat),
                body: b,
                geom: Some(g),
                rbound,
            });
        }
        Self { items }
    }

    /// The first hit of the ray from `pnt` along `vec` (`model` as given to `new`).
    pub fn cast(&self, model: &Model, pnt: Vec3, vec: Vec3) -> Option<RayHit> {
        self.first(model, pnt, vec).map(|(h, _)| h)
    }

    /// The first hit with what a sensor needs to know of the surface: where, its normal
    /// (facing the ray) and which geom (for its colour or reflectivity).
    pub fn cast_surface(&self, model: &Model, pnt: Vec3, vec: Vec3) -> Option<SurfaceHit> {
        let (hit, k) = self.first(model, pnt, vec)?;
        let it = &self.items[k];
        let point = add(pnt, scale(vec, hit.dist));
        let (local, _) = ray_map(it.pos, &it.mat, point, vec);
        let n_local = match it.what {
            What::Shape(shape) => shape_normal(shape, local),
            What::Mesh(g) => match &model.geoms.shape[g] {
                GeomShape::Mesh(m) => {
                    // The face plane the point lies on: the one it is least behind.
                    let mut best = (f64::NEG_INFINITY, [0.0, 0.0, 1.0]);
                    for (poly, n) in m.polygons.iter().zip(&m.poly_normal) {
                        let v = m.vert[poly[0]];
                        let d = dot(*n, sub(local, [v[0] as f64, v[1] as f64, v[2] as f64]));
                        if d > best.0 {
                            best = (d, *n);
                        }
                    }
                    best.1
                }
                _ => unreachable!(),
            },
            What::HField(_) => {
                // From two neighbouring rays: the surface's slope there.
                let e = 1e-4 * (1.0 + hit.dist * norm(vec));
                let (u, v) = perpendiculars(vec);
                let p1 = self.first(model, add(pnt, scale(u, e)), vec);
                let p2 = self.first(model, add(pnt, scale(v, e)), vec);
                let n = match (p1, p2) {
                    (Some((h1, _)), Some((h2, _))) => {
                        let a = sub(add(add(pnt, scale(u, e)), scale(vec, h1.dist)), point);
                        let b = sub(add(add(pnt, scale(v, e)), scale(vec, h2.dist)), point);
                        cross(a, b)
                    }
                    _ => scale(vec, -1.0),
                };
                // Already in the world frame: back to local, to be turned again below.
                ray_map([0.0; 3], &it.mat, n, n).0
            }
        };
        let m = &it.mat;
        let mut normal = [
            m[0] * n_local[0] + m[1] * n_local[1] + m[2] * n_local[2],
            m[3] * n_local[0] + m[4] * n_local[1] + m[5] * n_local[2],
            m[6] * n_local[0] + m[7] * n_local[1] + m[8] * n_local[2],
        ];
        let len = norm(normal);
        normal = if len > 0.0 {
            scale(normal, 1.0 / len)
        } else {
            [0.0, 0.0, 1.0]
        };
        if dot(normal, vec) > 0.0 {
            normal = scale(normal, -1.0);
        }
        Some(SurfaceHit {
            dist: hit.dist,
            body: hit.body,
            geom: it.geom,
            point,
            normal,
        })
    }

    /// The first hit and the item hit.
    fn first(&self, model: &Model, pnt: Vec3, vec: Vec3) -> Option<(RayHit, usize)> {
        let mut best: Option<(RayHit, usize)> = None;
        let vv = dot(vec, vec);
        for (k, it) in self.items.iter().enumerate() {
            // Skip shapes the ray surely misses: its line passes outside their bounding
            // sphere (with room for rounding), or they lie behind the start.
            if it.rbound.is_finite() && vv > 0.0 {
                let d = sub(it.pos, pnt);
                let t = dot(d, vec) / vv;
                let r = it.rbound * (1.0 + 1e-9) + 1e-12;
                let closest = sub(d, scale(vec, t));
                if dot(closest, closest) > r * r || (t < 0.0 && dot(d, d) > r * r) {
                    continue;
                }
            }
            let dist = match it.what {
                What::Shape(shape) => ray_shape(it.pos, &it.mat, shape, pnt, vec),
                What::Mesh(g) => match &model.geoms.shape[g] {
                    GeomShape::Mesh(m) => ray_mesh(it.pos, &it.mat, m, pnt, vec),
                    _ => unreachable!(),
                },
                What::HField(g) => match &model.geoms.shape[g] {
                    GeomShape::HField(h) => ray_hfield(it.pos, &it.mat, h, pnt, vec),
                    _ => unreachable!(),
                },
            };
            if dist >= 0.0 && best.is_none_or(|(b, _)| dist < b.dist) {
                best = Some((
                    RayHit {
                        dist,
                        body: it.body,
                    },
                    k,
                ));
            }
        }
        best
    }
}

fn norm(v: Vec3) -> f64 {
    dot(v, v).sqrt()
}

/// A ray's hit on a surface (see `Scene::cast_surface`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SurfaceHit {
    /// Distance along the ray, in units of the direction vector's length.
    pub dist: f64,
    pub body: usize,
    /// The geom hit (`None`: the ground or a collision sphere).
    pub geom: Option<usize>,
    /// Where, and the surface's unit normal there, facing back along the ray.
    pub point: Vec3,
    pub normal: Vec3,
}

/// Two unit vectors perpendicular to `v` and to each other.
fn perpendiculars(v: Vec3) -> (Vec3, Vec3) {
    let a = if v[0].abs() < 0.9 {
        [1.0, 0.0, 0.0]
    } else {
        [0.0, 1.0, 0.0]
    };
    let u = cross(v, a);
    let u = scale(u, 1.0 / norm(u));
    let w = cross(v, u);
    (u, scale(w, 1.0 / norm(w)))
}

/// The outward normal of a shape at point `p` on its surface (its own frame; unscaled).
fn shape_normal(shape: RayShape, p: Vec3) -> Vec3 {
    match shape {
        RayShape::Plane { .. } => [0.0, 0.0, 1.0],
        RayShape::Sphere(_) => p,
        RayShape::Capsule(_, h) => [p[0], p[1], p[2] - p[2].clamp(-h, h)],
        RayShape::Ellipsoid(s) => [
            p[0] / (s[0] * s[0]),
            p[1] / (s[1] * s[1]),
            p[2] / (s[2] * s[2]),
        ],
        RayShape::Cylinder(r, h) => {
            // The cap or the side, whichever the point is nearer.
            if h - p[2].abs() < r - p[0].hypot(p[1]) {
                [0.0, 0.0, p[2].signum()]
            } else {
                [p[0], p[1], 0.0]
            }
        }
        RayShape::Box(s) => {
            let k = (0..3)
                .max_by(|&i, &j| (p[i].abs() / s[i]).total_cmp(&(p[j].abs() / s[j])))
                .unwrap();
            let mut n = [0.0; 3];
            n[k] = p[k].signum();
            n
        }
    }
}

/// Where the ray `pnt + x·vec` (x ≥ 0) first meets a shape at `pos` with orientation `mat`
/// (row-major): `x`, or −1 if it misses (MuJoCo's `mju_rayGeom`).
pub fn ray_shape(pos: Vec3, mat: &[f64; 9], shape: RayShape, pnt: Vec3, vec: Vec3) -> f64 {
    match shape {
        RayShape::Plane { half } => ray_plane(pos, mat, half, pnt, vec),
        RayShape::Sphere(r) => ray_sphere(pos, r * r, pnt, vec),
        RayShape::Capsule(r, h) => ray_capsule(pos, mat, [r, h], pnt, vec),
        RayShape::Ellipsoid(s) => ray_ellipsoid(pos, mat, s, pnt, vec),
        RayShape::Cylinder(r, h) => ray_cylinder(pos, mat, [r, h], pnt, vec),
        RayShape::Box(s) => ray_box(pos, mat, s, pnt, vec),
    }
}

/// Where the ray first meets a mesh's triangles (MuJoCo's `mj_rayMesh`), −1 if it misses.
pub fn ray_mesh(
    pos: Vec3,
    mat: &[f64; 9],
    mesh: &crate::collision::mesh::ConvexMesh,
    pnt: Vec3,
    vec: Vec3,
) -> f64 {
    let a = mesh.aamm;
    let size = [0, 1, 2].map(|k| a[k].abs().max(a[3 + k].abs()));
    if ray_box(pos, mat, size, pnt, vec) < 0.0 {
        return -1.0;
    }
    let (lpnt, lvec) = ray_map(pos, mat, pnt, vec);
    // Two axes across the ray.
    let mut b0 = [1.0; 3];
    if lvec[0].abs() >= lvec[1].abs() && lvec[0].abs() >= lvec[2].abs() {
        b0[0] = 0.0;
    } else if lvec[1].abs() >= lvec[2].abs() {
        b0[1] = 0.0;
    } else {
        b0[2] = 0.0;
    }
    let mut b1 = add(b0, scale(lvec, -dot(lvec, b0) / dot(lvec, lvec)));
    crate::collision::ccd::normalize3(&mut b1);
    b0 = cross(b1, lvec);
    crate::collision::ccd::normalize3(&mut b0);
    let mut x = -1.0;
    for f in &mesh.face {
        let v = f.map(|i| mesh.vert[i].map(|c| c as f64));
        let sol = ray_triangle(v, lpnt, lvec, b0, b1);
        if sol >= 0.0 && (x < 0.0 || sol < x) {
            x = sol;
        }
    }
    x
}

/// MuJoCo's `mju_rayTriangle`: `b0`, `b1` span the plane across the ray.
fn ray_triangle(v: [Vec3; 3], lpnt: Vec3, lvec: Vec3, b0: Vec3, b1: Vec3) -> f64 {
    let dif = v.map(|p| sub(p, lpnt));
    let planar = dif.map(|d| [dot(b0, d), dot(b1, d)]);
    for k in 0..2 {
        if planar.iter().all(|p| p[k] > 0.0) || planar.iter().all(|p| p[k] < 0.0) {
            return -1.0;
        }
    }
    let a = [
        planar[0][0] - planar[2][0],
        planar[1][0] - planar[2][0],
        planar[0][1] - planar[2][1],
        planar[1][1] - planar[2][1],
    ];
    let b = [-planar[2][0], -planar[2][1]];
    let det = a[0] * a[3] - a[1] * a[2];
    if det.abs() < MINVAL {
        return -1.0;
    }
    let t0 = (a[3] * b[0] - a[1] * b[1]) / det;
    let t1 = (-a[2] * b[0] + a[0] * b[1]) / det;
    if t0 < 0.0 || t1 < 0.0 || t0 + t1 > 1.0 {
        return -1.0;
    }
    let nrm = cross(sub(v[0], v[2]), sub(v[1], v[2]));
    let denom = dot(lvec, nrm);
    if denom.abs() < MINVAL {
        return -1.0;
    }
    let x = -dot(sub(lpnt, v[2]), nrm) / denom;
    if x < 0.0 { -1.0 } else { x }
}

/// The ray in the shape's frame.
fn ray_map(pos: Vec3, mat: &[f64; 9], pnt: Vec3, vec: Vec3) -> (Vec3, Vec3) {
    let dif = sub(pnt, pos);
    let t = |v: Vec3| {
        [
            mat[0] * v[0] + mat[3] * v[1] + mat[6] * v[2],
            mat[1] * v[0] + mat[4] * v[1] + mat[7] * v[2],
            mat[2] * v[0] + mat[5] * v[1] + mat[8] * v[2],
        ]
    };
    (t(dif), t(vec))
}

/// Both roots of `a·x² + 2b·x + c = 0` (ascending, −1 if none) and the smallest ≥ 0.
fn ray_quad(a: f64, b: f64, c: f64) -> (f64, [f64; 2]) {
    let det = b * b - a * c;
    if det < 0.0 || a < MINVAL {
        return (-1.0, [-1.0, -1.0]);
    }
    let det = det.sqrt();
    let x = [(-b - det) / a, (-b + det) / a];
    let best = if x[0] >= 0.0 {
        x[0]
    } else if x[1] >= 0.0 {
        x[1]
    } else {
        -1.0
    };
    (best, x)
}

fn ray_plane(pos: Vec3, mat: &[f64; 9], half: [f64; 2], pnt: Vec3, vec: Vec3) -> f64 {
    let (lp, lv) = ray_map(pos, mat, pnt, vec);
    if lv[2] > -MINVAL {
        return -1.0;
    }
    let x = -lp[2] / lv[2];
    if x < 0.0 {
        return -1.0;
    }
    let (p0, p1) = (lp[0] + x * lv[0], lp[1] + x * lv[1]);
    if (half[0] <= 0.0 || p0.abs() <= half[0]) && (half[1] <= 0.0 || p1.abs() <= half[1]) {
        x
    } else {
        -1.0
    }
}

fn ray_sphere(pos: Vec3, dist_sqr: f64, pnt: Vec3, vec: Vec3) -> f64 {
    let dif = sub(pnt, pos);
    let a = vec[0] * vec[0] + vec[1] * vec[1] + vec[2] * vec[2];
    let b = vec[0] * dif[0] + vec[1] * dif[1] + vec[2] * dif[2];
    let c = dif[0] * dif[0] + dif[1] * dif[1] + dif[2] * dif[2] - dist_sqr;
    ray_quad(a, b, c).0
}

fn ray_capsule(pos: Vec3, mat: &[f64; 9], size: [f64; 2], pnt: Vec3, vec: Vec3) -> f64 {
    let ssz = size[0] + size[1];
    if ray_sphere(pos, ssz * ssz, pnt, vec) < 0.0 {
        return -1.0;
    }
    let (lp, lv) = ray_map(pos, mat, pnt, vec);
    let mut x = -1.0f64;
    let mut take = |s: f64| {
        if s >= 0.0 && (x < 0.0 || s < x) {
            x = s;
        }
    };
    // Round side.
    let a = lv[0] * lv[0] + lv[1] * lv[1];
    let b = lv[0] * lp[0] + lv[1] * lp[1];
    let c = lp[0] * lp[0] + lp[1] * lp[1] - size[0] * size[0];
    let sol = ray_quad(a, b, c).0;
    if sol >= 0.0 && (lp[2] + sol * lv[2]).abs() <= size[1] {
        take(sol);
    }
    // End caps: half spheres.
    let a = lv[0] * lv[0] + lv[1] * lv[1] + lv[2] * lv[2];
    for side in [1.0, -1.0] {
        let d = [lp[0], lp[1], lp[2] - side * size[1]];
        let b = lv[0] * d[0] + lv[1] * d[1] + lv[2] * d[2];
        let c = d[0] * d[0] + d[1] * d[1] + d[2] * d[2] - size[0] * size[0];
        for xi in ray_quad(a, b, c).1 {
            let z = lp[2] + xi * lv[2];
            if xi >= 0.0
                && (if side > 0.0 {
                    z >= size[1]
                } else {
                    z <= -size[1]
                })
            {
                take(xi);
            }
        }
    }
    x
}

fn ray_ellipsoid(pos: Vec3, mat: &[f64; 9], size: Vec3, pnt: Vec3, vec: Vec3) -> f64 {
    let (lp, lv) = ray_map(pos, mat, pnt, vec);
    let s = size.map(|x| 1.0 / (x * x));
    let a = s[0] * lv[0] * lv[0] + s[1] * lv[1] * lv[1] + s[2] * lv[2] * lv[2];
    let b = s[0] * lv[0] * lp[0] + s[1] * lv[1] * lp[1] + s[2] * lv[2] * lp[2];
    let c = s[0] * lp[0] * lp[0] + s[1] * lp[1] * lp[1] + s[2] * lp[2] * lp[2] - 1.0;
    ray_quad(a, b, c).0
}

fn ray_cylinder(pos: Vec3, mat: &[f64; 9], size: [f64; 2], pnt: Vec3, vec: Vec3) -> f64 {
    let ssz = size[0] * size[0] + size[1] * size[1];
    if ray_sphere(pos, ssz, pnt, vec) < 0.0 {
        return -1.0;
    }
    let (lp, lv) = ray_map(pos, mat, pnt, vec);
    let mut x = -1.0f64;
    if lv[2].abs() > MINVAL {
        for side in [-1.0, 1.0] {
            let sol = (side * size[1] - lp[2]) / lv[2];
            if sol >= 0.0 {
                let (p0, p1) = (lp[0] + sol * lv[0], lp[1] + sol * lv[1]);
                if p0 * p0 + p1 * p1 <= size[0] * size[0] && (x < 0.0 || sol < x) {
                    x = sol;
                }
            }
        }
    }
    let a = lv[0] * lv[0] + lv[1] * lv[1];
    let b = lv[0] * lp[0] + lv[1] * lp[1];
    let c = lp[0] * lp[0] + lp[1] * lp[1] - size[0] * size[0];
    let sol = ray_quad(a, b, c).0;
    if sol >= 0.0 && (lp[2] + sol * lv[2]).abs() <= size[1] && (x < 0.0 || sol < x) {
        x = sol;
    }
    x
}

fn ray_box(pos: Vec3, mat: &[f64; 9], size: Vec3, pnt: Vec3, vec: Vec3) -> f64 {
    ray_box_all(pos, mat, size, pnt, vec).0
}

/// `ray_box`, also returning where the ray crosses each face (−x, +x, −y, +y, −z, +z;
/// −1 where it does not).
fn ray_box_all(pos: Vec3, mat: &[f64; 9], size: Vec3, pnt: Vec3, vec: Vec3) -> (f64, [f64; 6]) {
    let mut all = [-1.0; 6];
    let ssz = size[0] * size[0] + size[1] * size[1] + size[2] * size[2];
    if ray_sphere(pos, ssz, pnt, vec) < 0.0 {
        return (-1.0, all);
    }
    const IFACE: [[usize; 2]; 3] = [[1, 2], [0, 2], [0, 1]];
    let (lp, lv) = ray_map(pos, mat, pnt, vec);
    let mut x = -1.0f64;
    for i in 0..3 {
        if lv[i].abs() <= MINVAL {
            continue;
        }
        for side in [-1.0, 1.0] {
            let sol = (side * size[i] - lp[i]) / lv[i];
            if sol >= 0.0 {
                let [a, b] = IFACE[i];
                let (p0, p1) = (lp[a] + sol * lv[a], lp[b] + sol * lv[b]);
                if p0.abs() <= size[a] && p1.abs() <= size[b] {
                    if x < 0.0 || sol < x {
                        x = sol;
                    }
                    all[2 * i + if side > 0.0 { 1 } else { 0 }] = sol;
                }
            }
        }
    }
    (x, all)
}

/// Where the ray first meets a heightfield at `pos` with orientation `mat`: its surface
/// triangles, its base box, or its sides (MuJoCo's `mj_rayHfield`); −1 if it misses.
pub fn ray_hfield(
    pos: Vec3,
    mat: &[f64; 9],
    h: &crate::collision::hfield::HField,
    pnt: Vec3,
    vec: Vec3,
) -> f64 {
    let (nrow, ncol, size, data) = (h.nrow, h.ncol, h.size, &h.data);
    let base_size = [size[0], size[1], size[3] * 0.5];
    let base_pos = [
        pos[0] - mat[2] * size[3] * 0.5,
        pos[1] - mat[5] * size[3] * 0.5,
        pos[2] - mat[8] * size[3] * 0.5,
    ];
    let top_size = [size[0], size[1], size[2] * 0.5];
    let top_pos = [
        pos[0] + mat[2] * size[2] * 0.5,
        pos[1] + mat[5] * size[2] * 0.5,
        pos[2] + mat[8] * size[2] * 0.5,
    ];
    let mut x = ray_box(base_pos, mat, base_size, pnt, vec);
    let (top, all) = ray_box_all(top_pos, mat, top_size, pnt, vec);
    if top < 0.0 {
        return x;
    }
    let (lpnt, lvec) = ray_map(pos, mat, pnt, vec);
    let mut b0 = [1.0; 3];
    if lvec[0].abs() >= lvec[1].abs() && lvec[0].abs() >= lvec[2].abs() {
        b0[0] = 0.0;
    } else if lvec[1].abs() >= lvec[2].abs() {
        b0[1] = 0.0;
    } else {
        b0[2] = 0.0;
    }
    let mut b1 = add(b0, scale(lvec, -dot(lvec, b0) / dot(lvec, lvec)));
    crate::collision::ccd::normalize3(&mut b1);
    b0 = cross(b1, lvec);
    crate::collision::ccd::normalize3(&mut b0);

    // The stretch of the ray inside the top box.
    let mut seg = [0.0, top];
    for &a in &all {
        if a > seg[1] {
            seg = [top, a];
        }
    }
    let dx = (2.0 * size[0]) / (ncol - 1) as f64;
    let dy = (2.0 * size[1]) / (nrow - 1) as f64;
    let sx = seg.map(|t| (lpnt[0] + t * lvec[0] + size[0]) / dx);
    let sy = seg.map(|t| (lpnt[1] + t * lvec[1] + size[1]) / dy);
    let clamp = |lo: f64, hi: f64, n: usize| {
        let a = (lo.floor() as i64 - 1).max(0) as usize;
        let b = (hi.ceil() as i64 + 1).min(n as i64 - 1).max(0) as usize;
        (a, b)
    };
    let (cmin, cmax) = clamp(sx[0].min(sx[1]), sx[0].max(sx[1]), ncol);
    let (rmin, rmax) = clamp(sy[0].min(sy[1]), sy[0].max(sy[1]), nrow);
    let v = |r: usize, c: usize| {
        [
            dx * c as f64 - size[0],
            dy * r as f64 - size[1],
            data[r * ncol + c] as f64 * size[2],
        ]
    };
    for r in rmin..rmax {
        for c in cmin..cmax {
            for tri in [
                [v(r, c), v(r, c + 1), v(r + 1, c + 1)],
                [v(r, c), v(r + 1, c + 1), v(r + 1, c)],
            ] {
                let sol = ray_triangle(tri, lpnt, lvec, b0, b1);
                if sol >= 0.0 && (x < 0.0 || sol < x) {
                    x = sol;
                }
            }
        }
    }
    // The four sides of the top box, below the edge profile.
    #[allow(clippy::needless_range_loop)]
    for i in 0..4 {
        if all[i] >= 0.0 && (all[i] < x || x < 0.0) {
            let z = (lpnt[2] + all[i] * lvec[2]) / size[2];
            let (y, y0, z0, z1);
            if i < 2 {
                y = (lpnt[1] + all[i] * lvec[1] + size[1]) / dy;
                y0 = 0f64.max(((nrow - 2) as f64).min(y.floor()));
                let col = if i == 1 { ncol - 1 } else { 0 };
                z0 = data[y0.round() as usize * ncol + col] as f64;
                z1 = data[(y0 + 1.0).round() as usize * ncol + col] as f64;
            } else {
                y = (lpnt[0] + all[i] * lvec[0] + size[0]) / dx;
                y0 = 0f64.max(((ncol - 2) as f64).min(y.floor()));
                let row = if i == 3 { (nrow - 1) * ncol } else { 0 };
                z0 = data[y0.round() as usize + row] as f64;
                z1 = data[(y0 + 1.0).round() as usize + row] as f64;
            }
            if z < z0 * (y0 + 1.0 - y) + z1 * (y - y0) {
                x = all[i];
            }
        }
    }
    x
}

#[cfg(test)]
mod tests {
    use super::*;
    const WORLD_BODY: usize = crate::WORLD;

    const I: [f64; 9] = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];

    #[test]
    fn rays_hit_each_shape_at_its_surface() {
        let down = [0.0, 0.0, -1.0];
        let from = [0.0, 0.0, 2.0];
        let hit = |s| ray_shape([0.0; 3], &I, s, from, down);
        assert!((hit(RayShape::Sphere(0.5)) - 1.5).abs() < 1e-12);
        assert!((hit(RayShape::Capsule(0.2, 0.5)) - 1.3).abs() < 1e-12);
        assert!((hit(RayShape::Cylinder(0.2, 0.5)) - 1.5).abs() < 1e-12);
        assert!((hit(RayShape::Box([0.1, 0.1, 0.3])) - 1.7).abs() < 1e-12);
        assert!((hit(RayShape::Ellipsoid([0.1, 0.1, 0.4])) - 1.6).abs() < 1e-12);
        assert!((hit(RayShape::Plane { half: [0.0; 2] }) - 2.0).abs() < 1e-12);
        // Sideways past them: misses.
        let miss = |s| ray_shape([0.0; 3], &I, s, [1.0, 0.0, 2.0], down);
        assert_eq!(miss(RayShape::Sphere(0.5)), -1.0);
        assert_eq!(miss(RayShape::Box([0.1, 0.1, 0.3])), -1.0);
        // From below, a plane is not seen.
        assert_eq!(
            ray_shape(
                [0.0; 3],
                &I,
                RayShape::Plane { half: [0.0; 2] },
                [0.0; 3],
                [0.0, 0.0, 1.0]
            ),
            -1.0
        );
    }

    #[test]
    fn surface_hits_give_the_normal_facing_the_ray() {
        use crate::physics::model::UsedBy;
        use crate::{Data, forward};
        let mut m = Model::new(0.002);
        m.ground = Some(Default::default());
        let tilt = crate::math::quat_from_axis_angle([0.0, 0.0, 1.0], 0.5);
        let shapes = [
            GeomShape::Box {
                half: [0.2, 0.3, 0.4],
            },
            GeomShape::Sphere { radius: 0.3 },
            GeomShape::Capsule {
                radius: 0.2,
                half_length: 0.3,
            },
            GeomShape::Cylinder {
                radius: 0.25,
                half_length: 0.3,
            },
            GeomShape::Ellipsoid {
                radii: [0.2, 0.3, 0.4],
            },
        ];
        for (k, shape) in shapes.into_iter().enumerate() {
            m.add_geom(
                WORLD_BODY,
                [2.0 * k as f64, 0.0, 1.0],
                tilt,
                shape,
                UsedBy::Constraint,
            );
        }
        let mut d = Data::new(&m);
        forward(&m, &mut d);
        let sc = Scene::new(&m, &d, None);
        let close = |a: Vec3, b: Vec3| (0..3).all(|i| (a[i] - b[i]).abs() < 1e-9);
        // Straight down onto each top (box, sphere, capsule, cylinder cap, ellipsoid): up.
        for k in 0..5 {
            let h = sc
                .cast_surface(&m, [2.0 * k as f64, 0.0, 3.0], [0.0, 0.0, -1.0])
                .unwrap();
            assert!(close(h.normal, [0.0, 0.0, 1.0]), "{k}: {:?}", h.normal);
            assert_eq!(h.geom, Some(k));
        }
        // Sideways at the box: its face, turned with it.
        let h = sc
            .cast_surface(&m, [-2.0, 0.0, 1.0], [1.0, 0.0, 0.0])
            .unwrap();
        assert!(
            close(h.normal, [-(0.5f64).cos(), -(0.5f64).sin(), 0.0]),
            "{:?}",
            h.normal
        );
        // The cylinder's side, at its axis' height: radial.
        let h = sc
            .cast_surface(&m, [6.0, -3.0, 1.0], [0.0, 1.0, 0.0])
            .unwrap();
        assert!(close(h.normal, [0.0, -1.0, 0.0]), "{:?}", h.normal);
        // The sphere off-centre: along the radius.
        let h = sc
            .cast_surface(&m, [2.1, -3.0, 1.1], [0.0, 1.0, 0.0])
            .unwrap();
        let r = sub(h.point, [2.0, 0.0, 1.0]);
        assert!(close(h.normal, scale(r, 1.0 / norm(r))));
        // The ground, between the shapes.
        let h = sc
            .cast_surface(&m, [1.0, 0.0, 3.0], [0.3, 0.0, -1.0])
            .unwrap();
        assert_eq!(h.geom, None);
        assert!(close(h.normal, [0.0, 0.0, 1.0]) && h.point[2].abs() < 1e-12);
        // And `cast` agrees on where.
        let c = sc.cast(&m, [1.0, 0.0, 3.0], [0.3, 0.0, -1.0]).unwrap();
        assert_eq!(c.dist, h.dist);
    }

    #[test]
    fn mesh_hits_give_the_face_normal() {
        use crate::collision::mesh::ConvexMesh;
        use crate::{Data, forward};
        let mut m = Model::new(0.002);
        // A unit cube as a mesh.
        let mut v = Vec::new();
        for z in [0.0, 1.0] {
            for y in [0.0, 1.0] {
                for x in [0.0, 1.0] {
                    v.extend_from_slice(&[x, y, z]);
                }
            }
        }
        let cube = ConvexMesh::compile("cube", &v, &[], &Default::default()).unwrap();
        m.add_mesh(WORLD_BODY, [0.0; 3], [1.0, 0.0, 0.0, 0.0], cube, 0.01);
        let mut d = Data::new(&m);
        forward(&m, &mut d);
        let sc = Scene::new(&m, &d, None);
        let h = sc
            .cast_surface(&m, [0.3, -2.0, 0.6], [0.0, 1.0, 0.0])
            .unwrap();
        assert!((h.dist - 2.0).abs() < 1e-6, "{}", h.dist);
        assert!((h.normal[1] + 1.0).abs() < 1e-6, "{:?}", h.normal);
    }
}
