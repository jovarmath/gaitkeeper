//! Ray casting, as MuJoCo's `mj_ray`: where a ray first hits the model's shapes. Used by
//! rangefinder and touch sensors, and handy on its own (line of sight, a foot's clearance).
//!
//! ```
//! use gaitkeeper::{Data, Model, forward, ray};
//! let mut model = Model::new(0.002);
//! model.ground = Some(Default::default());
//! let mut data = Data::new(&model);
//! forward(&model, &mut data);
//! // Straight down from 1 m: the ground is 1 m away.
//! let hit = ray::cast(&model, &data, [0.0, 0.0, 1.0], [0.0, 0.0, -1.0], None).unwrap();
//! assert!((hit.dist - 1.0).abs() < 1e-12);
//! ```

use crate::collision::geom_pose;
use crate::data::Data;
use crate::math::*;
use crate::model::{GeomShape, Model};
use crate::narrowphase::quat_to_mat;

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
/// ground, collision spheres and geoms (heightfields are not hit yet).
pub fn cast(
    model: &Model,
    data: &Data,
    pnt: Vec3,
    vec: Vec3,
    exclude: Option<usize>,
) -> Option<RayHit> {
    let mut best: Option<RayHit> = None;
    let mut consider = |dist: f64, body: usize| {
        if dist >= 0.0 && best.is_none_or(|b| dist < b.dist) {
            best = Some(RayHit { dist, body });
        }
    };
    let identity = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
    if let Some(g) = model.ground
        && exclude != Some(crate::WORLD)
    {
        let shape = RayShape::Plane { half: [0.0; 2] };
        consider(
            ray_shape([0.0, 0.0, g.height], &identity, shape, pnt, vec),
            crate::WORLD,
        );
    }
    let sp = &model.spheres;
    for s in 0..sp.body.len() {
        let b = sp.body[s];
        if !sp.used_by[s].constraint() || exclude == Some(b) {
            continue;
        }
        let c = add(data.xpos[b], quat_rotate(data.xquat[b], sp.pos[s]));
        consider(
            ray_shape(c, &identity, RayShape::Sphere(sp.radius[s]), pnt, vec),
            b,
        );
    }
    let gm = &model.geoms;
    for g in 0..gm.body.len() {
        let b = gm.body[g];
        if !gm.used_by[g].constraint() || exclude == Some(b) {
            continue;
        }
        let shape = match gm.shape[g] {
            GeomShape::Box { half } => RayShape::Box(half),
            GeomShape::Sphere { radius } => RayShape::Sphere(radius),
            GeomShape::Capsule {
                radius,
                half_length,
            } => RayShape::Capsule(radius, half_length),
            GeomShape::Cylinder {
                radius,
                half_length,
            } => RayShape::Cylinder(radius, half_length),
            GeomShape::Ellipsoid { radii } => RayShape::Ellipsoid(radii),
            _ => continue,
        };
        let (pos, quat) = geom_pose(model, data, g);
        consider(ray_shape(pos, &quat_to_mat(quat), shape, pnt, vec), b);
    }
    best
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
    let ssz = size[0] * size[0] + size[1] * size[1] + size[2] * size[2];
    if ray_sphere(pos, ssz, pnt, vec) < 0.0 {
        return -1.0;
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
                if p0.abs() <= size[a] && p1.abs() <= size[b] && (x < 0.0 || sol < x) {
                    x = sol;
                }
            }
        }
    }
    x
}

#[cfg(test)]
mod tests {
    use super::*;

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
}
