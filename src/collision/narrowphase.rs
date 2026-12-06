//! Exact shape-against-shape collision for the constraint solver, ported from MuJoCo 4.1
//! (`engine_collision_primitive.c`, `engine_collision_box.c`): the same functions for the
//! same shape pairs, so contacts come out where MuJoCo puts them.
//!
//! | | sphere | capsule | cylinder | box |
//! |---|---|---|---|---|
//! | **plane** | ✓ | ✓ (2 points) | ✓ (up to 4) | ✓ (up to 4) |
//! | **sphere** | ✓ | ✓ | ✓ | ✓ |
//! | **capsule** | | ✓ (2 if parallel) | – | ✓ (up to 2) |
//! | **cylinder** | | | – | – |
//! | **box** | | | | ✓ (face clipping, up to 8) |
//!
//! (– : MuJoCo uses general convex collision there; not supported yet.)
//!
//! Conventions as MuJoCo's: shapes are ordered by kind (plane < sphere < capsule <
//! cylinder < box); the normal points from the first shape to the second; `dist` is the
//! signed distance between the surfaces (negative = overlap) and `pos` is midway between
//! them. Rotations are row-major 3×3 matrices whose columns are the shape's axes.

use crate::math::{Vec3, add, cross, dot, scale, sub};

/// Row-major rotation matrix (MuJoCo's `xmat`).
pub type Mat3 = [f64; 9];

const MINVAL: f64 = 1e-15;
const MAXVAL: f64 = 1e10;

/// Shape kinds in MuJoCo's order (it decides which shape comes first in a pair).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Kind {
    Plane,
    /// A MuJoCo heightfield, in `Prim::hfield`.
    HField,
    Sphere,
    Capsule,
    Ellipsoid,
    Cylinder,
    Box,
    /// A convex mesh (its hull), in `Prim::mesh`.
    Mesh,
}

/// A shape placed in the world. `size` as MuJoCo's `geom_size`: sphere `[r]`, capsule and
/// cylinder `[r, half length]`, box half sizes; a plane is infinite with normal = local z.
/// A mesh's vertices are in `mesh`, in this frame; its `size` is unused.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Prim<'a> {
    pub kind: Kind,
    pub pos: Vec3,
    pub mat: Mat3,
    pub size: [f64; 3],
    pub mesh: Option<&'a crate::collision::mesh::ConvexMesh>,
    pub hfield: Option<&'a crate::collision::hfield::HField>,
}

impl Prim<'_> {
    /// A box around the shape in its own frame: centre and half sizes (none for the
    /// unbounded plane and heightfield).
    pub fn obb(&self) -> Option<(Vec3, Vec3)> {
        let s = self.size;
        match self.kind {
            Kind::Plane | Kind::HField => None,
            Kind::Sphere => Some(([0.0; 3], [s[0]; 3])),
            Kind::Capsule => Some(([0.0; 3], [s[0], s[0], s[0] + s[1]])),
            Kind::Cylinder => Some(([0.0; 3], [s[0], s[0], s[1]])),
            Kind::Ellipsoid | Kind::Box => Some(([0.0; 3], s)),
            Kind::Mesh => self.mesh.map(|m| {
                let a = m.aamm;
                (
                    std::array::from_fn(|i| 0.5 * (a[i] + a[i + 3])),
                    std::array::from_fn(|i| 0.5 * (a[i + 3] - a[i])),
                )
            }),
        }
    }

    /// Radius of a sphere around `pos` that holds the shape (∞ for a plane).
    pub fn rbound(&self) -> f64 {
        let s = self.size;
        match self.kind {
            Kind::Plane => f64::INFINITY,
            Kind::Sphere => s[0],
            Kind::Capsule => s[0] + s[1],
            Kind::Ellipsoid => s[0].max(s[1]).max(s[2]),
            Kind::Cylinder => (s[0] * s[0] + s[1] * s[1]).sqrt(),
            Kind::Box => dot(s, s).sqrt(),
            Kind::Mesh => self.mesh.map_or(0.0, |m| m.rbound()),
            Kind::HField => self.hfield.map_or(0.0, |h| h.rbound()),
        }
    }
}

/// One contact point between two shapes.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PreContact {
    /// Signed distance between the surfaces (< 0: overlapping).
    pub dist: f64,
    /// Midway between the surfaces.
    pub pos: Vec3,
    /// Unit normal, from the first shape to the second.
    pub normal: Vec3,
    /// Second axis for the contact frame if the shapes fix one, else zero.
    pub tangent: Vec3,
}

/// Contacts between `a` and `b` (with `a.kind <= b.kind`) closer than `margin`, appended
/// to `out`. Returns `false` for a pair of kinds that is not supported.
pub fn collide(a: &Prim, b: &Prim, margin: f64, out: &mut Vec<PreContact>) -> bool {
    use Kind::*;
    debug_assert!(a.kind <= b.kind);
    let (p1, m1, s1, p2, m2, s2) = (a.pos, &a.mat, a.size, b.pos, &b.mat, b.size);
    match (a.kind, b.kind) {
        (Plane, Sphere) => {
            if let Some(c) = plane_sphere(margin, p1, col(m1, 2), p2, s2[0]) {
                out.push(c);
            }
        }
        (Plane, Capsule) => plane_capsule(out, margin, p1, m1, p2, m2, s2),
        (Plane, Cylinder) => plane_cylinder(out, margin, p1, m1, p2, m2, s2),
        (Plane, Box) => plane_box(out, margin, p1, m1, p2, m2, s2),
        (Sphere, Sphere) => out.extend(sphere_sphere(margin, p1, m1, s1[0], p2, m2, s2[0])),
        (Sphere, Capsule) => out.extend(sphere_capsule(margin, p1, m1, s1, p2, m2, s2)),
        (Sphere, Cylinder) => out.extend(sphere_cylinder(margin, p1, m1, s1, p2, m2, s2)),
        (Sphere, Box) => out.extend(sphere_box(margin, p1, s1, p2, m2, s2)),
        (Capsule, Capsule) => capsule_capsule(out, margin, p1, m1, s1, p2, m2, s2),
        (Capsule, Box) => {
            capsule_box(out, margin, p1, m1, s1, p2, m2, s2);
        }
        (Box, Box) => box_box(out, margin, p1, m1, s1, p2, m2, s2),
        // MuJoCo collides neither planes nor heightfields with each other.
        (Plane | HField, Plane | HField) => return false,
        (HField, _) => crate::collision::ccd::hfield_convex(a, b, margin, out),
        // No special function in MuJoCo either: general convex collision (GJK/EPA).
        (Plane, _) => crate::collision::ccd::plane_convex(a, b, margin, out),
        _ => crate::collision::ccd::convex(a, b, margin, out),
    }
    true
}

// ---- small helpers (MuJoCo's mju_* in the same floating-point order) ----

/// Column `k` of `m`: the shape's local axis `k` in world coordinates.
pub fn col(m: &Mat3, k: usize) -> Vec3 {
    [m[k], m[3 + k], m[6 + k]]
}

pub(crate) fn mat_vec(m: &Mat3, v: Vec3) -> Vec3 {
    [
        m[0] * v[0] + m[1] * v[1] + m[2] * v[2],
        m[3] * v[0] + m[4] * v[1] + m[5] * v[2],
        m[6] * v[0] + m[7] * v[1] + m[8] * v[2],
    ]
}

fn mat_t_vec(m: &Mat3, v: Vec3) -> Vec3 {
    [
        m[0] * v[0] + m[3] * v[1] + m[6] * v[2],
        m[1] * v[0] + m[4] * v[1] + m[7] * v[2],
        m[2] * v[0] + m[5] * v[1] + m[8] * v[2],
    ]
}

/// `a + s·b` (mju_addScl3).
fn add_scl(a: Vec3, b: Vec3, s: f64) -> Vec3 {
    [a[0] + b[0] * s, a[1] + b[1] * s, a[2] + b[2] * s]
}

/// Normalize in place, return the old length; a tiny vector becomes (1, 0, 0).
fn normalize3(v: &mut Vec3) -> f64 {
    let norm = dot(*v, *v).sqrt();
    if norm < MINVAL {
        *v = [1.0, 0.0, 0.0];
    } else {
        let inv = 1.0 / norm;
        *v = [v[0] * inv, v[1] * inv, v[2] * inv];
    }
    norm
}

/// MuJoCo's `mju_quat2Mat`.
pub fn quat_to_mat(q: [f64; 4]) -> Mat3 {
    if q == [1.0, 0.0, 0.0, 0.0] {
        return [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
    }
    let (q00, q01, q02, q03) = (q[0] * q[0], q[0] * q[1], q[0] * q[2], q[0] * q[3]);
    let (q11, q12, q13) = (q[1] * q[1], q[1] * q[2], q[1] * q[3]);
    let (q22, q23, q33) = (q[2] * q[2], q[2] * q[3], q[3] * q[3]);
    // The diagonal grouped as MuJoCo's mji_quat2Mat does (same rounding).
    let (d02, d13) = (q00 - q22, q11 - q33);
    [
        d02 + d13,
        2.0 * (q12 - q03),
        2.0 * (q13 + q02),
        2.0 * (q12 + q03),
        (q00 + q22) - (q11 + q33),
        2.0 * (q23 - q01),
        2.0 * (q13 - q02),
        2.0 * (q23 + q01),
        d02 - d13,
    ]
}

fn pc(dist: f64, pos: Vec3, normal: Vec3) -> PreContact {
    PreContact {
        dist,
        pos,
        normal,
        tangent: [0.0; 3],
    }
}

// ---- plane ----

/// Plane through `pp` with normal `n`, against a sphere.
fn plane_sphere(margin: f64, pp: Vec3, n: Vec3, ps: Vec3, r: f64) -> Option<PreContact> {
    let cdist = dot(sub(ps, pp), n);
    if cdist > margin + r {
        return None;
    }
    let dist = cdist - r;
    Some(pc(dist, add(ps, scale(n, -dist / 2.0 - r)), n))
}

fn plane_capsule(
    out: &mut Vec<PreContact>,
    margin: f64,
    p1: Vec3,
    m1: &Mat3,
    p2: Vec3,
    m2: &Mat3,
    s2: [f64; 3],
) {
    let axis = col(m2, 2);
    let segment = scale(axis, s2[1]);
    for end in [add(p2, segment), sub(p2, segment)] {
        if let Some(mut c) = plane_sphere(margin, p1, col(m1, 2), end, s2[0]) {
            c.tangent = axis;
            out.push(c);
        }
    }
}

fn plane_cylinder(
    out: &mut Vec<PreContact>,
    margin: f64,
    p1: Vec3,
    m1: &Mat3,
    p2: Vec3,
    m2: &Mat3,
    s2: [f64; 3],
) {
    let normal = col(m1, 2);
    let mut axis = col(m2, 2);
    let mut prjaxis = dot(normal, axis);
    if prjaxis > 0.0 {
        axis = scale(axis, -1.0);
        prjaxis = -prjaxis;
    }
    let dist0 = dot(sub(p2, p1), normal);
    // Remove the component of −normal along the axis.
    let mut vec = cross(axis, cross(axis, normal));
    let len_sqr = dot(vec, vec);
    if len_sqr >= MINVAL * MINVAL {
        vec = scale(vec, s2[0] / len_sqr.sqrt());
    } else {
        vec = scale(col(m2, 0), s2[0]); // disk parallel to the plane
    }
    let prjvec = dot(vec, normal);
    let axis = scale(axis, s2[1]);
    let prjaxis = prjaxis * s2[1];

    let mut put = |dist: f64, p: Vec3| {
        out.push(pc(dist, add_scl(p, normal, -dist * 0.5), normal));
    };
    let d1 = dist0 + prjaxis + prjvec;
    if d1 > margin {
        return; // nearest point is above the margin
    }
    put(d1, add(add(p2, vec), axis));
    let d2 = dist0 - prjaxis + prjvec;
    if d2 <= margin {
        put(d2, sub(add(p2, vec), axis));
    }
    // Two more points on the rim on the side closer to the plane.
    let prjvec1 = -prjvec * 0.5;
    let d3 = dist0 + prjaxis + prjvec1;
    if d3 <= margin {
        let mut vec1 = cross(vec, axis);
        normalize3(&mut vec1);
        let vec1 = scale(vec1, s2[0] * 3f64.sqrt() / 2.0);
        put(d3, add_scl(add(add(p2, vec1), axis), vec, -0.5));
        put(d3, add_scl(add(sub(p2, vec1), axis), vec, -0.5));
    }
}

fn plane_box(
    out: &mut Vec<PreContact>,
    margin: f64,
    p1: Vec3,
    m1: &Mat3,
    p2: Vec3,
    m2: &Mat3,
    s2: [f64; 3],
) {
    let norm = col(m1, 2);
    let dist = dot(sub(p2, p1), norm);
    let mut cnt = 0;
    for i in 0..8 {
        let v = [
            if i & 1 != 0 { s2[0] } else { -s2[0] },
            if i & 2 != 0 { s2[1] } else { -s2[1] },
            if i & 4 != 0 { s2[2] } else { -s2[2] },
        ];
        let corner = mat_vec(m2, v);
        let ldist = dot(norm, corner);
        if dist + ldist > margin || ldist > 0.0 {
            continue;
        }
        let d = dist + ldist;
        out.push(pc(d, add(add(corner, p2), scale(norm, -d / 2.0)), norm));
        cnt += 1;
        if cnt >= 4 {
            return;
        }
    }
}

// ---- spheres and capsules ----

fn sphere_sphere(
    margin: f64,
    p1: Vec3,
    m1: &Mat3,
    r1: f64,
    p2: Vec3,
    m2: &Mat3,
    r2: f64,
) -> Option<PreContact> {
    let dif = sub(p1, p2);
    let cdist_sqr = dot(dif, dif);
    let min_dist = margin + r1 + r2;
    if cdist_sqr > min_dist * min_dist {
        return None;
    }
    let dist = cdist_sqr.sqrt() - r1 - r2;
    let mut normal = sub(p2, p1);
    let len = normalize3(&mut normal);
    if len < MINVAL {
        // Same centre: the cross product of the z axes (or x if they are parallel).
        normal = cross(col(m1, 2), col(m2, 2));
        normalize3(&mut normal);
    }
    let pos = add(scale(normal, r1 + dist / 2.0), p1);
    Some(pc(dist, pos, normal))
}

fn sphere_capsule(
    margin: f64,
    p1: Vec3,
    m1: &Mat3,
    s1: [f64; 3],
    p2: Vec3,
    m2: &Mat3,
    s2: [f64; 3],
) -> Option<PreContact> {
    let axis = col(m2, 2);
    let x = dot(axis, sub(p1, p2)).clamp(-s2[1], s2[1]);
    let near = add(scale(axis, x), p2);
    sphere_sphere(margin, p1, m1, s1[0], near, m2, s2[0])
}

fn sphere_cylinder(
    margin: f64,
    p1: Vec3,
    m1: &Mat3,
    s1: [f64; 3],
    p2: Vec3,
    m2: &Mat3,
    s2: [f64; 3],
) -> Option<PreContact> {
    let (radius, height) = (s2[0], s2[1]);
    let axis = col(m2, 2);
    let vec = sub(p1, p2);
    let x = dot(axis, vec);
    let a_proj = scale(axis, x);
    let p_proj = sub(vec, a_proj);
    let p_proj_sqr = dot(p_proj, p_proj);
    let mut side = x.abs() < height;
    let mut cap = p_proj_sqr < radius * radius;
    if side && cap {
        // Centre inside: use whichever surface is nearer.
        if height - x.abs() < radius - p_proj_sqr.sqrt() {
            side = false;
        } else {
            cap = false;
        }
    }
    if side {
        return sphere_sphere(margin, p1, m1, s1[0], add(a_proj, p2), m2, s2[0]);
    }
    if cap {
        let (pos_cap, n) = if x > 0.0 {
            (add_scl(p2, axis, height), axis)
        } else {
            (add_scl(p2, axis, -height), scale(axis, -1.0))
        };
        let mut c = plane_sphere(margin, pos_cap, n, p1, s1[0])?;
        c.normal = scale(c.normal, -1.0); // from the sphere to the cylinder
        return Some(c);
    }
    // The rim: a point sphere at the nearest rim point.
    let rim = add(
        add(
            scale(axis, if x > 0.0 { height } else { -height }),
            scale(p_proj, radius / p_proj_sqr.sqrt()),
        ),
        p2,
    );
    sphere_sphere(margin, p1, m1, s1[0], rim, m2, 0.0)
}

#[allow(clippy::too_many_arguments)]
fn capsule_capsule(
    out: &mut Vec<PreContact>,
    margin: f64,
    p1: Vec3,
    m1: &Mat3,
    s1: [f64; 3],
    p2: Vec3,
    m2: &Mat3,
    s2: [f64; 3],
) {
    let axis1 = scale(col(m1, 2), s1[1]);
    let axis2 = scale(col(m2, 2), s2[1]);
    let (a, b) = (sub(p1, axis1), add(p1, axis1));
    let (c, d) = (sub(p2, axis2), add(p2, axis2));
    let (w, n) = seg_weights(a, b, c, d);
    for i in 0..n {
        let v1 = [0, 1, 2].map(|k| a[k] + w[2 * i] * (b[k] - a[k]));
        let v2 = [0, 1, 2].map(|k| c[k] + w[2 * i + 1] * (d[k] - c[k]));
        out.extend(sphere_sphere(margin, v1, m1, s1[0], v2, m2, s2[0]));
    }
}

/// Clamp `t` to [0, 1] and recompute `s` (MuJoCo's clampSeg).
fn clamp_seg(s: f64, t: f64, s0: f64, s1: f64) -> [f64; 2] {
    if t < 0.0 {
        [s0.clamp(0.0, 1.0), 0.0]
    } else if t > 1.0 {
        [s1.clamp(0.0, 1.0), 1.0]
    } else {
        [s, t]
    }
}

/// Weights `[s1, t1, s2, t2]` of the closest points `a + s(b − a)`, `c + t(d − c)` of
/// two segments, and how many pairs (2 if parallel). MuJoCo's mjc_segWeights.
fn seg_weights(a: Vec3, b: Vec3, c: Vec3, d: Vec3) -> ([f64; 4], usize) {
    const SIN2: f64 = 1e-8;
    let (ab, cd, ca) = (sub(b, a), sub(d, c), sub(a, c));
    let (dot1, dot2, dot3, dot4, dot5) = (
        dot(ab, ab),
        dot(cd, cd),
        dot(cd, ca),
        dot(ab, ca),
        dot(ab, cd),
    );
    if dot1 <= MINVAL && dot2 <= MINVAL {
        return ([0.0; 4], 1);
    }
    if dot1 <= MINVAL {
        return ([0.0, (dot3 / dot2).clamp(0.0, 1.0), 0.0, 0.0], 1);
    }
    if dot2 <= MINVAL {
        return ([(-dot4 / dot1).clamp(0.0, 1.0), 0.0, 0.0, 0.0], 1);
    }
    let s0 = -dot4 / dot1;
    let s1 = (dot5 - dot4) / dot1;
    let cr = cross(ab, cd);
    let det = dot(cr, cr);
    if det > SIN2 * dot1 * dot2 {
        let s = (dot(cr, cross(cd, ca)) / det).clamp(0.0, 1.0);
        let [x, y] = clamp_seg(s, (dot5 * s + dot3) / dot2, s0, s1);
        return ([x, y, 0.0, 0.0], 1);
    }
    let [x, y] = clamp_seg(0.0, dot3 / dot2, s0, s1);
    let [z, w] = clamp_seg(1.0, (dot5 + dot3) / dot2, s0, s1);
    ([x, y, z, w], 2)
}

// ---- boxes ----

/// Sphere (`p1`, radius `s1[0]`) against a box.
fn sphere_box(
    margin: f64,
    p1: Vec3,
    s1: [f64; 3],
    p2: Vec3,
    m2: &Mat3,
    s2: [f64; 3],
) -> Option<PreContact> {
    let center = mat_t_vec(m2, sub(p1, p2));
    let clamped = [0, 1, 2].map(|i| {
        if s2[i] > 0.0 {
            center[i].clamp(-s2[i], s2[i])
        } else {
            center[i]
        }
    });
    let mut tmp = sub(clamped, center);
    let mut dist = normalize3(&mut tmp);
    if dist - s1[0] > margin {
        return None;
    }
    let (pos, normal);
    if dist <= MINVAL {
        // Centre inside the box: out through the nearest face.
        let mut closest = (s2[0] + s2[1] + s2[2]) * 2.0;
        let mut k = 0;
        for i in 0..6 {
            let face = if i % 2 == 1 { 1.0 } else { -1.0 } * s2[i / 2] - center[i / 2];
            if closest > face.abs() {
                closest = face.abs();
                k = i;
            }
        }
        let mut nearest = [0.0; 3];
        nearest[k / 2] = if k % 2 == 1 { -1.0 } else { 1.0 };
        pos = add_scl(center, nearest, (s1[0] - closest) / 2.0);
        normal = mat_vec(m2, nearest);
        dist = -closest;
    } else {
        let deepest = add_scl(center, tmp, s1[0]);
        pos = add_scl(scale(clamped, 0.5), deepest, 0.5);
        normal = mat_vec(m2, tmp);
    }
    Some(pc(dist - s1[0], add(mat_vec(m2, pos), p2), normal))
}

/// Depth of the segment `p + t·u`, |t| ≤ `l`, inside the box `[−h, h]` (≤ 0 if outside),
/// and the direction out of it.
fn segment_box_depth(p: Vec3, u: Vec3, l: f64, h: Vec3) -> (f64, Vec3) {
    let mut depth = MAXVAL;
    let mut n = [0.0; 3];
    for k in 0..6 {
        let mut e = [0.0; 3];
        e[k % 3] = 1.0;
        let mut c = e;
        if k >= 3 {
            c = cross(e, u);
            if normalize3(&mut c) < MINVAL {
                continue;
            }
        }
        let cp = dot(c, p);
        let d =
            (h[0] * c[0]).abs() + (h[1] * c[1]).abs() + (h[2] * c[2]).abs() + l * dot(c, u).abs()
                - cp.abs();
        if d < depth {
            depth = d;
            n = scale(c, if cp < 0.0 { -1.0 } else { 1.0 });
        }
    }
    (depth, n)
}

/// Capsule against box: the closest point of the capsule's segment, plus a second one
/// along the box's face or edge when the capsule lies along it. Returns how many.
#[allow(clippy::too_many_arguments)]
fn capsule_box(
    out: &mut Vec<PreContact>,
    margin: f64,
    pos1: Vec3,
    mat1: &Mat3,
    size1: [f64; 3],
    pos2: Vec3,
    mat2: &Mat3,
    size2: [f64; 3],
) -> usize {
    let halflength = size1[1];
    let mut secondpos = -4.0;
    // Capsule centre and axis in the box's frame.
    let pos = mat_t_vec(mat2, sub(pos1, pos2));
    let axis = mat_t_vec(mat2, col(mat1, 2));
    let halfaxis = scale(axis, halflength);

    // Centre line inside the box: shift out until touching, collide, shift back.
    let (shift, out_dir) = segment_box_depth(pos, axis, halflength, size2);
    if shift > 0.0 {
        let shift = shift + size1[0];
        let dif = mat_vec(mat2, out_dir);
        let moved = add_scl(pos1, dif, shift);
        let start = out.len();
        let n = capsule_box(out, margin + shift, moved, mat1, size1, pos2, mat2, size2);
        for c in &mut out[start..] {
            c.dist -= shift;
            c.pos = add_scl(c.pos, dif, -shift / 2.0);
        }
        return n;
    }

    let mut axisdir = 0usize;
    for (k, &h) in halfaxis.iter().enumerate() {
        if h > 0.0 {
            axisdir += 1 << k;
        }
    }
    let mut bestdistmax = margin + 2.0 * (size1[0] + halflength + size2[0] + size2[1] + size2[2]);
    bestdistmax *= bestdistmax;
    let mut bestdist = bestdistmax;
    let mut bestsegmentpos = 0.0;
    let mut bestboxpos = 0.0;
    let mut cltype: i32 = -4;
    let mut clface: i32 = -1;
    let mut clcorner = 0usize;
    let mut cledge = 0usize;

    // Is a face of the box closest to an end of the capsule?
    for i in [-1i32, 1] {
        let mut tmp1 = add_scl(pos, halfaxis, i as f64);
        let tmp2 = tmp1;
        let (mut c1, mut c2) = (0, -1i32);
        for j in 0..3 {
            if tmp1[j] < -size2[j] {
                c1 += 1;
                c2 = j as i32;
                tmp1[j] = -size2[j];
            } else if tmp1[j] > size2[j] {
                c1 += 1;
                c2 = j as i32;
                tmp1[j] = size2[j];
            }
        }
        if c1 > 1 {
            continue;
        }
        let d = sub(tmp1, tmp2);
        let dist = dot(d, d);
        if dist < bestdist {
            bestdist = dist;
            bestsegmentpos = i as f64;
            cltype = -2 + i;
            clface = c2;
        }
    }

    // Or an edge of the box?
    let sgn = |b: bool| if b { 1.0 } else { -1.0 };
    for j in 0..3 {
        for i in 0..8usize {
            if i & (1 << j) != 0 {
                continue;
            }
            let mut tmp3 = [
                sgn(i & 1 != 0) * size2[0],
                sgn(i & 2 != 0) * size2[1],
                sgn(i & 4 != 0) * size2[2],
            ];
            tmp3[j] = 0.0;
            let dif = sub(tmp3, pos);
            let ma = size2[j] * size2[j];
            let mb = -size2[j] * halfaxis[j];
            let mc = size1[1] * size1[1];
            let u = -size2[j] * dif[j];
            let v = dot(halfaxis, dif);
            let det = ma * mc - mb * mb;
            if det.abs() < MINVAL {
                continue;
            }
            let idet = 1.0 / det;
            let mut x1 = (mc * u - mb * v) * idet;
            let mut x2 = (ma * v - mb * u) * idet;
            let (mut s1, mut s2) = (1i32, 1i32);
            if x1 > 1.0 {
                x1 = 1.0;
                s1 = 2;
                x2 = (v - mb) * (1.0 / mc);
            } else if x1 < -1.0 {
                x1 = -1.0;
                s1 = 0;
                x2 = (v + mb) * (1.0 / mc);
            }
            let clamp1 = |x1: &mut f64, s1: &mut i32| {
                if *x1 > 1.0 {
                    *x1 = 1.0;
                    *s1 = 2;
                } else if *x1 < -1.0 {
                    *x1 = -1.0;
                    *s1 = 0;
                }
            };
            if x2 > 1.0 {
                x2 = 1.0;
                s2 = 2;
                x1 = (u - mb) * (1.0 / ma);
                clamp1(&mut x1, &mut s1);
            } else if x2 < -1.0 {
                x2 = -1.0;
                s2 = 0;
                x1 = (u + mb) * (1.0 / ma);
                clamp1(&mut x1, &mut s1);
            }
            let mut dif = add_scl(sub(tmp3, pos), halfaxis, -x2);
            dif[j] += size2[j] * x1;
            let d2 = dot(dif, dif);
            let c1 = s1 * 3 + s2;
            if d2 < bestdist - MINVAL {
                bestdist = d2;
                bestsegmentpos = x2;
                bestboxpos = x1;
                clcorner = i + (1 << j) * (c1 / 6) as usize;
                cledge = j;
                cltype = c1;
            }
        }
    }

    if cltype == -4 {
        return 0;
    }

    // Where along the capsule a second contact goes (cltype: -3/-1 an end is nearest a
    // face; 0..8 an edge, /3 = which part of the capsule, %3 = which part of the edge).
    if cltype >= 0 && cltype / 3 != 1 {
        // Nearest a corner of the box.
        let mut c1 = axisdir ^ clcorner;
        if c1 != 0 && c1 != 7 {
            let (mul, de, dp);
            if c1 == 1 || c1 == 2 || c1 == 4 {
                mul = 1.0;
                de = 1.0 - bestsegmentpos;
                dp = 1.0 + bestsegmentpos;
            } else {
                mul = -1.0;
                c1 = 7 - c1;
                dp = 1.0 - bestsegmentpos;
                de = 1.0 + bestsegmentpos;
            }
            let (ax, ax1, ax2) = match c1 {
                1 => (0, 1, 2),
                2 => (1, 2, 0),
                _ => (2, 0, 1),
            };
            if axis[ax] * axis[ax] > 0.5 {
                // Along the box's edge.
                secondpos = de;
                let e1 = 2.0 * size2[ax] / halfaxis[ax].abs();
                if e1 < secondpos {
                    secondpos = e1;
                }
                secondpos *= mul;
            } else {
                // Along a face.
                secondpos = dp;
                for a in [ax1, ax2] {
                    let e1 = 2.0 * size2[a] / halfaxis[a].abs();
                    if e1 < secondpos {
                        secondpos = e1;
                    }
                }
                secondpos *= -mul;
            }
        }
    } else if cltype >= 0 {
        // Nearest the middle of an edge.
        let c1 = (axisdir ^ clcorner) & (7 - (1 << cledge));
        if c1 == 1 || c1 == 2 || c1 == 4 {
            let ax = cledge;
            let (mut ax1, ax2) = match cledge {
                0 => (1, 2),
                1 => (2, 0),
                _ => (0, 1),
            };
            if axis[ax1].abs() > axis[ax2].abs() {
                ax1 = ax2;
            }
            let ax2 = 3 - ax - ax1;
            let mul;
            if c1 & (1 << ax2) != 0 {
                mul = 1.0;
                secondpos = 1.0 - bestsegmentpos;
            } else {
                mul = -1.0;
                secondpos = 1.0 + bestsegmentpos;
            }
            let e1 = 2.0 * size2[ax2] / halfaxis[ax2].abs();
            if e1 < secondpos {
                secondpos = e1;
            }
            let e2 = if ((axisdir & (1 << ax)) != 0) == ((c1 & (1 << ax2)) != 0) {
                1.0 - bestboxpos
            } else {
                1.0 + bestboxpos
            };
            let e1 = size2[ax] * e2 / halfaxis[ax].abs();
            if e1 < secondpos {
                secondpos = e1;
            }
            secondpos *= mul;
        }
    } else if clface != -1 {
        // An end nearest a face: the farthest point of the capsule still over the box.
        let mul = if cltype == -3 { 1.0 } else { -1.0 };
        secondpos = 2.0;
        let tmp1 = add_scl(pos, halfaxis, -mul);
        for i in 0..3 {
            if i as i32 == clface {
                continue;
            }
            for lim in [size2[i], -size2[i]] {
                let e1 = (lim - tmp1[i]) / halfaxis[i] * mul;
                if e1 > 0.0 && e1 < secondpos {
                    secondpos = e1;
                }
            }
        }
        secondpos *= mul;
    }

    // Spheres at the contact points against the box.
    let at = |t: f64| add(mat_vec(mat2, add_scl(pos, halfaxis, t)), pos2);
    let mut n = 0;
    if let Some(c) = sphere_box(margin, at(bestsegmentpos), size1, pos2, mat2, size2) {
        out.push(c);
        n += 1;
    }
    if secondpos > -3.0
        && let Some(c) = sphere_box(
            margin,
            at(secondpos + bestsegmentpos),
            size1,
            pos2,
            mat2,
            size2,
        )
    {
        out.push(c);
        n += 1;
    }
    n
}

const BOX_SEPEPS: f64 = 1e-13;
const BOX_PAREPS: f64 = 1e-16;
const BOX_SGNEPS: f64 = 1e-9;
const BOX_DUPEPS: f64 = 1e-14;
const BOX_EDGEBIAS: f64 = 1e-6;
const BOX_MAXVERT: usize = 12;

/// Clip a polygon against `sign·v[coord] ≤ limit` (Sutherland–Hodgman).
fn clip_half_plane(poly: &mut Vec<Vec3>, coord: usize, sign: f64, limit: f64) {
    let d: Vec<f64> = poly.iter().map(|p| sign * p[coord] - limit).collect();
    if d.iter().all(|&x| x <= 0.0) {
        return;
    }
    let n = poly.len();
    let mut out = Vec::with_capacity(BOX_MAXVERT);
    for k in 0..n {
        let k1 = if k + 1 == n { 0 } else { k + 1 };
        let (p, dp, dq) = (poly[k], d[k], d[k1]);
        if dp <= 0.0 && out.len() < BOX_MAXVERT {
            out.push(p);
        }
        if ((dp < 0.0 && dq > 0.0) || (dp > 0.0 && dq < 0.0)) && out.len() < BOX_MAXVERT {
            let q = poly[k1];
            let t = dp / (dp - dq);
            out.push([0, 1, 2].map(|i| p[i] + t * (q[i] - p[i])));
        }
    }
    *poly = out;
}

/// Box against box: separating axes, then the incident face clipped against the reference
/// face (or one point for an edge–edge contact).
#[allow(clippy::too_many_arguments)]
fn box_box(
    out: &mut Vec<PreContact>,
    margin: f64,
    pos1: Vec3,
    mat1: &Mat3,
    size1: [f64; 3],
    pos2: Vec3,
    mat2: &Mat3,
    size2: [f64; 3],
) {
    // rot: box2's axes in box1's frame (columns).
    let pos21 = mat_t_vec(mat1, sub(pos2, pos1));
    let pos12 = mat_t_vec(mat2, sub(pos1, pos2));
    let mut rot = [0.0; 9];
    for i in 0..3 {
        for j in 0..3 {
            rot[3 * i + j] =
                mat1[i] * mat2[j] + mat1[3 + i] * mat2[3 + j] + mat1[6 + i] * mat2[6 + j];
        }
    }
    let rotabs = rot.map(f64::abs);

    let septol =
        margin + BOX_SEPEPS * (size1[0] + size1[1] + size1[2] + size2[0] + size2[1] + size2[2]);
    let mut sep_best = -MAXVAL;
    let mut code: i32 = -1;
    for i in 0..3 {
        let radius2 =
            rotabs[3 * i] * size2[0] + rotabs[3 * i + 1] * size2[1] + rotabs[3 * i + 2] * size2[2];
        let sep = pos21[i].abs() - size1[i] - radius2;
        if sep > septol {
            return;
        }
        if sep > sep_best {
            sep_best = sep;
            code = i as i32;
        }
    }
    for j in 0..3 {
        let radius1 = rotabs[j] * size1[0] + rotabs[3 + j] * size1[1] + rotabs[6 + j] * size1[2];
        let sep = pos12[j].abs() - size2[j] - radius1;
        if sep > septol {
            return;
        }
        if sep > sep_best {
            sep_best = sep;
            code = 3 + j as i32;
        }
    }
    let sep_face = sep_best;
    let code_face = code;

    for i in 0..3 {
        for j in 0..3 {
            let (i1, i2) = ((i + 1) % 3, (i + 2) % 3);
            let mut ax1 = -rot[3 * i2 + j];
            let mut ax2 = rot[3 * i1 + j];
            let norm2 = ax1 * ax1 + ax2 * ax2;
            if norm2 < BOX_PAREPS {
                continue;
            }
            let inv = 1.0 / norm2.sqrt();
            ax1 *= inv;
            ax2 *= inv;
            let radius1 = size1[i1] * ax1.abs() + size1[i2] * ax2.abs();
            let (j1, j2) = ((j + 1) % 3, (j + 2) % 3);
            let a2_1 = ax1 * rot[3 * i1 + j1] + ax2 * rot[3 * i2 + j1];
            let a2_2 = ax1 * rot[3 * i1 + j2] + ax2 * rot[3 * i2 + j2];
            let radius2 = size2[j1] * a2_1.abs() + size2[j2] * a2_2.abs();
            let sep = (ax1 * pos21[i1] + ax2 * pos21[i2]).abs() - radius1 - radius2;
            if sep > septol {
                return;
            }
            if sep - BOX_EDGEBIAS * sep.abs() > sep_best && sep > sep_face {
                sep_best = sep;
                code = 6 + 3 * i as i32 + j as i32;
            }
        }
    }
    if code < 0 {
        return;
    }
    let edge_axis = |code: i32| {
        let (i, j) = (((code - 6) / 3) as usize, ((code - 6) % 3) as usize);
        let (i1, i2) = ((i + 1) % 3, (i + 2) % 3);
        let mut axis = [0.0; 3];
        axis[i1] = -rot[3 * i2 + j];
        axis[i2] = rot[3 * i1 + j];
        normalize3(&mut axis);
        axis
    };
    // An edge axis nearly parallel to the best face axis: use the face (more points).
    if code >= 6 {
        let axis = edge_axis(code);
        let face_dot = if code_face < 3 {
            axis[code_face as usize].abs()
        } else {
            let f = (code_face - 3) as usize;
            (axis[0] * rot[f] + axis[1] * rot[3 + f] + axis[2] * rot[6 + f]).abs()
        };
        if face_dot > 0.99 && sep_best < sep_face + 0.05 * sep_face.abs() + MINVAL {
            code = code_face;
        }
    }

    if code >= 6 {
        // Edge against edge: one contact between the closest points of the two edges.
        let (i, j) = (((code - 6) / 3) as usize, ((code - 6) % 3) as usize);
        let (i1, i2) = ((i + 1) % 3, (i + 2) % 3);
        let (j1, j2) = ((j + 1) % 3, (j + 2) % 3);
        let mut axis = edge_axis(code);
        if dot(axis, pos21) < 0.0 {
            axis = scale(axis, -1.0);
        }
        let a2 = [0, 1, 2].map(|c| axis[0] * rot[c] + axis[1] * rot[3 + c] + axis[2] * rot[6 + c]);
        let mut amb1 = None;
        if axis[i1].abs() < BOX_SGNEPS {
            amb1 = Some(i1);
        } else if axis[i2].abs() < BOX_SGNEPS {
            amb1 = Some(i2);
        }
        let mut amb2 = None;
        if a2[j1].abs() < BOX_SGNEPS {
            amb2 = Some(j1);
        } else if a2[j2].abs() < BOX_SGNEPS {
            amb2 = Some(j2);
        }
        let d2 = [rot[j], rot[3 + j], rot[6 + j]];
        let b = d2[i];
        let denom = 1.0 - b * b;
        let (mut w1, mut w2) = ([0.0; 3], [0.0; 3]);
        let mut best_d2 = MAXVAL;
        for v1 in 0..if amb1.is_some() { 2 } else { 1 } {
            for v2 in 0..if amb2.is_some() { 2 } else { 1 } {
                let mut c1 = [0.0; 3];
                c1[i1] = if axis[i1] >= 0.0 {
                    size1[i1]
                } else {
                    -size1[i1]
                };
                c1[i2] = if axis[i2] >= 0.0 {
                    size1[i2]
                } else {
                    -size1[i2]
                };
                if let Some(a) = amb1
                    && v1 == 1
                {
                    c1[a] = -c1[a];
                }
                let mut cc = [0.0; 3];
                cc[j1] = if a2[j1] >= 0.0 { -size2[j1] } else { size2[j1] };
                cc[j2] = if a2[j2] >= 0.0 { -size2[j2] } else { size2[j2] };
                if let Some(a) = amb2
                    && v2 == 1
                {
                    cc[a] = -cc[a];
                }
                let c2 = add(mat_vec(&rot, cc), pos21);
                let e = sub(c2, c1);
                let d1e = e[i];
                let d2e = dot(d2, e);
                let mut s = if denom < MINVAL {
                    0.0
                } else {
                    (d1e - b * d2e) / denom
                };
                s = s.clamp(-size1[i], size1[i]);
                let t = (b * s - d2e).clamp(-size2[j], size2[j]);
                s = (d1e + b * t).clamp(-size1[i], size1[i]);
                let mut p1 = c1;
                p1[i] += s;
                let p2 = add_scl(c2, d2, t);
                let gap = sub(p2, p1);
                let g2 = dot(gap, gap);
                if g2 < best_d2 {
                    best_d2 = g2;
                    w1 = p1;
                    w2 = p2;
                }
            }
        }
        let dist = dot(sub(w2, w1), axis);
        if dist > septol {
            return;
        }
        let mid = [0, 1, 2].map(|k| 0.5 * (w1[k] + w2[k]));
        out.push(pc(dist, add(mat_vec(mat1, mid), pos1), mat_vec(mat1, axis)));
        return;
    }

    // Face contact: clip the incident box's face against the reference face.
    let ref1 = code < 3;
    let a = if ref1 { code } else { code - 3 } as usize;
    let (sizeref, sizeinc, posref, matref, posoi) = if ref1 {
        (size1, size2, pos1, mat1, pos21)
    } else {
        (size2, size1, pos2, mat2, pos12)
    };
    let rinc = if ref1 {
        rot
    } else {
        [
            rot[0], rot[3], rot[6], rot[1], rot[4], rot[7], rot[2], rot[5], rot[8],
        ]
    };
    let sgn = if posoi[a] >= 0.0 { 1.0 } else { -1.0 };
    let mut binc = 0;
    for k in 1..3 {
        if rinc[3 * a + k].abs() > rinc[3 * a + binc].abs() {
            binc = k;
        }
    }
    let tinc = if sgn * rinc[3 * a + binc] > 0.0 {
        -1.0
    } else {
        1.0
    };
    let (ax, ay) = ((a + 1) % 3, (a + 2) % 3);
    let (bu, bv) = ((binc + 1) % 3, (binc + 2) % 3);
    let (mut cx, mut du, mut dv) = ([0.0; 3], [0.0; 3], [0.0; 3]);
    for r in 0..3 {
        let c = [ax, ay, a][r];
        cx[r] = posoi[c] + tinc * sizeinc[binc] * rinc[3 * c + binc];
        du[r] = sizeinc[bu] * rinc[3 * c + bu];
        dv[r] = sizeinc[bv] * rinc[3 * c + bv];
    }
    cx[2] = sgn * cx[2] - sizeref[a];
    du[2] *= sgn;
    dv[2] *= sgn;
    let mut poly: Vec<Vec3> = [[1.0, 1.0], [-1.0, 1.0], [-1.0, -1.0], [1.0, -1.0]]
        .iter()
        .map(|&[su, sv]| [0, 1, 2].map(|r| cx[r] + su * du[r] + sv * dv[r]))
        .collect();
    clip_half_plane(&mut poly, 0, 1.0, sizeref[ax]);
    clip_half_plane(&mut poly, 0, -1.0, sizeref[ax]);
    clip_half_plane(&mut poly, 1, 1.0, sizeref[ay]);
    clip_half_plane(&mut poly, 1, -1.0, sizeref[ay]);

    let dupe2 = BOX_DUPEPS * (sizeref[ax] * sizeref[ax] + sizeref[ay] * sizeref[ay]);
    let mut accepted: Vec<Vec3> = Vec::new();
    for v in poly {
        if v[2] > margin {
            continue;
        }
        let dupe = accepted.iter().any(|q| {
            let (dx, dy) = (q[0] - v[0], q[1] - v[1]);
            dx * dx + dy * dy < dupe2
        });
        if !dupe {
            accepted.push(v);
        }
    }
    let nsign = if ref1 { sgn } else { -sgn };
    let normal = scale(col(matref, a), nsign);
    for v in accepted {
        let mut posc = [0.0; 3];
        posc[ax] = v[0];
        posc[ay] = v[1];
        posc[a] = sgn * (sizeref[a] + 0.5 * v[2]);
        out.push(pc(v[2], add(mat_vec(matref, posc), posref), normal));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const ID: Mat3 = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];

    fn prim(kind: Kind, pos: Vec3, quat: [f64; 4], size: [f64; 3]) -> Prim<'static> {
        Prim {
            mesh: None,
            hfield: None,
            kind,
            pos,
            mat: quat_to_mat(crate::math::quat_normalize(quat)),
            size,
        }
    }

    fn run(a: &Prim, b: &Prim, margin: f64) -> Vec<PreContact> {
        let mut out = vec![];
        assert!(collide(a, b, margin, &mut out));
        out
    }

    #[test]
    fn box_resting_on_the_floor_and_on_another_box() {
        let floor = prim(Kind::Plane, [0.0; 3], [1.0, 0.0, 0.0, 0.0], [0.0; 3]);
        let b = prim(
            Kind::Box,
            [0.0, 0.0, 0.099],
            [1.0, 0.0, 0.0, 0.0],
            [0.2, 0.1, 0.1],
        );
        let c = run(&floor, &b, 0.0);
        assert_eq!(c.len(), 4, "four bottom corners");
        for k in &c {
            assert!((k.dist + 0.001).abs() < 1e-12 && k.normal == [0.0, 0.0, 1.0]);
            assert!((k.pos[2] + 0.0005).abs() < 1e-12, "midway: {k:?}");
        }
        // A smaller box on top, turned 45° about z: the clipped face is an octagon.
        let q = crate::math::quat_from_axis_angle([0.0, 0.0, 1.0], 0.25 * std::f64::consts::PI);
        let top = prim(Kind::Box, [0.0, 0.0, 0.297], q, [0.12, 0.12, 0.1]);
        let c = run(&b, &top, 0.0);
        assert!(c.len() >= 4, "{c:?}");
        for k in &c {
            assert!((k.dist + 0.002).abs() < 1e-12 && (k.normal[2] - 1.0).abs() < 1e-12);
        }
        // Lifted clear: nothing (and nothing within a margin smaller than the gap).
        let high = prim(Kind::Box, [0.0, 0.0, 0.35], q, [0.12, 0.12, 0.1]);
        assert!(run(&b, &high, 0.04).is_empty() && run(&b, &high, 0.06).len() >= 4);
    }

    #[test]
    fn capsule_lying_on_the_floor_gets_two_contacts_along_it() {
        let floor = prim(Kind::Plane, [0.0; 3], [1.0, 0.0, 0.0, 0.0], [0.0; 3]);
        // Along x (z rotated onto x), radius 0.05, half length 0.3, sunk 1 mm.
        let q = crate::math::quat_from_axis_angle([0.0, 1.0, 0.0], std::f64::consts::FRAC_PI_2);
        let cap = prim(Kind::Capsule, [0.0, 0.0, 0.049], q, [0.05, 0.3, 0.0]);
        let c = run(&floor, &cap, 0.0);
        assert_eq!(c.len(), 2);
        assert!(c.iter().all(|k| (k.dist + 0.001).abs() < 1e-12));
        assert!((c[0].pos[0] - c[1].pos[0]).abs() > 0.59, "at both ends");
        assert!(
            (c[0].tangent[0].abs() - 1.0).abs() < 1e-12,
            "frame along the capsule"
        );
    }

    #[test]
    fn sphere_against_capsule_cylinder_and_box() {
        let s = prim(
            Kind::Sphere,
            [0.0, 0.0, 0.29],
            [1.0, 0.0, 0.0, 0.0],
            [0.1, 0.0, 0.0],
        );
        let up = [1.0, 0.0, 0.0, 0.0];
        // Capsule standing up, top at 0.2: the sphere sits on its round end.
        let cap = prim(Kind::Capsule, [0.0; 3], up, [0.05, 0.15, 0.0]);
        let c = run(&s, &cap, 0.0);
        assert!(c.len() == 1 && (c[0].dist + 0.01).abs() < 1e-12 && c[0].normal[2] < -0.99);
        // Cylinder, flat top at 0.2: same depth, through the cap.
        let cyl = prim(Kind::Cylinder, [0.0; 3], up, [0.05, 0.2, 0.0]);
        let c = run(&s, &cyl, 0.0);
        assert!(c.len() == 1 && (c[0].dist + 0.01).abs() < 1e-12 && c[0].normal[2] < -0.99);
        // Box, top at 0.2.
        let bx = prim(Kind::Box, [0.0, 0.0, 0.1], up, [0.3, 0.3, 0.1]);
        let c = run(&s, &bx, 0.0);
        assert!(c.len() == 1 && (c[0].dist + 0.01).abs() < 1e-12 && c[0].normal[2] < -0.99);
        assert!((c[0].pos[2] - 0.195).abs() < 1e-12);
    }

    #[test]
    fn capsules_crossed_and_parallel() {
        let x = crate::math::quat_from_axis_angle([0.0, 1.0, 0.0], std::f64::consts::FRAC_PI_2);
        let y = crate::math::quat_from_axis_angle([1.0, 0.0, 0.0], std::f64::consts::FRAC_PI_2);
        let a = prim(Kind::Capsule, [0.0; 3], x, [0.05, 0.3, 0.0]);
        let b = prim(Kind::Capsule, [0.0, 0.0, 0.09], y, [0.05, 0.3, 0.0]);
        let c = run(&a, &b, 0.0);
        assert!(c.len() == 1 && (c[0].dist + 0.01).abs() < 1e-12);
        let b = prim(Kind::Capsule, [0.1, 0.0, 0.09], x, [0.05, 0.3, 0.0]);
        assert_eq!(
            run(&a, &b, 0.0).len(),
            2,
            "parallel: both ends of the overlap"
        );
    }

    #[test]
    fn capsule_lying_on_a_box_gets_two_contacts() {
        let x = crate::math::quat_from_axis_angle([0.0, 1.0, 0.0], std::f64::consts::FRAC_PI_2);
        let cap = prim(Kind::Capsule, [0.0, 0.0, 0.249], x, [0.05, 0.2, 0.0]);
        let bx = prim(
            Kind::Box,
            [0.0, 0.0, 0.1],
            [1.0, 0.0, 0.0, 0.0],
            [0.5, 0.5, 0.1],
        );
        let c = run(&cap, &bx, 0.0);
        assert_eq!(c.len(), 2, "{c:?}");
        assert!(
            c.iter()
                .all(|k| (k.dist + 0.001).abs() < 1e-9 && k.normal[2] < -0.99)
        );
    }

    #[test]
    fn cylinder_standing_on_the_floor() {
        let floor = prim(Kind::Plane, [0.0; 3], [1.0, 0.0, 0.0, 0.0], [0.0; 3]);
        let cyl = prim(
            Kind::Cylinder,
            [0.0, 0.0, 0.199],
            [1.0, 0.0, 0.0, 0.0],
            [0.1, 0.2, 0.0],
        );
        let c = run(&floor, &cyl, 0.0);
        assert_eq!(c.len(), 3, "a triangle of rim points");
        assert!(c.iter().all(|k| (k.dist + 0.001).abs() < 1e-12));
        assert_eq!(ID, quat_to_mat([1.0, 0.0, 0.0, 0.0]));
    }
}
