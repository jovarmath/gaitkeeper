//! General convex collision, ported from MuJoCo 4.1's "nativeccd"
//! (`engine_collision_gjk.c`, `engine_collision_convex.c`): GJK finds whether two convex
//! shapes overlap, EPA how deep and along which direction, and the multi-contact step
//! clips the touching faces against each other for up to four contact points (cylinder on
//! a box, two cylinders, ...).
//!
//! `narrowphase` uses it for the pairs MuJoCo has no special function for: ellipsoids,
//! capsule–cylinder, cylinder–cylinder and cylinder–box, convex meshes (hill-climbing
//! support, polygon clipping), and heightfields (each grid cell as two triangular prisms,
//! `hfield_convex`). Same algorithm, same tolerances (35 iterations, 1e-6), so the
//! contacts land where MuJoCo puts them. Flexes are not ported.

// Index loops and MuJoCo's own rounded constants keep the port line-for-line comparable.
#![allow(clippy::needless_range_loop, clippy::approx_constant)]

use crate::collision::mesh::ConvexMesh;
use crate::collision::narrowphase::{Kind, Mat3, PreContact, Prim};
use crate::math::{Vec3, add, cross, dot, scale, sub};

const MINVAL: f64 = 1e-15;
const MINVAL2: f64 = MINVAL * MINVAL;
const MAX_LIMIT: f64 = f64::MAX;
const MINDIST2: f64 = MINVAL2;
const MINDIST3: f64 = MINVAL2;
const MINDIST4: f64 = MINVAL2;
const MINEPATOL: f64 = MINVAL;
const MINEPATOL2: f64 = MINEPATOL * MINEPATOL;
const FACE_TOL: f64 = 0.996;
const EDGE_TOL: f64 = 0.0888;
/// MuJoCo's `opt.ccd_iterations` and `opt.ccd_tolerance` defaults.
pub const ITERATIONS: usize = 35;
pub const TOLERANCE: f64 = 1e-6;
const MAXCONPAIR: usize = 50;
/// Meshes with fewer vertices are searched exhaustively, larger ones by hill climbing.
const MESH_HILLCLIMB_MIN: usize = 10;

/// How a shape answers "farthest point in direction d": the full shape, or (for spheres
/// and capsules, whose radius is added afterwards) just its centre or centre line.
#[derive(Clone, Copy, PartialEq)]
enum Supp {
    Full,
    Point,
    Line,
}

#[derive(Clone)]
struct Obj<'a> {
    kind: Kind,
    mesh: Option<&'a ConvexMesh>,
    /// Hill-climbing warm start: the last support vertex, as an index into `mesh.hull`.
    meshindex: i32,
    /// For a heightfield: the prism being tested (base corners, then top corners).
    prism: [Vec3; 6],
    supp: Supp,
    size: [f64; 3],
    pos: Vec3,
    mat: Mat3,
    margin: f64,
    vertindex: i32,
    suppvert: [Vec3; 4],
    suppind: [i32; 4],
    nsupp: usize,
}

impl<'a> Obj<'a> {
    fn new(p: &Prim<'a>, margin: f64) -> Self {
        Obj {
            kind: p.kind,
            mesh: p.mesh,
            meshindex: -1,
            prism: [[0.0; 3]; 6],
            supp: Supp::Full,
            size: p.size,
            pos: p.pos,
            mat: p.mat,
            margin,
            vertindex: -1,
            suppvert: [[0.0; 3]; 4],
            suppind: [0; 4],
            nsupp: 0,
        }
    }

    /// Farthest point of the shape along the unit direction `dir`.
    fn support(&mut self, dir: Vec3) -> Vec3 {
        let mat = self.mat;
        let (m, p, s) = (&mat, self.pos, self.size);
        match self.supp {
            Supp::Point => return p,
            Supp::Line => {
                let d = m[2] * dir[0] + m[5] * dir[1] + m[8] * dir[2];
                let scl = if d >= 0.0 { s[1] } else { -s[1] };
                return [m[2] * scl + p[0], m[5] * scl + p[1], m[8] * scl + p[2]];
            }
            Supp::Full => {}
        }
        let l = mat_t_vec(m, dir);
        let local = match self.kind {
            Kind::Sphere => {
                return [
                    s[0] * dir[0] + p[0],
                    s[0] * dir[1] + p[1],
                    s[0] * dir[2] + p[2],
                ];
            }
            Kind::Capsule => {
                let mut v = [l[0] * s[0], l[1] * s[0], l[2] * s[0]];
                v[2] += if l[2] >= 0.0 { s[1] } else { -s[1] };
                v
            }
            Kind::Ellipsoid => {
                let v = [l[0] * s[0], l[1] * s[1], l[2] * s[2]];
                let n2 = v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
                if n2 < MINVAL2 {
                    return [m[0] * s[0] + p[0], m[3] * s[0] + p[1], m[6] * s[0] + p[2]];
                }
                let inv = 1.0 / n2.sqrt();
                [
                    v[0] * (inv * s[0]),
                    v[1] * (inv * s[1]),
                    v[2] * (inv * s[2]),
                ]
            }
            Kind::Cylinder => {
                let n2 = l[0] * l[0] + l[1] * l[1];
                let scl = if n2 >= MINVAL2 { s[0] / n2.sqrt() } else { 0.0 };
                self.vertindex = if l[2] >= 0.0 { 0 } else { 1 };
                [
                    scl * l[0],
                    scl * l[1],
                    if l[2] >= 0.0 { s[1] } else { -s[1] },
                ]
            }
            Kind::Box => {
                let v = [0, 1, 2].map(|k| if l[k] >= 0.0 { s[k] } else { -s[k] });
                self.vertindex =
                    (v[0] > 0.0) as i32 | ((v[1] > 0.0) as i32) << 1 | ((v[2] > 0.0) as i32) << 2;
                v
            }
            Kind::Plane => [0.0; 3],
            Kind::HField => {
                // MuJoCo's `mjc_prism_support`: the best corner of the bottom or top face.
                let start = if l[2] < 0.0 { 0 } else { 3 };
                let mut ibest = start;
                let mut best = dot(self.prism[start], l);
                for i in 1..3 {
                    let t = dot(self.prism[start + i], l);
                    if t > best {
                        ibest = start + i;
                        best = t;
                    }
                }
                self.vertindex = ibest as i32;
                self.prism[ibest]
            }
            Kind::Mesh => {
                let mesh = self.mesh.expect("mesh shape without mesh data");
                let i = if mesh.vert.len() < MESH_HILLCLIMB_MIN {
                    self.mesh_support_exhaustive(mesh, l)
                } else {
                    self.mesh_support_hillclimb(mesh, l)
                };
                mesh.vert[i].map(|x| x as f64)
            }
        };
        add(mat_vec(m, local), p)
    }

    /// MuJoCo's `mjc_meshSupport`: the vertex farthest along local direction `l`, by
    /// checking every vertex (small meshes).
    fn mesh_support_exhaustive(&mut self, mesh: &ConvexMesh, l: Vec3) -> usize {
        let (mut imax, mut max) = (0, -(f32::MAX as f64));
        if self.vertindex >= 0 {
            imax = self.vertindex as usize;
            max = dot3f(l, mesh.vert[imax]);
        }
        for (i, &v) in mesh.vert.iter().enumerate() {
            let d = dot3f(l, v);
            if d > max {
                max = d;
                imax = i;
            }
        }
        self.vertindex = imax as i32;
        imax
    }

    /// MuJoCo's `mjc_hillclimbSupport`: walk the hull from the last support vertex (or the
    /// precomputed one for the nearest of 27 directions) to ever better neighbours.
    fn mesh_support_hillclimb(&mut self, mesh: &ConvexMesh, l: Vec3) -> usize {
        let c = |x: f64| (x > 0.4) as usize + 1 - (x < -0.4) as usize;
        let grid = mesh.extrema[c(l[0]) * 9 + c(l[1]) * 3 + c(l[2])];
        let mut imax = if self.meshindex >= 0 {
            self.meshindex as usize
        } else {
            grid
        };
        let mut max = dot3f(l, mesh.vert[mesh.hull[imax]]);
        if grid != imax {
            let seed = dot3f(l, mesh.vert[mesh.hull[grid]]);
            if seed > max {
                max = seed;
                imax = grid;
            }
        }
        loop {
            let prev = imax;
            for &n in &mesh.hull_adj[prev] {
                let d = dot3f(l, mesh.vert[mesh.hull[n]]);
                if d > max {
                    max = d;
                    imax = n;
                }
            }
            if imax == prev {
                break;
            }
        }
        self.meshindex = imax as i32;
        let g = mesh.hull[imax];
        self.vertindex = g as i32;
        g
    }

    /// Finite convergence: a box (or a shrunk point or line) without margin.
    fn discrete(&self) -> bool {
        if self.margin != 0.0 {
            return false;
        }
        self.supp != Supp::Full || matches!(self.kind, Kind::Box | Kind::Mesh | Kind::HField)
    }

    /// Where GJK starts: the shape's centre (a heightfield prism's centroid; MuJoCo's
    /// `mjc_center`).
    fn center(&self) -> Vec3 {
        if self.kind != Kind::HField {
            return self.pos;
        }
        let mut c = [0.0; 3];
        for p in &self.prism {
            c = add(c, *p);
        }
        add(mat_vec(&self.mat, scale(c, 1.0 / 6.0)), self.pos)
    }
}

/// Dot product of a direction with a single-precision vertex (MuJoCo's `dot3f`).
fn dot3f(a: Vec3, b: [f32; 3]) -> f64 {
    a[0] * b[0] as f64 + a[1] * b[1] as f64 + a[2] * b[2] as f64
}

fn mat_vec(m: &Mat3, v: Vec3) -> Vec3 {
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

fn norm3(v: Vec3) -> f64 {
    dot(v, v).sqrt()
}

fn add_scl(a: Vec3, b: Vec3, s: f64) -> Vec3 {
    [a[0] + b[0] * s, a[1] + b[1] * s, a[2] + b[2] * s]
}

pub(crate) fn normalize3(v: &mut Vec3) -> f64 {
    let norm = norm3(*v);
    if norm < MINVAL {
        *v = [1.0, 0.0, 0.0];
    } else {
        let inv = 1.0 / norm;
        *v = [v[0] * inv, v[1] * inv, v[2] * inv];
    }
    norm
}

fn det3(v1: Vec3, v2: Vec3, v3: Vec3) -> f64 {
    v1[0] * (v2[1] * v3[2] - v2[2] * v3[1])
        + v1[1] * (v2[2] * v3[0] - v2[0] * v3[2])
        + v1[2] * (v2[0] * v3[1] - v2[1] * v3[0])
}

fn lincomb(coef: &[f64], v: &[Vec3]) -> Vec3 {
    match v.len() {
        0 => [0.0; 3],
        1 => [0, 1, 2].map(|i| coef[0] * v[0][i]),
        2 => [0, 1, 2].map(|i| coef[0] * v[0][i] + coef[1] * v[1][i]),
        3 => [0, 1, 2].map(|i| coef[0] * v[0][i] + coef[1] * v[1][i] + coef[2] * v[2][i]),
        _ => [0, 1, 2]
            .map(|i| coef[0] * v[0][i] + coef[1] * v[1][i] + coef[2] * v[2][i] + coef[3] * v[3][i]),
    }
}

/// The two shapes' support points for direction `dir` (and −dir), with margins.
fn support(o1: &mut Obj, o2: &mut Obj, dir: Vec3, dir_neg: Vec3) -> (Vec3, Vec3, Vec3, i32, i32) {
    let mut v1 = o1.support(dir);
    if o1.margin > 0.0 {
        let m = 0.5 * o1.margin;
        v1 = [v1[0] + dir[0] * m, v1[1] + dir[1] * m, v1[2] + dir[2] * m];
    }
    let mut v2 = o2.support(dir_neg);
    if o2.margin > 0.0 {
        let m = 0.5 * o2.margin;
        v2 = [
            v2[0] + dir_neg[0] * m,
            v2[1] + dir_neg[1] * m,
            v2[2] + dir_neg[2] * m,
        ];
    }
    (sub(v1, v2), v1, v2, o1.vertindex, o2.vertindex)
}

fn gjk_support(o1: &mut Obj, o2: &mut Obj, x_k: Vec3, x_norm: f64) -> (Vec3, Vec3, Vec3, i32, i32) {
    let s = 1.0 / x_norm;
    let dir_neg = [x_k[0] * s, x_k[1] * s, x_k[2] * s];
    let dir = scale(dir_neg, -1.0);
    support(o1, o2, dir, dir_neg)
}

struct Status {
    separated: bool,
    dist: [f64; MAXCONPAIR],
    x1: [Vec3; MAXCONPAIR],
    x2: [Vec3; MAXCONPAIR],
    nx: usize,
    max_iterations: usize,
    tolerance: f64,
    max_contacts: usize,
    dist_cutoff: f64,
    epa_nocontact: bool,
}

// ---- GJK ----

fn project_origin_plane(v1: Vec3, v2: Vec3, v3: Vec3) -> Option<Vec3> {
    let (d21, d31, d32) = (sub(v2, v1), sub(v3, v1), sub(v3, v2));
    for (n, v, last) in [
        (cross(d32, d21), v2, false),
        (cross(d21, d31), v1, false),
        (cross(d31, d32), v3, true),
    ] {
        let nv = dot(n, v);
        let nn = dot(n, n);
        if nn == 0.0 {
            return None;
        }
        if last || (nv != 0.0 && nn > MINVAL) {
            return Some(scale(n, nv / nn));
        }
    }
    unreachable!()
}

fn project_origin_line(v1: Vec3, v2: Vec3) -> Option<Vec3> {
    let diff = sub(v2, v1);
    let dd = dot(diff, diff);
    if dd < MINVAL2 {
        return None;
    }
    let scl = -(dot(v2, diff) / dd);
    Some(add_scl(v2, diff, scl))
}

fn same_sign2(a: f64, b: f64) -> i32 {
    if a > 0.0 && b > 0.0 {
        1
    } else if a < 0.0 && b < 0.0 {
        -1
    } else {
        0
    }
}

/// Barycentric coordinates of the simplex point closest to the origin; returns the
/// dimension of the affine-hull projection written to `p_out` (0 if none).
fn subdistance(lambda: &mut [f64; 4], p_out: &mut Vec3, s: &[Vec3]) -> usize {
    *lambda = [0.0; 4];
    match s.len() {
        4 => s3d(lambda, p_out, s[0], s[1], s[2], s[3]),
        3 => {
            let mut l = [0.0; 3];
            let d = s2d(&mut l, p_out, s[0], s[1], s[2]);
            lambda[..3].copy_from_slice(&l);
            d
        }
        2 => {
            let mut l = [0.0; 2];
            let d = s1d(&mut l, p_out, s[0], s[1]);
            lambda[..2].copy_from_slice(&l);
            d
        }
        _ => {
            lambda[0] = 1.0;
            0
        }
    }
}

fn s3d(lambda: &mut [f64; 4], p_out: &mut Vec3, s1: Vec3, s2: Vec3, s3: Vec3, s4: Vec3) -> usize {
    let c41 = -det3(s2, s3, s4);
    let c42 = det3(s1, s3, s4);
    let c43 = -det3(s1, s2, s4);
    let c44 = det3(s1, s2, s3);
    let m_det = c41 + c42 + c43 + c44;
    let comp = [
        same_sign2(m_det, c41),
        same_sign2(m_det, c42),
        same_sign2(m_det, c43),
        same_sign2(m_det, c44),
    ];
    if comp.iter().all(|&c| c != 0) {
        *lambda = [c41 / m_det, c42 / m_det, c43 / m_det, c44 / m_det];
        return 0;
    }
    let mut dmin = MAX_LIMIT;
    let mut best_dim = 0;
    let mut best_p = [0.0; 3];
    let all = [s1, s2, s3, s4];
    for skip in 0..4 {
        if comp[skip] != 0 {
            continue;
        }
        let tri = match skip {
            0 => [all[1], all[2], all[3]],
            1 => [all[0], all[2], all[3]],
            2 => [all[0], all[1], all[3]],
            _ => [all[0], all[1], all[2]],
        };
        let (mut l2, mut p2) = ([0.0; 3], [0.0; 3]);
        let p_dim = s2d(&mut l2, &mut p2, tri[0], tri[1], tri[2]);
        let x = lincomb(&l2, &tri);
        let d = dot(x, x);
        // The first candidate is always taken (as MuJoCo's first branch).
        let first = skip == 0;
        if first || d < dmin {
            let mut k = 0;
            for i in 0..4 {
                if i == skip {
                    lambda[i] = 0.0;
                } else {
                    lambda[i] = l2[k];
                    k += 1;
                }
            }
            if skip != 3 {
                dmin = d;
            }
            best_dim = p_dim;
            if p_dim != 0 {
                best_p = p2;
            }
        }
    }
    if best_dim != 0 {
        *p_out = best_p;
    }
    best_dim
}

fn s2d(lambda: &mut [f64; 3], p_out: &mut Vec3, s1: Vec3, s2: Vec3, s3: Vec3) -> usize {
    let mut comp = [0; 3];
    if let Some(p_o) = project_origin_plane(s1, s2, s3) {
        let d21 = sub(s2, s1);
        let d31 = sub(s3, s1);
        let m14 = d21[1] * d31[2] - d21[2] * d31[1];
        let m24 = d21[0] * d31[2] - d21[2] * d31[0];
        let m34 = d21[0] * d31[1] - d21[1] * d31[0];
        let (mu1, mu2, mu3) = (m14.abs(), m24.abs(), m34.abs());
        let (m_max, x, y) = if mu1 >= mu2 && mu1 >= mu3 {
            (m14, 1, 2)
        } else if mu2 >= mu3 {
            (m24, 0, 2)
        } else {
            (m34, 0, 1)
        };
        let d1 = [s1[x] - p_o[x], s1[y] - p_o[y]];
        let d2 = [s2[x] - p_o[x], s2[y] - p_o[y]];
        let d3 = [s3[x] - p_o[x], s3[y] - p_o[y]];
        let c31 = d2[0] * d3[1] - d3[0] * d2[1];
        let c32 = d3[0] * d1[1] - d1[0] * d3[1];
        let c33 = d1[0] * d2[1] - d2[0] * d1[1];
        comp = [
            same_sign2(m_max, c31),
            same_sign2(m_max, c32),
            same_sign2(m_max, c33),
        ];
        if comp.iter().all(|&c| c != 0) {
            let m_det = c31 + c32 + c33;
            *lambda = [c31 / m_det, c32 / m_det, c33 / m_det];
            *p_out = p_o;
            return 3;
        }
    }
    let mut dmin = MAX_LIMIT;
    let mut best_dim = 0;
    let mut best_p = [0.0; 3];
    let all = [s1, s2, s3];
    for skip in 0..3 {
        if comp[skip] != 0 {
            continue;
        }
        let seg = match skip {
            0 => [all[1], all[2]],
            1 => [all[0], all[2]],
            _ => [all[0], all[1]],
        };
        let (mut l1, mut p1) = ([0.0; 2], [0.0; 3]);
        let p_dim = s1d(&mut l1, &mut p1, seg[0], seg[1]);
        let x = lincomb(&l1, &seg);
        let d = dot(x, x);
        if skip == 0 || d < dmin {
            let mut k = 0;
            for i in 0..3 {
                if i == skip {
                    lambda[i] = 0.0;
                } else {
                    lambda[i] = l1[k];
                    k += 1;
                }
            }
            if skip != 2 {
                dmin = d;
            }
            best_dim = p_dim;
            if p_dim != 0 {
                best_p = p1;
            }
        }
    }
    if best_dim != 0 {
        *p_out = best_p;
    }
    best_dim
}

fn s1d(lambda: &mut [f64; 2], p_out: &mut Vec3, s1: Vec3, s2: Vec3) -> usize {
    let Some(p_o) = project_origin_line(s1, s2) else {
        *lambda = [0.0, 1.0];
        return 0;
    };
    let mut mu_max = s1[0] - s2[0];
    let mut index = 0;
    for k in 1..3 {
        let mu = s1[k] - s2[k];
        if mu.abs() >= mu_max.abs() {
            mu_max = mu;
            index = k;
        }
    }
    let c1 = p_o[index] - s2[index];
    let c2 = s1[index] - p_o[index];
    let comp1 = same_sign2(mu_max, c1);
    let comp2 = same_sign2(mu_max, c2);
    if comp1 != 0 && comp2 != 0 {
        *lambda = [c1 / mu_max, c2 / mu_max];
        *p_out = p_o;
        return 2;
    }
    *lambda = if comp1 != 0 { [1.0, 0.0] } else { [0.0, 1.0] };
    0
}

fn gjk(st: &mut Status, o1: &mut Obj, o2: &mut Obj) {
    let get_dist = st.dist_cutoff > 0.0;
    let mut simplex = [[0.0; 3]; 4];
    let mut n = 0;
    let mut k = 0;
    let kmax = st.max_iterations;
    let mut lambda = [0.0; 4];
    let tol2 = st.tolerance * st.tolerance;
    st.separated = false;
    o1.nsupp = 0;
    o2.nsupp = 0;
    let discrete = o1.discrete() && o2.discrete();
    let epsilon = if discrete { 0.0 } else { 0.5 * tol2 };
    let min_norm = if discrete || get_dist {
        MINVAL
    } else {
        st.tolerance
    };

    let mut x_k = sub(st.x1[0], st.x2[0]);
    let mut x_norm = norm3(x_k);
    if x_norm < MINVAL {
        x_k = [1.0, 0.0, 0.0];
        x_norm = 1.0;
    }

    while k < kmax {
        let (s, s1, s2, i1, i2) = gjk_support(o1, o2, x_k, x_norm);
        simplex[n] = s;
        o1.suppvert[n] = s1;
        o2.suppvert[n] = s2;
        o1.suppind[n] = i1;
        o2.suppind[n] = i2;

        let lower = dot(x_k, s);
        if !get_dist {
            if lower > 0.0 {
                st.separated = true;
                st.nx = 0;
                st.dist[0] = MAX_LIMIT;
                return;
            }
        } else if lower > 0.0 {
            st.separated = true;
            if st.dist_cutoff < MAX_LIMIT && lower >= st.dist_cutoff * x_norm {
                st.nx = 0;
                st.dist[0] = MAX_LIMIT;
                return;
            }
        }

        if n == 0 {
            n = 1;
            lambda[0] = 1.0;
            let xn = norm3(s);
            x_k = s;
            x_norm = xn;
            if xn < MINVAL {
                break;
            }
            k += 1;
            continue;
        }

        let diff = sub(x_k, s);
        if dot(x_k, diff) < epsilon {
            break;
        }

        let m = n + 1;
        let mut p_out = [0.0; 3];
        let p_dim = subdistance(&mut lambda, &mut p_out, &simplex[..m]);

        n = 0;
        for i in 0..m {
            if lambda[i] == 0.0 {
                continue;
            }
            if n != i {
                simplex[n] = simplex[i];
                o1.suppvert[n] = o1.suppvert[i];
                o2.suppvert[n] = o2.suppvert[i];
                o1.suppind[n] = o1.suppind[i];
                o2.suppind[n] = o2.suppind[i];
            }
            lambda[n] = lambda[i];
            n += 1;
        }

        if n < 1 {
            st.nx = 0;
            st.dist[0] = MAX_LIMIT;
            st.separated = true;
            return;
        }
        if n == 4 {
            if !st.separated {
                x_norm = 0.0;
            }
            break;
        }

        let x_next = if p_dim == n {
            p_out
        } else {
            let p = match n {
                3 => project_origin_plane(simplex[0], simplex[1], simplex[2]),
                2 => project_origin_line(simplex[0], simplex[1]),
                _ => None,
            };
            p.unwrap_or_else(|| lincomb(&lambda[..n], &simplex[..n]))
        };

        let xnn = norm3(x_next);
        let tol = if n > 1 { min_norm } else { MINVAL };
        if xnn < tol || (xnn - x_norm).abs() < MINVAL {
            x_k = x_next;
            x_norm = xnn;
            break;
        }
        x_k = x_next;
        x_norm = xnn;
        k += 1;
    }

    if n > 0 {
        st.x1[0] = lincomb(&lambda[..n], &o1.suppvert[..n]);
        st.x2[0] = lincomb(&lambda[..n], &o2.suppvert[..n]);
    }
    if !st.separated && n < 4 && x_norm >= MINVAL {
        let (v, ..) = gjk_support(o1, o2, x_k, x_norm);
        if dot(x_k, v) > 0.0 {
            st.separated = true;
        }
    }
    st.nx = 1;
    o1.nsupp = n;
    o2.nsupp = n;
    st.dist[0] = x_norm;
}

// ---- EPA ----

#[derive(Clone, Copy)]
struct Vertex {
    vert: Vec3,
    vert1: Vec3,
    vert2: Vec3,
    index1: i32,
    index2: i32,
}

#[derive(Clone, Copy)]
struct Face {
    verts: [usize; 3],
    adj: [usize; 3],
    v: Vec3,
    dist2: f64,
    /// Position in the map; −1 not in it, −2 deleted.
    index: i32,
}

thread_local! {
    static POLYTOPE: std::cell::RefCell<Polytope> = std::cell::RefCell::new(Polytope::default());
}

#[derive(Default)]
struct Polytope {
    verts: Vec<Vertex>,
    faces: Vec<Face>,
    maxfaces: usize,
    center: Vec3,
    map: Vec<usize>,
    hz_indices: Vec<usize>,
    hz_edges: Vec<usize>,
    hz_nedges: usize,
    hz_maxedges: usize,
    hz_w: Vec3,
}

impl Polytope {
    fn reset(&mut self) {
        self.faces.clear();
        self.verts.clear();
        self.map.clear();
    }
}

fn epa_support(pt: &mut Polytope, o1: &mut Obj, o2: &mut Obj, d: Vec3, dnorm: f64) -> usize {
    let (mut dir, mut dir_neg) = ([1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]);
    if dnorm > MINVAL {
        dir = [d[0] / dnorm, d[1] / dnorm, d[2] / dnorm];
        dir_neg = scale(dir, -1.0);
    }
    let (vert, vert1, vert2, index1, index2) = support(o1, o2, dir, dir_neg);
    pt.verts.push(Vertex {
        vert,
        vert1,
        vert2,
        index1,
        index2,
    });
    pt.verts.len() - 1
}

fn insert_vertex(pt: &mut Polytope, o1: &Obj, o2: &Obj, i: usize) -> usize {
    pt.verts.push(Vertex {
        vert: sub(o1.suppvert[i], o2.suppvert[i]),
        vert1: o1.suppvert[i],
        vert2: o2.suppvert[i],
        index1: o1.suppind[i],
        index2: o2.suppind[i],
    });
    pt.verts.len() - 1
}

fn attach_face(
    pt: &mut Polytope,
    v1: usize,
    v2: usize,
    v3: usize,
    a1: usize,
    a2: usize,
    a3: usize,
) -> f64 {
    let mut face = Face {
        verts: [v1, v2, v3],
        adj: [a1, a2, a3],
        v: [0.0; 3],
        dist2: 0.0,
        index: -1,
    };
    let Some(v) = project_origin_plane(pt.verts[v3].vert, pt.verts[v2].vert, pt.verts[v1].vert)
    else {
        pt.faces.push(face);
        return 0.0;
    };
    face.v = v;
    let outward = sub(pt.verts[v1].vert, pt.center);
    if dot(face.v, outward) < 0.0 {
        face.v = scale(face.v, -1.0);
    }
    face.dist2 = dot(face.v, face.v);
    pt.faces.push(face);
    face.dist2
}

fn replace_simplex2(pt: &mut Polytope, o1: &mut Obj, o2: &mut Obj, v1: usize, v2: usize) {
    o1.nsupp = 2;
    o2.nsupp = 2;
    for (k, v) in [v1, v2].into_iter().enumerate() {
        o1.suppvert[k] = pt.verts[v].vert1;
        o2.suppvert[k] = pt.verts[v].vert2;
        o1.suppind[k] = pt.verts[v].index1;
        o2.suppind[k] = pt.verts[v].index2;
    }
    pt.reset();
}

fn replace_simplex3(
    pt: &mut Polytope,
    o1: &mut Obj,
    o2: &mut Obj,
    v1: usize,
    v2: usize,
    v3: usize,
) {
    o1.nsupp = 3;
    o2.nsupp = 3;
    for (k, v) in [v1, v2, v3].into_iter().enumerate() {
        o1.suppvert[k] = pt.verts[v].vert1;
        o2.suppvert[k] = pt.verts[v].vert2;
        o1.suppind[k] = pt.verts[v].index1;
        o2.suppind[k] = pt.verts[v].index2;
    }
    pt.reset();
}

fn origin_on_edge(v1: Vec3, v2: Vec3) -> bool {
    if dot(v1, v2) < 0.0
        && let Some(p) = project_origin_line(v1, v2)
    {
        return dot(p, p) < MINEPATOL2;
    }
    false
}

#[allow(clippy::too_many_arguments)]
fn replace_best_simplex3(
    pt: &mut Polytope,
    o1: &mut Obj,
    o2: &mut Obj,
    v1i: usize,
    v2i: usize,
    vai: usize,
    vbi: usize,
) {
    let (v1, v2, va, vb) = (
        pt.verts[v1i].vert,
        pt.verts[v2i].vert,
        pt.verts[vai].vert,
        pt.verts[vbi].vert,
    );
    let n1 = cross(sub(va, v1), sub(vb, v1));
    let nn1 = dot(n1, n1);
    let n2 = cross(sub(vb, v2), sub(va, v2));
    let nn2 = dot(n2, n2);
    if nn1 < MINVAL && nn2 >= MINVAL {
        return replace_simplex3(pt, o1, o2, v2i, vbi, vai);
    }
    if nn2 < MINVAL && nn1 >= MINVAL {
        return replace_simplex3(pt, o1, o2, v1i, vai, vbi);
    }
    let (mut l1, mut l2, mut p_o) = ([0.0; 3], [0.0; 3], [0.0; 3]);
    s2d(&mut l1, &mut p_o, v1, va, vb);
    let p1 = lincomb(&l1, &[v1, va, vb]);
    let d1 = dot(p1, p1);
    s2d(&mut l2, &mut p_o, v2, vb, va);
    let p2 = lincomb(&l2, &[v2, vb, va]);
    let d2 = dot(p2, p2);
    if d2 < d1 {
        replace_simplex3(pt, o1, o2, v2i, vbi, vai);
    } else {
        replace_simplex3(pt, o1, o2, v1i, vai, vbi);
    }
}

fn same_side(p0: Vec3, p1: Vec3, p2: Vec3, p3: Vec3) -> bool {
    let n = cross(sub(p1, p0), sub(p2, p0));
    let dot1 = dot(n, sub(p3, p0));
    let dot2 = dot(n, scale(p0, -1.0));
    (dot1 > 0.0 && dot2 > 0.0) || (dot1 < 0.0 && dot2 < 0.0)
}

fn test_tetra(p0: Vec3, p1: Vec3, p2: Vec3, p3: Vec3) -> bool {
    same_side(p0, p1, p2, p3)
        && same_side(p1, p2, p3, p0)
        && same_side(p2, p3, p0, p1)
        && same_side(p3, p0, p1, p2)
}

fn rotmat(axis: Vec3) -> Mat3 {
    let n = norm3(axis);
    let (u1, u2, u3) = (axis[0] / n, axis[1] / n, axis[2] / n);
    let sin = 0.86602540378;
    let cos = -0.5;
    [
        cos + u1 * u1 * (1.0 - cos),
        u1 * u2 * (1.0 - cos) - u3 * sin,
        u1 * u3 * (1.0 - cos) + u2 * sin,
        u2 * u1 * (1.0 - cos) + u3 * sin,
        cos + u2 * u2 * (1.0 - cos),
        u2 * u3 * (1.0 - cos) - u1 * sin,
        u1 * u3 * (1.0 - cos) - u2 * sin,
        u2 * u3 * (1.0 - cos) + u1 * sin,
        cos + u3 * u3 * (1.0 - cos),
    ]
}

fn ray_triangle(
    det: &mut [f64; 3],
    v1: Vec3,
    v2: Vec3,
    v3: Vec3,
    v4: Vec3,
    v5: Vec3,
    tol: f64,
) -> i32 {
    let d12 = sub(v2, v1);
    let d13 = sub(v3, v1);
    let d14 = sub(v4, v1);
    let d15 = sub(v5, v1);
    det[0] = det3(d13, d14, d12);
    det[1] = det3(d14, d15, d12);
    det[2] = det3(d15, d13, d12);
    if det[0] >= tol && det[1] >= tol && det[2] >= tol {
        return 1;
    }
    if det[0] <= -tol && det[1] <= -tol && det[2] <= -tol {
        return -1;
    }
    0
}

const P2_NONCONVEX: i32 = 2;
const P3_BAD_NORMAL: i32 = 4;
const P3_INVALID_V4: i32 = 5;
const P3_INVALID_V5: i32 = 6;
const P3_MISSING_ORIGIN: i32 = 7;
const P3_ORIGIN_ON_FACE: i32 = 8;
const P4_MISSING_ORIGIN: i32 = 9;

fn polytope2(pt: &mut Polytope, st: &mut Status, o1: &mut Obj, o2: &mut Obj) -> i32 {
    let v1i = insert_vertex(pt, o1, o2, 0);
    let v2i = insert_vertex(pt, o1, o2, 1);
    let (v1, v2) = (pt.verts[v1i].vert, pt.verts[v2i].vert);
    let diff = sub(v2, v1);
    let mut value = MAX_LIMIT;
    let mut index = 0;
    for i in 0..3 {
        if diff[i].abs() < value {
            value = diff[i].abs();
            index = i;
        }
    }
    let mut e = [0.0; 3];
    e[index] = 1.0;
    let d1 = cross(e, diff);
    let r = rotmat(diff);
    let d2 = mat_vec(&r, d1);
    let d3 = mat_vec(&r, d2);
    let v3i = epa_support(pt, o1, o2, d1, norm3(d1));
    let v4i = epa_support(pt, o1, o2, d2, norm3(d2));
    let v5i = epa_support(pt, o1, o2, d3, norm3(d3));

    let mut det = [0.0; 3];
    let diff2 = dot(diff, diff);
    let tol = MINVAL * diff2 * diff2.sqrt();
    {
        let (v3, v4, v5) = (pt.verts[v3i].vert, pt.verts[v4i].vert, pt.verts[v5i].vert);
        if ray_triangle(&mut det, v1, v2, v3, v4, v5, tol) == 0 {
            let (mut vai, mut vbi, mut vci) = (v5i, v3i, v4i);
            if det[0] <= det[1] && det[0] <= det[2] {
                (vai, vbi, vci) = (v3i, v4i, v5i);
            } else if det[1] <= det[0] && det[1] <= det[2] {
                (vai, vbi, vci) = (v4i, v5i, v3i);
            }
            let (va, vb, vc) = (pt.verts[vai].vert, pt.verts[vbi].vert, pt.verts[vci].vert);
            let edge = sub(vb, va);
            let d1c = sub(vc, v1);
            let mut d4 = cross(edge, diff);
            let sign = if dot(d1c, diff) >= 0.5 * diff2 {
                1e-3
            } else {
                -1e-3
            };
            d4 = add_scl(d4, diff, sign * norm3(edge));
            let v6i = epa_support(pt, o1, o2, d4, norm3(d4));
            let v6 = pt.verts[v6i];
            pt.verts.pop();
            let mut tmp = [0.0; 3];
            if ray_triangle(&mut tmp, v1, v2, v6.vert, vb, vc, tol) != 0 {
                pt.verts[vai] = v6;
            } else if ray_triangle(&mut tmp, v1, v2, va, v6.vert, vc, tol) != 0 {
                pt.verts[vbi] = v6;
            } else if ray_triangle(&mut tmp, v1, v2, va, vb, v6.vert, tol) != 0 {
                pt.verts[vci] = v6;
            }
        }
    }
    let (v3, v4, v5) = (pt.verts[v3i].vert, pt.verts[v4i].vert, pt.verts[v5i].vert);
    for i in 0..3 {
        pt.center[i] = 0.2 * (v1[i] + v2[i] + v3[i] + v4[i] + v5[i]);
    }

    let faces = [
        (v1i, v3i, v4i, 1, 3, 2, v3i, v4i),
        (v1i, v5i, v3i, 2, 4, 0, v5i, v3i),
        (v1i, v4i, v5i, 0, 5, 1, v4i, v5i),
        (v2i, v4i, v3i, 5, 0, 4, v3i, v4i),
        (v2i, v3i, v5i, 3, 1, 5, v5i, v3i),
        (v2i, v5i, v4i, 4, 2, 3, v4i, v5i),
    ];
    for (a, b, c, x, y, z, ra, rb) in faces {
        if attach_face(pt, a, b, c, x, y, z) < MINDIST2 {
            replace_best_simplex3(pt, o1, o2, v1i, v2i, ra, rb);
            return polytope3(pt, st, o1, o2, false);
        }
    }

    let mut tmp = [0.0; 3];
    if ray_triangle(&mut tmp, v1, v2, v3, v4, v5, 0.0) == 0 {
        for i in 0..6 {
            if pt.faces[i].dist2 < MINEPATOL2 {
                let vai = if i % 3 == 0 {
                    v3i
                } else if i % 3 == 1 {
                    v5i
                } else {
                    v4i
                };
                let vbi = if i % 3 == 0 {
                    v4i
                } else if i % 3 == 1 {
                    v3i
                } else {
                    v5i
                };
                replace_best_simplex3(pt, o1, o2, v1i, v2i, vai, vbi);
                return polytope3(pt, st, o1, o2, false);
            }
        }
        return P2_NONCONVEX;
    }
    fill_map(pt);
    0
}

fn fill_map(pt: &mut Polytope) {
    pt.map.clear();
    for i in 0..pt.faces.len() {
        pt.map.push(i);
        pt.faces[i].index = i as i32;
    }
}

fn tri_affine_coord(v1: Vec3, v2: Vec3, v3: Vec3, p: Vec3) -> [f64; 3] {
    let d21 = sub(v2, v1);
    let d31 = sub(v3, v1);
    let m14 = d21[1] * d31[2] - d21[2] * d31[1];
    let m24 = d21[0] * d31[2] - d21[2] * d31[0];
    let m34 = d21[0] * d31[1] - d21[1] * d31[0];
    let (mu1, mu2, mu3) = (m14.abs(), m24.abs(), m34.abs());
    let (x, y) = if mu1 >= mu2 && mu1 >= mu3 {
        (1, 2)
    } else if mu2 >= mu3 {
        (0, 2)
    } else {
        (0, 1)
    };
    let d1 = [v1[x] - p[x], v1[y] - p[y]];
    let d2 = [v2[x] - p[x], v2[y] - p[y]];
    let d3 = [v3[x] - p[x], v3[y] - p[y]];
    let c31 = d2[0] * d3[1] - d3[0] * d2[1];
    let c32 = d3[0] * d1[1] - d1[0] * d3[1];
    let c33 = d1[0] * d2[1] - d2[0] * d1[1];
    let m_det = c31 + c32 + c33;
    [c31 / m_det, c32 / m_det, c33 / m_det]
}

fn tri_point_intersect(v1: Vec3, v2: Vec3, v3: Vec3, p: Vec3) -> bool {
    let l = tri_affine_coord(v1, v2, v3, p);
    if l[0] < 0.0 || l[1] < 0.0 || l[2] < 0.0 {
        return false;
    }
    let pr = [0, 1, 2].map(|i| v1[i] * l[0] + v2[i] * l[1] + v3[i] * l[2]);
    norm3(sub(pr, p)) < MINVAL
}

fn recover_hexa(idx: &mut [usize; 5], det: &[f64; 3]) -> bool {
    let [i1, i2, i3, i4, i5] = *idx;
    if det[0] > 0.0 && det[1] < -MINVAL && det[2] < -MINVAL {
        *idx = [i3, i5, i4, i1, i2];
        return true;
    }
    if det[1] > 0.0 && det[2] < -MINVAL && det[0] < -MINVAL {
        *idx = [i1, i5, i4, i2, i3];
        return true;
    }
    if det[2] > 0.0 && det[0] < -MINVAL && det[1] < -MINVAL {
        *idx = [i2, i5, i4, i3, i1];
        return true;
    }
    if det[0] <= det[1] && det[0] <= det[2] {
        idx[0] = i1;
        idx[1] = i2;
    } else if det[1] <= det[0] && det[1] <= det[2] {
        idx[0] = i2;
        idx[1] = i3;
    } else {
        idx[0] = i3;
        idx[1] = i1;
    }
    false
}

fn polytope3(
    pt: &mut Polytope,
    st: &mut Status,
    o1: &mut Obj,
    o2: &mut Obj,
    allow_p2: bool,
) -> i32 {
    let v1i = insert_vertex(pt, o1, o2, 0);
    let v2i = insert_vertex(pt, o1, o2, 1);
    let v3i = insert_vertex(pt, o1, o2, 2);
    let (mut v1, mut v2, mut v3) = (pt.verts[v1i].vert, pt.verts[v2i].vert, pt.verts[v3i].vert);
    let n = cross(sub(v2, v1), sub(v3, v1));
    let n_norm = norm3(n);
    if n_norm < MINVAL {
        return P3_BAD_NORMAL;
    }
    let n_neg = scale(n, -1.0);
    let v5i = epa_support(pt, o1, o2, n_neg, n_norm);
    let v4i = epa_support(pt, o1, o2, n, n_norm);
    let (mut v4, mut v5) = (pt.verts[v4i].vert, pt.verts[v5i].vert);
    if tri_point_intersect(v1, v2, v3, v4) {
        return P3_INVALID_V4;
    }
    if tri_point_intersect(v1, v2, v3, v5) {
        return P3_INVALID_V5;
    }
    let d4 = sub(v4, v1);
    let d5 = sub(v5, v1);
    if dot(n, d4) < MINEPATOL * n_norm || dot(n_neg, d5) < MINEPATOL * n_norm {
        return P3_ORIGIN_ON_FACE;
    }
    let mut det = [0.0; 3];
    let mut idx = [v1i, v2i, v3i, v4i, v5i];
    let mut is_hexa = true;
    if ray_triangle(&mut det, v4, v5, v1, v2, v3, 0.0) == 0 {
        is_hexa = recover_hexa(&mut idx, &det);
        v1 = pt.verts[idx[0]].vert;
        v2 = pt.verts[idx[1]].vert;
        v3 = pt.verts[idx[2]].vert;
        v4 = pt.verts[idx[3]].vert;
        v5 = pt.verts[idx[4]].vert;
    }
    let (dist0, dist1, dist2, dist3, mut dist4, mut dist5);
    dist4 = MAX_LIMIT;
    dist5 = MAX_LIMIT;
    if is_hexa {
        for i in 0..3 {
            pt.center[i] = 0.2 * (v1[i] + v2[i] + v3[i] + v4[i] + v5[i]);
        }
        dist0 = attach_face(pt, idx[3], idx[0], idx[1], 1, 3, 2);
        dist1 = attach_face(pt, idx[3], idx[2], idx[0], 2, 4, 0);
        dist2 = attach_face(pt, idx[3], idx[1], idx[2], 0, 5, 1);
        dist3 = attach_face(pt, idx[4], idx[1], idx[0], 5, 0, 4);
        dist4 = attach_face(pt, idx[4], idx[0], idx[2], 3, 1, 5);
        dist5 = attach_face(pt, idx[4], idx[2], idx[1], 4, 2, 3);
    } else {
        pt.center = scale(add(add(add(v1, v2), v4), v5), 0.25);
        dist0 = attach_face(pt, idx[0], idx[1], idx[3], 1, 3, 2);
        dist1 = attach_face(pt, idx[0], idx[4], idx[1], 2, 3, 0);
        dist2 = attach_face(pt, idx[0], idx[3], idx[4], 0, 3, 1);
        dist3 = attach_face(pt, idx[4], idx[3], idx[1], 2, 0, 1);
    }
    let dists = [dist0, dist1, dist2, dist3, dist4, dist5];
    if dists.iter().any(|&d| d < MINDIST3) {
        if allow_p2 {
            for (a, b) in [(v1i, v2i), (v2i, v3i), (v3i, v1i)] {
                if origin_on_edge(pt.verts[a].vert, pt.verts[b].vert) {
                    replace_simplex2(pt, o1, o2, a, b);
                    return polytope2(pt, st, o1, o2);
                }
            }
        }
        return P3_ORIGIN_ON_FACE;
    }
    let tol2 = st.tolerance * st.tolerance;
    let missing = if is_hexa {
        (!same_side(v4, v1, v2, v3) && dist0 >= tol2)
            || (!same_side(v4, v3, v1, v2) && dist1 >= tol2)
            || (!same_side(v4, v2, v3, v1) && dist2 >= tol2)
            || (!same_side(v5, v2, v1, v3) && dist3 >= tol2)
            || (!same_side(v5, v1, v3, v2) && dist4 >= tol2)
            || (!same_side(v5, v3, v2, v1) && dist5 >= tol2)
    } else {
        (!same_side(v1, v2, v4, v5) && dist0 >= tol2)
            || (!same_side(v1, v5, v2, v4) && dist1 >= tol2)
            || (!same_side(v1, v4, v5, v2) && dist2 >= tol2)
            || (!same_side(v5, v4, v2, v1) && dist3 >= tol2)
    };
    if missing {
        return P3_MISSING_ORIGIN;
    }
    fill_map(pt);
    0
}

fn polytope4(pt: &mut Polytope, st: &mut Status, o1: &mut Obj, o2: &mut Obj) -> i32 {
    let v1 = insert_vertex(pt, o1, o2, 0);
    let v2 = insert_vertex(pt, o1, o2, 1);
    let v3 = insert_vertex(pt, o1, o2, 2);
    let v4 = insert_vertex(pt, o1, o2, 3);
    let vv = |i: usize, pt: &Polytope| pt.verts[i].vert;
    pt.center = scale(
        add(add(add(vv(v1, pt), vv(v2, pt)), vv(v3, pt)), vv(v4, pt)),
        0.25,
    );
    let tris = [
        (v1, v2, v3, 1, 3, 2),
        (v1, v4, v2, 2, 3, 0),
        (v1, v3, v4, 0, 3, 1),
        (v4, v3, v2, 2, 0, 1),
    ];
    let mut dists = [0.0; 4];
    for (k, &(a, b, c, x, y, z)) in tris.iter().enumerate() {
        dists[k] = attach_face(pt, a, b, c, x, y, z);
        if dists[k] < MINDIST4 {
            replace_simplex3(pt, o1, o2, a, b, c);
            return polytope3(pt, st, o1, o2, true);
        }
    }
    if !test_tetra(vv(v1, pt), vv(v2, pt), vv(v3, pt), vv(v4, pt)) {
        let mut dmin = dists[0];
        let mut t = (v1, v2, v3);
        for k in 1..4 {
            if dists[k] < dmin {
                dmin = dists[k];
                t = (tris[k].0, tris[k].1, tris[k].2);
            }
        }
        if dmin < MINEPATOL2 {
            replace_simplex3(pt, o1, o2, t.0, t.1, t.2);
            return polytope3(pt, st, o1, o2, true);
        }
        return P4_MISSING_ORIGIN;
    }
    fill_map(pt);
    0
}

fn delete_face(pt: &mut Polytope, f: usize) {
    let idx = pt.faces[f].index;
    if idx >= 0 {
        let last = pt.map.pop().unwrap();
        if (idx as usize) < pt.map.len() {
            pt.map[idx as usize] = last;
            pt.faces[last].index = idx;
        } else {
            // f was the last entry in the map
            pt.faces[last].index = idx;
        }
    }
    pt.faces[f].index = -2;
}

fn add_edge(pt: &mut Polytope, index: usize, edge: usize) -> bool {
    let i = pt.hz_nedges;
    pt.hz_nedges += 1;
    if i < pt.hz_maxedges {
        pt.hz_edges.push(edge);
        pt.hz_indices.push(index);
        return true;
    }
    false
}

fn get_edge(face: &Face, vertex: usize) -> usize {
    if face.verts[0] == vertex {
        0
    } else if face.verts[1] == vertex {
        1
    } else {
        2
    }
}

fn horizon_rec(pt: &mut Polytope, f: usize, e: usize) -> i32 {
    let face = pt.faces[f];
    let diff = dot(face.v, pt.hz_w) - face.dist2;
    if diff > MINVAL {
        if face.dist2 > 1.0 {
            let tol = MINEPATOL * face.dist2.sqrt();
            if diff <= if tol > MINVAL { tol } else { MINVAL } {
                return 0;
            }
        }
        let verts = face.verts;
        delete_face(pt, f);
        let mut ret = 1;
        for k in 1..3 {
            let i = (e + k) % 3;
            let adj = face.adj[i];
            if pt.faces[adj].index > -2 {
                let adj_edge = get_edge(&pt.faces[adj], verts[(i + 1) % 3]);
                let r = horizon_rec(pt, adj, adj_edge);
                if r < 0 || (r == 0 && !add_edge(pt, adj, adj_edge)) {
                    ret = -1;
                }
            }
        }
        return ret;
    }
    0
}

fn horizon(pt: &mut Polytope, f: usize) -> i32 {
    delete_face(pt, f);
    let face = pt.faces[f];
    let mut ret = 0;
    for i in 0..3 {
        let adj = face.adj[i];
        if pt.faces[adj].index > -2 {
            let adj_edge = get_edge(&pt.faces[adj], face.verts[(i + 1) % 3]);
            let r = horizon_rec(pt, adj, adj_edge);
            if r < 0 || (r == 0 && !add_edge(pt, adj, adj_edge)) {
                ret = -1;
            }
        }
    }
    ret
}

fn epa_witness(pt: &Polytope, f: usize) -> (Vec3, Vec3, f64) {
    let face = &pt.faces[f];
    let [a, b, c] = face.verts.map(|i| pt.verts[i]);
    let l = tri_affine_coord(a.vert, b.vert, c.vert, face.v);
    (
        lincomb(&l, &[a.vert1, b.vert1, c.vert1]),
        lincomb(&l, &[a.vert2, b.vert2, c.vert2]),
        -face.dist2.sqrt(),
    )
}

fn epa(st: &mut Status, pt: &mut Polytope, o1: &mut Obj, o2: &mut Obj) -> Option<usize> {
    let mut upper = MAX_LIMIT;
    let mut upper2 = MAX_LIMIT;
    let mut face: Option<usize> = None;
    let discrete = o1.discrete() && o2.discrete();
    let tolerance = if discrete { MINEPATOL } else { st.tolerance };
    let kmax = st.max_iterations.min(1000);
    for k in 0..kmax {
        let pface = face;
        let mut lower2 = MAX_LIMIT;
        for &m in &pt.map {
            if pt.faces[m].dist2 < lower2 {
                face = Some(m);
                lower2 = pt.faces[m].dist2;
            }
        }
        if lower2 > upper2 || face.is_none() {
            face = pface;
            break;
        }
        let f = face.unwrap();
        if lower2 <= 0.0 {
            break;
        }
        let lower = lower2.sqrt();
        let fv = pt.faces[f].v;
        let wi = epa_support(pt, o1, o2, fv, lower);
        let w = pt.verts[wi];
        let upper_k = dot(fv, w.vert) / lower;
        if upper_k < upper {
            upper = upper_k;
            upper2 = upper * upper;
        }
        if upper_k - lower < tolerance {
            if k == 0 && upper < lower - tolerance {
                face = None;
                st.epa_nocontact = true;
            }
            break;
        }
        if discrete {
            let nverts = pt.verts.len() - 1;
            if (0..nverts).any(|i| w.index1 == pt.verts[i].index1 && w.index2 == pt.verts[i].index2)
            {
                break;
            }
        }
        pt.hz_w = w.vert;
        if horizon(pt, f) < 0 {
            face = None;
            break;
        }
        if pt.hz_nedges < 3 {
            face = None;
            break;
        }
        let nfaces = pt.faces.len();
        let nedges = pt.hz_nedges;
        if nedges > pt.maxfaces - nfaces {
            break;
        }
        let mut degenerate = false;
        for i in 0..nedges {
            let cur = nfaces + i;
            let next = nfaces + (i + 1) % nedges;
            let prev = if i == 0 { nfaces + nedges - 1 } else { cur - 1 };
            let (hi, he) = (pt.hz_indices[i], pt.hz_edges[i]);
            let hv = pt.faces[hi].verts;
            let (v1, v2) = (hv[he], hv[(he + 1) % 3]);
            pt.faces[hi].adj[he] = cur;
            let d2 = attach_face(pt, wi, v2, v1, prev, hi, next);
            if d2 == 0.0 {
                if i > 0 {
                    pt.map.clear();
                }
                degenerate = true;
                break;
            }
            if d2 >= lower2 && d2 <= upper2 {
                let last = pt.faces.len() - 1;
                pt.faces[last].index = pt.map.len() as i32;
                pt.map.push(last);
            }
        }
        pt.hz_nedges = 0;
        pt.hz_edges.clear();
        pt.hz_indices.clear();
        if degenerate && !pt.map.is_empty() {
            break; // first face degenerate: stop with the current face
        }
        if pt.map.is_empty() || face.is_none() {
            break;
        }
    }
    if let Some(f) = face {
        let (x1, x2, d) = epa_witness(pt, f);
        st.x1[0] = x1;
        st.x2[0] = x2;
        st.dist[0] = d;
        st.nx = 1;
        o1.nsupp = 3;
        o2.nsupp = 3;
        for i in 0..3 {
            let v = pt.verts[pt.faces[f].verts[i]];
            o1.suppvert[i] = v.vert1;
            o2.suppvert[i] = v.vert2;
            o1.suppind[i] = v.index1;
            o2.suppind[i] = v.index2;
        }
    } else {
        st.nx = 0;
        st.dist[0] = 0.0;
    }
    face
}

// ---- multiple contacts ----

fn area4(h: &[Vec3], a: usize, b: usize, c: usize, d: usize) -> f64 {
    0.5 * norm3(cross(sub(h[a], h[c]), sub(h[b], h[d])))
}

fn hull4(h: &[Vec3]) -> [usize; 4] {
    let nhull = h.len();
    let (mut a, mut b, mut c, mut d) = (0, 1, 2, 3);
    let mut res = [0, 1, 2, 3];
    let mut m = area4(h, a, b, c, d);
    while a < nhull {
        loop {
            let d_next = (d + 1) % nhull;
            let m_next = area4(h, a, b, c, d_next);
            if m_next <= m {
                break;
            }
            d = d_next;
            m = m_next;
            res = [a, b, c, d];
            loop {
                let c_next = (c + 1) % nhull;
                let m_next = area4(h, a, b, c_next, d);
                if m_next <= m {
                    break;
                }
                c = c_next;
                m = m_next;
                res = [a, b, c, d];
            }
            loop {
                let b_next = (b + 1) % nhull;
                let m_next = area4(h, a, b_next, c, d);
                if m_next <= m {
                    break;
                }
                b = b_next;
                m = m_next;
                res = [a, b, c, d];
            }
        }
        if b == a {
            b = (b + 1) % nhull;
            if c == b {
                c = (c + 1) % nhull;
                if d == c {
                    d = (d + 1) % nhull;
                }
            }
        }
        a += 1;
    }
    res
}

fn plane_normal(v1: Vec3, v2: Vec3, n: Vec3) -> (Vec3, f64) {
    let v3 = add(v1, n);
    let mut res = cross(sub(v2, v1), sub(v3, v1));
    normalize3(&mut res);
    (res, dot(res, v1))
}

fn halfspace(a: Vec3, n: Vec3, p: Vec3) -> bool {
    dot(sub(p, a), n) > -MINVAL
}

fn witness_on_face(v: Vec3, p: Vec3, n: Vec3, dir: Vec3) -> (Vec3, Vec3, f64) {
    let d = sub(v, p);
    let w1 = add_scl(v, n, -dot(d, n));
    let dist = dot(sub(w1, v), dir);
    let w2 = add_scl(w1, dir, -dist);
    (w1, w2, dist)
}

/// Clip polygon `face2` against `face1` (a plane if empty); contacts into `x1`, `x2`, `dist`.
#[allow(clippy::too_many_arguments)]
fn polygon_clip(
    x1: &mut [Vec3],
    x2: &mut [Vec3],
    dist: &mut [f64],
    nconmax: usize,
    face1: &[Vec3],
    face2: &[Vec3],
    n: Vec3,
    dir: Vec3,
    margin: f64,
) -> usize {
    let nface1 = face1.len();
    if nface1 != 0 && nface1 < 3 {
        return 0;
    }
    let pn: Vec<Vec3> = (0..nface1)
        .map(|i| plane_normal(face1[i], face1[(i + 1) % nface1], n).0)
        .collect();
    let mut polygon: Vec<Vec3> = face2.to_vec();
    for e in 0..nface1 {
        let mut clipped = Vec::new();
        let np = polygon.len();
        for i in 0..np {
            let p = polygon[i];
            let q = if i < np - 1 {
                polygon[i + 1]
            } else {
                polygon[0]
            };
            let pq = sub(q, p);
            let in1 = halfspace(face1[e], pn[e], p);
            let in2 = halfspace(face1[e], pn[e], q);
            if !in1 && !in2 {
                continue;
            }
            if in1 && in2 {
                clipped.push(q);
                continue;
            }
            let dist_p = dot(sub(p, face1[e]), pn[e]);
            let dist_q = dot(sub(q, face1[e]), pn[e]);
            let denom = dist_p - dist_q;
            if denom != 0.0 {
                let t = dist_p / denom;
                if (0.0..=1.0).contains(&t) {
                    clipped.push(add_scl(p, pq, t));
                }
            }
            if in2 {
                clipped.push(q);
            }
        }
        polygon = clipped;
    }
    let f0 = face1.first().copied().unwrap_or([0.0; 3]);
    polygon.retain(|&v| dot(sub(v, f0), n) <= margin);
    if polygon.is_empty() {
        return 0;
    }
    let mut put = |k: usize, v: Vec3| {
        let (a, b, d) = witness_on_face(v, f0, n, dir);
        x1[k] = a;
        x2[k] = b;
        dist[k] = d;
    };
    if nconmax < 5 && polygon.len() > 4 {
        let idx = hull4(&polygon);
        for (k, &i) in idx.iter().enumerate() {
            put(k, polygon[i]);
        }
        return 4;
    }
    if face2.len() == 2 && polygon.len() > 2 {
        let (mut b1, mut b2, mut d) = (0, 1, 0.0);
        for i in 0..polygon.len() {
            for j in i + 1..polygon.len() {
                let df = sub(polygon[j], polygon[i]);
                let d2 = dot(df, df);
                if d2 > d {
                    d = d2;
                    b1 = i;
                    b2 = j;
                }
            }
        }
        put(0, polygon[b1]);
        put(1, polygon[b2]);
        return 2;
    }
    let np = polygon.len().min(nconmax);
    for (k, &v) in polygon.iter().take(np).enumerate() {
        put(k, v);
    }
    np
}

fn global(mat: &Mat3, pos: Option<Vec3>, l: Vec3) -> Vec3 {
    let r = mat_vec(mat, l);
    match pos {
        Some(p) => add(r, p),
        None => r,
    }
}

fn cylinder_normals(res: &mut Vec<Vec3>, ind: &mut Vec<usize>, dim: usize, o: &Obj, vi: [i32; 3]) {
    if dim == 1 {
        res.push(global(
            &o.mat,
            None,
            [0.0, 0.0, if vi[0] != 0 { -1.0 } else { 1.0 }],
        ));
        ind.push(vi[0] as usize);
    }
}

fn box_normals2(res: &mut Vec<Vec3>, ind: &mut Vec<usize>, mat: &Mat3, n: Vec3) {
    const N: [Vec3; 6] = [
        [1.0, 0.0, 0.0],
        [-1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, -1.0, 0.0],
        [0.0, 0.0, 1.0],
        [0.0, 0.0, -1.0],
    ];
    let mut l = mat_t_vec(mat, n);
    l = scale(l, 1.0 / dot(l, l).sqrt());
    for (i, ni) in N.iter().enumerate() {
        if dot(l, *ni) > FACE_TOL {
            res.clear();
            ind.clear();
            res.push(global(mat, None, *ni));
            ind.push(i);
            return;
        }
    }
    res.clear();
    ind.clear();
}

fn box_normals(
    res: &mut Vec<Vec3>,
    ind: &mut Vec<usize>,
    dim: usize,
    o: &Obj,
    vi: [i32; 3],
    dir: Vec3,
) {
    let [v1, v2, v3] = vi;
    let mat = &o.mat;
    let bit = |v: i32, b: i32| v & b != 0;
    if dim == 3 {
        let ax = |b: i32| {
            (bit(v1, b) && bit(v2, b) && bit(v3, b)) as i32
                - (!bit(v1, b) && !bit(v2, b) && !bit(v3, b)) as i32
        };
        let (x, y, z) = (ax(1), ax(2), ax(4));
        res.push(global(mat, None, [x as f64, y as f64, z as f64]));
        let sgn = x + y + z;
        let mut r = Vec::new();
        if x != 0 {
            r.push(0);
        }
        if y != 0 {
            r.push(2);
        }
        if z != 0 {
            r.push(4);
        }
        if sgn == -1 && !r.is_empty() {
            r[0] += 1;
        }
        if r.len() == 1 {
            ind.push(r[0]);
            return;
        }
        return box_normals2(res, ind, mat, dir);
    }
    if dim == 2 {
        let ax = |b: i32| (bit(v1, b) && bit(v2, b)) as i32 - (!bit(v1, b) && !bit(v2, b)) as i32;
        let (x, y, z) = (ax(1), ax(2), ax(4));
        if x != 0 {
            res.push(global(mat, None, [x as f64, 0.0, 0.0]));
            ind.push(if x > 0 { 0 } else { 1 });
        }
        if y != 0 {
            res.push(global(mat, None, [0.0, y as f64, 0.0]));
            ind.push(if y > 0 { 2 } else { 3 });
        }
        if z != 0 {
            res.push(global(mat, None, [0.0, 0.0, z as f64]));
            ind.push(if z > 0 { 4 } else { 5 });
        }
        if res.is_empty() {
            box_normals2(res, ind, mat, dir);
        }
        return;
    }
    if dim == 1 {
        let s = |b: i32| if bit(v1, b) { 1.0 } else { -1.0 };
        let (x, y, z) = (s(1), s(2), s(4));
        res.push(global(mat, None, [x, 0.0, 0.0]));
        res.push(global(mat, None, [0.0, y, 0.0]));
        res.push(global(mat, None, [0.0, 0.0, z]));
        ind.extend([
            if x > 0.0 { 0 } else { 1 },
            if y > 0.0 { 2 } else { 3 },
            if z > 0.0 { 4 } else { 5 },
        ]);
    }
}

fn box_edge_normals(
    res: &mut Vec<Vec3>,
    endverts: &mut Vec<Vec3>,
    dim: usize,
    o: &Obj,
    v: &mut [Vec3; 3],
    vi: [i32; 3],
) {
    let (mat, pos, s) = (&o.mat, o.pos, o.size);
    let corner = |i: i32| {
        [
            if i & 1 != 0 { s[0] } else { -s[0] },
            if i & 2 != 0 { s[1] } else { -s[1] },
            if i & 4 != 0 { s[2] } else { -s[2] },
        ]
    };
    let [x, y, z] = corner(vi[0]);
    v[0] = global(mat, Some(pos), [x, y, z]);
    if dim == 2 {
        v[1] = global(mat, Some(pos), corner(vi[1]));
        endverts.push(v[1]);
        let mut r = sub(v[1], v[0]);
        normalize3(&mut r);
        res.push(r);
    } else if dim == 1 {
        for l in [[-x, y, z], [x, -y, z], [x, y, -z]] {
            let e = global(mat, Some(pos), l);
            endverts.push(e);
            let mut r = sub(e, v[0]);
            normalize3(&mut r);
            res.push(r);
        }
    }
}

fn cylinder_edge(o: &Obj, normal: Vec3) -> Option<[Vec3; 2]> {
    let (radius, halflen) = (o.size[0], o.size[1]);
    let axis = [o.mat[2], o.mat[5], o.mat[8]];
    let proj = add_scl(normal, axis, -dot(normal, axis));
    let n = norm3(proj);
    if n < MINVAL {
        return None;
    }
    let scl = -radius / n;
    let center = add_scl(o.pos, proj, scl);
    Some([
        add_scl(center, axis, -halflen),
        add_scl(center, axis, halflen),
    ])
}

fn cylinder_face(o: &Obj, idx: usize) -> Vec<Vec3> {
    const COS: [f64; 16] = [
        1.000000000000000,
        0.923879532511287,
        0.707106781186548,
        0.382683432365090,
        0.000000000000000,
        -0.382683432365090,
        -0.707106781186547,
        -0.923879532511287,
        -1.000000000000000,
        -0.923879532511287,
        -0.707106781186548,
        -0.382683432365090,
        0.000000000000000,
        0.382683432365090,
        0.707106781186547,
        0.923879532511287,
    ];
    const SIN: [f64; 16] = [
        0.000000000000000,
        0.382683432365090,
        0.707106781186547,
        0.923879532511287,
        1.000000000000000,
        0.923879532511287,
        0.707106781186548,
        0.382683432365090,
        0.000000000000000,
        -0.382683432365090,
        -0.707106781186547,
        -0.923879532511287,
        -1.000000000000000,
        -0.923879532511287,
        -0.707106781186548,
        -0.382683432365090,
    ];
    let sgn = if idx != 0 { -1.0 } else { 1.0 };
    (0..16)
        .map(|i| {
            let x = COS[i] * o.size[0];
            let y = -SIN[i] * o.size[0] * sgn;
            global(&o.mat, Some(o.pos), [x, y, sgn * o.size[1]])
        })
        .collect()
}

fn box_face(o: &Obj, idx: usize) -> Vec<Vec3> {
    let s = o.size;
    let c = |a: f64, b: f64, d: f64| global(&o.mat, Some(o.pos), [a, b, d]);
    match idx {
        0 => vec![
            c(s[0], s[1], s[2]),
            c(s[0], s[1], -s[2]),
            c(s[0], -s[1], -s[2]),
            c(s[0], -s[1], s[2]),
        ],
        1 => vec![
            c(-s[0], s[1], -s[2]),
            c(-s[0], s[1], s[2]),
            c(-s[0], -s[1], s[2]),
            c(-s[0], -s[1], -s[2]),
        ],
        2 => vec![
            c(-s[0], s[1], -s[2]),
            c(s[0], s[1], -s[2]),
            c(s[0], s[1], s[2]),
            c(-s[0], s[1], s[2]),
        ],
        3 => vec![
            c(-s[0], -s[1], s[2]),
            c(s[0], -s[1], s[2]),
            c(s[0], -s[1], -s[2]),
            c(-s[0], -s[1], -s[2]),
        ],
        4 => vec![
            c(-s[0], s[1], s[2]),
            c(s[0], s[1], s[2]),
            c(s[0], -s[1], s[2]),
            c(-s[0], -s[1], s[2]),
        ],
        5 => vec![
            c(s[0], s[1], -s[2]),
            c(-s[0], s[1], -s[2]),
            c(-s[0], -s[1], -s[2]),
            c(s[0], -s[1], -s[2]),
        ],
        _ => vec![],
    }
}

fn aligned_faces(v: &[Vec3], w: &[Vec3], dir: Vec3, face_tol: f64) -> Option<[usize; 2]> {
    let mut found = None;
    let mut best = -face_tol;
    let dir_tol = EDGE_TOL * norm3(dir);
    for (i, vi) in v.iter().enumerate() {
        if dot(*vi, dir) >= -dir_tol {
            continue;
        }
        for (j, wj) in w.iter().enumerate() {
            if dot(*wj, dir) <= dir_tol {
                continue;
            }
            let t = dot(*vi, *wj);
            if t < best {
                best = t;
                found = Some([i, j]);
            }
        }
    }
    found
}

fn aligned_face_edge(edge: &[Vec3], face: &[Vec3], dir: Vec3) -> Option<[usize; 2]> {
    for (i, f) in face.iter().enumerate() {
        if dot(*f, dir) <= MINVAL {
            continue;
        }
        for (j, e) in edge.iter().enumerate() {
            if dot(*e, *f).abs() < EDGE_TOL {
                return Some([j, i]);
            }
        }
    }
    None
}

fn simplex_dim(vi: &mut [i32; 3], v: &mut [Vec3; 3]) -> usize {
    if vi[0] != vi[1] {
        return if vi[2] == vi[0] || vi[2] == vi[1] {
            2
        } else {
            3
        };
    }
    if vi[0] != vi[2] {
        vi[1] = vi[2];
        v[1] = v[2];
        return 2;
    }
    1
}

fn inflate(
    nx: usize,
    x1: &mut [Vec3],
    x2: &mut [Vec3],
    dist: &mut [f64],
    m1: f64,
    m2: f64,
    normal: Option<Vec3>,
) {
    if m1 == 0.0 && m2 == 0.0 {
        return;
    }
    let n = normal.unwrap_or_else(|| {
        let mut n = sub(x2[0], x1[0]);
        normalize3(&mut n);
        n
    });
    for i in 0..nx {
        if m1 != 0.0 {
            x1[i] = add_scl(x1[i], n, m1);
        }
        if m2 != 0.0 {
            x2[i] = add_scl(x2[i], n, -m2);
        }
        dist[i] -= m1 + m2;
    }
}

/// Edge directions (and their far ends) of a shape touching with a vertex or an edge.
fn edge_normals(
    res: &mut Vec<Vec3>,
    endverts: &mut Vec<Vec3>,
    dim: usize,
    o: &Obj,
    triface: &mut [Vec3; 3],
    trifacei: [i32; 3],
    x: Vec3,
) {
    match o.kind {
        Kind::Box => box_edge_normals(res, endverts, dim, o, triface, trifacei),
        Kind::Mesh => mesh_edge_normals(res, endverts, dim, o, triface, trifacei),
        Kind::Cylinder if dim == 1 || dim == 2 => res.push([o.mat[2], o.mat[5], o.mat[8]]),
        Kind::Capsule => {
            let r = [o.mat[2], o.mat[5], o.mat[8]];
            let pr = dot(sub(x, o.pos), r);
            let length = o.size[1];
            triface[0] = add_scl(x, r, -pr - length);
            endverts.push(add_scl(x, r, -pr + length));
            res.push(r);
        }
        _ => {}
    }
}

fn face_normals(
    res: &mut Vec<Vec3>,
    ind: &mut Vec<usize>,
    dim: usize,
    o: &Obj,
    vi: [i32; 3],
    dir: Vec3,
) {
    match o.kind {
        Kind::Box => box_normals(res, ind, dim, o, vi, dir),
        Kind::Cylinder => cylinder_normals(res, ind, dim, o, vi),
        Kind::Mesh => mesh_normals(res, ind, dim, o, vi),
        _ => {}
    }
}

fn face_of(o: &Obj, idx: usize) -> Vec<Vec3> {
    match o.kind {
        Kind::Box => box_face(o, idx),
        Kind::Cylinder => cylinder_face(o, idx),
        Kind::Mesh => mesh_face(o, idx),
        _ => vec![],
    }
}

/// Up to two numbers common to `a` and `b`, in `a`'s order (MuJoCo's `intersect`).
fn intersect(a: &[usize], b: &[usize]) -> Vec<usize> {
    let mut res = Vec::with_capacity(2);
    for &x in a {
        for &y in b {
            if x == y {
                res.push(x);
                if res.len() == 2 {
                    return res;
                }
            }
        }
    }
    res
}

/// Normals of the mesh polygons that the touching vertex, edge or triangle can lie on
/// (MuJoCo's `meshNormals`).
fn mesh_normals(res: &mut Vec<Vec3>, ind: &mut Vec<usize>, dim: usize, o: &Obj, vi: [i32; 3]) {
    let mesh = o.mesh.expect("mesh data");
    let map = |k: usize| mesh.polymap[vi[k] as usize].as_slice();
    let faces = match dim {
        3 => {
            let edge = intersect(map(0), map(1));
            if edge.is_empty() {
                return;
            }
            let face = intersect(&edge, map(2));
            face.into_iter().take(1).collect()
        }
        2 => intersect(map(0), map(1)),
        1 => map(0).to_vec(),
        _ => return,
    };
    for f in faces {
        res.push(global(&o.mat, None, mesh.poly_normal[f]));
        ind.push(f);
    }
}

fn mesh_vertex(o: &Obj, mesh: &ConvexMesh, i: usize) -> Vec3 {
    global(&o.mat, Some(o.pos), mesh.vert[i].map(|x| x as f64))
}

/// Directions along the mesh edges at the touching vertex or edge, and their far ends
/// (MuJoCo's `meshEdgeNormals`).
fn mesh_edge_normals(
    res: &mut Vec<Vec3>,
    endverts: &mut Vec<Vec3>,
    dim: usize,
    o: &Obj,
    v: &mut [Vec3; 3],
    vi: [i32; 3],
) {
    let mesh = o.mesh.expect("mesh data");
    let v1i = vi[0] as usize;
    v[0] = mesh_vertex(o, mesh, v1i);
    if dim == 2 {
        v[1] = mesh_vertex(o, mesh, vi[1] as usize);
        endverts.push(v[1]);
        let mut d = sub(v[1], v[0]);
        normalize3(&mut d);
        res.push(d);
    } else if dim == 1 {
        for &p in &mesh.polymap[v1i] {
            let poly = &mesh.polygons[p];
            if let Some(j) = poly.iter().position(|&x| x == v1i) {
                let k = if j == 0 { poly.len() - 1 } else { j - 1 };
                let e = mesh_vertex(o, mesh, poly[k]);
                endverts.push(e);
                let mut d = sub(e, v[0]);
                normalize3(&mut d);
                res.push(d);
            }
        }
    }
}

/// Polygon `idx` of a mesh in world coordinates, in reverse order (MuJoCo's `meshFace`).
fn mesh_face(o: &Obj, idx: usize) -> Vec<Vec3> {
    let mesh = o.mesh.expect("mesh data");
    mesh.polygons[idx]
        .iter()
        .rev()
        .map(|&i| mesh_vertex(o, mesh, i))
        .collect()
}

fn multicontact(
    o1: &Obj,
    o2: &Obj,
    x1: &mut [Vec3],
    x2: &mut [Vec3],
    dist: &mut [f64],
    nconmax: usize,
) -> usize {
    if o1.nsupp < 1 || o2.nsupp < 1 {
        return 1;
    }
    let tri = |o: &Obj| {
        let (s1, s2) = (
            if o.nsupp > 1 { 1 } else { 0 },
            if o.nsupp > 2 { 2 } else { 0 },
        );
        let mut ti = [o.suppind[0], o.suppind[s1], o.suppind[s2]];
        let mut tv = [o.suppvert[0], o.suppvert[s1], o.suppvert[s2]];
        let n = simplex_dim(&mut ti, &mut tv);
        (ti, tv, n)
    };
    let (t1i, mut t1, nface1) = tri(o1);
    let (t2i, mut t2, nface2) = tri(o2);

    let dir = sub(x2[0], x1[0]);
    let dir_neg = sub(x1[0], x2[0]);
    let (mut n1, mut idx1, mut n2, mut idx2) = (vec![], vec![], vec![], vec![]);
    face_normals(&mut n1, &mut idx1, nface1, o1, t1i, dir_neg);
    face_normals(&mut n2, &mut idx2, nface2, o2, t2i, dir);

    let mut edgecon1 = false;
    let mut edgecon2 = false;
    let mut endverts = Vec::new();
    let res = match aligned_faces(&n1, &n2, dir, FACE_TOL) {
        Some(r) => r,
        None => {
            let mut order = [1, 2];
            if (nface2 < nface1 || n2.is_empty()) && nface2 < 3 && !n1.is_empty() {
                order = [2, 1];
            }
            let mut found = None;
            for k in order {
                if k == 1 && nface1 < 3 && !n2.is_empty() {
                    let mut edge = Vec::new();
                    edge_normals(&mut edge, &mut endverts, nface1, o1, &mut t1, t1i, x1[0]);
                    if let Some(r) = aligned_face_edge(&edge, &n2, dir) {
                        edgecon1 = true;
                        found = Some(r);
                        break;
                    }
                    endverts.clear();
                } else if k == 2 && nface2 < 3 && !n1.is_empty() {
                    let mut edge = Vec::new();
                    edge_normals(&mut edge, &mut endverts, nface2, o2, &mut t2, t2i, x2[0]);
                    if let Some(r) = aligned_face_edge(&edge, &n1, dir_neg) {
                        edgecon2 = true;
                        found = Some(r);
                        break;
                    }
                    endverts.clear();
                }
            }
            match found {
                Some(r) => r,
                None => return 1,
            }
        }
    };
    let [i, j] = res;

    let face1 = if edgecon1 {
        if o1.kind == Kind::Cylinder {
            match cylinder_edge(o1, n2[j]) {
                Some(e) => e.to_vec(),
                None => return 1,
            }
        } else {
            vec![t1[0], endverts[i]]
        }
    } else {
        face_of(o1, if edgecon2 { idx1[j] } else { idx1[i] })
    };
    let face2 = if edgecon2 {
        if o2.kind == Kind::Cylinder {
            match cylinder_edge(o2, n1[j]) {
                Some(e) => e.to_vec(),
                None => return 1,
            }
        } else {
            vec![t2[0], endverts[i]]
        }
    } else {
        face_of(o2, idx2[j])
    };

    let m1 = if o1.kind != Kind::Capsule {
        0.5 * o1.margin
    } else {
        0.0
    };
    let m2 = if o2.kind != Kind::Capsule {
        0.5 * o2.margin
    } else {
        0.0
    };
    let margin = m1 + m2;
    let (nx, normal) = if edgecon1 {
        let wit_dir = scale(n2[j], -1.0);
        (
            polygon_clip(
                x2, x1, dist, nconmax, &face2, &face1, n2[j], wit_dir, margin,
            ),
            wit_dir,
        )
    } else if edgecon2 {
        let wit_dir = scale(n1[j], -1.0);
        (
            polygon_clip(
                x1, x2, dist, nconmax, &face1, &face2, n1[j], wit_dir, margin,
            ),
            n1[j],
        )
    } else {
        (
            polygon_clip(x1, x2, dist, nconmax, &face1, &face2, n1[i], n2[j], margin),
            scale(n2[j], -1.0),
        )
    };
    if nx > 0 {
        inflate(nx, x1, x2, dist, m1, m2, Some(normal));
        return nx;
    }
    1
}

// ---- driver ----

fn ccd(st: &mut Status, o1: &mut Obj, o2: &mut Obj) -> f64 {
    st.x1[0] = o1.center();
    st.x2[0] = o2.center();
    st.epa_nocontact = false;
    let max_contacts = st.max_contacts;

    let shrink = matches!(o1.kind, Kind::Sphere | Kind::Capsule)
        || matches!(o2.kind, Kind::Sphere | Kind::Capsule)
        || o1.margin > 0.0
        || o2.margin > 0.0;
    if shrink {
        let (margin1, margin2) = (o1.margin, o2.margin);
        let mut full1 = 0.5 * margin1;
        o1.margin = 0.0;
        match o1.kind {
            Kind::Sphere => {
                full1 += o1.size[0];
                o1.supp = Supp::Point;
            }
            Kind::Capsule => {
                full1 += o1.size[0];
                o1.supp = Supp::Line;
            }
            _ => {}
        }
        let mut full2 = 0.5 * margin2;
        o2.margin = 0.0;
        match o2.kind {
            Kind::Sphere => {
                full2 += o2.size[0];
                o2.supp = Supp::Point;
            }
            Kind::Capsule => {
                full2 += o2.size[0];
                o2.supp = Supp::Line;
            }
            _ => {}
        }
        let cutoff = st.dist_cutoff;
        st.dist_cutoff += full1 + full2;
        gjk(st, o1, o2);
        st.dist_cutoff = cutoff;
        o1.margin = margin1;
        o2.margin = margin2;
        o1.supp = Supp::Full;
        o2.supp = Supp::Full;

        if st.dist[0] > st.tolerance {
            let nx = st.nx;
            inflate(nx, &mut st.x1, &mut st.x2, &mut st.dist, full1, full2, None);
            if st.dist[0] > st.dist_cutoff {
                st.dist[0] = MAX_LIMIT;
            } else if max_contacts > 1 && st.dist[0] < 0.0 && o1.nsupp > 0 {
                st.nx = multicontact(o1, o2, &mut st.x1, &mut st.x2, &mut st.dist, max_contacts);
                return st.dist[..st.nx]
                    .iter()
                    .copied()
                    .fold(f64::INFINITY, f64::min);
            }
            return st.dist[0];
        }
        // Deep: start over with the full shapes.
        st.x1[0] = o1.center();
        st.x2[0] = o2.center();
    }
    gjk(st, o1, o2);

    if st.dist[0] <= st.tolerance && o1.nsupp > 1 && !st.separated {
        let gjk_dist = st.dist[0];
        st.dist[0] = 0.0;
        let n = st.max_iterations;
        // The polytope's buffers are kept per thread between calls (MuJoCo takes them
        // from its arena): no allocation per pair once warm.
        let mut pt = POLYTOPE.with_borrow_mut(std::mem::take);
        pt.reset();
        pt.hz_indices.clear();
        pt.hz_edges.clear();
        pt.verts.reserve(5 + n);
        pt.faces.reserve(6 * n);
        pt.map.reserve(6 * n);
        pt.maxfaces = 6 * n;
        pt.center = [0.0; 3];
        pt.hz_nedges = 0;
        pt.hz_maxedges = 24 + n.saturating_sub(35);
        pt.hz_w = [0.0; 3];
        let ret = match o1.nsupp {
            2 => polytope2(&mut pt, st, o1, o2),
            3 => polytope3(&mut pt, st, o1, o2, true),
            _ => polytope4(&mut pt, st, o1, o2),
        };
        if ret == 0 {
            let face = epa(st, &mut pt, o1, o2);
            if max_contacts > 1 && face.is_some() {
                st.nx = multicontact(o1, o2, &mut st.x1, &mut st.x2, &mut st.dist, max_contacts);
            }
            if face.is_none() && st.dist_cutoff > 0.0 && st.epa_nocontact {
                st.nx = 1;
                st.dist[0] = gjk_dist;
            }
        }
        POLYTOPE.with_borrow_mut(|p| *p = pt);
    }
    let nx = st.nx.max(1);
    st.dist[..nx].iter().copied().fold(f64::INFINITY, f64::min)
}

/// How many contacts MuJoCo looks for between two kinds of shape.
fn max_contacts(k1: Kind, k2: Kind) -> usize {
    let face = |k: Kind| matches!(k, Kind::Box | Kind::Cylinder | Kind::Mesh);
    let edge = |k: Kind| k == Kind::Capsule;
    if k1 == Kind::Box && k2 == Kind::Box {
        8
    } else if face(k1) && face(k2) {
        4
    } else if (edge(k1) && face(k2)) || (face(k1) && edge(k2)) || (edge(k1) && edge(k2)) {
        2
    } else {
        1
    }
}

/// MuJoCo's `mjc_Convex`: contacts between two convex shapes (normal from `a` to `b`).
pub fn convex(a: &Prim, b: &Prim, margin: f64, out: &mut Vec<PreContact>) {
    let (mut o1, mut o2) = (Obj::new(a, margin), Obj::new(b, margin));
    penetration(&mut o1, &mut o2, margin, max_contacts(a.kind, b.kind), out);
}

/// MuJoCo's `mjc_penetration`: up to `max_contacts` contacts between two objects.
fn penetration(
    o1: &mut Obj,
    o2: &mut Obj,
    margin: f64,
    max_contacts: usize,
    out: &mut Vec<PreContact>,
) {
    let mut st = Status {
        separated: false,
        dist: [0.0; MAXCONPAIR],
        x1: [[0.0; 3]; MAXCONPAIR],
        x2: [[0.0; 3]; MAXCONPAIR],
        nx: 0,
        max_iterations: ITERATIONS,
        tolerance: TOLERANCE,
        max_contacts,
        dist_cutoff: 0.0,
        epa_nocontact: false,
    };
    if ccd(&mut st, o1, o2) < 0.0 {
        for i in 0..st.nx {
            let (x1, x2) = (st.x1[i], st.x2[i]);
            let pos = scale(add(x1, x2), 0.5);
            let mut normal = sub(x1, x2);
            normalize3(&mut normal);
            out.push(PreContact {
                dist: margin + st.dist[i],
                pos,
                normal,
                tangent: [0.0; 3],
            });
        }
    }
}

/// MuJoCo's `mjc_ConvexHField`: a heightfield `hf` against a convex shape `b`. Every grid
/// cell under `b` holds two triangular prisms (surface triangle down to the base); each
/// that reaches up to `b` is collided with GJK/EPA for one contact. Over 50 contacts are
/// thinned out like MuJoCo does: the deepest, then always the farthest from those kept.
pub fn hfield_convex(hf: &Prim, b: &Prim, margin: f64, out: &mut Vec<PreContact>) {
    let h = hf
        .hfield
        .expect("heightfield shape without heightfield data");
    let m1 = &hf.mat;
    let lp = mat_t_vec(m1, sub(b.pos, hf.pos));
    let s = h.size;
    let r = b.rbound() + margin;
    if s[0] < lp[0] - r
        || -s[0] > lp[0] + r
        || s[1] < lp[1] - r
        || -s[1] > lp[1] + r
        || s[2] < lp[2] - r
        || -s[3] > lp[2] + r
    {
        return;
    }
    // `b`'s bounding box in the heightfield frame, from six support points.
    let mut local = Obj::new(b, 0.0);
    local.mat = mat_t_mat(m1, &b.mat);
    local.pos = lp;
    let mut aamm = [0.0; 6];
    for i in 0..3 {
        let mut dir = [0.0; 3];
        dir[i] = 1.0;
        aamm[i + 3] = local.support(dir)[i] + margin;
        dir[i] = -1.0;
        aamm[i] = local.support(dir)[i] - margin;
    }
    let zmin = aamm[2];
    let Some([rmin, rmax, cmin, cmax]) = h.subgrid(aamm) else {
        return;
    };
    let nc = h.ncol - 1;
    let mut found = Vec::new();
    for r in rmin..rmax {
        for c in cmin..cmax {
            let mask = h.cell_mask(r, c, zmin);
            for tri in 0..2 {
                if mask >> tri & 1 == 0 {
                    continue;
                }
                let mut o1 = Obj::new(hf, margin);
                o1.prism = h.prism((r * nc + c) * 2 + tri);
                let mut o2 = Obj::new(b, margin);
                penetration(&mut o1, &mut o2, margin, 1, &mut found);
            }
        }
    }
    if found.len() > MAXCONPAIR {
        found = farthest_points(&found, MAXCONPAIR);
    }
    out.extend(found);
}

/// Keep `n` contacts: the deepest, then repeatedly the one farthest from all kept (in
/// their original order; MuJoCo's `filterPreContacts`).
fn farthest_points(c: &[PreContact], n: usize) -> Vec<PreContact> {
    let mut selected = vec![false; c.len()];
    let mut min_dist = vec![f64::MAX; c.len()];
    let (mut best, mut bestdist) = (None, -f64::MAX);
    for (i, con) in c.iter().enumerate() {
        if -con.dist > bestdist {
            bestdist = -con.dist;
            best = Some(i);
        }
    }
    let mut nselected = 0;
    while nselected < n {
        let Some(b) = best else { break };
        selected[b] = true;
        nselected += 1;
        let bp = c[b].pos;
        let (mut next, mut nextdist) = (None, -1.0);
        for i in 0..c.len() {
            if selected[i] {
                continue;
            }
            let p = c[i].pos;
            let (dx, dy, dz) = (p[0] - bp[0], p[1] - bp[1], p[2] - bp[2]);
            let d2 = dx * dx + dy * dy + dz * dz;
            if d2 < min_dist[i] {
                min_dist[i] = d2;
            }
            if min_dist[i] > nextdist {
                nextdist = min_dist[i];
                next = Some(i);
            }
        }
        best = next;
    }
    c.iter()
        .zip(&selected)
        .filter(|(_, s)| **s)
        .map(|(x, _)| *x)
        .collect()
}

/// `aᵀ·b` (MuJoCo's `mji_mulMatTMat3`).
fn mat_t_mat(a: &Mat3, b: &Mat3) -> Mat3 {
    let mut r = [0.0; 9];
    for i in 0..3 {
        for j in 0..3 {
            r[3 * i + j] = a[i] * b[j] + a[3 + i] * b[3 + j] + a[6 + i] * b[6 + j];
        }
    }
    r
}

/// The farthest point of `p` along the unit direction `dir`.
pub fn support_point(p: &Prim, dir: Vec3) -> Vec3 {
    Obj::new(p, 0.0).support(dir)
}

/// MuJoCo's `mjc_PlaneConvex`: the deepest point, and for a mesh up to three more corners
/// of its face most facing the plane.
pub fn plane_convex(plane: &Prim, b: &Prim, margin: f64, out: &mut Vec<PreContact>) {
    let m1 = &plane.mat;
    let normal = [m1[2], m1[5], m1[8]];
    let mut o = Obj::new(b, 0.0);
    let v = o.support([-m1[2], -m1[5], -m1[8]]);
    let dist = dot(normal, sub(v, plane.pos));
    if dist > margin {
        return;
    }
    out.push(PreContact {
        dist,
        pos: add_scl(v, normal, -0.5 * dist),
        normal,
        tangent: [0.0; 3],
    });
    let Some(mesh) = b.mesh else { return };
    if mesh.polygons.is_empty() || o.vertindex < 0 {
        return;
    }
    let anchor = o.vertindex as usize;
    // The face at the support vertex most anti-aligned with the plane normal.
    let local_normal = mat_t_vec(&b.mat, normal);
    let (mut best, mut best_dot) = (None, 1.0);
    for &p in &mesh.polymap[anchor] {
        let pn = mesh.poly_normal[p];
        let d = pn[0] * local_normal[0] + pn[1] * local_normal[1] + pn[2] * local_normal[2];
        if d < best_dot {
            best_dot = d;
            best = Some(p);
        }
    }
    let Some(best) = best else { return };
    let face = &mesh.polygons[best];
    let a = face.iter().position(|&i| i == anchor).unwrap_or(0);
    let pts: Vec<[f32; 3]> = face.iter().map(|&i| mesh.vert[i]).collect();
    let (idx, n) = hull4f(&pts, a);
    for &k in &idx[1..n] {
        let pnt = add(mat_vec(&b.mat, pts[k].map(|x| x as f64)), b.pos);
        let vdist = dot(normal, sub(pnt, plane.pos));
        // Skip points beyond the margin or above the mesh centre.
        if vdist > margin || dot(normal, sub(pnt, b.pos)) > 0.0 {
            continue;
        }
        out.push(PreContact {
            dist: vdist,
            pos: add_scl(pnt, normal, -0.5 * vdist),
            normal,
            tangent: [0.0; 3],
        });
    }
}

/// Area of the quadrilateral `a b c d` of single-precision points (MuJoCo's `area4f`).
fn area4f(h: &[[f32; 3]], a: usize, b: usize, c: usize, d: usize) -> f64 {
    let s = |x: [f32; 3], y: [f32; 3]| [0, 1, 2].map(|k| x[k] as f64 - y[k] as f64);
    norm3(cross(s(h[a], h[c]), s(h[b], h[d]))) * 0.5
}

/// Up to four corners of polygon `h` enclosing the most area, one of them `a` (MuJoCo's
/// `hull4f`): their positions in `h`, and how many.
fn hull4f(h: &[[f32; 3]], a: usize) -> ([usize; 4], usize) {
    let n = h.len();
    let (mut b, mut c, mut d) = ((a + 1) % n, (a + 2) % n, (a + 3) % n);
    if n <= 4 {
        return ([a, b, c, d], n);
    }
    let mut m = area4f(h, a, b, c, d);
    loop {
        let dn = (d + 1) % n;
        let mn = area4f(h, a, b, c, dn);
        if mn <= m {
            break;
        }
        (d, m) = (dn, mn);
        loop {
            let cn = (c + 1) % n;
            let mn = area4f(h, a, b, cn, d);
            if mn <= m {
                break;
            }
            (c, m) = (cn, mn);
        }
        loop {
            let bn = (b + 1) % n;
            let mn = area4f(h, a, bn, c, d);
            if mn <= m {
                break;
            }
            (b, m) = (bn, mn);
        }
    }
    ([a, b, c, d], 4)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::collision::narrowphase::quat_to_mat;

    const EYE: Mat3 = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];

    fn prim(kind: Kind, pos: Vec3, mat: Mat3, size: [f64; 3]) -> Prim<'static> {
        Prim {
            mesh: None,
            hfield: None,
            kind,
            pos,
            mat,
            size,
        }
    }

    #[test]
    fn cylinder_standing_on_a_box_touches_at_four_rim_points() {
        let slab = prim(Kind::Box, [0.0, 0.0, -0.1], EYE, [1.0, 1.0, 0.1]);
        // Sunk 1 mm into the box.
        let can = prim(Kind::Cylinder, [0.0, 0.0, 0.079], EYE, [0.05, 0.08, 0.0]);
        let mut out = Vec::new();
        convex(&can, &slab, 0.0, &mut out);
        assert_eq!(out.len(), 4);
        for c in &out {
            assert!((c.dist + 0.001).abs() < 1e-9, "{}", c.dist);
            assert!(
                (c.normal[2] + 1.0).abs() < 1e-9,
                "normal from the can into the box"
            );
            let r = (c.pos[0] * c.pos[0] + c.pos[1] * c.pos[1]).sqrt();
            assert!((r - 0.05).abs() < 1e-9, "on the rim");
        }
    }

    #[test]
    fn crossed_cylinders_touch_once() {
        let x = quat_to_mat([0.5f64.sqrt(), 0.0, 0.5f64.sqrt(), 0.0]); // axis along x
        let y = quat_to_mat([0.5f64.sqrt(), 0.5f64.sqrt(), 0.0, 0.0]); // axis along y
        let low = prim(Kind::Cylinder, [0.0, 0.0, 0.0], x, [0.05, 0.2, 0.0]);
        let high = prim(Kind::Cylinder, [0.0, 0.0, 0.098], y, [0.05, 0.2, 0.0]);
        let mut out = Vec::new();
        convex(&low, &high, 0.0, &mut out);
        assert_eq!(out.len(), 1);
        assert!((out[0].dist + 0.002).abs() < 1e-6);
        assert!(out[0].normal[2] > 0.999);
        assert!(norm3(sub(out[0].pos, [0.0, 0.0, 0.049])) < 1e-4);
    }

    #[test]
    fn ellipsoid_on_the_floor_and_apart() {
        let floor = prim(Kind::Plane, [0.0; 3], EYE, [0.0; 3]);
        let egg = prim(Kind::Ellipsoid, [0.0, 0.0, 0.03], EYE, [0.06, 0.04, 0.035]);
        let mut out = Vec::new();
        plane_convex(&floor, &egg, 0.0, &mut out);
        assert_eq!(out.len(), 1);
        assert!((out[0].dist + 0.005).abs() < 1e-12);
        // An ellipsoid and a sphere 1 cm apart: nothing.
        let ball = prim(Kind::Sphere, [0.08, 0.0, 0.03], EYE, [0.01, 0.0, 0.0]);
        out.clear();
        convex(&ball, &egg, 0.0, &mut out);
        assert!(out.is_empty());
        // Overlapping by 5 mm along x.
        let ball = prim(Kind::Sphere, [0.065, 0.0, 0.03], EYE, [0.01, 0.0, 0.0]);
        convex(&ball, &egg, 0.0, &mut out);
        assert_eq!(out.len(), 1);
        assert!((out[0].dist + 0.005).abs() < 1e-6, "{}", out[0].dist);
    }
}
