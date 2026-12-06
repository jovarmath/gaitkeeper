//! Meshes as collision shapes, prepared the way MuJoCo prepares them (`user_mesh.cc`).
//!
//! A mesh collides as its **convex hull**, like in MuJoCo. Compiling one:
//! 1. reads its vertices (STL, OBJ, or given directly) as 32-bit floats, as MuJoCo stores them;
//! 2. finds the convex hull and merges coplanar hull triangles into polygons (for
//!    multi-point contact between flat faces);
//! 3. scales it, finds its volume, centre of mass and principal axes of inertia (MuJoCo's
//!    default "legacy" method), and moves the vertices into that frame: `pos` and `quat` say
//!    where that frame sits in the mesh file's frame, so a geom using the mesh is placed at
//!    its own pose times (`pos`, `quat`).
//!
//! ```
//! use gaitkeeper::mesh::ConvexMesh;
//! // A tetrahedron.
//! let v = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
//! let m = ConvexMesh::compile("tet", &v, &[], &Default::default()).unwrap();
//! assert!((m.volume - 1.0 / 6.0).abs() < 1e-7);
//! assert_eq!(m.hull.len(), 4);
//! ```

// MuJoCo's own rounded constants keep the port bit-for-bit comparable.
#![allow(clippy::approx_constant)]

use crate::math::Vec3;
use std::collections::{HashMap, HashSet};
use std::path::Path;

const MINVAL: f64 = 1e-15;
const EPS: f64 = 1e-14;

/// A mesh ready for collision (see the module docs).
#[derive(Debug, Clone, PartialEq)]
pub struct ConvexMesh {
    pub name: String,
    /// All vertices, in the mesh's own (centre of mass, principal axes) frame.
    pub vert: Vec<[f32; 3]>,
    /// Triangles (as given, or the hull's), for drawing and ray casting.
    pub face: Vec<[usize; 3]>,
    /// Vertices on the convex hull (indices into `vert`), and each one's neighbours on the
    /// hull (indices into `hull`), for hill-climbing support search.
    pub hull: Vec<usize>,
    pub hull_adj: Vec<Vec<usize>>,
    /// For each of the 27 directions (−1, 0, 1)³, the hull vertex farthest along it: where
    /// a search along a nearby direction starts.
    pub extrema: [usize; 27],
    /// The hull's flat faces: vertex indices, counter-clockwise seen from outside.
    pub polygons: Vec<Vec<usize>>,
    /// Their outward unit normals.
    pub poly_normal: Vec<Vec3>,
    /// For each vertex, the polygons it is on.
    pub polymap: Vec<Vec<usize>>,
    /// Volume, and the half sizes of the box with the same inertia (MuJoCo's `boxsz`).
    pub volume: f64,
    pub box_half: Vec3,
    /// Where the mesh's frame sits in its file's frame.
    pub pos: Vec3,
    pub quat: [f64; 4],
    /// Bounding box in its own frame: min, max.
    pub aamm: [f64; 6],
}

/// How a mesh's volume and inertia are found (MuJoCo's mesh `inertia` attribute).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum MeshInertia {
    /// MuJoCo's default: every face's pyramid counts positive (fine for closed meshes).
    #[default]
    Legacy,
    /// Signed pyramids: exact for closed, consistently oriented meshes.
    Exact,
    /// From the convex hull.
    Convex,
    /// A thin shell: mass on the surface (density per area; `volume` is the area).
    Shell,
}

/// How the file's vertices are placed before compiling (MuJoCo's `refpos`, `refquat`,
/// `scale`, applied in that order) and how inertia is found.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MeshOptions {
    pub refpos: Vec3,
    pub refquat: [f64; 4],
    pub scale: Vec3,
    pub inertia: MeshInertia,
}

impl Default for MeshOptions {
    fn default() -> Self {
        MeshOptions {
            refpos: [0.0; 3],
            refquat: [1.0, 0.0, 0.0, 0.0],
            scale: [1.0; 3],
            inertia: MeshInertia::Legacy,
        }
    }
}

/// Why a mesh could not be used.
#[derive(Debug, Clone, PartialEq)]
pub struct MeshError(pub String);

impl std::fmt::Display for MeshError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.0)
    }
}

impl std::error::Error for MeshError {}

type Result<T> = std::result::Result<T, MeshError>;

fn fail<T>(msg: impl Into<String>) -> Result<T> {
    Err(MeshError(msg.into()))
}

/// Vertices (x, y, z, ...) and triangles of a mesh file: `.stl` (binary or text) or `.obj`
/// (polygons split into fans). Repeated STL vertices are merged, as MuJoCo does.
pub fn load_file(path: &Path) -> Result<(Vec<f32>, Vec<usize>)> {
    let bytes = std::fs::read(path)
        .map_err(|e| MeshError(format!("cannot read {}: {e}", path.display())))?;
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or_default()
        .to_ascii_lowercase();
    match ext.as_str() {
        "stl" => load_stl(&bytes),
        "obj" => load_obj(&String::from_utf8_lossy(&bytes)),
        other => fail(format!(
            "mesh format .{other} is not supported (use .stl or .obj)"
        )),
    }
}

fn load_stl(bytes: &[u8]) -> Result<(Vec<f32>, Vec<usize>)> {
    let mut soup: Vec<[f32; 3]> = Vec::new();
    let binary_len = |n: usize| 84 + 50 * n;
    let n = (bytes.len() >= 84)
        .then(|| u32::from_le_bytes([bytes[80], bytes[81], bytes[82], bytes[83]]) as usize);
    if let Some(n) = n.filter(|&n| bytes.len() == binary_len(n)) {
        let f = |o: usize| f32::from_le_bytes([bytes[o], bytes[o + 1], bytes[o + 2], bytes[o + 3]]);
        for t in 0..n {
            let base = 84 + 50 * t + 12;
            for k in 0..3 {
                let o = base + 12 * k;
                soup.push([f(o), f(o + 4), f(o + 8)]);
            }
        }
    } else {
        let text = String::from_utf8_lossy(bytes);
        for line in text.lines() {
            let mut w = line.split_whitespace();
            if w.next() == Some("vertex") {
                let v: Vec<f32> = w.filter_map(|x| x.parse().ok()).collect();
                if v.len() != 3 {
                    return fail("bad STL vertex line");
                }
                soup.push([v[0], v[1], v[2]]);
            }
        }
        if !soup.len().is_multiple_of(3) {
            return fail("STL vertex count is not a multiple of 3");
        }
    }
    // Merge repeated vertices (first occurrence order).
    let mut index: HashMap<[u32; 3], usize> = HashMap::new();
    let (mut vert, mut face) = (Vec::new(), Vec::with_capacity(soup.len()));
    for v in soup {
        let key = v.map(|x| (x + 0.0).to_bits());
        let i = *index.entry(key).or_insert_with(|| {
            vert.extend_from_slice(&v);
            vert.len() / 3 - 1
        });
        face.push(i);
    }
    Ok((vert, face))
}

fn load_obj(text: &str) -> Result<(Vec<f32>, Vec<usize>)> {
    let (mut vert, mut face) = (Vec::new(), Vec::new());
    for line in text.lines() {
        let mut w = line.split_whitespace();
        match w.next() {
            Some("v") => {
                let v: Vec<f32> = w.take(3).filter_map(|x| x.parse().ok()).collect();
                if v.len() != 3 {
                    return fail("bad OBJ vertex line");
                }
                vert.extend(v);
            }
            Some("f") => {
                let nv = vert.len() as i64 / 3;
                let idx: Vec<usize> = w
                    .map(|t| {
                        let i: i64 = t.split('/').next().unwrap_or("").parse().unwrap_or(0);
                        let i = if i < 0 { nv + i } else { i - 1 };
                        if i < 0 || i >= nv {
                            Err(MeshError("OBJ face refers to a missing vertex".into()))
                        } else {
                            Ok(i as usize)
                        }
                    })
                    .collect::<Result<_>>()?;
                for k in 1..idx.len().saturating_sub(1) {
                    face.extend([idx[0], idx[k], idx[k + 1]]);
                }
            }
            _ => {}
        }
    }
    Ok((vert, face))
}

impl ConvexMesh {
    /// Compile a mesh from vertices (x, y, z, ...) and optional triangles (vertex indices,
    /// in threes; without them the hull's are used), as MuJoCo's mesh compiler does.
    pub fn compile(name: &str, vert: &[f32], face: &[usize], opts: &MeshOptions) -> Result<Self> {
        let scale = opts.scale;
        if vert.len() < 12 || !vert.len().is_multiple_of(3) {
            return fail(format!("mesh '{name}': at least 4 vertices required"));
        }
        if !face.len().is_multiple_of(3) || face.iter().any(|&f| 3 * f >= vert.len()) {
            return fail(format!("mesh '{name}': bad face data"));
        }
        if vert.iter().any(|v| !v.is_finite()) {
            return fail(format!("mesh '{name}': vertices must be finite"));
        }
        let nv = vert.len() / 3;
        let mut dv: Vec<Vec3> = (0..nv)
            .map(|i| {
                [
                    vert[3 * i] as f64,
                    vert[3 * i + 1] as f64,
                    vert[3 * i + 2] as f64,
                ]
            })
            .collect();
        let hull_faces = convex_hull(&dv).ok_or_else(|| {
            MeshError(format!(
                "mesh '{name}': its vertices are colocated, collinear or coplanar (no volume)"
            ))
        })?;
        let mut faces: Vec<[usize; 3]> = if face.is_empty() {
            hull_faces.clone()
        } else {
            face.chunks(3).map(|f| [f[0], f[1], f[2]]).collect()
        };
        let mut polygons = make_polygons(&dv, &hull_faces);

        let mut hull_faces = hull_faces;
        // Mirrored (negative) scale: flip windings.
        if scale[0] * scale[1] * scale[2] <= 0.0 {
            for f in faces.iter_mut().chain(hull_faces.iter_mut()) {
                f.swap(1, 2);
            }
            for p in &mut polygons {
                p[1..].reverse();
            }
        }
        if opts.refpos != [0.0; 3] {
            for v in &mut dv {
                for k in 0..3 {
                    v[k] -= opts.refpos[k];
                }
            }
        }
        if opts.refquat != [1.0, 0.0, 0.0, 0.0] {
            let mut q = opts.refquat;
            normvec4(&mut q);
            let m = quat2mat(q);
            for v in &mut dv {
                // mat' · v (MuJoCo's mjuu_mulvecmatT).
                *v = [
                    m[0] * v[0] + m[3] * v[1] + m[6] * v[2],
                    m[1] * v[0] + m[4] * v[1] + m[7] * v[2],
                    m[2] * v[0] + m[5] * v[1] + m[8] * v[2],
                ];
            }
        }
        if scale != [1.0; 3] {
            for v in &mut dv {
                for k in 0..3 {
                    v[k] *= scale[k];
                }
            }
        }

        // Area-weighted centre of the faces, then volume and centre of mass (legacy:
        // every pyramid counts positive).
        let tri = |f: &[usize; 3]| triangle(dv[f[0]], dv[f[1]], dv[f[2]]);
        let (mut facecen, mut area) = ([0.0; 3], 0.0);
        for f in &faces {
            let (a, _, c) = tri(f);
            for k in 0..3 {
                facecen[k] += a * c[k];
            }
            area += a;
        }
        if area < MINVAL {
            return fail(format!("mesh '{name}': surface area is too small"));
        }
        facecen = facecen.map(|x| x / area);
        let legacy = opts.inertia == MeshInertia::Legacy;
        let solid = if opts.inertia == MeshInertia::Convex {
            &hull_faces
        } else {
            &faces
        };
        let shell = opts.inertia == MeshInertia::Shell;
        let (mut com, mut volume) = ([0.0; 3], 0.0);
        for f in solid {
            let (a, n, c) = tri(f);
            let vec = [c[0] - facecen[0], c[1] - facecen[1], c[2] - facecen[2]];
            let mut vol = (vec[0] * n[0] + vec[1] * n[1] + vec[2] * n[2]) * a / 3.0;
            if legacy {
                vol = vol.abs();
            }
            if shell {
                vol = a;
            }
            volume += vol;
            for k in 0..3 {
                com[k] += vol * (c[k] * 3.0 / 4.0 + facecen[k] / 4.0);
            }
        }
        if volume < MINVAL {
            let why = if volume < 0.0 {
                "negative (faces inside out)"
            } else {
                "too small"
            };
            return fail(format!("mesh '{name}': volume is {why}"));
        }
        com = com.map(|x| x / volume);

        // Inertia about the centre of mass (per unit density).
        let centered: Vec<Vec3> = dv
            .iter()
            .map(|v| [v[0] - com[0], v[1] - com[1], v[2] - com[2]])
            .collect();
        const K: [[usize; 2]; 6] = [[0, 0], [1, 1], [2, 2], [0, 1], [0, 2], [1, 2]];
        let mut p = [0.0; 6];
        let mut total = 0.0;
        for f in solid {
            let (d, e, ff) = (centered[f[0]], centered[f[1]], centered[f[2]]);
            let (a, n, c) = triangle(d, e, ff);
            let mut vol = (c[0] * n[0] + c[1] * n[1] + c[2] * n[2]) * a / 3.0;
            if legacy {
                vol = vol.abs();
            }
            if shell {
                vol = a;
            }
            total += vol;
            // Triangle (shell) or pyramid (solid) second moments.
            let cdiv = if shell { 12.0 } else { 20.0 };
            for j in 0..6 {
                let [x, y] = K[j];
                p[j] += vol / cdiv
                    * (2.0 * (d[x] * d[y] + e[x] * e[y] + ff[x] * ff[y])
                        + d[x] * e[y]
                        + d[y] * e[x]
                        + d[x] * ff[y]
                        + d[y] * ff[x]
                        + e[x] * ff[y]
                        + e[y] * ff[x]);
            }
        }
        volume = total;
        let inert = [p[1] + p[2], p[0] + p[2], p[0] + p[1], -p[3], -p[4], -p[5]];
        let full = [
            inert[0], inert[3], inert[4], inert[3], inert[1], inert[5], inert[4], inert[5],
            inert[2],
        ];
        let (eigval, quat) = eig3(&full, 1e-7);
        if eigval[2] <= 0.0 {
            return fail(format!("mesh '{name}': inertia is not positive"));
        }
        let (atol, rtol) = (1e-9, 1e-6);
        let e = eigval;
        if e[0] + e[1] < e[2] * (1.0 - rtol) - atol
            || e[0] + e[2] < e[1] * (1.0 - rtol) - atol
            || e[1] + e[2] < e[0] * (1.0 - rtol) - atol
        {
            return fail(format!("mesh '{name}': inertia violates A + B >= C"));
        }
        let box_half = [
            0.5 * (6.0 * (eigval[1] + eigval[2] - eigval[0]) / volume).sqrt(),
            0.5 * (6.0 * (eigval[0] + eigval[2] - eigval[1]) / volume).sqrt(),
            0.5 * (6.0 * (eigval[0] + eigval[1] - eigval[2]) / volume).sqrt(),
        ];

        // Into the centre-of-mass, principal-axes frame; then back to float.
        let mat = quat2mat([quat[0], -quat[1], -quat[2], -quat[3]]);
        let mut aamm = [f64::MAX, f64::MAX, f64::MAX, f64::MIN, f64::MIN, f64::MIN];
        for v in &mut dv {
            let c = [v[0] - com[0], v[1] - com[1], v[2] - com[2]];
            *v = mulvecmat(c, &mat);
            for k in 0..3 {
                aamm[k] = aamm[k].min(v[k]);
                aamm[3 + k] = aamm[3 + k].max(v[k]);
            }
        }
        let poly_normal = polygons
            .iter()
            .map(|poly| {
                let mut n = [0.0; 3];
                for j in 0..poly.len() {
                    let (v0, v1) = (dv[poly[j]], dv[poly[(j + 1) % poly.len()]]);
                    n[0] += (v0[1] - v1[1]) * (v0[2] + v1[2]);
                    n[1] += (v0[2] - v1[2]) * (v0[0] + v1[0]);
                    n[2] += (v0[0] - v1[0]) * (v0[1] + v1[1]);
                }
                let nrm = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
                if nrm < EPS {
                    [1.0, 0.0, 0.0]
                } else {
                    n.map(|x| x / nrm)
                }
            })
            .collect();
        let vert: Vec<[f32; 3]> = dv.iter().map(|v| v.map(|x| x as f32)).collect();

        // Hull vertices (ascending index), their neighbours, and the 27 seed directions.
        let mut on_hull: Vec<usize> = hull_faces.iter().flatten().copied().collect();
        on_hull.sort_unstable();
        on_hull.dedup();
        let local: HashMap<usize, usize> =
            on_hull.iter().enumerate().map(|(l, &g)| (g, l)).collect();
        let mut adj: Vec<Vec<usize>> = vec![Vec::new(); on_hull.len()];
        for f in &hull_faces {
            for k in 0..3 {
                let (a, b) = (local[&f[k]], local[&f[(k + 1) % 3]]);
                if !adj[a].contains(&b) {
                    adj[a].push(b);
                }
                if !adj[b].contains(&a) {
                    adj[b].push(a);
                }
            }
        }
        let mut extrema = [0usize; 27];
        let mut best = [f32::MIN; 27];
        for (l, &g) in on_hull.iter().enumerate() {
            let [x, y, z] = vert[g];
            let mut k = 0;
            for cx in -1..=1 {
                for cy in -1..=1 {
                    for cz in -1..=1 {
                        let d = x * cx as f32 + y * cy as f32 + z * cz as f32;
                        if d > best[k] {
                            best[k] = d;
                            extrema[k] = l;
                        }
                        k += 1;
                    }
                }
            }
        }
        let mut polymap = vec![Vec::new(); nv];
        for (i, poly) in polygons.iter().enumerate() {
            for &v in poly {
                polymap[v].push(i);
            }
        }
        Ok(ConvexMesh {
            name: name.to_string(),
            vert,
            face: faces,
            hull: on_hull,
            hull_adj: adj,
            extrema,
            polygons,
            poly_normal,
            polymap,
            volume,
            box_half,
            pos: com,
            quat,
            aamm,
        })
    }

    /// Radius of the sphere around the mesh frame's origin that holds the mesh.
    pub fn rbound(&self) -> f64 {
        let h: Vec<f64> = (0..3)
            .map(|k| self.aamm[k].abs().max(self.aamm[3 + k].abs()))
            .collect();
        (h[0] * h[0] + h[1] * h[1] + h[2] * h[2]).sqrt()
    }

    /// Inertia per unit mass about its own axes (MuJoCo: from the equivalent box).
    pub fn unit_inertia(&self) -> Vec3 {
        let b = self.box_half;
        [
            (b[1] * b[1] + b[2] * b[2]) / 3.0,
            (b[0] * b[0] + b[2] * b[2]) / 3.0,
            (b[0] * b[0] + b[1] * b[1]) / 3.0,
        ]
    }
}

/// Area, unit normal and centre of a triangle (MuJoCo's `triangle`; zero area for slivers).
fn triangle(v1: Vec3, v2: Vec3, v3: Vec3) -> (f64, Vec3, Vec3) {
    let center = [
        (v1[0] + v2[0] + v3[0]) / 3.0,
        (v1[1] + v2[1] + v3[1]) / 3.0,
        (v1[2] + v2[2] + v3[2]) / 3.0,
    ];
    let b = [v2[0] - v1[0], v2[1] - v1[1], v2[2] - v1[2]];
    let c = [v3[0] - v1[0], v3[1] - v1[1], v3[2] - v1[2]];
    let n = [
        b[1] * c[2] - b[2] * c[1],
        b[2] * c[0] - b[0] * c[2],
        b[0] * c[1] - b[1] * c[0],
    ];
    let len = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
    if len < MINVAL {
        return (0.0, [0.0; 3], center);
    }
    (0.5 * len, n.map(|x| x / len), center)
}

// ---- MuJoCo's user_util helpers (same floating-point order) ----

pub(crate) fn quat2mat(q: [f64; 4]) -> [f64; 9] {
    if q == [1.0, 0.0, 0.0, 0.0] {
        return [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
    }
    let (q00, q01, q02, q03) = (q[0] * q[0], q[0] * q[1], q[0] * q[2], q[0] * q[3]);
    let (q11, q12, q13) = (q[1] * q[1], q[1] * q[2], q[1] * q[3]);
    let (q22, q23, q33) = (q[2] * q[2], q[2] * q[3], q[3] * q[3]);
    [
        q00 + q11 - q22 - q33,
        2.0 * (q12 - q03),
        2.0 * (q13 + q02),
        2.0 * (q12 + q03),
        q00 - q11 + q22 - q33,
        2.0 * (q23 - q01),
        2.0 * (q13 - q02),
        2.0 * (q23 + q01),
        q00 - q11 - q22 + q33,
    ]
}

/// `mat · vec` (MuJoCo's `mjuu_mulvecmat`).
pub(crate) fn mulvecmat(v: Vec3, m: &[f64; 9]) -> Vec3 {
    [
        m[0] * v[0] + m[1] * v[1] + m[2] * v[2],
        m[3] * v[0] + m[4] * v[1] + m[5] * v[2],
        m[6] * v[0] + m[7] * v[1] + m[8] * v[2],
    ]
}

fn normvec4(q: &mut [f64; 4]) {
    let nrm = q.iter().map(|x| x * x).sum::<f64>();
    if nrm < EPS {
        return;
    }
    let nrm = nrm.sqrt();
    if (nrm - 1.0).abs() > EPS {
        for x in q.iter_mut() {
            *x /= nrm;
        }
    }
}

/// `qa · qb`, normalized (MuJoCo's `mjuu_mulquat`).
pub(crate) fn mulquat(qa: [f64; 4], qb: [f64; 4]) -> [f64; 4] {
    let mut t = [
        qa[0] * qb[0] - qa[1] * qb[1] - qa[2] * qb[2] - qa[3] * qb[3],
        qa[0] * qb[1] + qa[1] * qb[0] + qa[2] * qb[3] - qa[3] * qb[2],
        qa[0] * qb[2] - qa[1] * qb[3] + qa[2] * qb[0] + qa[3] * qb[1],
        qa[0] * qb[3] + qa[1] * qb[2] - qa[2] * qb[1] + qa[3] * qb[0],
    ];
    normvec4(&mut t);
    t
}

/// Move a child frame into its parent's: (pos, quat) ∘ (child_pos, child_quat)
/// (MuJoCo's `mjuu_frameaccum`).
pub fn frame_accum(
    pos: Vec3,
    quat: [f64; 4],
    child_pos: Vec3,
    child_quat: [f64; 4],
) -> (Vec3, [f64; 4]) {
    let v = mulvecmat(child_pos, &quat2mat(quat));
    (
        [pos[0] + v[0], pos[1] + v[1], pos[2] + v[2]],
        mulquat(quat, child_quat),
    )
}

fn mulmat(a: &[f64; 9], b: &[f64; 9]) -> [f64; 9] {
    let mut r = [0.0; 9];
    for i in 0..3 {
        for j in 0..3 {
            r[3 * i + j] = a[3 * i] * b[j] + a[3 * i + 1] * b[3 + j] + a[3 * i + 2] * b[6 + j];
        }
    }
    r
}

fn transpose(a: &[f64; 9]) -> [f64; 9] {
    [a[0], a[3], a[6], a[1], a[4], a[7], a[2], a[5], a[8]]
}

/// Eigenvalues (decreasing) and the rotation (quaternion) to the eigenvectors of a
/// symmetric 3×3 matrix, by Jacobi rotations (MuJoCo's `mjuu_eig3`).
fn eig3(mat: &[f64; 9], reltol: f64) -> (Vec3, [f64; 4]) {
    const TOL: f64 = 4e-15;
    const SWAP_EPS: f64 = 1e-12;
    let scale = mat.iter().fold(0.0f64, |m, x| m.max(x.abs()));
    let tol = scale * reltol.max(TOL);
    let mut quat = [1.0, 0.0, 0.0, 0.0];
    let mut eigval = [0.0; 3];
    for _ in 0..500 {
        let ev = quat2mat(quat);
        let d = mulmat(&mulmat(&transpose(&ev), mat), &ev);
        eigval = [d[0], d[4], d[8]];
        let (rk, ck, rotk) = if d[1].abs() > d[2].abs() && d[1].abs() > d[5].abs() {
            (0, 1, 2)
        } else if d[2].abs() > d[5].abs() {
            (0, 2, 1)
        } else {
            (1, 2, 0)
        };
        if d[3 * rk + ck].abs() <= tol {
            break;
        }
        let tau = (d[4 * ck] - d[4 * rk]) / (2.0 * d[3 * rk + ck]);
        let t = if tau >= 0.0 {
            1.0 / (tau + (1.0 + tau * tau).sqrt())
        } else {
            -1.0 / (-tau + (1.0 + tau * tau).sqrt())
        };
        let h = t / (1.0 + (1.0 + t * t).sqrt());
        let mut tmp = [1.0 / (1.0 + h * h).sqrt(), 0.0, 0.0, 0.0];
        tmp[rotk + 1] = (if rotk == 1 { h } else { -h }) * tmp[0];
        quat = mulquat(quat, tmp);
        normvec4(&mut quat);
    }
    let eps = scale * reltol.max(SWAP_EPS);
    for j in 0..3 {
        let j1 = j % 2;
        if eigval[j1] + eps < eigval[j1 + 1] {
            eigval.swap(j1, j1 + 1);
            let mut tmp = [0.707106781186548, 0.0, 0.0, 0.0];
            tmp[(j1 + 2) % 3 + 1] = tmp[0];
            quat = mulquat(quat, tmp);
            normvec4(&mut quat);
        }
    }
    (eigval, quat)
}

// ---- Convex hull ----

/// Triangles of the convex hull of `p` (counter-clockwise seen from outside), or `None` if
/// the points have no volume. Incremental (quickhull-style): points within a small
/// tolerance of a face are inside.
pub fn convex_hull(p: &[Vec3]) -> Option<Vec<[usize; 3]>> {
    // Rounding can make the faces a point sees inconsistent (nearly coplanar points, often
    // from single-precision mesh files): then again, treating points closer to a face
    // than a larger tolerance as on it.
    // Repeated points (common in mesh files) count once, by their first index, as in
    // MuJoCo's hull: which copy a face names decides which faces a vertex belongs to.
    let mut first: HashMap<[u64; 3], usize> = HashMap::new();
    let unique: Vec<usize> = (0..p.len())
        .filter(|&i| *first.entry(p[i].map(|x| (x + 0.0).to_bits())).or_insert(i) == i)
        .collect();
    let mut unique = unique;
    // Rebuild without points that ended up inside a face or along an edge (quickhull keeps
    // them if they were corners of an earlier, smaller hull); MuJoCo's hull (qhull) has only
    // true corners.
    for _ in 0..8 {
        let pts: Vec<Vec3> = unique.iter().map(|&i| p[i]).collect();
        let hull = [1e-12, 1e-10, 1e-8, 1e-6]
            .into_iter()
            .find_map(|tol| quickhull(&pts, tol).ok())?;
        let h = hull?;
        let flat = flat_vertices(&pts, &h);
        if flat.is_empty() {
            return Some(h.into_iter().map(|f| f.map(|k| unique[k])).collect());
        }
        let keep: HashSet<usize> = h
            .iter()
            .flatten()
            .copied()
            .filter(|k| !flat.contains(k))
            .collect();
        unique = (0..pts.len())
            .filter(|k| keep.contains(k))
            .map(|k| unique[k])
            .collect();
    }
    None
}

/// Hull vertices that are no corner: their faces' normals all lie in one or two planes
/// (all at right angles to one direction), so the vertex sits inside a face or on an edge.
fn flat_vertices(p: &[Vec3], hull: &[[usize; 3]]) -> HashSet<usize> {
    // Like qhull's roundoff merging: lengths are judged against the mesh's size.
    let size = p
        .iter()
        .flatten()
        .fold(0.0f64, |m, x| m.max(x.abs()))
        .max(1e-300);
    let eps = FLAT_REL * size;
    let mut around: HashMap<usize, Vec<(Vec3, [usize; 3])>> = HashMap::new();
    for f in hull {
        let (a, b, c) = (p[f[0]], p[f[1]], p[f[2]]);
        let e1 = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
        let e2 = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
        let n = cross3(e1, e2);
        let l = dot3(n, n).sqrt();
        if l <= 0.0 {
            continue;
        }
        for &v in f {
            around.entry(v).or_default().push((n.map(|x| x / l), *f));
        }
    }
    let mut out = HashSet::new();
    for (v, fs) in around {
        // Lies in one of two planes through `v`: those of the most different pair of
        // facets. One plane: inside a flat face; two: on a straight edge between faces.
        let off = |n: Vec3, u: usize| {
            let d = [p[u][0] - p[v][0], p[u][1] - p[v][1], p[u][2] - p[v][2]];
            dot3(n, d).abs()
        };
        let (mut n1, mut n2, mut best) = (fs[0].0, fs[0].0, -1.0);
        for i in 0..fs.len() {
            for j in i + 1..fs.len() {
                let c = cross3(fs[i].0, fs[j].0);
                let l = dot3(c, c);
                if l > best {
                    (n1, n2, best) = (fs[i].0, fs[j].0, l);
                }
            }
        }
        let on = |n: Vec3, f: &[usize; 3]| f.iter().all(|&u| off(n, u) <= eps);
        if fs.iter().all(|(_, f)| on(n1, f) || on(n2, f)) {
            out.insert(v);
        }
    }
    out
}

/// Distance, relative to the mesh's largest coordinate, within which hull corners count
/// as lying in one plane (qhull's merging of coplanar facets).
const FLAT_REL: f64 = 1e-12;

fn cross3(a: Vec3, b: Vec3) -> Vec3 {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn dot3(a: Vec3, b: Vec3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// Quickhull, with points within `tol` (relative to the extent) of a face taken as on it;
/// `Err` if rounding left the hull inconsistent.
fn quickhull(p: &[Vec3], tol: f64) -> std::result::Result<Option<Vec<[usize; 3]>>, ()> {
    let n = p.len();
    if n < 4 {
        return Ok(None);
    }
    let sub = |a: Vec3, b: Vec3| [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
    let cross = |a: Vec3, b: Vec3| {
        [
            a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0],
        ]
    };
    let dot = |a: Vec3, b: Vec3| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    let extent = p
        .iter()
        .flat_map(|v| v.iter())
        .fold(0.0f64, |m, x| m.max(x.abs()))
        .max(MINVAL);
    let eps = tol * extent;

    // Starting tetrahedron: extreme along x, farthest from it, from that line, that plane.
    let Some(i0) = (0..n).min_by(|&a, &b| p[a][0].total_cmp(&p[b][0])) else {
        return Ok(None);
    };
    let i1 = (0..n)
        .max_by(|&a, &b| {
            let (da, db) = (sub(p[a], p[i0]), sub(p[b], p[i0]));
            dot(da, da).total_cmp(&dot(db, db))
        })
        .unwrap_or(i0);
    let line = sub(p[i1], p[i0]);
    if dot(line, line).sqrt() <= eps {
        return Ok(None);
    }
    let i2 = (0..n)
        .max_by(|&a, &b| {
            let (ca, cb) = (cross(line, sub(p[a], p[i0])), cross(line, sub(p[b], p[i0])));
            dot(ca, ca).total_cmp(&dot(cb, cb))
        })
        .unwrap_or(i0);
    let nrm = cross(line, sub(p[i2], p[i0]));
    if dot(nrm, nrm).sqrt() <= eps * dot(line, line).sqrt() {
        return Ok(None);
    }
    let i3 = (0..n)
        .max_by(|&a, &b| {
            dot(nrm, sub(p[a], p[i0]))
                .abs()
                .total_cmp(&dot(nrm, sub(p[b], p[i0])).abs())
        })
        .unwrap_or(i0);
    let h3 = dot(nrm, sub(p[i3], p[i0]));
    if h3.abs() <= eps * dot(nrm, nrm).sqrt() {
        return Ok(None);
    }

    struct Face {
        v: [usize; 3],
        n: Vec3,
        d: f64,
        outside: Vec<usize>,
        alive: bool,
    }
    let make = |v: [usize; 3]| {
        let mut nn = cross(sub(p[v[1]], p[v[0]]), sub(p[v[2]], p[v[0]]));
        let l = dot(nn, nn).sqrt();
        if l > 0.0 {
            nn = nn.map(|x| x / l);
        }
        Face {
            v,
            n: nn,
            d: dot(nn, p[v[0]]),
            outside: Vec::new(),
            alive: true,
        }
    };
    let mut faces: Vec<Face> = if h3 < 0.0 {
        vec![
            make([i0, i1, i2]),
            make([i0, i3, i1]),
            make([i1, i3, i2]),
            make([i2, i3, i0]),
        ]
    } else {
        vec![
            make([i0, i2, i1]),
            make([i0, i1, i3]),
            make([i1, i2, i3]),
            make([i2, i0, i3]),
        ]
    };
    // Directed edge → the face it belongs to (each edge has one face on each side).
    let mut edge_face: HashMap<(usize, usize), usize> = HashMap::new();
    for (i, f) in faces.iter().enumerate() {
        for k in 0..3 {
            edge_face.insert((f.v[k], f.v[(k + 1) % 3]), i);
        }
    }
    let used = [i0, i1, i2, i3];
    for (i, &pt) in p.iter().enumerate() {
        if used.contains(&i) {
            continue;
        }
        if let Some(f) = faces.iter_mut().find(|f| dot(f.n, pt) - f.d > eps) {
            f.outside.push(i);
        }
    }
    let mut pending: Vec<usize> = (0..faces.len()).collect();
    while let Some(fi) = pending.pop() {
        if !faces[fi].alive || faces[fi].outside.is_empty() {
            continue;
        }
        // The farthest outside point of this face.
        let f = &faces[fi];
        let &apex = f
            .outside
            .iter()
            .max_by(|&&a, &&b| (dot(f.n, p[a]) - f.d).total_cmp(&(dot(f.n, p[b]) - f.d)))
            .unwrap();
        let ap = p[apex];
        // Faces that see the apex: spread out from this one.
        let mut visible = vec![fi];
        let mut seen: HashSet<usize> = HashSet::from([fi]);
        let mut horizon = Vec::new();
        let mut k = 0;
        while k < visible.len() {
            let v = faces[visible[k]].v;
            for e in 0..3 {
                let (a, b) = (v[e], v[(e + 1) % 3]);
                let nb = *edge_face.get(&(b, a)).ok_or(())?;
                if seen.contains(&nb) {
                    continue;
                }
                if dot(faces[nb].n, ap) - faces[nb].d > eps {
                    seen.insert(nb);
                    visible.push(nb);
                } else {
                    horizon.push((a, b));
                }
            }
            k += 1;
        }
        // A horizon edge whose neighbour turned visible later is not on the horizon.
        if horizon
            .iter()
            .any(|&(a, b)| !edge_face.contains_key(&(b, a)))
        {
            return Err(());
        }
        horizon.retain(|&(a, b)| !seen.contains(&edge_face[&(b, a)]));
        // The horizon must be one loop: each vertex starts one edge and ends one.
        let mut starts: HashMap<usize, i32> = HashMap::new();
        for &(a, b) in &horizon {
            *starts.entry(a).or_default() += 1;
            *starts.entry(b).or_default() -= 1;
        }
        let firsts: HashSet<usize> = horizon.iter().map(|e| e.0).collect();
        if firsts.len() != horizon.len() || starts.values().any(|&c| c != 0) {
            return Err(());
        }
        let mut orphans = Vec::new();
        for &i in &visible {
            let v = faces[i].v;
            for e in 0..3 {
                let key = (v[e], v[(e + 1) % 3]);
                if edge_face.get(&key) == Some(&i) {
                    edge_face.remove(&key);
                }
            }
            faces[i].alive = false;
            orphans.extend(std::mem::take(&mut faces[i].outside));
        }
        let first_new = faces.len();
        for (a, b) in horizon {
            let i = faces.len();
            faces.push(make([a, b, apex]));
            for key in [(a, b), (b, apex), (apex, a)] {
                edge_face.insert(key, i);
            }
        }
        for o in orphans {
            if o == apex {
                continue;
            }
            if let Some(f) = faces[first_new..]
                .iter_mut()
                .find(|f| dot(f.n, p[o]) - f.d > eps)
            {
                f.outside.push(o);
            }
        }
        pending.extend(first_new..faces.len());
    }
    let hull: Vec<[usize; 3]> = faces.into_iter().filter(|f| f.alive).map(|f| f.v).collect();
    // Closed: every edge has its twin.
    let edges: HashSet<(usize, usize)> = hull
        .iter()
        .flat_map(|v| (0..3).map(move |k| (v[k], v[(k + 1) % 3])))
        .collect();
    if edges.len() != 3 * hull.len() || edges.iter().any(|&(a, b)| !edges.contains(&(b, a))) {
        return Err(());
    }
    Ok(Some(hull))
}

// ---- Polygons: coplanar hull triangles merged (MuJoCo's MeshPolygon) ----

fn polygon_key(v1: Vec3, v2: Vec3, v3: Vec3, tol: f64) -> Option<(i64, i64)> {
    let d12 = [v2[0] - v1[0], v2[1] - v1[1], v2[2] - v1[2]];
    let d13 = [v3[0] - v1[0], v3[1] - v1[1], v3[2] - v1[2]];
    let mut n = [
        d12[1] * d13[2] - d12[2] * d13[1],
        d12[2] * d13[0] - d12[0] * d13[2],
        d12[0] * d13[1] - d12[1] * d13[0],
    ];
    let norm = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
    if norm < MINVAL {
        return None;
    }
    n = n.map(|x| x / norm + 0.0);
    if n[2].abs() > 1.0 - 1e-7 {
        let phi = if n[2] < 0.0 {
            (std::f64::consts::PI / tol).round()
        } else {
            0.0
        };
        return Some((0, phi as i64));
    }
    let theta = (n[1].atan2(n[0]) / tol).round();
    let phi = (n[2].acos() / tol).round();
    Some((theta as i64, phi as i64))
}

struct Polygon {
    edges: Vec<(usize, usize)>,
    islands: Vec<usize>,
    nisland: usize,
}

impl Polygon {
    fn new(a: usize, b: usize, c: usize) -> Self {
        Polygon {
            edges: vec![(a, b), (b, c), (c, a)],
            islands: vec![0, 0, 0],
            nisland: 1,
        }
    }

    fn combine(&mut self, i1: &mut usize, i2: &mut usize) {
        if *i2 < *i1 {
            std::mem::swap(i1, i2);
        }
        for k in &mut self.islands {
            if *k == *i2 {
                *k = *i1;
            } else if *k > *i2 {
                *k -= 1;
            }
        }
    }

    fn insert(&mut self, v1: usize, v2: usize, v3: usize) {
        let mut island: Option<usize> = None;
        let mut add = [true; 3];
        for (k, (a, b)) in [(v1, v2), (v2, v3), (v3, v1)].into_iter().enumerate() {
            if let Some(i) = self.edges.iter().position(|&e| e == (b, a)) {
                let mut other = self.islands[i];
                match island {
                    None => island = Some(other),
                    Some(mut mine) if mine != other => {
                        self.nisland -= 1;
                        self.combine(&mut mine, &mut other);
                        island = Some(mine);
                    }
                    _ => {}
                }
                add[k] = false;
                self.edges.remove(i);
                self.islands.remove(i);
            }
        }
        let island = island.unwrap_or_else(|| {
            self.nisland += 1;
            self.nisland - 1
        });
        for (k, e) in [(v1, v2), (v2, v3), (v3, v1)].into_iter().enumerate() {
            if add[k] {
                self.edges.push(e);
                self.islands.push(island);
            }
        }
    }

    fn paths(&self) -> Vec<Vec<usize>> {
        let mut out = Vec::new();
        for i in 0..self.nisland {
            let Some(j) = (0..self.edges.len()).find(|&j| self.islands[j] == i) else {
                continue;
            };
            let mut path = vec![self.edges[j].0, self.edges[j].1];
            let mut next = self.edges[j].1;
            for _ in 0..self.edges.len() {
                let mut finished = false;
                for k in 1..self.edges.len() {
                    if self.islands[k] == i && self.edges[k].0 == next {
                        next = self.edges[k].1;
                        if next == path[0] {
                            out.push(path.clone());
                            finished = true;
                            break;
                        }
                        path.push(next);
                        break;
                    }
                }
                if finished {
                    break;
                }
            }
        }
        out
    }
}

/// Merge hull triangles whose normals agree within 0.01 rad into polygons.
fn make_polygons(dv: &[Vec3], hull: &[[usize; 3]]) -> Vec<Vec<usize>> {
    let mut order: Vec<(i64, i64)> = Vec::new();
    let mut groups: HashMap<(i64, i64), Polygon> = HashMap::new();
    for f in hull {
        let Some(key) = polygon_key(dv[f[0]], dv[f[1]], dv[f[2]], 0.01) else {
            continue;
        };
        match groups.get_mut(&key) {
            Some(poly) => poly.insert(f[0], f[1], f[2]),
            None => {
                order.push(key);
                groups.insert(key, Polygon::new(f[0], f[1], f[2]));
            }
        }
    }
    let mut out = Vec::new();
    for key in order {
        for path in groups[&key].paths() {
            if path.len() >= 3 {
                out.push(path);
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cube() -> Vec<f32> {
        let mut v = Vec::new();
        for k in 0..8 {
            for b in 0..3 {
                v.push(if k >> b & 1 == 1 { 0.5 } else { -0.5 });
            }
        }
        v
    }

    /// A square pyramid with one base edge split at its midpoint: the midpoint (on an edge,
    /// between two planes) is flagged, the corners and apex are not.
    #[test]
    fn edge_midpoint_is_no_corner() {
        let p = [
            [-1.0, -1.0, 0.0],
            [1.0, -1.0, 0.0],
            [1.0, 1.0, 0.0],
            [-1.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 0.0], // midpoint of edge 1-2
        ];
        let faces = [
            [0, 5, 1],
            [0, 3, 5],
            [3, 2, 5],
            [4, 1, 5],
            [4, 5, 2],
            [4, 2, 3],
            [4, 3, 0],
            [4, 0, 1],
        ];
        assert_eq!(flat_vertices(&p, &faces), HashSet::from([5]));
    }

    /// Flatness is a distance relative to the mesh's size, as qhull's: a pyramid's base
    /// centre raised 1e-8 is a corner (its facets tilt by only 1e-8 rad), raised 1e-14 not.
    #[test]
    fn flatness_is_a_relative_distance() {
        for (h, flat) in [(1e-8, false), (1e-14, true)] {
            let p = [
                [-1.0, -1.0, 0.0],
                [1.0, -1.0, 0.0],
                [1.0, 1.0, 0.0],
                [-1.0, 1.0, 0.0],
                [0.0, 0.0, -1.0],
                [0.0, 0.0, h], // base centre, pushed out of the base
            ];
            let faces = [
                [5, 1, 0],
                [5, 2, 1],
                [5, 3, 2],
                [5, 0, 3],
                [4, 0, 1],
                [4, 1, 2],
                [4, 2, 3],
                [4, 3, 0],
            ];
            assert_eq!(flat_vertices(&p, &faces).contains(&5), flat, "raised {h}");
        }
    }

    /// Points along edges and inside faces are no corners, and repeated points count once
    /// (by their first copy): a cube's hull has its 8 corners and 6 square faces, as qhull's.
    #[test]
    fn hull_keeps_only_corners() {
        let mut pts = Vec::new();
        for g in [-1.0, 0.0, 1.0] {
            for h in [-1.0, 0.0, 1.0] {
                for k in [-1.0, 0.0, 1.0] {
                    if (g, h, k) != (0.0, 0.0, 0.0) {
                        pts.push([g, h, k]);
                    }
                }
            }
        }
        let n = pts.len();
        pts.extend_from_slice(&pts.clone()); // every point twice
        let hull = convex_hull(&pts).unwrap();
        let verts: HashSet<usize> = hull.iter().flatten().copied().collect();
        assert_eq!(verts.len(), 8);
        assert!(
            verts
                .iter()
                .all(|&v| v < n && pts[v].iter().all(|x| x.abs() == 1.0))
        );
        let flat: Vec<f32> = pts.iter().flatten().map(|&x| x as f32).collect();
        let m = ConvexMesh::compile("cube", &flat, &[], &MeshOptions::default()).unwrap();
        assert_eq!(m.polygons.len(), 6);
        assert!(m.polygons.iter().all(|p| p.len() == 4));
    }

    /// Grids on a rotated cube's faces, rounded to single precision as mesh files are:
    /// thousands of nearly coplanar points. The hull must come out closed and holding them.
    #[test]
    fn hull_of_nearly_coplanar_points_is_closed() {
        let q = crate::math::quat_normalize([0.9, 0.2, -0.3, 0.25]);
        let mut pts = Vec::new();
        let k = 25;
        for face in 0..6 {
            for i in 0..=k {
                for j in 0..=k {
                    let (u, v) = (i as f64 / k as f64 - 0.5, j as f64 / k as f64 - 0.5);
                    let s = if face % 2 == 0 { 0.5 } else { -0.5 };
                    let p = match face / 2 {
                        0 => [s, u, v],
                        1 => [u, s, v],
                        _ => [u, v, s],
                    };
                    let r = crate::math::quat_rotate(q, p);
                    pts.push(r.map(|x| x as f32 as f64));
                }
            }
        }
        let hull = convex_hull(&pts).expect("a hull");
        let edges: HashSet<(usize, usize)> = hull
            .iter()
            .flat_map(|v| (0..3).map(move |k| (v[k], v[(k + 1) % 3])))
            .collect();
        assert_eq!(edges.len(), 3 * hull.len());
        assert!(edges.iter().all(|&(a, b)| edges.contains(&(b, a))));
        // The unit cube's volume.
        let mut volume = 0.0;
        for f in &hull {
            let (a, b, c) = (pts[f[0]], pts[f[1]], pts[f[2]]);
            volume += crate::math::dot(a, crate::math::cross(b, c)) / 6.0;
            // Well-shaped faces hold every point behind them.
            let e1 = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
            let e2 = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
            let n = crate::math::cross(e1, e2);
            let l = crate::math::dot(n, n).sqrt();
            if l > 1e-3 {
                for p in &pts {
                    let d = [p[0] - a[0], p[1] - a[1], p[2] - a[2]];
                    assert!(crate::math::dot(n, d) / l < 1e-6);
                }
            }
        }
        assert!((volume - 1.0).abs() < 1e-6, "volume {volume}");
    }

    #[test]
    fn cube_has_six_square_faces_and_box_inertia() {
        let m = ConvexMesh::compile(
            "cube",
            &cube(),
            &[],
            &MeshOptions {
                scale: [2.0, 1.0, 1.0],
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(m.hull.len(), 8);
        assert_eq!(m.polygons.len(), 6);
        assert!(m.polygons.iter().all(|p| p.len() == 4));
        assert!((m.volume - 2.0).abs() < 1e-6, "{}", m.volume);
        // The equivalent box of a box mesh is the box itself (up to axis order).
        let mut h = m.box_half;
        h.sort_by(f64::total_cmp);
        assert!(
            (h[0] - 0.5).abs() < 1e-6 && (h[2] - 1.0).abs() < 1e-6,
            "{h:?}"
        );
        // Every polygon normal points away from the centre.
        for (poly, n) in m.polygons.iter().zip(&m.poly_normal) {
            let v = m.vert[poly[0]];
            assert!(v[0] as f64 * n[0] + v[1] as f64 * n[1] + v[2] as f64 * n[2] > 0.0);
        }
    }

    #[test]
    fn hull_ignores_inner_points() {
        let mut v = cube();
        v.extend([0.1, 0.0, 0.0, 0.0, 0.2, 0.1, 0.0, 0.0, 0.5]); // last one on a face
        let m = ConvexMesh::compile("c", &v, &[], &Default::default()).unwrap();
        assert_eq!(m.hull.len(), 8);
    }

    #[test]
    fn hull_of_many_points_is_closed_and_contains_them_all() {
        let mut seed = 12345u64;
        let mut rnd = || {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (seed >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0
        };
        let mut pts = Vec::new();
        for i in 0..2000 {
            let v = [rnd(), rnd(), rnd()];
            let n = dot3(v, v).sqrt();
            // Half on the unit sphere, half inside.
            let r = if i % 2 == 0 {
                1.0 / n
            } else {
                0.9 * rnd().abs() / n
            };
            pts.push(v.map(|x| x * r));
        }
        let hull = convex_hull(&pts).unwrap();
        let mut verts: Vec<usize> = hull.iter().flatten().copied().collect();
        verts.sort_unstable();
        verts.dedup();
        let mut edges = HashSet::new();
        for f in &hull {
            for k in 0..3 {
                assert!(edges.insert((f[k], f[(k + 1) % 3])), "edge used twice");
            }
        }
        for &(a, b) in &edges {
            assert!(edges.contains(&(b, a)), "open edge");
        }
        assert_eq!(
            verts.len() as i64 - edges.len() as i64 / 2 + hull.len() as i64,
            2
        );
        assert_eq!(verts.len(), 1000, "every sphere point is a corner");
        for f in &hull {
            let (a, b, c) = (pts[f[0]], pts[f[1]], pts[f[2]]);
            let n = cross3(sub3(b, a), sub3(c, a));
            for p in &pts {
                assert!(dot3(n, sub3(*p, a)) <= 1e-9, "point outside the hull");
            }
        }
    }

    fn dot3(a: Vec3, b: Vec3) -> f64 {
        a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
    }
    fn sub3(a: Vec3, b: Vec3) -> Vec3 {
        [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
    }
    fn cross3(a: Vec3, b: Vec3) -> Vec3 {
        [
            a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0],
        ]
    }

    #[test]
    fn stl_and_obj_files_give_the_same_mesh() {
        // A unit cube as 12 triangles, outward.
        let c = cube();
        let quads = [
            [0, 2, 3, 1],
            [4, 5, 7, 6],
            [0, 1, 5, 4],
            [2, 6, 7, 3],
            [0, 4, 6, 2],
            [1, 3, 7, 5],
        ];
        let tris: Vec<[usize; 3]> = quads
            .iter()
            .flat_map(|q| [[q[0], q[1], q[2]], [q[0], q[2], q[3]]])
            .collect();
        let v = |i: usize| [c[3 * i], c[3 * i + 1], c[3 * i + 2]];
        let dir = std::env::temp_dir().join(format!("gaitkeeper_mesh_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();

        let mut bin = vec![0u8; 80];
        bin.extend((tris.len() as u32).to_le_bytes());
        let mut ascii = String::from("solid cube\n");
        for t in &tris {
            bin.extend([0u8; 12]);
            ascii += " facet normal 0 0 0\n  outer loop\n";
            for &i in t {
                for x in v(i) {
                    bin.extend(x.to_le_bytes());
                }
                ascii += &format!("   vertex {} {} {}\n", v(i)[0], v(i)[1], v(i)[2]);
            }
            bin.extend([0u8; 2]);
            ascii += "  endloop\n endfacet\n";
        }
        ascii += "endsolid cube\n";
        let mut obj = String::new();
        for i in 0..8 {
            obj += &format!("v {} {} {}\n", v(i)[0], v(i)[1], v(i)[2]);
        }
        for q in &quads {
            // Quads, with texture/normal indices and one negative (relative) index.
            obj += &format!(
                "f {}/1/1 {}//2 {} {}\n",
                q[0] + 1,
                q[1] + 1,
                q[2] + 1,
                q[3] as i64 - 8
            );
        }
        let files = [
            ("b.stl", bin),
            ("a.stl", ascii.into_bytes()),
            ("c.obj", obj.into_bytes()),
        ];
        let mut meshes = Vec::new();
        for (name, bytes) in files {
            let path = dir.join(name);
            std::fs::write(&path, bytes).unwrap();
            let (vert, face) = load_file(&path).unwrap();
            assert_eq!(vert.len(), 24, "{name}: repeated corners merged");
            assert_eq!(face.len(), 36, "{name}");
            meshes.push(ConvexMesh::compile(name, &vert, &face, &Default::default()).unwrap());
        }
        std::fs::remove_dir_all(&dir).ok();
        for m in &meshes {
            assert!((m.volume - 1.0).abs() < 1e-12, "{}", m.volume);
            assert_eq!(m.polygons.len(), 6);
            assert_eq!(m.aamm, meshes[0].aamm);
        }
    }

    #[test]
    fn exact_inertia_matches_a_box_and_inside_out_faces_are_refused() {
        let c = cube();
        let quads = [
            [0, 2, 3, 1],
            [4, 5, 7, 6],
            [0, 1, 5, 4],
            [2, 6, 7, 3],
            [0, 4, 6, 2],
            [1, 3, 7, 5],
        ];
        let mut face: Vec<usize> = quads
            .iter()
            .flat_map(|q| [q[0], q[1], q[2], q[0], q[2], q[3]])
            .collect();
        let exact = MeshOptions {
            inertia: MeshInertia::Exact,
            scale: [1.0, 2.0, 3.0],
            ..Default::default()
        };
        let m = ConvexMesh::compile("box", &c, &face, &exact).unwrap();
        assert!((m.volume - 6.0).abs() < 1e-12);
        let mut h = m.box_half;
        h.sort_by(f64::total_cmp);
        for (a, b) in h.iter().zip([0.5, 1.0, 1.5]) {
            assert!((a - b).abs() < 1e-9, "{h:?}");
        }
        for f in face.chunks_mut(3) {
            f.swap(1, 2);
        }
        assert!(ConvexMesh::compile("inside out", &c, &face, &exact).is_err());
    }

    #[test]
    fn flat_points_have_no_hull() {
        let v = [
            0.0f32, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0,
        ];
        assert!(ConvexMesh::compile("flat", &v, &[], &Default::default()).is_err());
    }
}
