//! Triangle meshes for drawing: unit primitives (scaled per instance), capsules, convex
//! meshes, heightfields, and mesh files (STL, OBJ, and COLLADA `.dae`, common in URDFs).

use super::render::{MeshData, Vertex};
use std::collections::HashMap;
use std::path::Path;

const TAU: f32 = std::f32::consts::TAU;
const PI: f32 = std::f32::consts::PI;

fn v(pos: [f32; 3], nrm: [f32; 3], col: [f32; 4]) -> Vertex {
    Vertex { pos, nrm, col }
}

const WHITE: [f32; 4] = [1.0; 4];

/// Unit sphere (radius 1).
pub fn sphere() -> MeshData {
    rings(1.0, 0.0, 32, 24)
}

/// Capsule along z: radius `r`, `hl` half the length of the straight part.
pub fn capsule(r: f32, hl: f32) -> MeshData {
    rings(r, hl, 32, 24)
}

/// A sphere of radius `r` whose upper half is lifted by `hl` and lower half lowered by it.
fn rings(r: f32, hl: f32, nlon: u32, nlat: u32) -> MeshData {
    let mut m = MeshData::default();
    // Rings from the south pole up; the equator twice (bottom and top of the straight part).
    let mut lats: Vec<(f32, f32)> = Vec::new(); // (angle from -pi/2, z offset)
    for i in 0..=nlat / 2 {
        lats.push((-PI / 2.0 + PI * i as f32 / nlat as f32, -hl));
    }
    for i in nlat / 2..=nlat {
        lats.push((-PI / 2.0 + PI * i as f32 / nlat as f32, hl));
    }
    for &(lat, off) in &lats {
        for j in 0..=nlon {
            let lon = TAU * j as f32 / nlon as f32;
            let n = [lat.cos() * lon.cos(), lat.cos() * lon.sin(), lat.sin()];
            m.verts
                .push(v([r * n[0], r * n[1], r * n[2] + off], n, WHITE));
        }
    }
    let w = nlon + 1;
    for i in 0..lats.len() as u32 - 1 {
        for j in 0..nlon {
            let a = i * w + j;
            m.idx.extend([a, a + 1, a + w + 1, a, a + w + 1, a + w]);
        }
    }
    m
}

/// Unit box (half sizes 1).
pub fn cube() -> MeshData {
    let mut m = MeshData::default();
    for axis in 0..3 {
        for s in [-1.0f32, 1.0] {
            let mut n = [0.0; 3];
            n[axis] = s;
            let (u, w) = ((axis + 1) % 3, (axis + 2) % 3);
            let base = m.verts.len() as u32;
            for (a, b) in [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)] {
                let mut p = [0.0; 3];
                p[axis] = s;
                p[u] = a;
                p[w] = b;
                m.verts.push(v(p, n, WHITE));
            }
            let quad = if s > 0.0 {
                [0, 1, 2, 0, 2, 3]
            } else {
                [0, 2, 1, 0, 3, 2]
            };
            m.idx.extend(quad.map(|k| base + k));
        }
    }
    m
}

/// Unit cylinder along z: radius 1, from z = -1 to 1.
pub fn cylinder() -> MeshData {
    let n = 40u32;
    let mut m = MeshData::default();
    for j in 0..=n {
        let a = TAU * j as f32 / n as f32;
        let (c, s) = (a.cos(), a.sin());
        m.verts.push(v([c, s, -1.0], [c, s, 0.0], WHITE));
        m.verts.push(v([c, s, 1.0], [c, s, 0.0], WHITE));
    }
    for j in 0..n {
        let k = 2 * j;
        m.idx.extend([k, k + 2, k + 3, k, k + 3, k + 1]);
    }
    for z in [-1.0f32, 1.0] {
        let centre = m.verts.len() as u32;
        m.verts.push(v([0.0, 0.0, z], [0.0, 0.0, z], WHITE));
        for j in 0..=n {
            let a = TAU * j as f32 / n as f32;
            m.verts.push(v([a.cos(), a.sin(), z], [0.0, 0.0, z], WHITE));
        }
        for j in 0..n {
            let (a, b) = (centre + 1 + j, centre + 2 + j);
            if z > 0.0 {
                m.idx.extend([centre, a, b]);
            } else {
                m.idx.extend([centre, b, a]);
            }
        }
    }
    m
}

/// Triangles with normals smoothed across edges flatter than ~35° (sharp edges stay sharp),
/// one vertex per corner. `colors` per triangle, or white.
pub fn crease(pos: &[[f32; 3]], tris: &[[u32; 3]], colors: Option<&[[f32; 4]]>) -> MeshData {
    let sub = |a: [f32; 3], b: [f32; 3]| [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
    let cross = |a: [f32; 3], b: [f32; 3]| {
        [
            a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0],
        ]
    };
    let dot = |a: [f32; 3], b: [f32; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    let unit = |a: [f32; 3]| {
        let l = dot(a, a).sqrt().max(1e-20);
        [a[0] / l, a[1] / l, a[2] / l]
    };
    // Area-weighted and unit face normals; faces around each vertex.
    let area: Vec<[f32; 3]> = tris
        .iter()
        .map(|t| {
            let [a, b, c] = t.map(|i| pos[i as usize]);
            cross(sub(b, a), sub(c, a))
        })
        .collect();
    let fnrm: Vec<[f32; 3]> = area.iter().map(|&a| unit(a)).collect();
    let mut around: Vec<Vec<u32>> = vec![Vec::new(); pos.len()];
    for (f, t) in tris.iter().enumerate() {
        for &i in t {
            around[i as usize].push(f as u32);
        }
    }
    let cos_max = 35f32.to_radians().cos();
    let mut m = MeshData::default();
    for (f, t) in tris.iter().enumerate() {
        let col = colors.map_or(WHITE, |c| c[f]);
        for &i in t {
            let mut n = [0.0f32; 3];
            for &g in &around[i as usize] {
                if dot(fnrm[g as usize], fnrm[f]) > cos_max {
                    let a = area[g as usize];
                    n = [n[0] + a[0], n[1] + a[1], n[2] + a[2]];
                }
            }
            m.idx.push(m.verts.len() as u32);
            m.verts.push(v(pos[i as usize], unit(n), col));
        }
    }
    m
}

/// A convex mesh with flat faces.
pub fn convex(c: &crate::collision::mesh::ConvexMesh) -> MeshData {
    let tris: Vec<[u32; 3]> = c.face.iter().map(|f| f.map(|i| i as u32)).collect();
    crease(&c.vert, &tris, None)
}

/// A height grid: `z(ix, iy)` at `(x0 + ix·dx, y0 + iy·dy)`, coloured from green (low) to
/// brown (high).
pub fn grid(
    nx: usize,
    ny: usize,
    origin: [f32; 2],
    d: [f32; 2],
    z: impl Fn(usize, usize) -> f32,
) -> MeshData {
    let (mut lo, mut hi) = (f32::MAX, f32::MIN);
    for j in 0..ny {
        for i in 0..nx {
            lo = lo.min(z(i, j));
            hi = hi.max(z(i, j));
        }
    }
    let span = (hi - lo).max(1e-6);
    let mut m = MeshData::default();
    for j in 0..ny {
        for i in 0..nx {
            let h = |i: usize, j: usize| z(i.min(nx - 1), j.min(ny - 1));
            let gx = (h(i + 1, j) - h(i.saturating_sub(1), j)) / (2.0 * d[0]);
            let gy = (h(i, j + 1) - h(i, j.saturating_sub(1))) / (2.0 * d[1]);
            let l = (1.0 + gx * gx + gy * gy).sqrt();
            let t = (z(i, j) - lo) / span;
            let mix = |a: f32, b: f32| a + (b - a) * t;
            m.verts.push(v(
                [
                    origin[0] + d[0] * i as f32,
                    origin[1] + d[1] * j as f32,
                    z(i, j),
                ],
                [-gx / l, -gy / l, 1.0 / l],
                [mix(0.42, 0.62), mix(0.55, 0.47), mix(0.35, 0.32), 1.0],
            ));
        }
    }
    for j in 0..ny as u32 - 1 {
        for i in 0..nx as u32 - 1 {
            let k = j * nx as u32 + i;
            let n = nx as u32;
            m.idx.extend([k, k + 1, k + n + 1, k, k + n + 1, k + n]);
        }
    }
    m
}

/// A MuJoCo heightfield, centred on its geom.
pub fn hfield(h: &crate::collision::hfield::HField) -> MeshData {
    let (nr, nc) = (h.nrow, h.ncol);
    let dx = (2.0 * h.size[0] / (nc - 1) as f64) as f32;
    let dy = (2.0 * h.size[1] / (nr - 1) as f64) as f32;
    let top = h.size[2] as f32;
    grid(
        nc,
        nr,
        [-h.size[0] as f32, -h.size[1] as f32],
        [dx, dy],
        |c, r| h.data[r * nc + c] * top,
    )
}

/// A mesh file. COLLADA files carry their own colours (returns true); STL and OBJ don't.
pub fn load(path: &str) -> Result<(MeshData, bool), String> {
    let p = Path::new(path);
    let ext = p
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or_default()
        .to_ascii_lowercase();
    if ext == "dae" {
        let text = std::fs::read_to_string(p).map_err(|e| format!("cannot read {path}: {e}"))?;
        let (pos, tris, cols) = collada(&text).map_err(|e| format!("{path}: {e}"))?;
        return Ok((crease(&pos, &tris, Some(&cols)), true));
    }
    let (vert, face) = crate::collision::mesh::load_file(p).map_err(|e| e.to_string())?;
    let pos: Vec<[f32; 3]> = vert.as_chunks::<3>().0.to_vec();
    let tris: Vec<[u32; 3]> = face
        .as_chunks::<3>()
        .0
        .iter()
        .map(|c| c.map(|i| i as u32))
        .collect();
    Ok((crease(&pos, &tris, None), false))
}

type Mat = [[f32; 4]; 4]; // row-major

const IDENTITY: Mat = [
    [1.0, 0.0, 0.0, 0.0],
    [0.0, 1.0, 0.0, 0.0],
    [0.0, 0.0, 1.0, 0.0],
    [0.0, 0.0, 0.0, 1.0],
];

fn mat_mul(a: &Mat, b: &Mat) -> Mat {
    let mut r = [[0.0; 4]; 4];
    for i in 0..4 {
        for j in 0..4 {
            r[i][j] = (0..4).map(|k| a[i][k] * b[k][j]).sum();
        }
    }
    r
}

fn floats(s: &str) -> Vec<f32> {
    s.split_whitespace()
        .filter_map(|x| x.parse().ok())
        .collect()
}

/// The triangles of a COLLADA file (all its geometry, placed by its scene), with one
/// colour per triangle from the materials' diffuse colours. Textures are not read.
#[allow(clippy::type_complexity)]
fn collada(text: &str) -> Result<(Vec<[f32; 3]>, Vec<[u32; 3]>, Vec<[f32; 4]>), String> {
    let doc = roxmltree::Document::parse(text).map_err(|e| e.to_string())?;
    let tag = |n: &roxmltree::Node, name: &str| n.is_element() && n.tag_name().name() == name;
    let id_of = |s: &str| s.trim_start_matches('#').to_string();
    let root = doc.root_element();

    let unit = root
        .descendants()
        .find(|n| tag(n, "unit"))
        .and_then(|n| n.attribute("meter"))
        .and_then(|m| m.parse::<f32>().ok())
        .unwrap_or(1.0);
    let y_up = root
        .descendants()
        .find(|n| tag(n, "up_axis"))
        .and_then(|n| n.text())
        .is_some_and(|t| t.trim() == "Y_UP");

    // Effects' diffuse colours, and materials pointing at effects.
    let mut effect_color: HashMap<String, [f32; 4]> = HashMap::new();
    for e in root.descendants().filter(|n| tag(n, "effect")) {
        let c = e
            .descendants()
            .find(|n| tag(n, "diffuse"))
            .and_then(|d| d.children().find(|n| tag(n, "color")))
            .and_then(|c| c.text())
            .map(floats);
        if let (Some(id), Some(c)) = (e.attribute("id"), c)
            && c.len() >= 3
        {
            effect_color.insert(id.into(), [c[0], c[1], c[2], *c.get(3).unwrap_or(&1.0)]);
        }
    }
    let mut material_color: HashMap<String, [f32; 4]> = HashMap::new();
    for m in root.descendants().filter(|n| tag(n, "material")) {
        let eff = m
            .children()
            .find(|n| tag(n, "instance_effect"))
            .and_then(|n| n.attribute("url"))
            .map(id_of);
        if let (Some(id), Some(c)) = (m.attribute("id"), eff.and_then(|e| effect_color.get(&e))) {
            material_color.insert(id.into(), *c);
        }
    }

    // Each geometry: positions and triangles by material symbol.
    struct Geo {
        pos: Vec<[f32; 3]>,
        groups: Vec<(Option<String>, Vec<[u32; 3]>)>,
    }
    let mut geos: HashMap<String, Geo> = HashMap::new();
    for g in root.descendants().filter(|n| tag(n, "geometry")) {
        let Some(mesh) = g.children().find(|n| tag(n, "mesh")) else {
            continue;
        };
        let mut sources: HashMap<String, Vec<f32>> = HashMap::new();
        for s in mesh.children().filter(|n| tag(n, "source")) {
            if let (Some(id), Some(arr)) = (
                s.attribute("id"),
                s.children().find(|n| tag(n, "float_array")),
            ) {
                sources.insert(id.into(), floats(arr.text().unwrap_or("")));
            }
        }
        let mut vertices: HashMap<String, String> = HashMap::new();
        for vtx in mesh.children().filter(|n| tag(n, "vertices")) {
            let pos = vtx
                .children()
                .find(|n| tag(n, "input") && n.attribute("semantic") == Some("POSITION"))
                .and_then(|n| n.attribute("source"))
                .map(id_of);
            if let (Some(id), Some(p)) = (vtx.attribute("id"), pos) {
                vertices.insert(id.into(), p);
            }
        }
        let mut geo = Geo {
            pos: Vec::new(),
            groups: Vec::new(),
        };
        let mut offsets: HashMap<String, u32> = HashMap::new(); // position source -> first vertex
        for prim in mesh.children().filter(|n| {
            n.is_element() && matches!(n.tag_name().name(), "triangles" | "polylist" | "polygons")
        }) {
            let inputs: Vec<_> = prim.children().filter(|n| tag(n, "input")).collect();
            let stride = inputs
                .iter()
                .filter_map(|n| n.attribute("offset")?.parse::<usize>().ok())
                .max()
                .unwrap_or(0)
                + 1;
            let Some(vin) = inputs
                .iter()
                .find(|n| n.attribute("semantic") == Some("VERTEX"))
            else {
                continue;
            };
            let voff: usize = vin
                .attribute("offset")
                .and_then(|o| o.parse().ok())
                .unwrap_or(0);
            let src = id_of(vin.attribute("source").unwrap_or(""));
            let src = vertices.get(&src).cloned().unwrap_or(src);
            let Some(p) = sources.get(&src) else {
                continue;
            };
            let base = *offsets.entry(src.clone()).or_insert_with(|| {
                let b = geo.pos.len() as u32;
                geo.pos.extend_from_slice(p.as_chunks::<3>().0);
                b
            });
            // Polygons: their corner counts, then one index list (or one <p> each).
            let mut polys: Vec<Vec<u32>> = Vec::new();
            let corners = |idx: &[f32]| -> Vec<u32> {
                idx.chunks(stride)
                    .filter_map(|c| c.get(voff).map(|&i| base + i as u32))
                    .collect()
            };
            match prim.tag_name().name() {
                "triangles" => {
                    for p in prim.children().filter(|n| tag(n, "p")) {
                        polys.extend(
                            corners(&floats(p.text().unwrap_or("")))
                                .as_chunks::<3>()
                                .0
                                .iter()
                                .map(|c| c.to_vec()),
                        );
                    }
                }
                "polylist" => {
                    let counts = prim
                        .children()
                        .find(|n| tag(n, "vcount"))
                        .map(|n| floats(n.text().unwrap_or("")))
                        .unwrap_or_default();
                    let all = prim
                        .children()
                        .find(|n| tag(n, "p"))
                        .map(|n| corners(&floats(n.text().unwrap_or(""))))
                        .unwrap_or_default();
                    let mut at = 0;
                    for c in counts {
                        let c = c as usize;
                        if at + c > all.len() {
                            break;
                        }
                        polys.push(all[at..at + c].to_vec());
                        at += c;
                    }
                }
                _ => {
                    for p in prim.children().filter(|n| tag(n, "p")) {
                        polys.push(corners(&floats(p.text().unwrap_or(""))));
                    }
                }
            }
            let mut tris = Vec::new();
            for poly in polys {
                for k in 1..poly.len().saturating_sub(1) {
                    tris.push([poly[0], poly[k], poly[k + 1]]);
                }
            }
            geo.groups
                .push((prim.attribute("material").map(String::from), tris));
        }
        if let Some(id) = g.attribute("id") {
            geos.insert(id.into(), geo);
        }
    }

    // Place the geometry as the scene's nodes say.
    let mut out = (Vec::new(), Vec::new(), Vec::new());
    let mut emit = |geo: &Geo, m: &Mat, bind: &HashMap<String, String>| {
        let base = out.0.len() as u32;
        for p in &geo.pos {
            let q = [p[0], p[1], p[2], 1.0];
            let mut r = [0.0f32; 3];
            for (i, ri) in r.iter_mut().enumerate() {
                *ri = (0..4).map(|k| m[i][k] * q[k]).sum::<f32>() * unit;
            }
            if y_up {
                r = [r[0], -r[2], r[1]];
            }
            out.0.push(r);
        }
        for (symbol, tris) in &geo.groups {
            let color = symbol
                .as_ref()
                .and_then(|s| material_color.get(bind.get(s).unwrap_or(s)))
                .copied()
                .unwrap_or([0.7, 0.7, 0.7, 1.0]);
            for t in tris {
                out.1.push(t.map(|i| base + i));
                out.2.push(color);
            }
        }
    };
    fn local(n: &roxmltree::Node) -> Mat {
        let mut m = IDENTITY;
        for t in n.children().filter(|c| c.is_element()) {
            let f = floats(t.text().unwrap_or(""));
            let step: Mat = match (t.tag_name().name(), f.len()) {
                ("matrix", 16) => std::array::from_fn(|i| std::array::from_fn(|j| f[4 * i + j])),
                ("translate", 3) => {
                    let mut s = IDENTITY;
                    (s[0][3], s[1][3], s[2][3]) = (f[0], f[1], f[2]);
                    s
                }
                ("scale", 3) => {
                    let mut s = IDENTITY;
                    (s[0][0], s[1][1], s[2][2]) = (f[0], f[1], f[2]);
                    s
                }
                ("rotate", 4) => {
                    let l = (f[0] * f[0] + f[1] * f[1] + f[2] * f[2]).sqrt().max(1e-12);
                    let (x, y, z) = (f[0] / l, f[1] / l, f[2] / l);
                    let (s, c) = f[3].to_radians().sin_cos();
                    let t = 1.0 - c;
                    [
                        [t * x * x + c, t * x * y - s * z, t * x * z + s * y, 0.0],
                        [t * x * y + s * z, t * y * y + c, t * y * z - s * x, 0.0],
                        [t * x * z - s * y, t * y * z + s * x, t * z * z + c, 0.0],
                        [0.0, 0.0, 0.0, 1.0],
                    ]
                }
                _ => continue,
            };
            m = mat_mul(&m, &step);
        }
        m
    }
    let scene = root.descendants().find(|n| tag(n, "visual_scene"));
    match scene {
        Some(scene) => {
            let mut stack: Vec<(roxmltree::Node, Mat)> = scene
                .children()
                .filter(|n| tag(n, "node"))
                .map(|n| (n, IDENTITY))
                .collect();
            while let Some((n, parent)) = stack.pop() {
                let m = mat_mul(&parent, &local(&n));
                for c in n.children().filter(|c| c.is_element()) {
                    match c.tag_name().name() {
                        "node" => stack.push((c, m)),
                        "instance_geometry" => {
                            let Some(geo) =
                                c.attribute("url").map(id_of).and_then(|u| geos.get(&u))
                            else {
                                continue;
                            };
                            let bind: HashMap<String, String> = c
                                .descendants()
                                .filter(|n| tag(n, "instance_material"))
                                .filter_map(|n| {
                                    Some((
                                        n.attribute("symbol")?.into(),
                                        id_of(n.attribute("target")?),
                                    ))
                                })
                                .collect();
                            emit(geo, &m, &bind);
                        }
                        _ => {}
                    }
                }
            }
        }
        None => {
            for geo in geos.values() {
                emit(geo, &IDENTITY, &HashMap::new());
            }
        }
    }
    if out.1.is_empty() {
        return Err("no triangles".into());
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn collada_triangle_with_material_and_node_matrix() {
        let dae = r##"<COLLADA><asset><unit meter="0.5"/><up_axis>Z_UP</up_axis></asset>
        <library_effects><effect id="red-fx"><profile_COMMON><technique><lambert>
          <diffuse><color>1 0 0 1</color></diffuse></lambert></technique></profile_COMMON></effect></library_effects>
        <library_materials><material id="red"><instance_effect url="#red-fx"/></material></library_materials>
        <library_geometries><geometry id="g"><mesh>
          <source id="p"><float_array count="12">0 0 0 1 0 0 1 1 0 0 1 0</float_array></source>
          <vertices id="v"><input semantic="POSITION" source="#p"/></vertices>
          <polylist material="sym" count="1"><input semantic="VERTEX" source="#v" offset="0"/>
            <input semantic="NORMAL" source="#n" offset="1"/><vcount>4</vcount><p>0 0 1 0 2 0 3 0</p></polylist>
        </mesh></geometry></library_geometries>
        <library_visual_scenes><visual_scene><node><matrix>1 0 0 2 0 1 0 0 0 0 1 0 0 0 0 1</matrix>
          <instance_geometry url="#g"><bind_material><technique_common>
            <instance_material symbol="sym" target="#red"/></technique_common></bind_material></instance_geometry>
        </node></visual_scene></library_visual_scenes></COLLADA>"##;
        let (pos, tris, cols) = collada(dae).unwrap();
        assert_eq!(tris.len(), 2); // a quad, split in two
        assert_eq!(cols[0], [1.0, 0.0, 0.0, 1.0]);
        // Moved 2 along x by the node, then halved by the unit.
        assert_eq!(pos[0], [1.0, 0.0, 0.0]);
        assert_eq!(pos[2], [1.5, 0.5, 0.0]);
    }

    #[test]
    fn primitives_have_matching_normals() {
        for m in [sphere(), cube(), cylinder(), capsule(0.5, 1.0)] {
            assert!(m.idx.iter().all(|&i| (i as usize) < m.verts.len()));
            for vt in &m.verts {
                let l = vt.nrm.iter().map(|x| x * x).sum::<f32>();
                assert!((l - 1.0).abs() < 1e-4);
            }
        }
    }
}
