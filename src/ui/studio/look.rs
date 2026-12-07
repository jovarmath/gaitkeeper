//! What the 3D view draws for a model: each body's visuals (or, without any, its collision
//! shapes), the terrain, and optionally the collision shapes over everything; the orbit
//! camera; and which body is under the mouse.

use super::render::{Draw, Instance, MeshData, Renderer, View};
use super::shapes;
use crate::math::{add, quat_mul, quat_rotate};
use crate::physics::model::{GeomShape, VisualShape};
use crate::{Data, Model, WORLD};
use eframe::wgpu;
use std::collections::HashMap;
use std::sync::Arc;

/// Which of the drawn parts to show.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Layer {
    /// How the model looks (visuals, or the shapes of bodies that have none).
    Look,
    /// Collision shapes, drawn see-through over the look when asked for.
    Collision,
}

/// One drawn shape, fixed to a body.
#[derive(Clone, Copy, Debug)]
pub struct Part {
    pub body: usize,
    pub pos: [f64; 3],
    pub quat: [f64; 4],
    pub scale: [f32; 3],
    pub mesh: usize,
    pub color: [f32; 4],
    pub layer: Layer,
}

/// Uploaded meshes, kept for the whole session so a rebuilt model (something added or
/// removed) reuses them.
#[derive(Default)]
pub struct Meshes {
    unit: Option<[usize; 3]>, // sphere, cube, cylinder
    files: HashMap<String, Option<(usize, bool)>>,
    capsules: HashMap<(u64, u64), usize>,
    /// Keyed by the shared mesh's address; the `Arc` is kept so the address stays its own.
    convex: Vec<(Arc<crate::collision::mesh::ConvexMesh>, usize)>,
    hfields: Vec<(Arc<crate::collision::hfield::HField>, usize)>,
    grids: HashMap<(usize, usize, u64, u64), usize>,
    pub warnings: Vec<String>,
}

impl Meshes {
    fn unit(&mut self, r: &mut Renderer, dev: &wgpu::Device) -> [usize; 3] {
        *self.unit.get_or_insert_with(|| {
            [
                r.add_mesh(dev, &shapes::sphere()),
                r.add_mesh(dev, &shapes::cube()),
                r.add_mesh(dev, &shapes::cylinder()),
            ]
        })
    }

    /// The unit sphere (radius 1).
    pub fn sphere(&mut self, r: &mut Renderer, dev: &wgpu::Device) -> usize {
        self.unit(r, dev)[0]
    }

    /// The unit cylinder (radius 1, z from −1 to 1).
    pub fn cylinder(&mut self, r: &mut Renderer, dev: &wgpu::Device) -> usize {
        self.unit(r, dev)[2]
    }

    fn capsule(&mut self, r: &mut Renderer, dev: &wgpu::Device, radius: f64, hl: f64) -> usize {
        *self
            .capsules
            .entry((radius.to_bits(), hl.to_bits()))
            .or_insert_with(|| r.add_mesh(dev, &shapes::capsule(radius as f32, hl as f32)))
    }

    /// A mesh file and whether it carries its own colours; `None` if it can't be read.
    fn file(&mut self, r: &mut Renderer, dev: &wgpu::Device, path: &str) -> Option<(usize, bool)> {
        if let Some(m) = self.files.get(path) {
            return *m;
        }
        let m = match shapes::load(path) {
            Ok((mesh, own)) => Some((r.add_mesh(dev, &mesh), own)),
            Err(e) => {
                self.warnings.push(e);
                None
            }
        };
        self.files.insert(path.to_string(), m);
        m
    }

    fn convex(
        &mut self,
        r: &mut Renderer,
        dev: &wgpu::Device,
        m: &Arc<crate::collision::mesh::ConvexMesh>,
    ) -> usize {
        if let Some((_, id)) = self.convex.iter().find(|(c, _)| Arc::ptr_eq(c, m)) {
            return *id;
        }
        let id = r.add_mesh(dev, &shapes::convex(m));
        self.convex.push((m.clone(), id));
        id
    }

    fn hfield(
        &mut self,
        r: &mut Renderer,
        dev: &wgpu::Device,
        h: &Arc<crate::collision::hfield::HField>,
    ) -> usize {
        if let Some((_, id)) = self.hfields.iter().find(|(c, _)| Arc::ptr_eq(c, h)) {
            return *id;
        }
        let id = r.add_mesh(dev, &shapes::hfield(h));
        self.hfields.push((h.clone(), id));
        id
    }

    fn grid(
        &mut self,
        r: &mut Renderer,
        dev: &wgpu::Device,
        nx: usize,
        ny: usize,
        cell: f64,
        heights: &[f64],
    ) -> usize {
        let sum: f64 = heights.iter().sum();
        let key = (nx, ny, cell.to_bits(), sum.to_bits());
        if let Some(id) = self.grids.get(&key) {
            return *id;
        }
        let c = cell as f32;
        let mesh: MeshData = shapes::grid(nx, ny, [0.0, 0.0], [c, c], |i, j| {
            heights[j * nx + i] as f32
        });
        let id = r.add_mesh(dev, &mesh);
        self.grids.insert(key, id);
        id
    }
}

const COLLISION: [f32; 4] = [0.95, 0.45, 0.2, 0.45];
const SPHERE: [f32; 4] = [0.25, 0.25, 0.28, 1.0];

/// Every part to draw for `model`, uploading the meshes it needs.
pub fn parts(
    model: &Model,
    meshes: &mut Meshes,
    r: &mut Renderer,
    dev: &wgpu::Device,
) -> Vec<Part> {
    let [sphere, cube, cylinder] = meshes.unit(r, dev);
    let mut out = Vec::new();
    let nb = model.nbody();
    let (v, gm, sp) = (&model.visuals, &model.geoms, &model.spheres);
    let mut has_visual = vec![false; nb];
    for &b in &v.body {
        has_visual[b] = true;
    }
    let part = |body, pos, quat, scale, mesh, color, layer| Part {
        body,
        pos,
        quat,
        scale,
        mesh,
        color,
        layer,
    };

    // ---- Visuals ----
    for k in 0..v.body.len() {
        let (b, pos, quat, rgba) = (v.body[k], v.pos[k], v.quat[k], v.rgba[k]);
        let (mesh, scale, color) = match &v.shape[k] {
            VisualShape::Box { half } => (cube, half.map(|x| x as f32), rgba),
            VisualShape::Sphere { radius } => (sphere, [*radius as f32; 3], rgba),
            VisualShape::Cylinder { radius, length } => {
                let r = *radius as f32;
                (cylinder, [r, r, 0.5 * *length as f32], rgba)
            }
            VisualShape::Capsule { radius, length } => (
                meshes.capsule(r, dev, *radius, 0.5 * length),
                [1.0; 3],
                rgba,
            ),
            VisualShape::Mesh { path, scale } => match meshes.file(r, dev, path) {
                // A file with its own colours keeps them (only the opacity is the model's).
                Some((id, true)) => (id, scale.map(|x| x as f32), [1.0, 1.0, 1.0, rgba[3]]),
                Some((id, false)) => (id, scale.map(|x| x as f32), rgba),
                None => continue,
            },
        };
        out.push(part(b, pos, quat, scale, mesh, color, Layer::Look));
    }

    // ---- Geoms: terrain, bodies without visuals, and the collision layer ----
    for g in 0..gm.body.len() {
        let b = gm.body[g];
        let (pos, quat) = (gm.pos[g], gm.quat[g]);
        let shape = match &gm.shape[g] {
            GeomShape::Box { half } => Some((cube, half.map(|x| x as f32))),
            GeomShape::Plane { half } => {
                // A thin slab just behind the surface (20 m across if no size is given).
                let h = half.map(|x| if x > 0.0 { x as f32 } else { 10.0 });
                let t = 0.002;
                let n = crate::math::quat_rotate(quat, [0.0, 0.0, -t]);
                out.push(part(
                    b,
                    std::array::from_fn(|k| pos[k] + n[k]),
                    quat,
                    [h[0], h[1], t as f32],
                    cube,
                    [0.55, 0.6, 0.65, 1.0],
                    Layer::Look,
                ));
                continue;
            }
            GeomShape::Sphere { radius } => Some((sphere, [*radius as f32; 3])),
            GeomShape::Ellipsoid { radii } => Some((sphere, radii.map(|x| x as f32))),
            GeomShape::Cylinder {
                radius,
                half_length,
            } => {
                let r = *radius as f32;
                Some((cylinder, [r, r, *half_length as f32]))
            }
            GeomShape::Capsule {
                radius,
                half_length,
            } => Some((meshes.capsule(r, dev, *radius, *half_length), [1.0; 3])),
            GeomShape::Mesh(m) => Some((meshes.convex(r, dev, m), [1.0; 3])),
            // Not drawn until SDF geoms are implemented.
            #[cfg(feature = "planned")]
            GeomShape::Sdf(_) => None,
            GeomShape::HField(h) => Some((meshes.hfield(r, dev, h), [1.0; 3])),
            GeomShape::Heightfield {
                nx,
                ny,
                cell,
                heights,
            } => {
                let id = meshes.grid(r, dev, *nx, *ny, *cell, heights);
                // Follows only the geom's position.
                out.push(part(
                    b,
                    pos,
                    [1.0, 0.0, 0.0, 0.0],
                    [1.0; 3],
                    id,
                    [1.0; 4],
                    Layer::Look,
                ));
                continue;
            }
        };
        let Some((mesh, scale)) = shape else { continue };
        // Terrain is always drawn (MJCF loading leaves fixed boxes out of the visuals); a
        // moving body's shapes are its look when it has no visuals.
        let terrain = b == WORLD
            && (matches!(gm.shape[g], GeomShape::Box { .. } | GeomShape::HField(_))
                || !has_visual[WORLD]);
        if terrain || (b != WORLD && !has_visual[b]) {
            out.push(part(b, pos, quat, scale, mesh, gm.rgba[g], Layer::Look));
        } else {
            out.push(part(b, pos, quat, scale, mesh, COLLISION, Layer::Collision));
        }
    }

    // ---- Collision spheres (penalty contacts) ----
    let mut has_geom = vec![false; nb];
    for &b in &gm.body {
        has_geom[b] = true;
    }
    for s in 0..sp.body.len() {
        let b = sp.body[s];
        let own = !has_visual[b] && !has_geom[b];
        let (color, layer) = if own {
            (SPHERE, Layer::Look)
        } else {
            (COLLISION, Layer::Collision)
        };
        let rad = sp.radius[s] as f32;
        out.push(part(
            b,
            sp.pos[s],
            [1.0, 0.0, 0.0, 0.0],
            [rad; 3],
            sphere,
            color,
            layer,
        ));
    }

    // ---- Bodies with no shapes of their own (only contact spheres, or nothing): bones to
    // their children and spheres, so a stick figure shows how it is built ----
    let bodies = &model.bodies;
    let bare: Vec<bool> = (0..nb)
        .map(|b| b != WORLD && !has_visual[b] && !has_geom[b])
        .collect();
    let mut drawn = vec![false; nb];
    for b in 1..nb {
        if !bare[b] {
            continue;
        }
        let ends = (1..nb)
            .filter(|&c| bodies.parent[c] == Some(b))
            .map(|c| bodies.pos[c])
            .chain(
                (0..sp.body.len())
                    .filter(|&s| sp.body[s] == b)
                    .map(|s| sp.pos[s]),
            );
        for end in ends {
            let len = (end[0] * end[0] + end[1] * end[1] + end[2] * end[2]).sqrt();
            if len < 1e-6 {
                continue;
            }
            let rad = (0.12 * len).clamp(0.01, 0.03) as f32;
            let mid = end.map(|x| 0.5 * x);
            let dir = end.map(|x| x / len);
            let c = PALETTE[b % PALETTE.len()];
            out.push(part(
                b,
                mid,
                z_to(dir),
                [rad, rad, 0.5 * len as f32],
                cylinder,
                c,
                Layer::Look,
            ));
            drawn[b] = true;
        }
    }

    // ---- Bodies with nothing to show at all: a ball at the centre of mass, volume ∝ mass ----
    for p in &out {
        drawn[p.body] = true;
    }
    for b in 1..nb {
        if !drawn[b] && model.bodies.mass[b] > 0.0 {
            let rad = (0.04 * model.bodies.mass[b].max(0.01).cbrt()) as f32;
            let c = PALETTE[b % PALETTE.len()];
            out.push(part(
                b,
                model.bodies.ipos[b],
                [1.0, 0.0, 0.0, 0.0],
                [rad; 3],
                sphere,
                c,
                Layer::Look,
            ));
        }
    }
    out
}

const PALETTE: [[f32; 4]; 6] = [
    [0.86, 0.42, 0.33, 1.0],
    [0.35, 0.6, 0.85, 1.0],
    [0.5, 0.75, 0.4, 1.0],
    [0.9, 0.75, 0.3, 1.0],
    [0.65, 0.45, 0.8, 1.0],
    [0.4, 0.75, 0.75, 1.0],
];

/// The rotation taking the z axis to the unit vector `n` (w, x, y, z).
pub fn z_to(n: [f64; 3]) -> [f64; 4] {
    // Half-way between z and n: q = (z·h, z × h).
    let h = [n[0], n[1], n[2] + 1.0];
    let l = (h[0] * h[0] + h[1] * h[1] + h[2] * h[2]).sqrt();
    if l < 1e-9 {
        return [0.0, 1.0, 0.0, 0.0]; // n = −z: half a turn about x
    }
    let h = h.map(|x| x / l);
    [h[2], -h[1], h[0], 0.0]
}

/// The draw list for the current state.
pub fn draws(
    parts: &[Part],
    xpos: &[[f64; 3]],
    xquat: &[[f64; 4]],
    collision: bool,
    selected: Option<usize>,
) -> Vec<Draw> {
    let mut out = Vec::with_capacity(parts.len());
    for p in parts {
        if p.layer == Layer::Collision && !collision {
            continue;
        }
        let (Some(bp), Some(bq)) = (xpos.get(p.body), xquat.get(p.body)) else {
            continue;
        };
        let pos = add(*bp, quat_rotate(*bq, p.pos));
        let quat = quat_mul(*bq, p.quat);
        let mut inst = Instance::new(pos, quat, p.scale, p.color);
        if selected == Some(p.body) && p.body != WORLD {
            inst = inst.highlight(0.35);
        }
        out.push(Draw { mesh: p.mesh, inst });
    }
    out
}

/// An orbit camera: looks at `target` from `dist` away, turned `azimuth` about the vertical
/// and raised `elevation` (radians).
#[derive(Clone, Copy, Debug)]
pub struct Camera {
    pub target: [f32; 3],
    pub dist: f32,
    pub azimuth: f32,
    pub elevation: f32,
    pub fovy: f32,
}

impl Default for Camera {
    fn default() -> Self {
        Self {
            target: [0.0, 0.0, 0.4],
            dist: 3.0,
            azimuth: -2.2,
            elevation: 0.35,
            fovy: 45f32.to_radians(),
        }
    }
}

impl Camera {
    /// Frame a model of this size (its bodies' positions).
    pub fn frame(xpos: &[[f64; 3]]) -> Self {
        let pts: Vec<[f64; 3]> = xpos.iter().skip(1).copied().collect();
        let mut cam = Self::default();
        if pts.is_empty() {
            return cam;
        }
        let mut lo = [f64::MAX; 3];
        let mut hi = [f64::MIN; 3];
        for p in &pts {
            for k in 0..3 {
                lo[k] = lo[k].min(p[k]);
                hi[k] = hi[k].max(p[k]);
            }
        }
        let c: [f32; 3] = std::array::from_fn(|k| (0.5 * (lo[k] + hi[k])) as f32);
        let size = (0..3).map(|k| hi[k] - lo[k]).fold(0.0, f64::max) as f32;
        cam.target = c;
        cam.dist = (2.2 * size).clamp(0.6, 30.0);
        cam
    }

    pub fn eye(&self) -> [f32; 3] {
        let (ce, se) = (self.elevation.cos(), self.elevation.sin());
        let (ca, sa) = (self.azimuth.cos(), self.azimuth.sin());
        let t = self.target;
        [
            t[0] + self.dist * ce * ca,
            t[1] + self.dist * ce * sa,
            t[2] + self.dist * se,
        ]
    }

    pub fn view(&self, floor: Option<f32>, shadows: bool) -> View {
        View {
            eye: self.eye(),
            target: self.target,
            up: [0.0, 0.0, 1.0],
            fovy: self.fovy,
            floor,
            shadows,
        }
    }

    /// Unit vectors: towards the target, to the right, and up on the screen.
    fn basis(&self) -> [[f64; 3]; 3] {
        let e = self.eye();
        let f = norm(std::array::from_fn(|k| (self.target[k] - e[k]) as f64));
        let r = norm(cross(f, [0.0, 0.0, 1.0]));
        let u = cross(r, f);
        [f, r, u]
    }

    /// Turn by a mouse drag of `(dx, dy)` pixels.
    pub fn orbit(&mut self, dx: f32, dy: f32) {
        self.azimuth -= dx * 0.008;
        self.elevation = (self.elevation + dy * 0.008).clamp(-1.5, 1.5);
    }

    /// Slide the target with the view by a drag of `(dx, dy)` pixels in a view `height` tall.
    pub fn pan(&mut self, dx: f32, dy: f32, height: f32) {
        let [_, r, u] = self.basis();
        let s = 2.0 * self.dist * (0.5 * self.fovy).tan() / height.max(1.0);
        for k in 0..3 {
            self.target[k] += (-(r[k] as f32) * dx + u[k] as f32 * dy) * s;
        }
    }

    pub fn zoom(&mut self, factor: f32) {
        self.dist = (self.dist * factor).clamp(0.05, 500.0);
    }

    /// The ray through a point of the view (`u`, `v` in -1..1, up positive), as (origin,
    /// unit direction).
    pub fn ray(&self, u: f32, v: f32, aspect: f32) -> ([f64; 3], [f64; 3]) {
        let [f, r, up] = self.basis();
        let t = (0.5 * self.fovy).tan() as f64;
        let (a, b) = (u as f64 * t * aspect as f64, v as f64 * t);
        let d = norm(std::array::from_fn(|k| f[k] + r[k] * a + up[k] * b));
        (self.eye().map(|x| x as f64), d)
    }

    /// The camera's forward direction.
    pub fn forward(&self) -> [f64; 3] {
        self.basis()[0]
    }
}

fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn norm(a: [f64; 3]) -> [f64; 3] {
    let l = (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt().max(1e-300);
    a.map(|x| x / l)
}

/// The body under a ray, and where (world), if any (the ground and terrain don't count).
pub fn pick(
    model: &Model,
    data: &Data,
    origin: [f64; 3],
    dir: [f64; 3],
) -> Option<(usize, [f64; 3])> {
    let hit = crate::physics::ray::cast(model, data, origin, dir, None)?;
    (hit.body != WORLD).then(|| {
        let p = std::array::from_fn(|k| origin[k] + dir[k] * hit.dist);
        (hit.body, p)
    })
}

/// Where the ray meets the plane through `point` facing the camera direction `normal`.
pub fn on_plane(
    origin: [f64; 3],
    dir: [f64; 3],
    point: [f64; 3],
    normal: [f64; 3],
) -> Option<[f64; 3]> {
    let d: f64 = (0..3).map(|k| dir[k] * normal[k]).sum();
    if d.abs() < 1e-9 {
        return None;
    }
    let t: f64 = (0..3)
        .map(|k| (point[k] - origin[k]) * normal[k])
        .sum::<f64>()
        / d;
    (t > 0.0).then(|| std::array::from_fn(|k| origin[k] + dir[k] * t))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn z_to_turns_z_onto_the_direction() {
        for n in [
            [1.0, 0.0, 0.0],
            [0.0, 0.6, 0.8],
            [0.0, 0.0, -1.0],
            [0.0, 0.0, 1.0],
        ] {
            let z = quat_rotate(z_to(n), [0.0, 0.0, 1.0]);
            for k in 0..3 {
                assert!((z[k] - n[k]).abs() < 1e-12, "{n:?} -> {z:?}");
            }
        }
    }

    #[test]
    fn the_ray_through_the_centre_hits_the_target() {
        let cam = Camera::default();
        let (o, d) = cam.ray(0.0, 0.0, 1.5);
        let to: [f64; 3] = std::array::from_fn(|k| cam.target[k] as f64 - o[k]);
        let len = (to[0] * to[0] + to[1] * to[1] + to[2] * to[2]).sqrt();
        for k in 0..3 {
            assert!((d[k] - to[k] / len).abs() < 1e-6);
        }
    }

    #[test]
    fn panning_moves_the_target_across_the_view() {
        let mut cam = Camera::default();
        let before = cam.target;
        let fwd = cam.forward();
        cam.pan(30.0, 10.0, 600.0);
        let moved: [f64; 3] = std::array::from_fn(|k| (cam.target[k] - before[k]) as f64);
        let along: f64 = (0..3).map(|k| moved[k] * fwd[k]).sum();
        assert!(along.abs() < 1e-6, "pan should not move along the view");
        assert!(moved.iter().any(|x| x.abs() > 1e-4));
    }
}
