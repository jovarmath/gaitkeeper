//! Stream a simulation to the Rerun viewer (enable with `--features viz`).
//!
//! What gets logged:
//! - `world/bodies/<name>`: each body's pose. Under it: its `visual/<k>` shapes and meshes
//!   (from URDF `<visual>` or `model.add_visual`), its collision `spheres`, its object
//!   `geom/<k>` boxes, and, for bodies without visuals, a ball at the centre of mass.
//! - `world/terrain/<k>`: static boxes and heightfields; `world/ground`: the floor.
//! - `world/skeleton` (models without visuals), `world/contact_forces` (arrows).
//! - `plots/qpos/<i>`, `plots/qvel/<i>`, `plots/energy/*`: time series.

use crate::physics::model::{GeomShape, VisualShape};
use crate::{Data, Model, WORLD, energy};
use rerun::{
    Arrows3D, Asset3D, Boxes3D, Capsules3D, Color, Cylinders3D, Ellipsoids3D, FillMode,
    LineStrips3D, Mesh3D, Quaternion, RecordingStream, Scalars, Transform3D,
};
use std::collections::HashMap;

pub use rerun::RecordingStreamResult;

const PALETTE: [u32; 6] = [
    0x4C78A8FF, 0xF58518FF, 0x54A24BFF, 0xE45756FF, 0x72B7B2FF, 0xB279A2FF,
];

pub struct Viewer {
    rec: RecordingStream,
    /// What has been drawn, per owner (a body's name, or "" for terrain and floor): a
    /// fingerprint of its shapes, and the entity paths logged for it. When a model changes
    /// (`set_model`), only owners whose fingerprint changed are cleared and drawn again.
    drawn: HashMap<String, (String, Vec<String>)>,
}

fn quat(q: [f64; 4]) -> Quaternion {
    Quaternion::from_xyzw([q[1] as f32, q[2] as f32, q[3] as f32, q[0] as f32])
}

fn f3(v: [f64; 3]) -> [f32; 3] {
    v.map(|x| x as f32)
}

fn color(rgba: [f32; 4]) -> Color {
    let c = rgba.map(|x| (x.clamp(0.0, 1.0) * 255.0).round() as u8);
    Color::from_unmultiplied_rgba(c[0], c[1], c[2], c[3])
}

/// Logs static things and remembers their paths.
struct Static<'a> {
    rec: &'a RecordingStream,
    paths: Vec<String>,
}

impl Static<'_> {
    fn log(&mut self, path: String, what: &impl rerun::AsComponents) -> RecordingStreamResult<()> {
        self.rec.log_static(path.as_str(), what)?;
        if !self.paths.contains(&path) {
            self.paths.push(path);
        }
        Ok(())
    }

    /// A shape placed at `pos`/`rot` (and `scale`) in its parent's frame.
    fn shape(
        &mut self,
        path: String,
        place: Transform3D,
        what: &impl rerun::AsComponents,
    ) -> RecordingStreamResult<()> {
        self.log(path.clone(), &place)?;
        self.log(path, what)
    }
}

impl Viewer {
    /// Open a live Rerun viewer (needs the `rerun` binary on your PATH).
    pub fn spawn(model: &Model) -> RecordingStreamResult<Self> {
        Self::init(
            model,
            rerun::RecordingStreamBuilder::new("gaitkeeper").spawn()?,
        )
    }

    /// Write to an `.rrd` file instead; open it later with `rerun file.rrd`.
    pub fn save(model: &Model, path: &str) -> RecordingStreamResult<Self> {
        Self::init(
            model,
            rerun::RecordingStreamBuilder::new("gaitkeeper").save(path)?,
        )
    }

    fn init(model: &Model, rec: RecordingStream) -> RecordingStreamResult<Self> {
        let mut v = Self {
            rec,
            drawn: HashMap::new(),
        };
        v.set_model(model)?;
        Ok(v)
    }

    /// Show a changed model (things added or removed while running, see `sandbox`). Only
    /// what changed is sent again: a robot's meshes are not reloaded when a ball is added.
    pub fn set_model(&mut self, model: &Model) -> RecordingStreamResult<()> {
        let mut now: HashMap<String, String> = (1..model.nbody())
            .map(|b| (model.bodies.name[b].clone(), body_fingerprint(model, b)))
            .collect();
        now.insert(String::new(), terrain_fingerprint(model));

        // Clear what is gone or changed (one flat clear per entity, as Rerun recommends).
        let stale: Vec<String> = self
            .drawn
            .iter()
            .filter(|(owner, (fp, _))| now.get(*owner) != Some(fp))
            .map(|(owner, _)| owner.clone())
            .collect();
        for owner in stale {
            let (_, paths) = self.drawn.remove(&owner).unwrap();
            for p in paths {
                self.rec.log_static(p, &rerun::Clear::flat())?;
            }
        }
        // Draw what is new or changed.
        for (owner, fp) in now {
            if self.drawn.contains_key(&owner) {
                continue;
            }
            let mut st = Static {
                rec: &self.rec,
                paths: Vec::new(),
            };
            if owner.is_empty() {
                log_terrain(&mut st, model)?;
            } else {
                log_body(&mut st, model, model.body_id(&owner).unwrap())?;
            }
            self.drawn.insert(owner, (fp, st.paths));
        }
        Ok(())
    }

    /// Log the current state. Call `forward(model, data)` (or `step`) first so poses and
    /// contacts are fresh.
    pub fn log(&self, model: &Model, data: &Data) -> RecordingStreamResult<()> {
        let rec = &self.rec;
        rec.set_duration_secs("sim_time", data.time);

        let mut segments = Vec::new();
        for body in 1..model.nbody() {
            rec.log(
                format!("world/bodies/{}", model.bodies.name[body]),
                &Transform3D::from_translation_rotation(
                    f3(data.xpos[body]),
                    quat(data.xquat[body]),
                ),
            )?;
            let parent = model.bodies.parent[body].unwrap_or(WORLD);
            segments.push(vec![
                f3(data.xpos[parent]),
                f3(data.xpos[body]),
                f3(data.xipos[body]),
            ]);
        }
        // Down to the collision spheres too (the feet), so a leg reaches the ground it stands
        // on instead of ending at its centre of mass.
        for (s, &body) in model.spheres.body.iter().enumerate() {
            if let Some(p) = data.sphere_xpos.get(s) {
                segments.push(vec![f3(data.xpos[body]), f3(*p)]);
            }
        }
        if model.visuals.body.is_empty() {
            rec.log(
                "world/skeleton",
                &LineStrips3D::new(segments)
                    .with_radii([0.01])
                    .with_colors([Color::from_u32(0xCCCCCCFF)]),
            )?;
        }

        // Spatial tendons as strings (each pulley branch its own strip), lengths as plots.
        let strands: Vec<Vec<[f32; 3]>> = data
            .ten_path
            .iter()
            .flatten()
            .map(|s| s.iter().map(|&p| f3(p)).collect())
            .collect();
        if !strands.is_empty() {
            rec.log(
                "world/tendons",
                &LineStrips3D::new(strands)
                    .with_radii([0.004])
                    .with_colors([Color::from_u32(0x9C6ADEFF)]),
            )?;
        }
        for (t, l) in data.ten_length.iter().enumerate() {
            let name = &model.tendons.name[t];
            rec.log(
                format!("plots/tendon_length/{t}_{name}"),
                &Scalars::new([*l]),
            )?;
        }

        // Contact forces as arrows from the contact point (1 cm per 5 N).
        let (origins, vectors): (Vec<_>, Vec<_>) = data
            .contacts
            .iter()
            .map(|c| (f3(c.contact.pos), c.force.map(|x| (x * 0.002) as f32)))
            .unzip();
        rec.log(
            "world/contact_forces",
            &Arrows3D::from_vectors(vectors)
                .with_origins(origins)
                .with_colors([Color::from_u32(0xE45756FF)]),
        )?;

        for (i, q) in data.qpos.iter().enumerate() {
            rec.log(format!("plots/qpos/{i}"), &Scalars::new([*q]))?;
        }
        for (i, v) in data.qvel.iter().enumerate() {
            rec.log(format!("plots/qvel/{i}"), &Scalars::new([*v]))?;
        }
        let (kinetic, potential) = energy(model, data);
        rec.log("plots/energy/kinetic", &Scalars::new([kinetic]))?;
        rec.log("plots/energy/potential", &Scalars::new([potential]))?;
        rec.log("plots/energy/total", &Scalars::new([kinetic + potential]))?;
        Ok(())
    }
}

/// Everything that decides how body `b` looks.
fn body_fingerprint(model: &Model, b: usize) -> String {
    let sp = &model.spheres;
    let v = &model.visuals;
    let gm = &model.geoms;
    let spheres: Vec<_> = (0..sp.body.len())
        .filter(|&s| sp.body[s] == b)
        .map(|s| (sp.pos[s], sp.radius[s]))
        .collect();
    let visuals: Vec<_> = (0..v.body.len())
        .filter(|&k| v.body[k] == b)
        .map(|k| (v.pos[k], v.quat[k], &v.shape[k], v.rgba[k]))
        .collect();
    let geoms: Vec<_> = (0..gm.body.len())
        .filter(|&g| gm.body[g] == b)
        .map(|g| (gm.pos[g], gm.quat[g], &gm.shape[g], gm.rgba[g]))
        .collect();
    let bd = &model.bodies;
    format!(
        "{:?}{:?}{spheres:?}{visuals:?}{geoms:?}",
        bd.mass[b], bd.ipos[b]
    )
}

/// Everything that decides how the terrain and floor look.
fn terrain_fingerprint(model: &Model) -> String {
    let gm = &model.geoms;
    let terrain: Vec<_> = (0..gm.body.len())
        .filter(|&g| gm.body[g] == WORLD)
        .map(|g| (gm.pos[g], gm.quat[g], &gm.shape[g], gm.rgba[g]))
        .collect();
    format!("{terrain:?}{:?}", model.ground.map(|g| g.height))
}

/// Shapes attached to body `body`: its visuals (or a debug ball at the centre of mass),
/// collision spheres, and object boxes.
fn log_body(st: &mut Static, model: &Model, body: usize) -> RecordingStreamResult<()> {
    let b = &model.bodies;
    let name = &b.name[body];
    let has_visual = model.visuals.body.contains(&body);
    if !has_visual && b.mass[body] > 0.0 {
        // Debug look: a ball at the centre of mass, volume ∝ mass.
        let radius = 0.04 * b.mass[body].max(0.01).cbrt();
        st.log(
            format!("world/bodies/{name}/com"),
            &Ellipsoids3D::from_centers_and_radii([f3(b.ipos[body])], [radius as f32])
                .with_colors([Color::from_u32(PALETTE[body % PALETTE.len()])])
                .with_fill_mode(FillMode::Solid),
        )?;
    }
    // Collision spheres; see-through when the body has a real look.
    let sp = &model.spheres;
    let mine: Vec<usize> = (0..sp.body.len()).filter(|&s| sp.body[s] == body).collect();
    if !mine.is_empty() {
        let c = if has_visual { 0x22222260 } else { 0x333333FF };
        st.log(
            format!("world/bodies/{name}/spheres"),
            &Ellipsoids3D::from_centers_and_radii(
                mine.iter().map(|&s| f3(sp.pos[s])),
                mine.iter().map(|&s| sp.radius[s] as f32),
            )
            .with_colors([Color::from_u32(c)])
            .with_fill_mode(FillMode::Solid),
        )?;
    }

    // Visuals: each one a child entity, placed in the body's frame.
    let v = &model.visuals;
    for (i, k) in (0..v.body.len()).filter(|&k| v.body[k] == body).enumerate() {
        let path = format!("world/bodies/{name}/visual/{i}");
        let place = Transform3D::from_translation_rotation(f3(v.pos[k]), quat(v.quat[k]));
        let c = color(v.rgba[k]);
        match &v.shape[k] {
            VisualShape::Box { half } => st.shape(
                path,
                place,
                &Boxes3D::from_half_sizes([f3(*half)])
                    .with_colors([c])
                    .with_fill_mode(FillMode::Solid),
            )?,
            VisualShape::Sphere { radius } => st.shape(
                path,
                place,
                &Ellipsoids3D::from_radii([*radius as f32])
                    .with_colors([c])
                    .with_fill_mode(FillMode::Solid),
            )?,
            VisualShape::Cylinder { radius, length } => st.shape(
                path,
                place,
                &Cylinders3D::from_lengths_and_radii([*length as f32], [*radius as f32])
                    .with_colors([c])
                    .with_fill_mode(FillMode::Solid),
            )?,
            VisualShape::Capsule { radius, length } => st.shape(
                path,
                place,
                &Capsules3D::from_lengths_and_radii([*length as f32], [*radius as f32])
                    .with_translations([[0.0, 0.0, -0.5 * *length as f32]])
                    .with_colors([c])
                    .with_fill_mode(FillMode::Solid),
            )?,
            VisualShape::Mesh { path: file, scale } => match Asset3D::from_file_path(file) {
                Ok(asset) => {
                    // STL/OBJ carry no colour of their own: use the model's.
                    let lower = file.to_lowercase();
                    let asset = if lower.ends_with(".stl") || lower.ends_with(".obj") {
                        asset.with_albedo_factor(c.0)
                    } else {
                        asset
                    };
                    st.shape(path, place.with_scale(f3(*scale)), &asset)?;
                }
                Err(e) => eprintln!("viewer: cannot load mesh {file}: {e}"),
            },
        }
    }

    // Object boxes (crates), unless the body's own look covers them.
    let gm = &model.geoms;
    if !has_visual {
        for (i, g) in (0..gm.body.len())
            .filter(|&g| gm.body[g] == body)
            .enumerate()
        {
            let path = format!("world/bodies/{name}/geom/{i}");
            let pose = Transform3D::from_translation_rotation(f3(gm.pos[g]), quat(gm.quat[g]));
            match &gm.shape[g] {
                GeomShape::Box { half } => st.shape(
                    path,
                    pose,
                    &Boxes3D::from_half_sizes([f3(*half)])
                        .with_colors([color(gm.rgba[g])])
                        .with_fill_mode(FillMode::Solid),
                )?,
                GeomShape::Mesh(m) => st.shape(path, pose, &convex_mesh(m, gm.rgba[g]))?,
                _ => {}
            }
        }
    }
    Ok(())
}

/// Terrain (static boxes and heightfields) and the floor.
fn log_terrain(st: &mut Static, model: &Model) -> RecordingStreamResult<()> {
    let gm = &model.geoms;
    for (i, g) in (0..gm.body.len())
        .filter(|&g| gm.body[g] == WORLD)
        .enumerate()
    {
        let path = format!("world/terrain/{i}");
        match &gm.shape[g] {
            GeomShape::Box { half } => st.shape(
                path,
                Transform3D::from_translation_rotation(f3(gm.pos[g]), quat(gm.quat[g])),
                &Boxes3D::from_half_sizes([f3(*half)])
                    .with_colors([color(gm.rgba[g])])
                    .with_fill_mode(FillMode::Solid),
            )?,
            GeomShape::Heightfield {
                nx,
                ny,
                cell,
                heights,
            } => st.shape(
                path,
                Transform3D::from_translation(f3(gm.pos[g])),
                &heightfield_mesh(*nx, *ny, *cell, heights),
            )?,
            GeomShape::Mesh(m) => st.shape(
                path,
                Transform3D::from_translation_rotation(f3(gm.pos[g]), quat(gm.quat[g])),
                &convex_mesh(m, gm.rgba[g]),
            )?,
            GeomShape::HField(h) => st.shape(
                path,
                Transform3D::from_translation_rotation(f3(gm.pos[g]), quat(gm.quat[g])),
                &hfield_mesh(h),
            )?,
            // Drawn with the model's visuals.
            GeomShape::Sphere { .. }
            | GeomShape::Capsule { .. }
            | GeomShape::Cylinder { .. }
            | GeomShape::Ellipsoid { .. } => {}
        }
    }
    if let Some(g) = model.ground {
        st.log("world/ground".into(), &checker_floor(g.height as f32))?;
    }
    Ok(())
}

/// A 20 m × 20 m checkerboard (0.5 m squares), so motion over the floor is easy to see.
fn checker_floor(z: f32) -> Mesh3D {
    let (n, size) = (40, 0.5f32);
    let (mut pos, mut tri, mut col) = (Vec::new(), Vec::new(), Vec::new());
    for i in 0..n {
        for j in 0..n {
            let (x, y) = (
                (i as f32 - n as f32 / 2.0) * size,
                (j as f32 - n as f32 / 2.0) * size,
            );
            let k = pos.len() as u32;
            pos.extend([
                [x, y, z],
                [x + size, y, z],
                [x + size, y + size, z],
                [x, y + size, z],
            ]);
            let c = if (i + j) % 2 == 0 {
                Color::from_u32(0xB8BFB0FF)
            } else {
                Color::from_u32(0x9CA694FF)
            };
            col.extend([c; 4]);
            tri.extend([[k, k + 1, k + 2], [k, k + 2, k + 3]]);
        }
    }
    Mesh3D::new(pos)
        .with_triangle_indices(tri)
        .with_vertex_colors(col)
        .with_vertex_normals(vec![[0.0f32, 0.0, 1.0]; (n * n * 4) as usize])
}

/// A heightfield as a triangle mesh, coloured from green (low) to brown (high).
/// A collision mesh's triangles.
fn convex_mesh(m: &crate::collision::mesh::ConvexMesh, rgba: [f32; 4]) -> Mesh3D {
    Mesh3D::new(m.vert.clone())
        .with_triangle_indices(m.face.iter().map(|f| f.map(|i| i as u32)))
        .with_albedo_factor(color(rgba).0)
}

/// A MuJoCo heightfield's surface, coloured by height.
fn hfield_mesh(h: &crate::collision::hfield::HField) -> Mesh3D {
    let (nr, nc) = (h.nrow, h.ncol);
    let dx = 2.0 * h.size[0] / (nc - 1) as f64;
    let dy = 2.0 * h.size[1] / (nr - 1) as f64;
    let (mut pos, mut col, mut tri) = (Vec::new(), Vec::new(), Vec::new());
    for r in 0..nr {
        for c in 0..nc {
            let z = h.data[r * nc + c];
            pos.push([
                (dx * c as f64 - h.size[0]) as f32,
                (dy * r as f64 - h.size[1]) as f32,
                (z as f64 * h.size[2]) as f32,
            ]);
            let mix = |a: f32, b: f32| ((a + (b - a) * z) * 255.0) as u8;
            col.push(Color::from_rgb(
                mix(0.42, 0.60),
                mix(0.55, 0.45),
                mix(0.35, 0.30),
            ));
        }
    }
    for r in 0..nr - 1 {
        for c in 0..nc - 1 {
            let k = (r * nc + c) as u32;
            let n = nc as u32;
            tri.extend([[k, k + 1, k + n + 1], [k, k + n + 1, k + n]]);
        }
    }
    Mesh3D::new(pos)
        .with_triangle_indices(tri)
        .with_vertex_colors(col)
}

fn heightfield_mesh(nx: usize, ny: usize, cell: f64, heights: &[f64]) -> Mesh3D {
    let (lo, hi) = heights
        .iter()
        .fold((f64::MAX, f64::MIN), |(a, b), &h| (a.min(h), b.max(h)));
    let span = (hi - lo).max(1e-9);
    let h = |i: usize, j: usize| heights[j.min(ny - 1) * nx + i.min(nx - 1)];
    let (mut pos, mut nrm, mut col, mut tri) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for j in 0..ny {
        for i in 0..nx {
            pos.push([
                (i as f64 * cell) as f32,
                (j as f64 * cell) as f32,
                h(i, j) as f32,
            ]);
            let dx = (h(i + 1, j) - h(i.saturating_sub(1), j)) / (2.0 * cell);
            let dy = (h(i, j + 1) - h(i, j.saturating_sub(1))) / (2.0 * cell);
            let l = (1.0 + dx * dx + dy * dy).sqrt();
            nrm.push([(-dx / l) as f32, (-dy / l) as f32, (1.0 / l) as f32]);
            let t = ((h(i, j) - lo) / span) as f32;
            let mix = |a: f32, b: f32| (a + (b - a) * t) * 255.0;
            col.push(Color::from_rgb(
                mix(0.42, 0.60) as u8,
                mix(0.55, 0.45) as u8,
                mix(0.35, 0.30) as u8,
            ));
        }
    }
    for j in 0..ny - 1 {
        for i in 0..nx - 1 {
            let k = (j * nx + i) as u32;
            let n = nx as u32;
            tri.extend([[k, k + 1, k + n + 1], [k, k + n + 1, k + n]]);
        }
    }
    Mesh3D::new(pos)
        .with_triangle_indices(tri)
        .with_vertex_normals(nrm)
        .with_vertex_colors(col)
}
