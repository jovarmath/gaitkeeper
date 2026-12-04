//! Stream a simulation to the Rerun viewer (enable with `--features viz`).
//!
//! What gets logged:
//! - `world/bodies/<name>`: each body's pose, with a sphere at its centre of mass.
//! - `world/skeleton`: lines joining parent → child → centre of mass.
//! - `plots/qpos/<i>`, `plots/qvel/<i>`, `plots/energy/*`: time series.

use crate::{Data, Model, WORLD, energy};
use rerun::{
    Color, Ellipsoids3D, FillMode, LineStrips3D, Quaternion, RecordingStream, Scalars, Transform3D,
};

pub use rerun::RecordingStreamResult;

const PALETTE: [u32; 6] = [
    0x4C78A8FF, 0xF58518FF, 0x54A24BFF, 0xE45756FF, 0x72B7B2FF, 0xB279A2FF,
];

pub struct Viewer {
    rec: RecordingStream,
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

    /// Log things that never change (the shapes attached to each body) once.
    fn init(model: &Model, rec: RecordingStream) -> RecordingStreamResult<Self> {
        let b = &model.bodies;
        for body in 1..model.nbody() {
            // Sphere volume ∝ mass, so heavier bodies look bigger.
            let radius = 0.06 * b.mass[body].max(0.01).cbrt();
            let ipos = b.ipos[body].map(|x| x as f32);
            rec.log_static(
                format!("world/bodies/{}/com", b.name[body]),
                &Ellipsoids3D::from_centers_and_radii([ipos], [radius as f32])
                    .with_colors([Color::from_u32(PALETTE[body % PALETTE.len()])])
                    .with_fill_mode(FillMode::Solid),
            )?;
        }
        Ok(Self { rec })
    }

    /// Log the current state. Call `forward(model, data)` (or `step`) first so poses are fresh.
    pub fn log(&self, model: &Model, data: &Data) -> RecordingStreamResult<()> {
        let rec = &self.rec;
        rec.set_duration_secs("sim_time", data.time);
        let f = |v: [f64; 3]| v.map(|x| x as f32);

        let mut segments = Vec::new();
        for body in 1..model.nbody() {
            let [w, x, y, z] = data.xquat[body];
            rec.log(
                format!("world/bodies/{}", model.bodies.name[body]),
                &Transform3D::from_translation_rotation(
                    f(data.xpos[body]),
                    Quaternion::from_xyzw([x as f32, y as f32, z as f32, w as f32]),
                ),
            )?;
            let parent = model.bodies.parent[body].unwrap_or(WORLD);
            segments.push(vec![
                f(data.xpos[parent]),
                f(data.xpos[body]),
                f(data.xipos[body]),
            ]);
        }
        rec.log(
            "world/skeleton",
            &LineStrips3D::new(segments)
                .with_radii([0.01])
                .with_colors([Color::from_u32(0xCCCCCCFF)]),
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
