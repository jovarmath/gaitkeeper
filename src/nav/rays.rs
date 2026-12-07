//! Where sensors cast their rays: on every CPU core, or on the GPU (feature `gpu`). One GPU
//! context can be shared by every sensor; each sensor's `caster` field says which to use.
//!
//! ```no_run
//! # #[cfg(feature = "gpu")] {
//! use gaitkeeper::nav::rays::Caster;
//! # let (mut lidar, mut camera): (gaitkeeper::nav::lidar::LidarSensor, gaitkeeper::nav::camera::CameraSensor) = todo!();
//! let gpu = Caster::gpu().expect("a GPU");
//! lidar.caster = gpu.clone();
//! camera.caster = gpu;
//! # }
//! ```

use crate::math::Vec3;
use crate::physics::data::Data;
use crate::physics::model::Model;
use crate::physics::ray::{Scene, SurfaceHit};

/// Where rays are cast.
#[derive(Clone, Default)]
pub enum Caster {
    /// In double precision, on all cores (rayon).
    #[default]
    Cpu,
    /// On the GPU, in single precision: millimetre agreement at tens of metres.
    #[cfg(feature = "gpu")]
    Gpu(std::sync::Arc<std::sync::Mutex<crate::nav::gpu::GpuRays>>),
}

impl std::fmt::Debug for Caster {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Caster::Cpu => write!(f, "Cpu"),
            #[cfg(feature = "gpu")]
            Caster::Gpu(_) => write!(f, "Gpu"),
        }
    }
}

impl Caster {
    /// A GPU caster (the first high-performance adapter).
    #[cfg(feature = "gpu")]
    pub fn gpu() -> Result<Self, String> {
        Ok(Caster::Gpu(std::sync::Arc::new(std::sync::Mutex::new(
            crate::nav::gpu::GpuRays::new()?,
        ))))
    }

    /// The first hit of each ray `(origin, direction)` at `data`'s poses, ignoring the
    /// bodies in `exclude`.
    pub fn cast(
        &self,
        model: &Model,
        data: &Data,
        exclude: &[usize],
        rays: &[(Vec3, Vec3)],
    ) -> Vec<Option<SurfaceHit>> {
        match self {
            Caster::Cpu => {
                use rayon::prelude::*;
                let scene = Scene::excluding(model, data, exclude);
                rays.par_iter()
                    .map(|&(o, d)| scene.cast_surface(model, o, d))
                    .collect()
            }
            #[cfg(feature = "gpu")]
            Caster::Gpu(g) => {
                let mut g = g.lock().expect("GPU caster poisoned");
                g.cast(model, data, exclude, rays)
            }
        }
    }
}
