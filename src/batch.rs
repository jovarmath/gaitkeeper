//! Many copies ("environments") of one model, stepped together. The API for training.
//!
//! All arrays are flat and environment-major: env `e`'s `qpos` lives at
//! `qpos[e * nq .. (e + 1) * nq]`. This is the layout ML libraries expect
//! (a `[n_envs, nq]` tensor), so data can be handed over without reshuffling.

use crate::{Data, Model, step};
use rayon::prelude::*;

/// A batch of environments sharing one model. CPU and GPU backends implement this.
pub trait BatchSim {
    fn model(&self) -> &Model;
    fn n_envs(&self) -> usize;

    /// Advance every environment by `n` timesteps (same `qfrc_applied` throughout).
    fn step(&mut self, n: usize);

    /// Overwrite all states. `qpos`: `n_envs * nq`, `qvel`: `n_envs * nv`.
    fn set_state(&mut self, qpos: &[f64], qvel: &[f64]);
    /// Read all states into `qpos` (`n_envs * nq`) and `qvel` (`n_envs * nv`).
    fn get_state(&mut self, qpos: &mut [f64], qvel: &mut [f64]);
    /// Set the applied joint forces (e.g. policy actions) of all envs, `n_envs * nv`.
    fn set_qfrc_applied(&mut self, qfrc: &[f64]);
}

/// CPU backend: one `Data` per environment, spread over all cores with rayon.
pub struct CpuBatch {
    model: Model,
    pub envs: Vec<Data>,
}

impl CpuBatch {
    pub fn new(model: Model, n_envs: usize) -> Self {
        let envs = vec![Data::new(&model); n_envs];
        Self { model, envs }
    }
}

impl BatchSim for CpuBatch {
    fn model(&self) -> &Model {
        &self.model
    }

    fn n_envs(&self) -> usize {
        self.envs.len()
    }

    fn step(&mut self, n: usize) {
        let model = &self.model;
        // Each env is independent, so rayon can hand them to different cores.
        // Running all `n` steps per env in one go keeps that env's data hot in cache.
        self.envs.par_iter_mut().for_each(|data| {
            for _ in 0..n {
                step(model, data);
            }
        });
    }

    fn set_state(&mut self, qpos: &[f64], qvel: &[f64]) {
        let (nq, nv) = (self.model.nq(), self.model.nv());
        assert_eq!(qpos.len(), self.n_envs() * nq, "qpos must be n_envs * nq");
        assert_eq!(qvel.len(), self.n_envs() * nv, "qvel must be n_envs * nv");
        for (e, data) in self.envs.iter_mut().enumerate() {
            data.qpos.copy_from_slice(&qpos[e * nq..(e + 1) * nq]);
            data.qvel.copy_from_slice(&qvel[e * nv..(e + 1) * nv]);
        }
    }

    fn get_state(&mut self, qpos: &mut [f64], qvel: &mut [f64]) {
        let (nq, nv) = (self.model.nq(), self.model.nv());
        for (e, data) in self.envs.iter().enumerate() {
            qpos[e * nq..(e + 1) * nq].copy_from_slice(&data.qpos);
            qvel[e * nv..(e + 1) * nv].copy_from_slice(&data.qvel);
        }
    }

    fn set_qfrc_applied(&mut self, qfrc: &[f64]) {
        let nv = self.model.nv();
        assert_eq!(qfrc.len(), self.n_envs() * nv, "qfrc must be n_envs * nv");
        for (e, data) in self.envs.iter_mut().enumerate() {
            data.qfrc_applied
                .copy_from_slice(&qfrc[e * nv..(e + 1) * nv]);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::pendulum_chain;

    #[test]
    fn batch_matches_single_env() {
        let model = pendulum_chain(2, 1e-3);
        let mut batch = CpuBatch::new(model.clone(), 3);
        let qpos = [0.1, 0.2, 0.5, -0.3, 1.0, 1.0];
        batch.set_state(&qpos, &[0.0; 6]);
        batch.step(100);

        // Env 1 on its own must give exactly the same answer.
        let mut single = Data::new(&model);
        single.qpos.copy_from_slice(&qpos[2..4]);
        for _ in 0..100 {
            step(&model, &mut single);
        }
        let (mut q, mut v) = ([0.0; 6], [0.0; 6]);
        batch.get_state(&mut q, &mut v);
        assert_eq!(&q[2..4], &single.qpos[..]);
        assert_eq!(&v[2..4], &single.qvel[..]);
    }
}
