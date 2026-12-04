//! Learning environments built on any `BatchSim` (CPU or GPU), vectorized over all envs.

use crate::batch::BatchSim;
use crate::math::{quat_from_axis_angle, quat_rotate};
use crate::models::{
    QUADRUPED_KD, QUADRUPED_KP, QUADRUPED_STAND, QUADRUPED_TORQUE_LIMIT, quadruped,
};
use crate::{Data, Model};

/// Settings for `QuadrupedWalk`.
#[derive(Debug, Clone)]
pub struct WalkConfig {
    /// Physics timestep (s).
    pub sim_dt: f64,
    /// Physics steps per policy decision. Control rate = 1 / (sim_dt · substeps).
    pub substeps: usize,
    /// Forward speed to learn (m/s, along the torso's x axis).
    pub target_speed: f64,
    /// Actions in [-1, 1] are scaled by this (rad) and added to the standing pose.
    pub action_scale: f64,
    /// Episode length in policy steps before a timeout.
    pub max_episode_steps: u32,
    /// Steps per second of the gait clock given to the policy.
    pub gait_frequency: f64,
    pub seed: u64,
}

impl Default for WalkConfig {
    fn default() -> Self {
        Self {
            sim_dt: 1e-3,
            substeps: 20, // 50 Hz control
            target_speed: 0.5,
            action_scale: 0.4,
            max_episode_steps: 1000, // 20 s
            gait_frequency: 2.0,
            seed: 0,
        }
    }
}

/// Result of one `QuadrupedWalk::step`, one entry per env.
#[derive(Debug, Clone, Default)]
pub struct StepResult {
    pub reward: Vec<f32>,
    /// The robot fell: the episode really ended (no future reward).
    pub terminated: Vec<bool>,
    /// The episode hit the time limit: it was cut off, the robot was still fine.
    pub truncated: Vec<bool>,
    /// Forward speed (m/s) of each env this step, for logging.
    pub forward_speed: Vec<f32>,
}

/// Teach the quadruped (`models::quadruped`) to walk forward.
///
/// Observation (`OBS` = 48 per env):
/// gravity in torso frame (3), torso angular velocity × 0.25 (3), torso linear velocity (3),
/// height − 0.3 (1), joint angles − standing pose (12), joint velocities × 0.05 (12),
/// previous action (12), gait clock sin/cos (2).
pub struct QuadrupedWalk<S: BatchSim> {
    pub sim: S,
    pub cfg: WalkConfig,
    /// Current observation of every env, `n_envs * OBS`. Ready after `new` and `step`.
    pub obs: Vec<f32>,
    /// For envs that were truncated in the last `step`: their observation *before* the reset,
    /// so the learner can estimate what the episode would still have been worth.
    pub final_obs: Vec<f32>,
    qpos: Vec<f64>,
    qvel: Vec<f64>,
    ctrl: Vec<f64>,
    prev_action: Vec<f32>,
    episode_step: Vec<u32>,
    qpos0: Vec<f64>,
    rng: u64,
    result: StepResult,
}

pub const OBS: usize = 48;
pub const ACT: usize = 12;
const NQ: usize = 19;
const NV: usize = 18;

/// The model the environment expects, at the configured timestep.
pub fn walk_model(cfg: &WalkConfig) -> Model {
    quadruped(cfg.sim_dt)
}

impl<S: BatchSim> QuadrupedWalk<S> {
    /// Wrap a batch built from `walk_model(&cfg)` and reset every env.
    pub fn new(mut sim: S, cfg: WalkConfig) -> Self {
        let model = sim.model();
        assert_eq!(
            (model.nq(), model.nv(), model.nu()),
            (NQ, NV, ACT),
            "expected the quadruped model"
        );
        let n = sim.n_envs();
        let qpos0 = Data::new(model).qpos;
        let mut env = Self {
            obs: vec![0.0; n * OBS],
            final_obs: vec![0.0; n * OBS],
            qpos: vec![0.0; n * NQ],
            qvel: vec![0.0; n * NV],
            ctrl: vec![0.0; n * ACT],
            prev_action: vec![0.0; n * ACT],
            episode_step: vec![0; n],
            qpos0,
            rng: cfg.seed ^ 0x9E37_79B9_7F4A_7C15,
            result: StepResult {
                reward: vec![0.0; n],
                terminated: vec![false; n],
                truncated: vec![false; n],
                forward_speed: vec![0.0; n],
            },
            cfg,
            sim: {
                sim.step(0);
                sim
            },
        };
        let all: Vec<usize> = (0..n).collect();
        env.reset(&all);
        // Spread episode starts out, so not every env times out on the same step.
        for e in 0..n {
            env.episode_step[e] = (env.random() * env.cfg.max_episode_steps as f64) as u32;
        }
        for e in 0..n {
            env.write_obs(e);
        }
        env
    }

    pub fn n_envs(&self) -> usize {
        self.sim.n_envs()
    }

    /// Apply `actions` (`n_envs * ACT`, roughly in [-1, 1]) for one control period.
    pub fn step(&mut self, actions: &[f32]) -> &StepResult {
        let n = self.n_envs();
        assert_eq!(actions.len(), n * ACT, "actions must be n_envs * ACT");

        // Actions → servo targets around the standing pose.
        for e in 0..n {
            for j in 0..ACT {
                let a = actions[e * ACT + j].clamp(-1.0, 1.0) as f64;
                self.ctrl[e * ACT + j] = QUADRUPED_STAND[j] + self.cfg.action_scale * a;
            }
        }
        self.sim.set_ctrl(&self.ctrl);
        self.sim.step(self.cfg.substeps);
        self.sim.get_state(&mut self.qpos, &mut self.qvel);

        let mut done = Vec::new();
        for e in 0..n {
            self.episode_step[e] += 1;
            let action = &actions[e * ACT..(e + 1) * ACT];
            let (reward, fell, speed) = self.reward(e, action);
            let timeout = self.episode_step[e] >= self.cfg.max_episode_steps;
            self.result.reward[e] = reward;
            self.result.terminated[e] = fell;
            self.result.truncated[e] = timeout && !fell;
            self.result.forward_speed[e] = speed;
            for j in 0..ACT {
                self.prev_action[e * ACT + j] = action[j].clamp(-1.0, 1.0);
            }
            if self.result.truncated[e] {
                self.write_obs(e);
                self.final_obs[e * OBS..(e + 1) * OBS]
                    .copy_from_slice(&self.obs[e * OBS..(e + 1) * OBS]);
            }
            if fell || timeout {
                done.push(e);
            }
        }
        self.reset(&done);
        for e in 0..n {
            self.write_obs(e);
        }
        &self.result
    }

    /// Reward for env `e` after a step; also whether it fell, and its forward speed.
    fn reward(&self, e: usize, action: &[f32]) -> (f32, bool, f32) {
        let (q, v) = (
            &self.qpos[e * NQ..(e + 1) * NQ],
            &self.qvel[e * NV..(e + 1) * NV],
        );
        let gravity = self.gravity_in_torso(e);
        let lin = self.torso_velocity(e);
        let (height, spin_z) = (q[2], v[5]);

        // Main goal: forward speed close to the target.
        let speed_err = lin[0] - self.cfg.target_speed;
        let mut r = 1.0 * (-speed_err * speed_err / 0.1).exp();
        // Keep going straight, level, at a normal height.
        r -= 0.5 * lin[1] * lin[1] + 0.2 * spin_z * spin_z;
        r -= 1.0 * (gravity[0] * gravity[0] + gravity[1] * gravity[1]);
        r -= 2.0 * (height - 0.32).powi(2);
        // Smooth, efficient motion: penalize action changes and motor torque.
        let mut rate = 0.0;
        let mut torque = 0.0;
        for j in 0..ACT {
            let da = (action[j].clamp(-1.0, 1.0) - self.prev_action[e * ACT + j]) as f64;
            rate += da * da;
            let tau = (QUADRUPED_KP * (self.ctrl[e * ACT + j] - q[7 + j])
                - QUADRUPED_KD * v[6 + j])
                .clamp(-QUADRUPED_TORQUE_LIMIT, QUADRUPED_TORQUE_LIMIT);
            torque += tau * tau;
        }
        r -= 0.01 * rate + 2e-5 * torque;

        // Fell: torso too low, or tilted more than 60° (gravity's down component < cos 60°).
        let fell = height < 0.18 || -gravity[2] < 0.5 || !q.iter().chain(v).all(|x| x.is_finite());
        if fell {
            r -= 2.0;
        }
        (r as f32, fell, lin[0] as f32)
    }

    /// Put the listed envs back at the standing pose, slightly randomized.
    fn reset(&mut self, envs: &[usize]) {
        if envs.is_empty() {
            return;
        }
        let mut q = Vec::with_capacity(envs.len() * NQ);
        let mut v = Vec::with_capacity(envs.len() * NV);
        for &e in envs {
            let mut qpos = self.qpos0.clone();
            qpos[2] += 0.03 * self.random();
            let yaw = 0.3 * (2.0 * self.random() - 1.0);
            qpos[3..7].copy_from_slice(&quat_from_axis_angle([0.0, 0.0, 1.0], yaw));
            for j in 0..ACT {
                qpos[7 + j] += 0.1 * (2.0 * self.random() - 1.0);
            }
            self.qpos[e * NQ..(e + 1) * NQ].copy_from_slice(&qpos);
            self.qvel[e * NV..(e + 1) * NV].fill(0.0);
            self.prev_action[e * ACT..(e + 1) * ACT].fill(0.0);
            self.episode_step[e] = 0;
            q.extend_from_slice(&qpos);
            v.extend(std::iter::repeat_n(0.0, NV));
        }
        self.sim.reset_envs(envs, &q, &v);
    }

    fn write_obs(&mut self, e: usize) {
        let (q, v) = (
            &self.qpos[e * NQ..(e + 1) * NQ],
            &self.qvel[e * NV..(e + 1) * NV],
        );
        let g = self.gravity_in_torso(e);
        let lin = self.torso_velocity(e);
        let phase = 2.0
            * std::f64::consts::PI
            * self.cfg.gait_frequency
            * self.episode_step[e] as f64
            * self.cfg.sim_dt
            * self.cfg.substeps as f64;
        let o = &mut self.obs[e * OBS..(e + 1) * OBS];
        let mut k = 0;
        let mut put = |x: f64| {
            o[k] = x as f32;
            k += 1;
        };
        g.iter().for_each(|&x| put(x));
        v[3..6].iter().for_each(|&x| put(0.25 * x)); // free-joint angular velocity is already local
        lin.iter().for_each(|&x| put(x));
        put(q[2] - 0.3);
        (0..ACT).for_each(|j| put(q[7 + j] - QUADRUPED_STAND[j]));
        (0..ACT).for_each(|j| put(0.05 * v[6 + j]));
        (0..ACT).for_each(|j| put(self.prev_action[e * ACT + j] as f64));
        put(phase.sin());
        put(phase.cos());
        debug_assert_eq!(k, OBS);
    }

    /// World "down" (0, 0, −1) seen from the torso: tells the policy how it is tilted.
    fn gravity_in_torso(&self, e: usize) -> [f64; 3] {
        quat_rotate(self.torso_quat_inv(e), [0.0, 0.0, -1.0])
    }

    /// Torso linear velocity in the torso's own frame (x = forward).
    fn torso_velocity(&self, e: usize) -> [f64; 3] {
        let v = &self.qvel[e * NV..e * NV + 3];
        quat_rotate(self.torso_quat_inv(e), [v[0], v[1], v[2]])
    }

    fn torso_quat_inv(&self, e: usize) -> [f64; 4] {
        let q = &self.qpos[e * NQ + 3..e * NQ + 7];
        [q[0], -q[1], -q[2], -q[3]]
    }

    /// Uniform random number in [0, 1) (SplitMix64: tiny, fast, good enough here).
    fn random(&mut self) -> f64 {
        self.rng = self.rng.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.rng;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        (z >> 11) as f64 / (1u64 << 53) as f64
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::CpuBatch;

    fn env(n: usize) -> QuadrupedWalk<CpuBatch> {
        let cfg = WalkConfig::default();
        QuadrupedWalk::new(CpuBatch::new(walk_model(&cfg), n), cfg)
    }

    #[test]
    fn standing_still_survives_and_is_rewarded_below_walking() {
        let mut env = env(4);
        let zero = vec![0.0; 4 * ACT];
        let mut total = 0.0;
        for _ in 0..250 {
            let r = env.step(&zero);
            assert!(
                r.terminated.iter().all(|&t| !t),
                "fell while standing still"
            );
            total += r.reward.iter().sum::<f32>() / 4.0;
        }
        // Standing still gets the speed term at error 0.5: exp(-2.5) ≈ 0.08 per step, minus
        // small penalties. Clearly positive but far below the ~1 per step of walking well.
        let per_step = total / 250.0;
        assert!(
            (0.0..0.2).contains(&per_step),
            "reward per step while standing: {per_step}"
        );
    }

    #[test]
    fn observations_have_expected_meaning() {
        let env = env(2);
        let o = &env.obs[..OBS];
        // Standing level: gravity points straight down in the torso frame.
        assert!((o[2] + 1.0).abs() < 0.05, "gravity z = {}", o[2]);
        assert!(o.iter().all(|x| x.is_finite()));
    }

    #[test]
    fn random_actions_never_produce_nan() {
        let mut env = env(8);
        let mut x = 0.3_f32;
        for _ in 0..300 {
            // Wild actions: deterministic pseudo-random in [-1, 1].
            let actions: Vec<f32> = (0..8 * ACT)
                .map(|_| {
                    x = (x * 3.7 + 0.1).fract();
                    2.0 * x - 1.0
                })
                .collect();
            env.step(&actions);
            assert!(env.obs.iter().all(|v| v.is_finite()), "NaN in observations");
        }
        assert!(env.obs.iter().all(|v| v.abs() < 100.0));
    }

    #[test]
    fn a_fall_terminates_and_resets_the_env() {
        // Tip env 0 upside down: the next step must end its episode and put it back standing.
        let mut env = env(2);
        let (mut q, mut v) = (vec![0.0; 2 * NQ], vec![0.0; 2 * NV]);
        env.sim.get_state(&mut q, &mut v);
        q[3..7].copy_from_slice(&[0.0, 1.0, 0.0, 0.0]); // 180° about x
        env.sim.set_state(&q, &v);
        let r = env.step(&[0.0; 2 * ACT]).clone();
        assert!(r.terminated[0] && !r.terminated[1]);
        assert!(r.reward[0] < -1.0, "fall penalty missing: {}", r.reward[0]);
        assert!((env.obs[2] + 1.0).abs() < 0.1, "env 0 not reset upright");
    }
}
