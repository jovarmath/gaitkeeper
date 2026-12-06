//! Learning environments: write a [`Task`], and [`VecEnv`] runs it in thousands of copies of
//! any robot on any [`BatchSim`] backend (CPU or GPU).
//!
//! A task decides four things; everything else (stepping, kinematics, episode resets, time
//! limits) is done here:
//!
//! | `Task` method   | Question it answers |
//! |-----------------|---------------------|
//! | `apply_action`  | How do the policy's numbers in [-1, 1] drive the motors (`ctrl`)? |
//! | `observe`       | What does the policy see? |
//! | `evaluate`      | How good was this step (reward), and did the episode end (fell)? |
//! | `reset`         | Where does a new episode start? |
//!
//! See `tasks::walk` for a full example, and `examples/cartpole.rs` for one built from a URDF.

use crate::math::{Vec3, add, cross, quat_rotate};
use crate::physics::kinematics::{fwd_position, fwd_velocity};
use crate::train::batch::BatchSim;
use crate::train::randomize::Randomization;
use crate::train::realism::{EnvRealism, Realism};
use crate::{Data, Model};
use rayon::prelude::*;

/// What a task can look at: the robot's state *after* a control step, with kinematics done.
pub struct Ctx<'a> {
    pub model: &'a Model,
    /// `qpos`, `qvel`, `ctrl`, plus body poses (`xpos`, `xquat`), velocities (`cvel`) and
    /// collision-sphere positions (`sphere_xpos`). Forces are not computed.
    pub data: &'a Data,
    /// The action just applied (clamped to [-1, 1]); zeros right after a reset.
    pub action: &'a [f32],
    /// The action before that.
    pub prev_action: &'a [f32],
    /// Policy steps since the episode started (1 after the first step).
    pub step: u32,
    /// Seconds per policy step.
    pub control_dt: f64,
}

impl Ctx<'_> {
    /// Seconds since the episode started.
    pub fn time(&self) -> f64 {
        self.step as f64 * self.control_dt
    }

    /// A world vector `v` seen from body `b`'s frame.
    pub fn to_body_frame(&self, b: usize, v: Vec3) -> Vec3 {
        let q = self.data.xquat[b];
        quat_rotate([q[0], -q[1], -q[2], -q[3]], v)
    }

    /// World "down" seen from body `b`: (0, 0, −1) when it is level. Tells a policy its tilt.
    pub fn gravity_in_body(&self, b: usize) -> Vec3 {
        self.to_body_frame(b, [0.0, 0.0, -1.0])
    }

    /// World velocity of a point fixed to body `b`, given in world coordinates.
    pub fn point_velocity(&self, b: usize, world_point: Vec3) -> Vec3 {
        let v = self.data.cvel[b]; // [ω; velocity of the point at the world origin]
        add([v[3], v[4], v[5]], cross([v[0], v[1], v[2]], world_point))
    }

    /// Angular velocity of body `b` in the world frame.
    pub fn angular_velocity(&self, b: usize) -> Vec3 {
        let v = self.data.cvel[b];
        [v[0], v[1], v[2]]
    }

    /// World velocity of collision sphere `s`'s centre.
    pub fn sphere_velocity(&self, s: usize) -> Vec3 {
        self.point_velocity(self.model.spheres.body[s], self.data.sphere_xpos[s])
    }

    /// Gap between sphere `s` and whatever is under it: ground, terrain or objects
    /// (negative = pressed in).
    pub fn sphere_clearance(&self, s: usize) -> f64 {
        crate::collision::sphere_clearance(self.model, self.data, s)
    }

    /// Is sphere `s` touching anything (within 2 mm)?
    pub fn in_contact(&self, s: usize) -> bool {
        self.sphere_clearance(s) < 2e-3
    }

    /// The torque (or force) actuator `i` applied at its joint or tendon in the last
    /// `forward`: `gear · actuator_force`.
    pub fn actuator_force(&self, i: usize) -> f64 {
        self.model.actuators.gear[i] * self.data.actuator_force[i]
    }
}

/// The result of `Task::evaluate` for one step.
#[derive(Debug, Clone, Copy, Default)]
pub struct Outcome {
    pub reward: f32,
    /// The episode really ended (fell, failed, succeeded...): no future reward.
    pub terminated: bool,
}

/// A small, fast random number generator (SplitMix64). Each env has its own.
#[derive(Debug, Clone)]
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Self {
        Self(seed ^ 0x9E37_79B9_7F4A_7C15)
    }
    /// Uniform in [0, 1).
    pub fn uniform(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        (z >> 11) as f64 / (1u64 << 53) as f64
    }
    /// Uniform in [lo, hi).
    pub fn range(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * self.uniform()
    }
    /// Standard normal (Box–Muller).
    pub fn normal(&mut self) -> f64 {
        let u = self.uniform().max(1e-300);
        (-2.0 * u.ln()).sqrt() * (2.0 * std::f64::consts::PI * self.uniform()).cos()
    }
}

/// A learning task for one robot. Implement this to make your own environment.
///
/// All methods see one env at a time and run in parallel across envs, so a task must be
/// `Sync` (plain settings are). Anything that changes during an episode goes in `State`.
pub trait Task: Sync {
    /// Per-env memory kept between steps (e.g. how long each foot has been in the air).
    /// Use `()` if you need none.
    type State: Clone + Send + Sync + Default;

    fn obs_size(&self) -> usize;
    /// Number of policy outputs (often `model.nu()`).
    fn action_size(&self) -> usize;
    /// Physics steps per policy step.
    fn substeps(&self) -> usize {
        20
    }
    /// Episode length (policy steps) before a timeout.
    fn max_episode_steps(&self) -> u32 {
        1000
    }
    /// How noisy each observation element is, relative to `Realism`'s sensing noise and
    /// bias: 1 for a plain sensor reading, 0 for something exact (a command, a phase
    /// clock), more for a poor sensor. Only used with `VecEnv::realism`.
    fn obs_noise(&self) -> Vec<f32> {
        vec![1.0; self.obs_size()]
    }
    /// Names of extra numbers `evaluate` reports for logging (e.g. "speed").
    fn info_names(&self) -> Vec<String> {
        Vec::new()
    }

    /// Start a new episode: `qpos` comes filled with `model.qpos0` and `qvel` with zeros;
    /// change them (e.g. randomize), and reset `state`.
    fn reset(
        &self,
        model: &Model,
        rng: &mut Rng,
        qpos: &mut [f64],
        qvel: &mut [f64],
        state: &mut Self::State,
    );

    /// Turn an action (`action_size` values, clamped to [-1, 1]) into actuator commands.
    fn apply_action(&self, model: &Model, action: &[f32], ctrl: &mut [f64]);

    /// Write the observation (`obs_size` values).
    fn observe(&self, ctx: &Ctx, state: &Self::State, obs: &mut [f32]);

    /// Score the step that just happened, and update `state`. `info` has one slot per
    /// `info_names` entry.
    fn evaluate(&self, ctx: &Ctx, state: &mut Self::State, info: &mut [f32]) -> Outcome;
}

/// One step's results, one entry per env.
#[derive(Debug, Clone, Default)]
pub struct StepResult {
    pub reward: Vec<f32>,
    /// The episode really ended (no future reward).
    pub terminated: Vec<bool>,
    /// The episode hit the time limit: cut off while the robot was still fine.
    pub truncated: Vec<bool>,
    /// `n_envs * info_names.len()` extra numbers from `Task::evaluate`.
    pub info: Vec<f32>,
}

/// Per-env bookkeeping.
#[derive(Clone)]
struct Slot<St> {
    data: Data,
    state: St,
    step: u32,
    action: Vec<f32>,
    prev_action: Vec<f32>,
    rng: Rng,
    outcome: Outcome,
    truncated: bool,
    info: Vec<f32>,
    /// Seconds until the next random push.
    next_push: f64,
    /// This episode's sensor and actuator imperfections.
    real: EnvRealism,
}

/// Many copies of a task, stepped together. This is what the RL code trains on.
pub struct VecEnv<S: BatchSim, T: Task> {
    pub sim: S,
    pub task: T,
    /// Current observation of every env, `n_envs * obs_size`. Ready after `new` and `step`.
    pub obs: Vec<f32>,
    /// For envs truncated in the last `step`: their observation *before* the reset, so the
    /// learner can estimate what the rest of the episode would have been worth (exact,
    /// without `realism`'s imperfections).
    pub final_obs: Vec<f32>,
    /// `obs` as the task computed it, before `realism`'s noise and delays (equal to `obs`
    /// without them): for a critic that may see the truth (asymmetric actor-critic).
    pub clean_obs: Vec<f32>,
    result: StepResult,
    slots: Vec<Slot<T::State>>,
    qpos: Vec<f64>,
    qvel: Vec<f64>,
    ctrl: Vec<f64>,
    n_info: usize,
    randomization: Option<Randomization>,
    realism: Option<Realism>,
    noise_scale: Vec<f32>,
}

impl<S: BatchSim, T: Task> VecEnv<S, T> {
    /// Wrap a batch of the task's robot, and start an episode in every env.
    pub fn new(mut sim: S, task: T, seed: u64) -> Self {
        let model = sim.model().clone();
        let n = sim.n_envs();
        let (nq, nv, nu) = (model.nq(), model.nv(), model.nu());
        let (no, na, n_info) = (task.obs_size(), task.action_size(), task.info_names().len());
        let noise_scale = task.obs_noise();
        let mut root = Rng::new(seed);
        let slots = (0..n)
            .map(|e| Slot {
                data: Data::new(&model),
                state: T::State::default(),
                step: 0,
                action: vec![0.0; na],
                prev_action: vec![0.0; na],
                rng: Rng::new(
                    seed.wrapping_mul(0x2545_F491_4F6C_DD1D)
                        ^ (e as u64)
                        ^ (root.uniform().to_bits()),
                ),
                outcome: Outcome::default(),
                truncated: false,
                info: vec![0.0; n_info],
                next_push: f64::INFINITY,
                real: EnvRealism::default(),
            })
            .collect();
        sim.step(0);
        let mut env = Self {
            sim,
            obs: vec![0.0; n * no],
            final_obs: vec![0.0; n * no],
            clean_obs: vec![0.0; n * no],
            result: StepResult {
                reward: vec![0.0; n],
                terminated: vec![false; n],
                truncated: vec![false; n],
                info: vec![0.0; n * n_info],
            },
            slots,
            qpos: vec![0.0; n * nq],
            qvel: vec![0.0; n * nv],
            ctrl: vec![0.0; n * nu],
            task,
            n_info,
            randomization: None,
            realism: None,
            noise_scale,
        };
        let all: Vec<usize> = (0..n).collect();
        env.reset(&all);
        // Spread episode starts out, so not every env times out on the same step.
        let max = env.task.max_episode_steps();
        for s in &mut env.slots {
            s.step = (s.rng.uniform() * max as f64) as u32;
        }
        env.observe_all();
        env
    }

    pub fn n_envs(&self) -> usize {
        self.slots.len()
    }

    /// Train with imperfect sensing and actuation (see `realism`): noise, bias, delays and
    /// dropouts on observations, late and noisy commands. Restarts every episode.
    pub fn realism(&mut self, r: Realism) -> Result<(), String> {
        if self.noise_scale.len() != self.task.obs_size() {
            return Err("Task::obs_noise must have obs_size entries".into());
        }
        if let Some(a) = r.actuation
            && a.delay[0].max(a.delay[1]) > self.task.substeps()
        {
            return Err(format!(
                "command delay up to {} physics steps: more than one control step ({})",
                a.delay[0].max(a.delay[1]),
                self.task.substeps()
            ));
        }
        self.realism = Some(r);
        let all: Vec<usize> = (0..self.n_envs()).collect();
        self.reset(&all);
        Ok(())
    }

    /// Train on varied robots and worlds (see `randomize`): from now on every episode
    /// starts on a new variant of the model, and pushes come as `r.push` says. Restarts
    /// every episode. Fails if the backend can't run per-env variants.
    pub fn randomize(&mut self, r: Randomization) -> Result<(), String> {
        if r.changes_model() {
            self.sim.set_env_model(0, None)?;
        }
        self.randomization = Some(r);
        let all: Vec<usize> = (0..self.n_envs()).collect();
        self.reset(&all);
        Ok(())
    }

    pub fn model(&self) -> &Model {
        self.sim.model()
    }

    /// Seconds per policy step.
    pub fn control_dt(&self) -> f64 {
        self.model().timestep * self.task.substeps() as f64
    }

    /// The full state of env `e` after the last step, kinematics included (for drawing,
    /// debugging, or your own metrics).
    pub fn data(&self, e: usize) -> &Data {
        &self.slots[e].data
    }

    /// The task's memory of env `e`.
    pub fn state(&self, e: usize) -> &T::State {
        &self.slots[e].state
    }

    /// Apply `actions` (`n_envs * action_size`) for one policy step.
    pub fn step(&mut self, actions: &[f32]) -> &StepResult {
        let (n, na) = (self.n_envs(), self.task.action_size());
        let (no, ni) = (self.task.obs_size(), self.n_info);
        assert_eq!(
            actions.len(),
            n * na,
            "actions must be n_envs * action_size"
        );
        let model = self.sim.model().clone();
        let nu = model.nu();

        // 1. Actions → actuator commands → physics.
        let task = &self.task;
        let act = self.realism.and_then(|r| r.actuation);
        self.slots.par_iter_mut().enumerate().for_each(|(e, s)| {
            std::mem::swap(&mut s.prev_action, &mut s.action);
            for (a, &x) in s.action.iter_mut().zip(&actions[e * na..(e + 1) * na]) {
                *a = if x.is_finite() {
                    x.clamp(-1.0, 1.0)
                } else {
                    0.0
                };
            }
            s.real.prev_ctrl.clone_from(&s.data.ctrl);
            match act.filter(|a| a.noise > 0.0) {
                Some(a) => {
                    let noisy: Vec<f32> = s
                        .action
                        .iter()
                        .map(|&x| (x + (a.noise * s.rng.normal()) as f32).clamp(-1.0, 1.0))
                        .collect();
                    task.apply_action(&model, &noisy, &mut s.data.ctrl);
                }
                None => task.apply_action(&model, &s.action, &mut s.data.ctrl),
            }
        });
        let sub = task.substeps();
        // Late commands: each env's new command starts at its own physics step, so the
        // batch runs in pieces between those moments.
        let mut points: Vec<usize> = self
            .slots
            .iter()
            .map(|s| s.real.act_delay)
            .filter(|&d| d > 0 && d < sub)
            .collect();
        let late = self.slots.iter().any(|s| s.real.act_delay > 0);
        points.push(sub);
        points.sort_unstable();
        points.dedup();
        let mut t = 0;
        for p in points {
            for (e, s) in self.slots.iter().enumerate() {
                let c = if late && t < s.real.act_delay {
                    &s.real.prev_ctrl
                } else {
                    &s.data.ctrl
                };
                self.ctrl[e * nu..(e + 1) * nu].copy_from_slice(c);
            }
            self.sim.set_ctrl(&self.ctrl);
            self.sim.step(p - t);
            t = p;
        }
        self.sim.get_state(&mut self.qpos, &mut self.qvel);

        // Random pushes: a sudden change of the base's velocity.
        let (nq, nv) = (model.nq(), model.nv());
        if let Some(p) = self.randomization.as_ref().and_then(|r| r.push) {
            let dt = self.control_dt();
            let mut pushed = Vec::new();
            for (e, s) in self.slots.iter_mut().enumerate() {
                s.next_push -= dt;
                if s.next_push <= 0.0 {
                    s.next_push = s.rng.range(p.interval[0], p.interval[1]);
                    let dv = Randomization::push_velocity(&model, &p, &mut s.rng);
                    for (v, d) in self.qvel[e * nv..(e + 1) * nv].iter_mut().zip(dv) {
                        *v += d;
                    }
                    pushed.push(e);
                }
            }
            if !pushed.is_empty() {
                let q: Vec<f64> = pushed
                    .iter()
                    .flat_map(|&e| self.qpos[e * nq..(e + 1) * nq].to_vec())
                    .collect();
                let v: Vec<f64> = pushed
                    .iter()
                    .flat_map(|&e| self.qvel[e * nv..(e + 1) * nv].to_vec())
                    .collect();
                self.sim.reset_envs(&pushed, &q, &v);
            }
        }

        // 2. Score every env, in parallel.
        let (dt, max) = (self.control_dt(), task.max_episode_steps());
        let (qpos, qvel) = (&self.qpos, &self.qvel);
        self.slots
            .par_iter_mut()
            .zip(self.final_obs.par_chunks_mut(no))
            .enumerate()
            .for_each(|(e, (s, final_obs))| {
                s.data.qpos.copy_from_slice(&qpos[e * nq..(e + 1) * nq]);
                s.data.qvel.copy_from_slice(&qvel[e * nv..(e + 1) * nv]);
                kinematics(&model, &mut s.data);
                s.step += 1;
                let ctx = Ctx {
                    model: &model,
                    data: &s.data,
                    action: &s.action,
                    prev_action: &s.prev_action,
                    step: s.step,
                    control_dt: dt,
                };
                let mut out = task.evaluate(&ctx, &mut s.state, &mut s.info);
                let finite = s
                    .data
                    .qpos
                    .iter()
                    .chain(&s.data.qvel)
                    .all(|x| x.is_finite());
                if !finite {
                    // The simulation blew up: end the episode, never pass NaN to the learner.
                    out = Outcome {
                        reward: -1.0,
                        terminated: true,
                    };
                }
                s.outcome = out;
                s.truncated = !out.terminated && s.step >= max;
                if s.truncated {
                    task.observe(&ctx, &s.state, final_obs);
                }
            });

        // 3. Restart finished episodes.
        let mut done = Vec::new();
        for (e, s) in self.slots.iter().enumerate() {
            self.result.reward[e] = s.outcome.reward;
            self.result.terminated[e] = s.outcome.terminated;
            self.result.truncated[e] = s.truncated;
            self.result.info[e * ni..(e + 1) * ni].copy_from_slice(&s.info);
            if s.outcome.terminated || s.truncated {
                done.push(e);
            }
        }
        self.restart(&done);
        self.observe_all();
        &self.result
    }

    /// Put the listed envs at the start of a new episode (`obs` shows their new start).
    pub fn reset(&mut self, envs: &[usize]) {
        self.restart(envs);
        self.observe_all();
    }

    /// `reset` without observing (`step` observes everything afterwards anyway).
    fn restart(&mut self, envs: &[usize]) {
        if envs.is_empty() {
            return;
        }
        let model = self.sim.model().clone();
        let (nq, nv) = (model.nq(), model.nv());
        let mut q = Vec::with_capacity(envs.len() * nq);
        let mut v = Vec::with_capacity(envs.len() * nv);
        let mut variants = Vec::new();
        for &e in envs {
            let s = &mut self.slots[e];
            s.data.qpos.copy_from_slice(&model.qpos0);
            s.data.qvel.fill(0.0);
            s.state = T::State::default();
            self.task.reset(
                &model,
                &mut s.rng,
                &mut s.data.qpos,
                &mut s.data.qvel,
                &mut s.state,
            );
            if let Some(r) = &self.realism {
                s.real.reset(
                    r,
                    &self.noise_scale,
                    self.task.substeps(),
                    model.nu(),
                    &mut s.rng,
                );
            }
            if let Some(r) = &self.randomization {
                if r.changes_model() {
                    variants.push((e, r.sample(&model, &mut s.rng)));
                }
                if let Some(p) = r.push {
                    s.next_push = s.rng.range(p.interval[0], p.interval[1]);
                }
            }
            s.step = 0;
            s.action.fill(0.0);
            s.prev_action.fill(0.0);
            kinematics(&model, &mut s.data);
            q.extend_from_slice(&s.data.qpos);
            v.extend_from_slice(&s.data.qvel);
        }
        self.sim.reset_envs(envs, &q, &v);
        for (e, m) in variants {
            self.sim
                .set_env_model(e, Some(m))
                .expect("the backend took variants in `randomize`");
        }
    }

    fn observe_all(&mut self) {
        let no = self.task.obs_size();
        let model = self.sim.model();
        let task = &self.task;
        let dt = model.timestep * task.substeps() as f64;
        let sensing = self.realism.and_then(|r| r.sensing);
        let scale = &self.noise_scale;
        self.obs
            .par_chunks_mut(no)
            .zip(self.clean_obs.par_chunks_mut(no))
            .zip(self.slots.par_iter_mut())
            .for_each(|((obs, clean), s)| {
                let ctx = Ctx {
                    model,
                    data: &s.data,
                    action: &s.action,
                    prev_action: &s.prev_action,
                    step: s.step,
                    control_dt: dt,
                };
                task.observe(&ctx, &s.state, obs);
                clean.copy_from_slice(obs);
                if let Some(sn) = &sensing {
                    s.real.sense(sn, scale, obs, &mut s.rng);
                }
            });
    }
}

/// Positions, velocities and sphere positions from `qpos` / `qvel`.
/// Positions, velocities and collision spheres from `qpos`/`qvel`: what `Ctx` promises.
pub(crate) fn kinematics(model: &Model, data: &mut Data) {
    fwd_position(model, data);
    fwd_velocity(model, data);
    for s in 0..model.spheres.body.len() {
        data.sphere_xpos[s] = crate::io::urdf::sphere_world_pos(model, data, s);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::CpuBatch;
    use crate::models::pendulum_chain;

    /// Minimal task: swing a motorized pendulum; reward = −angle².
    struct Swing;
    impl Task for Swing {
        type State = u32; // counts steps, to check state is kept and reset
        fn obs_size(&self) -> usize {
            2
        }
        fn action_size(&self) -> usize {
            1
        }
        fn max_episode_steps(&self) -> u32 {
            10
        }
        fn info_names(&self) -> Vec<String> {
            vec!["angle".into()]
        }
        fn reset(&self, _: &Model, rng: &mut Rng, qpos: &mut [f64], _: &mut [f64], _: &mut u32) {
            qpos[0] = rng.range(-0.5, 0.5);
        }
        fn apply_action(&self, _: &Model, a: &[f32], ctrl: &mut [f64]) {
            ctrl[0] = a[0] as f64;
        }
        fn observe(&self, ctx: &Ctx, _: &u32, obs: &mut [f32]) {
            obs[0] = ctx.data.qpos[0] as f32;
            obs[1] = ctx.data.qvel[0] as f32;
        }
        fn evaluate(&self, ctx: &Ctx, n: &mut u32, info: &mut [f32]) -> Outcome {
            *n += 1;
            let q = ctx.data.qpos[0];
            info[0] = q as f32;
            Outcome {
                reward: -(q * q) as f32,
                terminated: q.abs() > 3.0,
            }
        }
    }

    fn swing_env(n: usize) -> VecEnv<CpuBatch, Swing> {
        let mut model = pendulum_chain(1, 1e-3);
        model.add_motor(0, 1.0, 50.0);
        VecEnv::new(CpuBatch::new(model, n), Swing, 7)
    }

    #[test]
    fn randomized_envs_run_their_own_variants() {
        let mut env = swing_env(4);
        let base = env.model().clone();
        env.randomize(Randomization {
            mass: Some([0.5, 1.5]),
            damping: Some([0.5, 2.0]),
            ..Default::default()
        })
        .unwrap();
        let mass = |env: &VecEnv<CpuBatch, Swing>, e: usize| env.sim.env_model(e).bodies.mass[1];
        let before: Vec<f64> = (0..4).map(|e| mass(&env, e)).collect();
        assert!(before.iter().all(|&m| m != base.bodies.mass[1]));
        assert!(before[0] != before[1] && before[1] != before[2]);
        // A new episode, a new variant.
        env.reset(&[2]);
        assert_ne!(mass(&env, 2), before[2]);
        assert_eq!(mass(&env, 1), before[1]);
        // The variant is what is simulated: from the same state with the same push, the
        // envs end up in different places.
        env.sim.set_state(&[0.3; 4], &[0.0; 4]);
        env.step(&[0.5; 4]);
        let (mut q, mut v) = ([0.0; 4], [0.0; 4]);
        env.sim.get_state(&mut q, &mut v);
        assert!(q[0] != q[1] && q[1] != q[3], "{q:?}");
    }

    /// A free ball in zero gravity: only pushes move it.
    struct Float;
    impl Task for Float {
        type State = ();
        fn obs_size(&self) -> usize {
            1
        }
        fn action_size(&self) -> usize {
            0
        }
        fn reset(&self, _: &Model, _: &mut Rng, _: &mut [f64], _: &mut [f64], _: &mut ()) {}
        fn apply_action(&self, _: &Model, _: &[f32], _: &mut [f64]) {}
        fn observe(&self, ctx: &Ctx, _: &(), obs: &mut [f32]) {
            obs[0] = ctx.data.qvel[0] as f32;
        }
        fn evaluate(&self, _: &Ctx, _: &mut (), _: &mut [f32]) -> Outcome {
            Outcome::default()
        }
    }

    #[test]
    fn pushes_kick_the_base_now_and_then() {
        let mut model = Model::new(1e-3);
        model.gravity = [0.0; 3];
        let b = model.add_body(
            "ball",
            crate::WORLD,
            crate::BodyDesc {
                mass: 1.0,
                inertia: [0.01; 3],
                ..Default::default()
            },
        );
        model.add_joint(b, crate::JointKind::Free, [0.0, 0.0, 1.0]);
        let mut env = VecEnv::new(CpuBatch::new(model, 3), Float, 5);
        let push = crate::train::randomize::Push {
            interval: [0.05, 0.05],
            speed: 1.0,
            spin: 0.0,
        };
        env.randomize(Randomization {
            push: Some(push),
            ..Default::default()
        })
        .unwrap();
        assert!(
            env.sim
                .envs
                .iter()
                .all(|d| d.qvel.iter().all(|&v| v == 0.0))
        );
        // 0.02 s a step: the first push lands on step 3, the second on step 5.
        for _ in 0..3 {
            env.step(&[]);
        }
        let mut q = vec![0.0; 3 * 7];
        let mut v = vec![0.0; 3 * 6];
        env.sim.get_state(&mut q, &mut v);
        for e in 0..3 {
            let h = v[e * 6].hypot(v[e * 6 + 1]);
            assert!(h > 0.0 && h <= 1.0, "env {e}: {h}");
            assert_eq!(v[e * 6 + 2], 0.0, "pushes are horizontal");
        }
    }

    #[test]
    fn late_commands_start_at_their_physics_step() {
        use crate::train::realism::{Actuation, Realism};
        let mut env = swing_env(2);
        let model = env.model().clone();
        env.realism(Realism {
            sensing: None,
            actuation: Some(Actuation {
                delay: [7, 7],
                noise: 0.0,
            }),
        })
        .unwrap();
        env.reset(&[0, 1]);
        env.sim.set_state(&[0.2, 0.2], &[0.0, 0.0]);
        env.sim.envs.iter_mut().for_each(|d| d.ctrl[0] = 0.0);
        env.slots.iter_mut().for_each(|s| s.data.ctrl[0] = 0.0);
        env.step(&[1.0, 1.0]);
        // By hand: the old command (0) for 7 steps, then the new one (1) for 13.
        let mut d = Data::new(&model);
        d.qpos[0] = 0.2;
        for k in 0..20 {
            d.ctrl[0] = if k < 7 { 0.0 } else { 1.0 };
            crate::step(&model, &mut d);
        }
        let (mut q, mut v) = ([0.0; 2], [0.0; 2]);
        env.sim.get_state(&mut q, &mut v);
        assert_eq!(q[0], d.qpos[0]);
        assert_eq!(v[1], d.qvel[0]);
        // And it differs from no delay.
        let mut d0 = Data::new(&model);
        d0.qpos[0] = 0.2;
        d0.ctrl[0] = 1.0;
        for _ in 0..20 {
            crate::step(&model, &mut d0);
        }
        assert_ne!(q[0], d0.qpos[0]);
    }

    #[test]
    fn late_readings_are_the_last_steps_truth() {
        use crate::train::realism::{Realism, Sensing};
        let mut env = swing_env(2);
        env.realism(Realism {
            sensing: Some(Sensing {
                noise: 0.0,
                bias: 0.0,
                delay: [1, 1],
                dropout: 0.0,
            }),
            actuation: None,
        })
        .unwrap();
        let mut prev = env.clean_obs.clone();
        for _ in 0..5 {
            env.step(&[0.7, -0.7]);
            assert_eq!(env.obs, prev);
            assert_ne!(env.obs, env.clean_obs);
            prev = env.clean_obs.clone();
        }
    }

    #[test]
    fn episodes_time_out_reset_and_keep_state() {
        let mut env = swing_env(3);
        let mut truncations = 0;
        for _ in 0..25 {
            let r = env.step(&[0.0; 3]).clone();
            assert!(r.reward.iter().all(|x| x.is_finite() && *x <= 0.0));
            assert_eq!(r.info.len(), 3);
            for e in 0..3 {
                if r.truncated[e] {
                    truncations += 1;
                    // final_obs holds the state before the reset; obs the new start.
                    assert_ne!(env.final_obs[e * 2], env.obs[e * 2]);
                    assert_eq!(*env.state(e), 0);
                }
                assert!(*env.state(e) <= 10);
            }
        }
        assert!(
            truncations >= 3,
            "each env times out at least once in 25 steps"
        );
    }

    #[test]
    fn actions_drive_the_motor_and_are_clamped() {
        let mut env = swing_env(3);
        env.reset(&[0, 1, 2]); // episode clocks at 0: no timeout during the 5 steps
        env.sim.set_state(&[0.0; 3], &[0.0; 3]); // all hanging straight down, at rest
        for _ in 0..5 {
            env.step(&[5.0, -5.0, 0.0]); // clamped to ±1 N·m
        }
        assert_eq!(env.data(0).ctrl[0], 1.0);
        assert_eq!(env.data(1).ctrl[0], -1.0);
        let angle = |e: usize| env.obs[e * 2];
        assert!(
            angle(0) > 0.01 && angle(1) < -0.01,
            "{} {}",
            angle(0),
            angle(1)
        );
        assert!(angle(2).abs() < 1e-6, "no torque: stays down");
    }

    #[test]
    fn rng_is_uniform_and_normal() {
        let mut r = Rng::new(1);
        let n = 20000;
        let m: f64 = (0..n).map(|_| r.uniform()).sum::<f64>() / n as f64;
        assert!((m - 0.5).abs() < 0.01);
        let xs: Vec<f64> = (0..n).map(|_| r.normal()).collect();
        let mean = xs.iter().sum::<f64>() / n as f64;
        let var = xs.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / n as f64;
        assert!(
            mean.abs() < 0.03 && (var - 1.0).abs() < 0.05,
            "{mean} {var}"
        );
    }
}
