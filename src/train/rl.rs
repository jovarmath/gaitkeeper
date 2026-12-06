//! PPO (Proximal Policy Optimization) with Burn, for any `VecEnv` (any robot, any `Task`).
//! Enable with `--features rl`.
//!
//! One training iteration:
//! 1. **Rollout**: run the policy in every env for `horizon` steps, storing what happened.
//! 2. **Advantages (GAE)**: for each action, how much better it turned out than the critic
//!    expected. Positive → make that action more likely.
//! 3. **Update**: a few epochs of minibatch gradient steps on the clipped PPO loss, which
//!    stops the policy from changing too much in one iteration.

use crate::train::batch::BatchSim;
use crate::train::envs::{Task, VecEnv};
use burn::module::Param;
use burn::nn::{Linear, LinearConfig};
use burn::optim::{
    AdamConfig, GradientsParams, ModuleOptimizer, grad_clipping::GradientClippingConfig,
};
use burn::prelude::*;
use burn::tensor::{Distribution, activation::elu};
use std::time::Instant;

// ---------------------------------------------------------------------------
// Network
// ---------------------------------------------------------------------------

/// Actor (policy) and critic (value) networks. The policy is a Gaussian: the actor gives the
/// mean action, and a learned per-action `log_std` gives the exploration noise.
#[derive(Module, Debug)]
pub struct ActorCritic {
    actor: Vec<Linear>,
    critic: Vec<Linear>,
    log_std: Param<Tensor<1>>,
}

impl ActorCritic {
    pub fn new(obs: usize, act: usize, hidden: &[usize], init_std: f64, device: &Device) -> Self {
        let mlp = |out: usize| {
            let sizes: Vec<usize> = std::iter::once(obs)
                .chain(hidden.iter().copied())
                .chain([out])
                .collect();
            sizes
                .windows(2)
                .map(|w| LinearConfig::new(w[0], w[1]).init(device))
                .collect()
        };
        let log_std = Tensor::<1>::full([act], init_std.ln(), device);
        Self {
            actor: mlp(act),
            critic: mlp(1),
            log_std: Param::from_tensor(log_std),
        }
    }

    fn run<const D: usize>(layers: &[Linear], x: Tensor<D>) -> Tensor<D> {
        let last = layers.len() - 1;
        layers.iter().enumerate().fold(x, |x, (i, l)| {
            let y = l.forward(x);
            if i < last { elu(y, 1.0) } else { y }
        })
    }

    /// Mean action for each observation: `[.., obs]` → `[.., act]`.
    pub fn action_mean<const D: usize>(&self, obs: Tensor<D>) -> Tensor<D> {
        Self::run(&self.actor, obs)
    }

    /// Predicted future reward: `[.., obs]` → `[.., 1]`.
    pub fn value<const D: usize>(&self, obs: Tensor<D>) -> Tensor<D> {
        Self::run(&self.critic, obs)
    }

    pub fn log_std(&self) -> Tensor<1> {
        self.log_std.val()
    }
}

/// Log-probability of `actions` under a Gaussian with `mean` and `log_std`, summed over
/// action dimensions (the last one): `[.., act]` → `[.., 1]`.
fn gaussian_log_prob<const D: usize>(
    actions: Tensor<D>,
    mean: Tensor<D>,
    log_std: Tensor<1>,
) -> Tensor<D> {
    let act = log_std.dims()[0];
    let log_std = log_std.unsqueeze::<D>(); // [1, .., ACT], broadcast over the batch
    let z = (actions - mean) / log_std.clone().exp();
    (z.square().mul_scalar(-0.5) - log_std)
        .sum_dim(D - 1)
        .sub_scalar(act as f64 * 0.5 * (2.0 * std::f64::consts::PI).ln())
}

/// Split a minibatch `[rows, cols]` into `[chunks, rows / chunks, cols]`.
///
/// Why: in the backward pass every weight gradient is `Xᵀ·δ`, a matmul that sums over all
/// rows. GPU matmul kernels parallelize that long sum poorly (few output tiles, one long
/// loop each). As a batch of chunks, each chunk's product runs in parallel and Burn adds
/// them up ("split-K"). Same math, ~3× faster updates here.
fn chunked(t: Tensor<2>, chunks: usize) -> Tensor<3> {
    let [rows, cols] = t.dims();
    t.reshape([chunks, rows / chunks, cols])
}

/// Largest of a few chunk counts that divides `rows`.
fn chunk_count(rows: usize) -> usize {
    [12, 8, 6, 4, 3, 2]
        .into_iter()
        .find(|&c| rows.is_multiple_of(c))
        .unwrap_or(1)
}

// ---------------------------------------------------------------------------
// Observation normalization
// ---------------------------------------------------------------------------

/// Running mean / variance of observations, so every input reaches the network at a similar
/// scale. Updated from rollout data, frozen at evaluation time.
#[derive(Debug, Clone)]
pub struct ObsNorm {
    pub mean: Vec<f64>,
    pub var: Vec<f64>,
    pub count: f64,
}

impl ObsNorm {
    pub fn new(obs: usize) -> Self {
        Self {
            mean: vec![0.0; obs],
            var: vec![1.0; obs],
            count: 1e-4,
        }
    }

    pub fn dim(&self) -> usize {
        self.mean.len()
    }

    /// Merge the statistics of a batch (`n * dim`) in (parallel Welford update).
    pub fn update(&mut self, batch: &[f32]) {
        let d = self.dim();
        let n = (batch.len() / d) as f64;
        for i in 0..d {
            let col = batch.iter().skip(i).step_by(d).map(|&x| x as f64);
            let mean = col.clone().sum::<f64>() / n;
            let var = col.map(|x| (x - mean).powi(2)).sum::<f64>() / n;
            let total = self.count + n;
            let delta = mean - self.mean[i];
            self.mean[i] += delta * n / total;
            self.var[i] =
                (self.var[i] * self.count + var * n + delta * delta * self.count * n / total)
                    / total;
        }
        self.count += n;
    }

    /// Normalize in place, clipped to ±5 standard deviations.
    pub fn apply(&self, obs: &mut [f32]) {
        let d = self.dim();
        for (k, x) in obs.iter_mut().enumerate() {
            let i = k % d;
            *x = (((*x as f64 - self.mean[i]) / (self.var[i] + 1e-8).sqrt()).clamp(-5.0, 5.0))
                as f32;
        }
    }

    pub fn save(&self, path: &str) -> std::io::Result<()> {
        let line = |v: &[f64]| {
            v.iter()
                .map(|x| x.to_string())
                .collect::<Vec<_>>()
                .join(" ")
        };
        std::fs::write(
            path,
            format!(
                "{}\n{}\n{}\n",
                line(&self.mean),
                line(&self.var),
                self.count
            ),
        )
    }

    pub fn load(path: &str) -> std::io::Result<Self> {
        let text = std::fs::read_to_string(path)?;
        let mut lines = text.lines();
        let mut parse = || -> Vec<f64> {
            lines
                .next()
                .unwrap_or("")
                .split_whitespace()
                .filter_map(|x| x.parse().ok())
                .collect()
        };
        let (mean, var, count) = (parse(), parse(), parse());
        if mean.is_empty() || mean.len() != var.len() || count.len() != 1 {
            return Err(std::io::Error::other("bad normalizer file"));
        }
        Ok(Self {
            mean,
            var,
            count: count[0],
        })
    }
}

// ---------------------------------------------------------------------------
// PPO
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct PpoConfig {
    /// Policy steps per env per iteration.
    pub horizon: usize,
    pub epochs: usize,
    pub minibatches: usize,
    pub gamma: f64,
    pub gae_lambda: f64,
    pub clip: f64,
    pub value_coef: f64,
    pub entropy_coef: f64,
    pub learning_rate: f64,
    /// The learning rate adapts to keep the policy change (KL divergence) near this.
    pub target_kl: f64,
    pub max_grad_norm: f32,
    pub hidden: Vec<usize>,
    pub init_std: f64,
}

impl Default for PpoConfig {
    fn default() -> Self {
        Self {
            horizon: 24,
            epochs: 5,
            minibatches: 4,
            gamma: 0.99,
            gae_lambda: 0.95,
            clip: 0.2,
            value_coef: 1.0,
            entropy_coef: 0.005,
            learning_rate: 1e-3,
            target_kl: 0.01,
            max_grad_norm: 1.0,
            hidden: vec![256, 128, 64],
            init_std: 0.5,
        }
    }
}

/// Training statistics of one iteration.
#[derive(Debug, Clone, Default)]
pub struct IterStats {
    pub mean_reward: f64,
    /// The task's `info_names` metrics, averaged over the rollout.
    pub info: Vec<(String, f64)>,
    pub falls_per_episode: f64,
    pub mean_episode_len: f64,
    pub policy_loss: f64,
    pub value_loss: f64,
    pub kl: f64,
    pub action_std: f64,
    pub learning_rate: f64,
    pub env_steps_per_sec: f64,
    /// Wall time of the rollout and of the network update.
    pub rollout_secs: f64,
    pub update_secs: f64,
}

impl IterStats {
    /// A task metric by name (NaN if the task does not report it).
    pub fn info(&self, name: &str) -> f64 {
        self.info
            .iter()
            .find(|(n, _)| n == name)
            .map_or(f64::NAN, |&(_, v)| v)
    }
}

pub struct Ppo {
    pub cfg: PpoConfig,
    pub model: ActorCritic,
    pub norm: ObsNorm,
    obs_size: usize,
    act_size: usize,
    optim: ModuleOptimizer,
    lr: f64,
    /// Plain device for rollouts; `train_device` adds gradient tracking for updates.
    device: Device,
    train_device: Device,
    episode_len: Vec<u32>,
    finished_lens: Vec<u32>,
}

/// Everything collected during one rollout, flat and time-major: index = t * n_envs + env.
struct Rollout {
    obs: Vec<f32>,
    actions: Vec<f32>,
    log_probs: Vec<f32>,
    values: Vec<f32>,
    rewards: Vec<f32>,
    dones: Vec<bool>,
}

fn to_tensor(data: Vec<f32>, cols: usize, device: &Device) -> Tensor<2> {
    let rows = data.len() / cols;
    Tensor::from_data(TensorData::new(data, [rows, cols]), device)
}

fn to_vec(t: Tensor<2>) -> Vec<f32> {
    t.into_data().try_into_vec::<f32>().expect("f32 tensor")
}

impl Ppo {
    /// A fresh policy for `obs_size` inputs and `act_size` outputs (`Ppo::for_env` reads them
    /// from an env).
    pub fn new(cfg: PpoConfig, obs_size: usize, act_size: usize, device: Device) -> Self {
        let train_device = device.clone().autodiff();
        let model = ActorCritic::new(obs_size, act_size, &cfg.hidden, cfg.init_std, &train_device);
        let optim = AdamConfig::new()
            .with_grad_clipping(Some(GradientClippingConfig::Norm(cfg.max_grad_norm)))
            .init();
        Self {
            lr: cfg.learning_rate,
            cfg,
            model,
            norm: ObsNorm::new(obs_size),
            obs_size,
            act_size,
            optim,
            device,
            train_device,
            episode_len: Vec::new(),
            finished_lens: Vec::new(),
        }
    }

    /// A fresh policy sized for `env`'s task.
    pub fn for_env<S: BatchSim, T: Task>(
        cfg: PpoConfig,
        env: &VecEnv<S, T>,
        device: Device,
    ) -> Self {
        Self::new(cfg, env.task.obs_size(), env.task.action_size(), device)
    }

    /// Mean actions (no exploration noise) for raw observations: what to run after training.
    pub fn act_deterministic(&self, raw_obs: &[f32]) -> Vec<f32> {
        let mut obs = raw_obs.to_vec();
        self.norm.apply(&mut obs);
        let policy = self.model.valid();
        to_vec(policy.action_mean(to_tensor(obs, self.obs_size, &self.device)))
    }

    /// The trained actor and normalizer as a deployable `Policy` (pure Rust, or ONNX):
    /// `policy().act(obs)` is `act_deterministic(obs)` clamped to [-1, 1], as `VecEnv` does.
    pub fn policy(&self) -> crate::train::policy::Policy {
        let net = self.model.valid();
        let floats = |d: TensorData| {
            d.convert::<f32>()
                .try_into_vec::<f32>()
                .expect("f32 tensor")
        };
        let layers = net
            .actor
            .iter()
            .map(|l| {
                let w = l.weight.val();
                let [inputs, outputs] = w.dims();
                crate::train::policy::Layer {
                    inputs,
                    outputs,
                    weight: floats(w.into_data()),
                    bias: l
                        .bias
                        .as_ref()
                        .map_or(vec![0.0; outputs], |b| floats(b.val().into_data())),
                }
            })
            .collect();
        crate::train::policy::Policy {
            obs_mean: self.norm.mean.iter().map(|&m| m as f32).collect(),
            obs_std: self
                .norm
                .var
                .iter()
                .map(|&v| (v + 1e-8).sqrt() as f32)
                .collect(),
            obs_clip: 5.0,
            layers,
        }
    }

    /// Save the network (`<path>.bpk`) and the observation normalizer (`<path>.norm`).
    pub fn save(&self, path: &str) -> Result<(), String> {
        self.model
            .clone()
            .save_file(format!("{path}.bpk"))
            .map_err(|e| format!("{e:?}"))?;
        self.norm
            .save(&format!("{path}.norm"))
            .map_err(|e| e.to_string())
    }

    /// Load a policy saved with `save`, for `env`'s task (same `hidden` sizes as in training).
    pub fn load<S: BatchSim, T: Task>(
        cfg: PpoConfig,
        env: &VecEnv<S, T>,
        device: Device,
        path: &str,
    ) -> Result<Self, String> {
        let mut ppo = Self::for_env(cfg, env, device);
        let norm =
            ObsNorm::load(&format!("{path}.norm")).map_err(|e| format!("{path}.norm: {e}"))?;
        if norm.dim() != ppo.obs_size {
            return Err(format!(
                "{path} was trained with {} observations, this task has {}",
                norm.dim(),
                ppo.obs_size
            ));
        }
        ppo.norm = norm;
        let bpk = format!("{path}.bpk");
        if !std::path::Path::new(&bpk).exists() {
            return Err(format!("{bpk} not found"));
        }
        ppo.model = ppo.model.load_file(bpk);
        Ok(ppo)
    }

    /// Run one PPO iteration: collect a rollout from `env`, then update the networks.
    pub fn iterate<S: BatchSim, T: Task>(&mut self, env: &mut VecEnv<S, T>) -> IterStats {
        let start = Instant::now();
        let (n, t_max) = (env.n_envs(), self.cfg.horizon);
        let (obs_n, act_n) = (self.obs_size, self.act_size);
        assert_eq!(
            (env.task.obs_size(), env.task.action_size()),
            (obs_n, act_n),
            "this policy was made for a different task"
        );
        let info_names = env.task.info_names();
        let mut info_sum = vec![0.0f64; info_names.len()];
        let mut info_count = vec![0usize; info_names.len()];
        if self.episode_len.len() != n {
            self.episode_len = vec![0; n];
        }
        let mut roll = Rollout {
            obs: Vec::with_capacity(t_max * n * obs_n),
            actions: Vec::with_capacity(t_max * n * act_n),
            log_probs: Vec::with_capacity(t_max * n),
            values: Vec::with_capacity(t_max * n),
            rewards: Vec::with_capacity(t_max * n),
            dones: Vec::with_capacity(t_max * n),
        };
        let mut stats = IterStats::default();
        let (mut falls, mut episodes) = (0usize, 0usize);
        self.finished_lens.clear();

        // ---- 1. Rollout ----
        let policy = self.model.valid();
        let std = policy.log_std().exp();
        for _ in 0..t_max {
            self.norm.update(&env.obs);
            let mut obs = env.obs.clone();
            self.norm.apply(&mut obs);
            let obs_t = to_tensor(obs.clone(), obs_n, &self.device);
            let mean = policy.action_mean(obs_t.clone());
            let noise =
                Tensor::<2>::random([n, act_n], Distribution::Normal(0.0, 1.0), &self.device);
            let actions = mean.clone() + noise * std.clone().unsqueeze::<2>();
            let log_prob = gaussian_log_prob(actions.clone(), mean, policy.log_std());
            let values = to_vec(policy.value(obs_t));
            let actions = to_vec(actions);

            let r = env.step(&actions);
            let mut rewards = r.reward.clone();
            let dones: Vec<bool> = (0..n).map(|e| r.terminated[e] || r.truncated[e]).collect();
            stats.mean_reward +=
                rewards.iter().map(|&x| x as f64).sum::<f64>() / (n * t_max) as f64;
            // Task metrics: averaged over envs and steps, skipping NaN ("nothing to report").
            for (k, &x) in r.info.iter().enumerate() {
                if x.is_finite() {
                    info_sum[k % info_names.len()] += x as f64;
                    info_count[k % info_names.len()] += 1;
                }
            }
            falls += r.terminated.iter().filter(|&&x| x).count();

            // Timeouts are not real endings: add the value of the state we stopped in,
            // so the critic does not learn that the world ends after 20 s.
            let truncated: Vec<usize> = (0..n).filter(|&e| r.truncated[e]).collect();
            if !truncated.is_empty() {
                let mut fin: Vec<f32> = truncated
                    .iter()
                    .flat_map(|&e| env.final_obs[e * obs_n..(e + 1) * obs_n].to_vec())
                    .collect();
                self.norm.apply(&mut fin);
                let v = to_vec(policy.value(to_tensor(fin, obs_n, &self.device)));
                for (k, &e) in truncated.iter().enumerate() {
                    rewards[e] += (self.cfg.gamma as f32) * v[k];
                }
            }
            for e in 0..n {
                self.episode_len[e] += 1;
                if dones[e] {
                    self.finished_lens.push(self.episode_len[e]);
                    self.episode_len[e] = 0;
                    episodes += 1;
                }
            }

            roll.obs.extend_from_slice(&obs);
            roll.actions.extend_from_slice(&actions);
            roll.log_probs.extend(to_vec(log_prob));
            roll.values.extend(values);
            roll.rewards.extend(rewards);
            roll.dones.extend(dones);
        }
        let mut last_obs = env.obs.clone();
        self.norm.apply(&mut last_obs);
        let last_values = to_vec(policy.value(to_tensor(last_obs, obs_n, &self.device)));
        let rollout_secs = start.elapsed().as_secs_f64();

        // ---- 2. Advantages: GAE(λ), walking backwards in time ----
        let (gamma, lambda) = (self.cfg.gamma as f32, self.cfg.gae_lambda as f32);
        let mut adv = vec![0.0f32; n * t_max];
        let mut next_adv = vec![0.0f32; n];
        for t in (0..t_max).rev() {
            for e in 0..n {
                let i = t * n + e;
                let next_value = if t + 1 < t_max {
                    roll.values[i + n]
                } else {
                    last_values[e]
                };
                let alive = if roll.dones[i] { 0.0 } else { 1.0 };
                // TD error: what happened (reward + next value) minus what was expected.
                let delta = roll.rewards[i] + gamma * next_value * alive - roll.values[i];
                next_adv[e] = delta + gamma * lambda * alive * next_adv[e];
                adv[i] = next_adv[e];
            }
        }
        let returns: Vec<f32> = adv.iter().zip(&roll.values).map(|(a, v)| a + v).collect();
        let (m, s) = {
            let m = adv.iter().sum::<f32>() / adv.len() as f32;
            let v = adv.iter().map(|a| (a - m).powi(2)).sum::<f32>() / adv.len() as f32;
            (m, v.sqrt() + 1e-8)
        };
        let adv: Vec<f32> = adv.iter().map(|a| (a - m) / s).collect();

        // ---- 3. Update: clipped PPO loss on shuffled minibatches ----
        let update_start = Instant::now();
        let dev = &self.train_device;
        let total = n * t_max;
        let obs_t = to_tensor(roll.obs, obs_n, dev);
        let act_t = to_tensor(roll.actions, act_n, dev);
        let logp_t = to_tensor(roll.log_probs, 1, dev);
        let adv_t = to_tensor(adv, 1, dev);
        let ret_t = to_tensor(returns, 1, dev);
        let mb = total / self.cfg.minibatches;
        let mut order: Vec<i64> = (0..total as i64).collect();
        let mut seed =
            (total as u64).wrapping_mul(0x2545_F491_4F6C_DD1D) ^ self.finished_lens.len() as u64;
        let (mut pl_sum, mut vl_sum, mut kl_sum, mut updates) = (0.0, 0.0, 0.0, 0);

        for _ in 0..self.cfg.epochs {
            // Fisher–Yates shuffle.
            for i in (1..total).rev() {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                order.swap(i, (seed % (i as u64 + 1)) as usize);
            }
            for k in 0..self.cfg.minibatches {
                let idx = Tensor::<1, Int>::from_data(
                    TensorData::new(order[k * mb..(k + 1) * mb].to_vec(), [mb]),
                    dev,
                );
                let c = chunk_count(mb);
                let obs = chunked(obs_t.clone().select(0, idx.clone()), c);
                let act = chunked(act_t.clone().select(0, idx.clone()), c);
                let old_logp = chunked(logp_t.clone().select(0, idx.clone()), c);
                let a = chunked(adv_t.clone().select(0, idx.clone()), c);
                let ret = chunked(ret_t.clone().select(0, idx), c);

                let mean = self.model.action_mean(obs.clone());
                let logp = gaussian_log_prob(act, mean, self.model.log_std());
                let log_ratio = logp - old_logp;
                let ratio = log_ratio.clone().exp();
                // Clipped surrogate: take the more pessimistic of the clipped/unclipped gain.
                let surr1 = ratio.clone() * a.clone();
                let surr2 = ratio
                    .clone()
                    .clamp(1.0 - self.cfg.clip, 1.0 + self.cfg.clip)
                    * a;
                let policy_loss = surr1.min_pair(surr2).mean().neg();
                let value_loss = (self.model.value(obs) - ret).square().mean();
                // Entropy of a Gaussian grows with log_std: a bonus keeps it exploring.
                let entropy = self.model.log_std().sum();
                let loss = policy_loss.clone() + value_loss.clone().mul_scalar(self.cfg.value_coef)
                    - entropy.mul_scalar(self.cfg.entropy_coef);

                // Approximate KL divergence between old and new policy (≥ 0).
                let kl: f64 = ((ratio - 1.0) - log_ratio).mean().into_scalar::<f32>() as f64;
                pl_sum += policy_loss.into_scalar::<f32>() as f64;
                vl_sum += value_loss.into_scalar::<f32>() as f64;
                kl_sum += kl;
                updates += 1;

                let grads = GradientsParams::from_grads(loss.backward(), &self.model);
                self.model = self.optim.step(self.lr, self.model.clone(), grads);

                // Adaptive learning rate: slow down if the policy moved too far, speed up if not.
                if kl > 2.0 * self.cfg.target_kl {
                    self.lr = (self.lr / 1.5).max(1e-5);
                } else if kl < 0.5 * self.cfg.target_kl {
                    self.lr = (self.lr * 1.5).min(1e-2);
                }
            }
        }

        stats.policy_loss = pl_sum / updates as f64;
        stats.value_loss = vl_sum / updates as f64;
        stats.kl = kl_sum / updates as f64;
        stats.learning_rate = self.lr;
        stats.action_std = self
            .model
            .valid()
            .log_std()
            .exp()
            .mean()
            .into_scalar::<f32>() as f64;
        stats.falls_per_episode = if episodes > 0 {
            falls as f64 / episodes as f64
        } else {
            0.0
        };
        stats.mean_episode_len = if self.finished_lens.is_empty() {
            f64::NAN
        } else {
            self.finished_lens.iter().map(|&x| x as f64).sum::<f64>()
                / self.finished_lens.len() as f64
        };
        stats.env_steps_per_sec = (total * env.task.substeps()) as f64 / rollout_secs;
        stats.info = info_names
            .into_iter()
            .zip(info_sum.iter().zip(&info_count))
            .map(|(name, (&s, &c))| (name, if c > 0 { s / c as f64 } else { f64::NAN }))
            .collect();
        stats.rollout_secs = rollout_secs;
        stats.update_secs = update_start.elapsed().as_secs_f64();
        stats
    }
}

// ---------------------------------------------------------------------------
// Training loop
// ---------------------------------------------------------------------------

/// Train for `iters` iterations: prints a progress line per iteration, logs everything to
/// `<out>.csv`, and saves the policy to `<out>.bpk` / `<out>.norm` every 50 iterations and
/// at the end. The task's `info_names` metrics get their own columns.
pub fn train<S: BatchSim, T: Task>(
    ppo: &mut Ppo,
    env: &mut VecEnv<S, T>,
    iters: usize,
    out: &str,
) -> Result<(), Box<dyn std::error::Error>> {
    use std::io::Write;
    if let Some(dir) = std::path::Path::new(out).parent() {
        std::fs::create_dir_all(dir)?;
    }
    let names = env.task.info_names();
    let mut csv = std::fs::File::create(format!("{out}.csv"))?;
    writeln!(
        csv,
        "iter,seconds,mean_reward,episode_len,falls_per_episode,policy_loss,value_loss,kl,lr,action_std{}",
        names.iter().map(|n| format!(",{n}")).collect::<String>()
    )?;
    println!(
        "{:>5} {:>7} {:>8} {:>7} {:>6} {:>8} {:>6}{} {:>10} {:>13}",
        "iter",
        "time",
        "reward",
        "ep_len",
        "falls",
        "v_loss",
        "std",
        names
            .iter()
            .map(|n| format!(" {n:>10.10}"))
            .collect::<String>(),
        "steps/s",
        "rollout/upd"
    );
    let start = Instant::now();
    for it in 1..=iters {
        let s = ppo.iterate(env);
        let secs = start.elapsed().as_secs_f64();
        println!(
            "{it:>5} {secs:>6.0}s {:>8.3} {:>7.0} {:>6.2} {:>8.4} {:>6.3}{} {:>10.0} {:>6.2}s/{:.2}s",
            s.mean_reward,
            s.mean_episode_len,
            s.falls_per_episode,
            s.value_loss,
            s.action_std,
            s.info
                .iter()
                .map(|(_, v)| format!(" {v:>10.3}"))
                .collect::<String>(),
            s.env_steps_per_sec,
            s.rollout_secs,
            s.update_secs
        );
        writeln!(
            csv,
            "{it},{secs:.1},{},{},{},{},{},{},{},{}{}",
            s.mean_reward,
            s.mean_episode_len,
            s.falls_per_episode,
            s.policy_loss,
            s.value_loss,
            s.kl,
            s.learning_rate,
            s.action_std,
            s.info
                .iter()
                .map(|(_, v)| format!(",{v}"))
                .collect::<String>()
        )?;
        if it % 50 == 0 || it == iters {
            ppo.save(out)?;
        }
    }
    println!("saved policy to {out}.bpk / {out}.norm");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gaussian_log_prob_matches_formula() {
        let device = Device::flex();
        const ACT: usize = 12;
        let a = Tensor::<2>::from_floats([[0.5; ACT]], &device);
        let mean = Tensor::<2>::zeros([1, ACT], &device);
        let log_std = Tensor::<1>::full([ACT], 0.0f32, &device); // std = 1
        let lp: f32 = gaussian_log_prob(a, mean, log_std).into_scalar();
        let expected = ACT as f64 * (-0.5 * 0.25 - 0.5 * (2.0 * std::f64::consts::PI).ln());
        assert!((lp as f64 - expected).abs() < 1e-4, "{lp} vs {expected}");
    }

    #[test]
    fn exported_policy_acts_as_the_network() {
        let mut ppo = Ppo::new(PpoConfig::default(), 5, 3, Device::flex());
        // A normalizer that is not the identity.
        ppo.norm
            .update(&[0.0, 1.0, -2.0, 4.0, 3.0, 2.0, 3.0, 0.0, 8.0, -1.0]);
        let p = ppo.policy();
        p.validate().unwrap();
        let mut rng = crate::train::envs::Rng::new(4);
        for _ in 0..50 {
            let obs: Vec<f32> = (0..5).map(|_| (3.0 * rng.normal()) as f32).collect();
            let want: Vec<f32> = ppo
                .act_deterministic(&obs)
                .iter()
                .map(|a| a.clamp(-1.0, 1.0))
                .collect();
            let got = p.act(&obs);
            for (g, w) in got.iter().zip(&want) {
                assert!((g - w).abs() < 1e-5, "{got:?} vs {want:?}");
            }
        }
    }

    #[test]
    fn obs_norm_learns_mean_and_variance() {
        let mut norm = ObsNorm::new(5);
        // Column i has values {i, i + 2}: mean i + 1, variance 1.
        let batch: Vec<f32> = (0..2)
            .flat_map(|k| (0..5).map(move |i| (i + 2 * k) as f32))
            .collect();
        for _ in 0..10 {
            norm.update(&batch);
        }
        assert!((norm.mean[3] - 4.0).abs() < 1e-3);
        assert!((norm.var[3] - 1.0).abs() < 1e-2);
    }

    #[test]
    fn ppo_improves_a_tiny_problem() {
        // Smoke test on CPU: a few iterations with few envs must run and change the policy.
        use crate::train::tasks::walk::QuadrupedWalk;
        let task = QuadrupedWalk {
            max_episode_steps: 50,
            ..Default::default()
        };
        let mut env = VecEnv::new(crate::CpuBatch::new(task.model(), 16), task, 0);
        let ppo_cfg = PpoConfig {
            horizon: 8,
            epochs: 2,
            minibatches: 2,
            hidden: vec![32],
            ..Default::default()
        };
        let mut ppo = Ppo::for_env(ppo_cfg, &env, Device::flex());
        let before = ppo.act_deterministic(&env.obs);
        for _ in 0..3 {
            let s = ppo.iterate(&mut env);
            assert!(
                s.policy_loss.is_finite() && s.value_loss.is_finite(),
                "{s:?}"
            );
            assert!(s.info("speed").is_finite(), "{s:?}");
        }
        let after = ppo.act_deterministic(&env.obs);
        assert!(
            before.iter().zip(&after).any(|(a, b)| (a - b).abs() > 1e-6),
            "policy did not change"
        );
    }
}
