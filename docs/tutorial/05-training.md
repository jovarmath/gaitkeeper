# 5. Training

Chapter 4's `Hold` task, learned instead of hand-written. Needs the `rl` feature
(`gaitkeeper = { ..., features = ["rl"] }`), which brings in
[Burn](https://burn.dev) for the networks; programs also depend on `burn` for its
`Device`.

## PPO

`train::rl` has PPO (Proximal Policy Optimization), the usual algorithm for robot control.
The policy is a small network (by default 3 layers of 256, 128, 64) that maps observations
to actions, and a second network, the critic, learns how much reward to expect. Each
iteration runs every env for `horizon` control steps, then improves both networks on what
happened.

```rust,no_run
use burn::prelude::Device;
use gaitkeeper::prelude::*;
use gaitkeeper::train::rl::{Ppo, PpoConfig, train};
# /// Hold a pendulum at a target angle with a motor.
# struct Hold;
#
# impl Task for Hold {
#     /// Per-env memory: this episode's target angle.
#     type State = f64;
#
#     fn obs_size(&self) -> usize {
#         4 // sin q, cos q, q̇, target
#     }
#     fn action_size(&self) -> usize {
#         1 // motor torque
#     }
#     fn max_episode_steps(&self) -> u32 {
#         100 // 100 × 20 ms = 2 s
#     }
#     fn info_names(&self) -> Vec<String> {
#         vec!["error".into()] // logged during training
#     }
#
#     fn reset(&self, _: &Model, rng: &mut Rng, qpos: &mut [f64], qvel: &mut [f64], target: &mut f64) {
#         // Randomize the start: a policy that only ever saw one start knows only that one.
#         qpos[0] = rng.range(-0.5, 0.5);
#         qvel[0] = rng.range(-1.0, 1.0);
#         *target = rng.range(-1.2, 1.2);
#     }
#
#     fn apply_action(&self, _: &Model, action: &[f32], ctrl: &mut [f64]) {
#         ctrl[0] = action[0] as f64; // the motor's gain turns [-1, 1] into ±10 N·m
#     }
#
#     fn observe(&self, ctx: &Ctx, target: &f64, obs: &mut [f32]) {
#         let (q, v) = (ctx.data.qpos[0], ctx.data.qvel[0]);
#         obs.copy_from_slice(&[q.sin() as f32, q.cos() as f32, v as f32, *target as f32]);
#     }
#
#     fn evaluate(&self, ctx: &Ctx, target: &mut f64, info: &mut [f32]) -> Outcome {
#         let error = ctx.data.qpos[0] - *target;
#         info[0] = error.abs() as f32;
#         Outcome {
#             // Smooth rewards learn best: 1 at the target, falling off around it,
#             // minus a little for effort.
#             reward: ((-4.0 * error * error).exp() - 0.01 * (ctx.action[0] as f64).powi(2)) as f32,
#             terminated: false, // nothing to fail here; a walker would end on a fall
#         }
#     }
# }
#
# fn arm() -> Model {
#     let mut model = gaitkeeper::models::pendulum_chain(1, 1e-3);
#     model.add_motor(0, 10.0, 10.0); // ctrl 1 → 10 N·m
#     model
# }
// Many envs give the learner more to learn from per iteration.
let mut env = VecEnv::new(CpuBatch::new(arm(), 256), Hold, 0);
let mut ppo = Ppo::for_env(PpoConfig::default(), &env, Device::flex()); // CPU networks
train(&mut ppo, &mut env, 150, "policies/hold")?; // prints a table, writes hold.csv
// Saved every 50 iterations and at the end: policies/hold.bpk (network), .norm
// (observation scaling) and .csv (one line per iteration, for plotting).

// Run it: a fresh env, the saved policy, no exploration noise.
let mut env = VecEnv::new(CpuBatch::new(arm(), 1), Hold, 7);
let ppo = Ppo::load(PpoConfig::default(), &env, Device::flex(), "policies/hold")?;
let mut error = 0.0;
for _ in 0..100 {
    let actions = ppo.act_deterministic(&env.obs);
    error += env.step(&actions).info[0] / 100.0; // the task's "error" (info_names)
}
println!("mean distance from the target: {error:.3} rad");
# Ok::<(), Box<dyn std::error::Error>>(())
```

On a laptop CPU this takes about two minutes. A run of exactly this code went like this:

```text
 iter    time   reward  ep_len    v_loss    std      error
    1      1s    0.399      13   15.0410  0.517      0.591
   14     10s    0.885     100   14.0687  0.441      0.151
   59     43s    0.947     100    0.9840  0.221      0.068
  149    109s    0.938     100    0.1016  0.176      0.073
mean distance from the target: 0.098 rad
```

Most of the learning happens in the first 15 iterations. The result is a little better than
chapter 4's hand-written controller (0.94 against 0.92 reward per step).

The table `train` prints, one row per iteration:

| Column | Watch for |
|---|---|
| `reward` | mean reward per step: should climb, then flatten |
| `ep_len`, `falls` | episodes get longer and end in failure less often |
| `v_loss` | the critic's error; spikes mean the reward scale changed a lot |
| `std` | exploration noise: shrinks as the policy gets sure of itself |
| your `info` columns | what each reward term is doing |
| `steps/s` | simulation throughput |

## Settings

`PpoConfig::default()` suits most tasks. The ones worth knowing:

| Field | Default | |
|---|---|---|
| `hidden` | `[256, 128, 64]` | network layer sizes (must match when loading) |
| `horizon` | 24 | control steps per env per iteration |
| `learning_rate` | 1e-3 | starting step size; it adapts to keep each update's change near `target_kl` (0.01) |
| `epochs`, `minibatches` | 5, 4 | passes over each iteration's data |
| `gamma` | 0.99 | how far ahead rewards count (0.99 ≈ 100 steps) |
| `entropy_coef` | 0.005 | extra exploration |
| `init_std` | 0.5 | starting exploration noise (actions are in [-1, 1]) |

## Bigger robots, more envs

- **CPU** (`CpuBatch`): every core, any model and solver, contacts as in MuJoCo. Right for
  most robots, at a few hundred to a few thousand envs.
- **GPU** (`GpuBatch`, feature `gpu`): thousands of envs of a simple robot (penalty
  contact, sphere feet) in one compute shader. Pays off at 4096+ envs.

```text
# the quadruped trot (train::tasks::walk), physics and networks on the GPU
cargo run --release --example train --features rl,gpu -- --envs 4096 --iters 1000 --out policies/trot
cargo run --release --example play  --features rl,studio -- --policy policies/trot
```

`examples/cartpole.rs` is a complete program in one file, robot from URDF to trained
policy (under a minute): the template for your own.

Next: [sim to real](06-sim-to-real.md).
