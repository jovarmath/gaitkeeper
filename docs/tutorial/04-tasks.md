# 4. Tasks

To train a controller you say three things: what it **sees**, what it **controls**, and what
counts as **doing well**. In gaitkeeper that is a `Task`. `VecEnv` then runs the task in
many copies of the world at once, for a learner (chapter 5) or for your own tests.

## The loop

At every *control step* (by default every 20 physics steps):

1. the policy gives an **action** per env: numbers in [-1, 1];
2. `apply_action` turns it into actuator commands (`ctrl`);
3. the physics runs `substeps()` steps;
4. `evaluate` gives a **reward** and says whether the episode **ended**;
5. ended envs are `reset`; `observe` gives every env's next **observation**.

## A task: hold the arm at an angle

A motor on the pendulum from chapter 1; each episode asks for a new angle.

```rust
use gaitkeeper::prelude::*;

/// Hold a pendulum at a target angle with a motor.
struct Hold;

impl Task for Hold {
    /// Per-env memory: this episode's target angle.
    type State = f64;

    fn obs_size(&self) -> usize {
        4 // sin q, cos q, q̇, target
    }
    fn action_size(&self) -> usize {
        1 // motor torque
    }
    fn max_episode_steps(&self) -> u32 {
        100 // 100 × 20 ms = 2 s
    }
    fn info_names(&self) -> Vec<String> {
        vec!["error".into()] // logged during training
    }

    fn reset(&self, _: &Model, rng: &mut Rng, qpos: &mut [f64], qvel: &mut [f64], target: &mut f64) {
        // Randomize the start: a policy that only ever saw one start knows only that one.
        qpos[0] = rng.range(-0.5, 0.5);
        qvel[0] = rng.range(-1.0, 1.0);
        *target = rng.range(-1.2, 1.2);
    }

    fn apply_action(&self, _: &Model, action: &[f32], ctrl: &mut [f64]) {
        ctrl[0] = action[0] as f64; // the motor's gain turns [-1, 1] into ±10 N·m
    }

    fn observe(&self, ctx: &Ctx, target: &f64, obs: &mut [f32]) {
        let (q, v) = (ctx.data.qpos[0], ctx.data.qvel[0]);
        obs.copy_from_slice(&[q.sin() as f32, q.cos() as f32, v as f32, *target as f32]);
    }

    fn evaluate(&self, ctx: &Ctx, target: &mut f64, info: &mut [f32]) -> Outcome {
        let error = ctx.data.qpos[0] - *target;
        info[0] = error.abs() as f32;
        Outcome {
            // Smooth rewards learn best: 1 at the target, falling off around it,
            // minus a little for effort.
            reward: ((-4.0 * error * error).exp() - 0.01 * (ctx.action[0] as f64).powi(2)) as f32,
            terminated: false, // nothing to fail here; a walker would end on a fall
        }
    }
}

fn arm() -> Model {
    let mut model = gaitkeeper::models::pendulum_chain(1, 1e-3);
    model.add_motor(0, 10.0, 10.0); // ctrl 1 → 10 N·m
    model
}

// 64 copies, stepped on all CPU cores.
let mut env = VecEnv::new(CpuBatch::new(arm(), 64), Hold, 0);
assert_eq!(env.obs.len(), 64 * 4); // observations of all envs, one after another

// Before training anything, check the task with a hand-written controller: it should
// score clearly better than doing nothing. If it doesn't, fix the task first.
let score = |env: &mut VecEnv<CpuBatch, Hold>, controller: &dyn Fn(&[f32]) -> f32| {
    let mut total = 0.0;
    for _ in 0..200 {
        let actions: Vec<f32> = env.obs.chunks(4).map(controller).collect();
        total += env.step(&actions).reward.iter().sum::<f32>();
    }
    total / (200.0 * 64.0)
};
let nothing = score(&mut env, &|_| 0.0);
let pd = score(&mut env, &|o| {
    let q = o[0].atan2(o[1]);
    // Enough torque to hold the arm against gravity, plus a spring towards the target.
    (0.49 * q.sin() + 3.0 * (o[3] - q) - 0.3 * o[2]).clamp(-1.0, 1.0)
});
println!("reward per step: nothing {nothing:.2}, PD controller {pd:.2}");
assert!(pd > nothing + 0.3);
```

`VecEnv::step` returns, for every env, `reward`, `terminated` (the episode really ended),
`truncated` (it ran out of time) and `info`. Finished envs restart by themselves, and
`env.final_obs` holds what they saw last.

## What `Ctx` gives you

`observe` and `evaluate` get the state after the control step, with kinematics done:

| | |
|---|---|
| `ctx.data` | `qpos`, `qvel`, `ctrl`, body poses `xpos` / `xquat`, contact sphere positions |
| `ctx.action`, `ctx.prev_action` | the last two actions, e.g. to reward smoothness |
| `ctx.step`, `ctx.time()` | how far into the episode |
| `ctx.gravity_in_body(b)` | which way is down for body `b` (an IMU's view of tilt) |
| `ctx.to_body_frame(b, v)` | a world vector in body `b`'s frame (heading-relative velocity) |
| `ctx.point_velocity(b, p)`, `ctx.angular_velocity(b)` | velocities |
| `ctx.in_contact(s)`, `ctx.sphere_clearance(s)` | whether a foot touches, how high it is |
| `ctx.actuator_force(i)` | for energy or torque penalties |

## Designing tasks

- **Observe only what the real robot can measure**: joint encoders, an IMU, the command.
  Not the base's true world position, not the floor's friction.
- **Reward smoothly**: `exp(-k · error²)` instead of "1 if close"; the learner needs a slope
  to climb.
- **End episodes on failure** (`terminated: true`), so failing is not worth waiting for.
- **Randomize resets**: start poses, velocities, targets.
- **Log reward terms through `info`**, to see what the policy is really optimizing.
- `substeps()` sets the control rate: 20 substeps of 1 ms is a 50 Hz policy, typical for
  legged robots.

`train::tasks::walk::QuadrupedWalk` is a complete locomotion task (velocity tracking, gait
clock, foot-slip and smoothness terms) to read next to this one.

Next: [training](05-training.md).
