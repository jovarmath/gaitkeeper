//! Teach `models::quadruped` to trot forward.
//!
//! Observation (48): gravity in torso frame (3), torso angular velocity × 0.25 (3), torso
//! linear velocity (3), height − 0.3 (1), joint angles − standing pose (12), joint velocities
//! × 0.05 (12), last action (12), gait clock sin/cos (2).
//! Action (12): joint-angle offsets from the standing pose, × `action_scale` rad.

use crate::envs::{Ctx, Outcome, Rng, Task};
use crate::math::quat_from_axis_angle;
use crate::models::{QUADRUPED_STAND, quadruped};
use crate::{Data, Model};

/// Torso body index and foot sphere indices in `models::quadruped`.
const TORSO: usize = 1;
const FEET: usize = 4; // spheres 0..4: FL, FR, HL, HR
/// Feet that step together in a trot: FL + HR, then FR + HL.
const DIAGONAL_A: [bool; FEET] = [true, false, false, true];

#[derive(Debug, Clone)]
pub struct QuadrupedWalk {
    /// Physics timestep (s); `model()` uses it.
    pub sim_dt: f64,
    /// Physics steps per policy step (control at 1 / (sim_dt · substeps) Hz).
    pub substeps: usize,
    pub max_episode_steps: u32,
    /// Forward speed to learn (m/s, along the torso's x axis).
    pub target_speed: f64,
    /// Actions in [-1, 1] are scaled by this (rad) and added to the standing pose.
    pub action_scale: f64,
    /// Gait cycles per second. Each diagonal pair is on the ground for half of a cycle.
    pub gait_frequency: f64,
    /// Reward weights for the gait terms (0 turns a term off).
    pub w_clock: f64,
    pub w_air_time: f64,
    pub w_slip: f64,
}

impl Default for QuadrupedWalk {
    fn default() -> Self {
        Self {
            sim_dt: 1e-3,
            substeps: 20,            // 50 Hz control
            max_episode_steps: 1000, // 20 s
            target_speed: 0.5,
            action_scale: 0.4,
            gait_frequency: 2.0,
            w_clock: 0.3,
            w_air_time: 2.0,
            w_slip: 0.5,
        }
    }
}

/// What the task remembers about each env between steps.
#[derive(Debug, Clone, Default)]
pub struct FeetState {
    /// Seconds each foot has been in the air.
    pub air_time: [f64; FEET],
    pub in_contact: [bool; FEET],
}

impl QuadrupedWalk {
    /// The robot this task expects.
    pub fn model(&self) -> Model {
        quadruped(self.sim_dt)
    }

    /// Gait clock phase (rad) at this step.
    fn phase(&self, ctx: &Ctx) -> f64 {
        2.0 * std::f64::consts::PI * self.gait_frequency * ctx.time()
    }
}

impl Task for QuadrupedWalk {
    type State = FeetState;

    fn obs_size(&self) -> usize {
        48
    }
    fn action_size(&self) -> usize {
        12
    }
    fn substeps(&self) -> usize {
        self.substeps
    }
    fn max_episode_steps(&self) -> u32 {
        self.max_episode_steps
    }
    fn info_names(&self) -> Vec<String> {
        ["speed", "gait_match", "touchdown_air_time"]
            .map(String::from)
            .to_vec()
    }

    fn reset(&self, _: &Model, rng: &mut Rng, qpos: &mut [f64], _: &mut [f64], _: &mut FeetState) {
        qpos[2] += rng.range(0.0, 0.03);
        let yaw = rng.range(-0.3, 0.3);
        qpos[3..7].copy_from_slice(&quat_from_axis_angle([0.0, 0.0, 1.0], yaw));
        for q in &mut qpos[7..19] {
            *q += rng.range(-0.1, 0.1);
        }
    }

    fn apply_action(&self, _: &Model, action: &[f32], ctrl: &mut [f64]) {
        for j in 0..12 {
            ctrl[j] = QUADRUPED_STAND[j] + self.action_scale * action[j] as f64;
        }
    }

    fn observe(&self, ctx: &Ctx, _: &FeetState, obs: &mut [f32]) {
        let (q, v) = (&ctx.data.qpos, &ctx.data.qvel);
        let phase = self.phase(ctx);
        let mut k = 0;
        let mut put = |x: f64| {
            obs[k] = x as f32;
            k += 1;
        };
        ctx.gravity_in_body(TORSO).iter().for_each(|&x| put(x));
        v[3..6].iter().for_each(|&x| put(0.25 * x)); // free-joint angular velocity is local
        ctx.to_body_frame(TORSO, [v[0], v[1], v[2]])
            .iter()
            .for_each(|&x| put(x));
        put(q[2] - 0.3);
        (0..12).for_each(|j| put(q[7 + j] - QUADRUPED_STAND[j]));
        (0..12).for_each(|j| put(0.05 * v[6 + j]));
        ctx.action.iter().for_each(|&a| put(a as f64));
        put(phase.sin());
        put(phase.cos());
        debug_assert_eq!(k, 48);
    }

    fn evaluate(&self, ctx: &Ctx, feet: &mut FeetState, info: &mut [f32]) -> Outcome {
        let (q, v) = (&ctx.data.qpos, &ctx.data.qvel);
        let gravity = ctx.gravity_in_body(TORSO);
        let lin = ctx.to_body_frame(TORSO, [v[0], v[1], v[2]]);
        let (height, spin_z) = (q[2], v[5]);

        // Main goal: forward speed close to the target.
        let speed_err = lin[0] - self.target_speed;
        let mut r = (-speed_err * speed_err / 0.1).exp();
        // Keep going straight, level, at a normal height.
        r -= 0.5 * lin[1] * lin[1] + 0.2 * spin_z * spin_z;
        r -= gravity[0] * gravity[0] + gravity[1] * gravity[1];
        r -= 2.0 * (height - 0.32).powi(2);
        // Smooth, efficient motion: penalize action changes and motor torque.
        let rate: f64 = ctx
            .action
            .iter()
            .zip(ctx.prev_action)
            .map(|(a, b)| ((a - b) as f64).powi(2))
            .sum();
        let torque: f64 = (0..12).map(|i| ctx.actuator_force(i).powi(2)).sum();
        r -= 0.01 * rate + 2e-5 * torque;

        // ---- Gait shaping ----
        let dt = ctx.control_dt;
        // Which diagonal pair should be on the ground now: pair A while sin(phase) > 0.
        let s = self.phase(ctx).sin();
        let (mut matched, mut judged, mut air_sum, mut touchdowns) = (0.0, 0.0, 0.0, 0.0);
        for f in 0..FEET {
            let contact = ctx.in_contact(f);
            // 1. Follow the clock (skip the switch-over moments, where either is fine).
            if s.abs() > 0.3 {
                let want_stance = (s > 0.0) == DIAGONAL_A[f];
                judged += 1.0;
                if contact == want_stance {
                    matched += 1.0;
                }
                r += self.w_clock / FEET as f64 * if contact == want_stance { 1.0 } else { -1.0 };
            }
            // 2. Reward long swings, paid when the foot lands: real steps, not shuffling.
            if contact && !feet.in_contact[f] {
                let air = feet.air_time[f].min(0.4);
                r += self.w_air_time * (air - 0.15);
                air_sum += feet.air_time[f];
                touchdowns += 1.0;
            }
            feet.air_time[f] = if contact { 0.0 } else { feet.air_time[f] + dt };
            feet.in_contact[f] = contact;
            // 3. A foot on the ground should stay put, not slide.
            if contact {
                let fv = ctx.sphere_velocity(f);
                r -= self.w_slip * (fv[0] * fv[0] + fv[1] * fv[1]);
            }
        }

        // Fell: torso too low, or tilted more than 60°.
        let fell = height < 0.18 || -gravity[2] < 0.5;
        if fell {
            r -= 2.0;
        }
        info[0] = lin[0] as f32;
        info[1] = if judged > 0.0 {
            (matched / judged) as f32
        } else {
            f32::NAN
        };
        info[2] = if touchdowns > 0.0 {
            (air_sum / touchdowns) as f32
        } else {
            f32::NAN
        };
        Outcome {
            reward: r as f32,
            terminated: fell,
        }
    }
}

/// Fraction of time each foot (FL, FR, HL, HR) touches the ground, from a list of states.
/// Handy to check a gait: a trot has ~50% each.
pub fn duty_factors(model: &Model, states: &[Data]) -> [f64; FEET] {
    let mut on = [0.0; FEET];
    for d in states {
        let mut d = d.clone();
        crate::kinematics::fwd_position(model, &mut d);
        for (f, x) in on.iter_mut().enumerate() {
            let z = crate::urdf::sphere_world_pos(model, &d, f)[2] - model.spheres.radius[f];
            if z < 2e-3 {
                *x += 1.0 / states.len() as f64;
            }
        }
    }
    on
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::BatchSim;
    use crate::CpuBatch;
    use crate::envs::VecEnv;

    fn env(n: usize) -> VecEnv<CpuBatch, QuadrupedWalk> {
        let task = QuadrupedWalk::default();
        VecEnv::new(CpuBatch::new(task.model(), n), task, 0)
    }

    #[test]
    fn standing_still_survives_and_is_rewarded_below_walking() {
        let mut env = env(4);
        let zero = vec![0.0; 4 * 12];
        let mut total = 0.0;
        for _ in 0..250 {
            let r = env.step(&zero);
            assert!(
                r.terminated.iter().all(|&t| !t),
                "fell while standing still"
            );
            total += r.reward.iter().sum::<f32>() / 4.0;
        }
        // Speed term at error 0.5 is exp(-2.5) ≈ 0.08; the clock term then nets ≈ 0 (two
        // feet are always "wrong"). Far below the ~1.3 per step of trotting well.
        let per_step = total / 250.0;
        assert!(
            (-0.1..0.2).contains(&per_step),
            "reward per step while standing: {per_step}"
        );
        // All four feet down: half of them disagree with the clock.
        let gait = env.step(&zero).info[1];
        assert!((gait - 0.5).abs() < 1e-6, "gait match {gait}");
    }

    #[test]
    fn observations_have_expected_meaning() {
        let env = env(2);
        let o = &env.obs[..48];
        assert!(
            (o[2] + 1.0).abs() < 0.05,
            "standing level: gravity z = {}",
            o[2]
        );
        assert!(o.iter().all(|x| x.is_finite()));
    }

    #[test]
    fn random_actions_never_produce_nan() {
        let mut env = env(8);
        let mut x = 0.3_f32;
        for _ in 0..300 {
            let actions: Vec<f32> = (0..8 * 12)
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
        let mut env = env(2);
        let (mut q, mut v) = (vec![0.0; 2 * 19], vec![0.0; 2 * 18]);
        env.sim.get_state(&mut q, &mut v);
        q[3..7].copy_from_slice(&[0.0, 1.0, 0.0, 0.0]); // env 0 upside down
        env.sim.set_state(&q, &v);
        let r = env.step(&[0.0; 24]).clone();
        assert!(r.terminated[0] && !r.terminated[1]);
        assert!(r.reward[0] < -1.0, "fall penalty missing: {}", r.reward[0]);
        assert!((env.obs[2] + 1.0).abs() < 0.1, "env 0 not reset upright");
    }

    #[test]
    fn lifting_a_foot_counts_air_time() {
        let mut env = env(1);
        env.reset(&[0]);
        // Settle, then bend the FL knee up for 10 steps and put it back down.
        for _ in 0..30 {
            env.step(&[0.0; 12]);
        }
        let mut lift = [0.0f32; 12];
        lift[2] = -1.0; // FL knee bends 0.4 rad more (knee angles are negative): foot up
        for _ in 0..10 {
            env.step(&lift);
        }
        assert!(!env.state(0).in_contact[0], "FL foot should be in the air");
        assert!(env.state(0).air_time[0] > 0.1);
        let mut landed = false;
        for _ in 0..20 {
            env.step(&[0.0; 12]);
            landed |= env.state(0).in_contact[0];
        }
        assert!(landed, "FL foot should land again");
    }
}
