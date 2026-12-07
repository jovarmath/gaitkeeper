//! Watch a trained quadruped policy in the gaitkeeper app, after a report on its gait.
//!
//!   cargo run --release --example play --features rl,studio -- --policy policies/trot
//!   cargo run --release --example play --features rl,studio -- --policy policies/trot --report-only

use burn::prelude::Device;
use gaitkeeper::CpuBatch;
use gaitkeeper::train::envs::VecEnv;
use gaitkeeper::train::policy::TaskPolicy;
use gaitkeeper::train::rl::{Ppo, PpoConfig};
use gaitkeeper::train::tasks::walk::{QuadrupedWalk, duty_factors};
use gaitkeeper::ui::studio::{self, Start};
use gaitkeeper::world::sandbox::Sandbox;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().collect();
    let get = |name: &str| {
        args.iter()
            .position(|a| a == name)
            .and_then(|i| args.get(i + 1))
            .cloned()
    };
    let policy = get("--policy").unwrap_or("policies/trot".into());

    // One env on the CPU; a long episode so it keeps walking.
    let task = || QuadrupedWalk {
        max_episode_steps: 100_000,
        ..Default::default()
    };
    let model = task().model();
    let mut env = VecEnv::new(CpuBatch::new(model.clone(), 1), task(), 1);
    env.reset(&[0]);
    let ppo = Ppo::load(PpoConfig::default(), &env, Device::flex(), &policy)?;

    // ---- The report: 20 s of walking, measured ----
    let seconds = 20.0;
    let dt = env.control_dt();
    let (mut distance, mut states, mut gait) = (0.0, Vec::new(), (0.0, 0));
    for i in 0..(seconds / dt) as usize {
        let actions = ppo.act_deterministic(&env.obs);
        let r = env.step(&actions);
        distance += r.info[0] as f64 * dt;
        if r.info[1].is_finite() {
            gait = (gait.0 + r.info[1] as f64, gait.1 + 1);
        }
        if r.terminated[0] {
            println!("fell at t = {:.1} s", i as f64 * dt);
        }
        if i >= 100 {
            states.push(env.data(0).clone()); // skip the start-up for the gait report
        }
    }
    println!(
        "walked {distance:.1} m in {seconds} s ({:.2} m/s)",
        distance / seconds
    );
    let duty = duty_factors(&model, &states);
    println!(
        "time on the ground  FL {:.0}%  FR {:.0}%  HL {:.0}%  HR {:.0}%   (trot: ~50% each)",
        100.0 * duty[0],
        100.0 * duty[1],
        100.0 * duty[2],
        100.0 * duty[3]
    );
    println!(
        "feet following the gait clock: {:.0}%",
        100.0 * gait.0 / gait.1.max(1) as f64
    );
    if args.iter().any(|a| a == "--report-only") {
        return Ok(());
    }

    // ---- Watch it: the policy drives the robot in the app ----
    let mut sandbox = Sandbox::new(model);
    sandbox.set_controller(Box::new(TaskPolicy::new(task(), ppo.policy())?));
    studio::run(Start {
        sandbox,
        title: format!("policy {policy}"),
        ctrl0: None,
    })?;
    Ok(())
}
