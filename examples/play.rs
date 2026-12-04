//! Watch a trained policy walk, in Rerun.
//!
//!   cargo run --release --example play --features rl,viz -- --policy policies/walk
//!   cargo run --release --example play --features rl,viz -- --policy policies/walk --save walk.rrd

use burn::prelude::Device;
use gaitkeeper::envs::{QuadrupedWalk, WalkConfig, walk_model};
use gaitkeeper::rl::{Ppo, PpoConfig};
use gaitkeeper::viz::Viewer;
use gaitkeeper::{CpuBatch, forward};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().collect();
    let get = |name: &str| {
        args.iter()
            .position(|a| a == name)
            .and_then(|i| args.get(i + 1))
            .cloned()
    };
    let policy = get("--policy").unwrap_or("policies/walk".into());

    // One env on the CPU; long episodes so it keeps walking.
    let cfg = WalkConfig {
        max_episode_steps: 100_000,
        ..Default::default()
    };
    let model = walk_model(&cfg);
    let mut env = QuadrupedWalk::new(CpuBatch::new(model.clone(), 1), cfg);
    let ppo = Ppo::load(PpoConfig::default(), Device::flex(), &policy)?;

    let viewer = match get("--save") {
        Some(path) => Viewer::save(&model, &path)?,
        None => Viewer::spawn(&model).unwrap_or_else(|e| {
            eprintln!("{e}\n\nOr skip the live viewer: add `--save out.rrd` and open it later.");
            std::process::exit(1);
        }),
    };

    let seconds = 20.0;
    let control_dt = env.cfg.sim_dt * env.cfg.substeps as f64;
    let mut distance = 0.0;
    for i in 0..(seconds / control_dt) as usize {
        let actions = ppo.act_deterministic(&env.obs);
        let r = env.step(&actions);
        distance += r.forward_speed[0] as f64 * control_dt;
        if r.terminated[0] {
            println!("fell at t = {:.1} s", i as f64 * control_dt);
        }
        // `step` leaves kinematics from the start of the last substep: refresh before drawing.
        let mut data = env.sim.envs[0].clone();
        forward(&model, &mut data);
        data.time = i as f64 * control_dt;
        viewer.log(&model, &data)?;
    }
    println!(
        "walked {distance:.1} m in {seconds} s ({:.2} m/s)",
        distance / seconds
    );
    Ok(())
}
