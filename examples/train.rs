//! Train the quadruped to walk with PPO: physics on the GPU (wgpu), networks with Burn.
//!
//!   cargo run --release --example train --features rl,gpu
//!   cargo run --release --example train --features rl,gpu -- --envs 4096 --iters 1500 --out policies/walk
//!
//! Progress goes to the terminal and to `<out>.csv`; the policy is saved to
//! `<out>.bpk` + `<out>.norm` every 50 iterations. Watch it with the `play` example.

use burn::prelude::Device;
use gaitkeeper::envs::{QuadrupedWalk, WalkConfig, walk_model};
use gaitkeeper::gpu::GpuBatch;
use gaitkeeper::rl::{Ppo, PpoConfig};
use std::io::Write;
use std::time::Instant;

fn arg<T: std::str::FromStr>(name: &str, default: T) -> T {
    let args: Vec<String> = std::env::args().collect();
    args.iter()
        .position(|a| a == name)
        .and_then(|i| args.get(i + 1))
        .and_then(|v| v.parse().ok())
        .unwrap_or(default)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let n_envs: usize = arg("--envs", 4096);
    let iters: usize = arg("--iters", 1500);
    let out: String = arg("--out", "policies/walk".to_string());
    if let Some(dir) = std::path::Path::new(&out).parent() {
        std::fs::create_dir_all(dir)?;
    }

    let cfg = WalkConfig::default();
    let sim = GpuBatch::new(walk_model(&cfg), n_envs)?;
    println!(
        "physics on: {} ({:?})",
        sim.adapter_info().name,
        sim.adapter_info().device_type
    );
    let mut env = QuadrupedWalk::new(sim, cfg);

    let device = Device::default();
    println!("networks on: {device:?}");
    let mut ppo = Ppo::new(PpoConfig::default(), device);

    let mut csv = std::fs::File::create(format!("{out}.csv"))?;
    writeln!(
        csv,
        "iter,seconds,mean_reward,mean_speed,episode_len,falls_per_episode,policy_loss,value_loss,kl,lr,action_std"
    )?;
    let start = Instant::now();
    println!(
        "{:>5} {:>7} {:>8} {:>7} {:>7} {:>6} {:>8} {:>7} {:>9} {:>11} {:>15}",
        "iter",
        "time",
        "reward",
        "speed",
        "ep_len",
        "falls",
        "v_loss",
        "std",
        "lr",
        "env-steps/s",
        "rollout/update"
    );
    for it in 1..=iters {
        let s = ppo.iterate(&mut env);
        let secs = start.elapsed().as_secs_f64();
        println!(
            "{it:>5} {:>6.0}s {:>8.3} {:>6.2}m/s {:>7.0} {:>6.2} {:>8.4} {:>7.3} {:>9.2e} {:>11.0} {:>7.2}s/{:.2}s",
            secs,
            s.mean_reward,
            s.mean_speed,
            s.mean_episode_len,
            s.falls_per_episode,
            s.value_loss,
            s.action_std,
            s.learning_rate,
            s.env_steps_per_sec,
            s.rollout_secs,
            s.update_secs
        );
        writeln!(
            csv,
            "{it},{secs:.1},{},{},{},{},{},{},{},{},{}",
            s.mean_reward,
            s.mean_speed,
            s.mean_episode_len,
            s.falls_per_episode,
            s.policy_loss,
            s.value_loss,
            s.kl,
            s.learning_rate,
            s.action_std
        )?;
        if it % 50 == 0 || it == iters {
            ppo.save(&out)?;
        }
    }
    println!("saved policy to {out}.bpk / {out}.norm");
    Ok(())
}
