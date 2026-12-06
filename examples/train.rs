//! Train the quadruped to trot with PPO: physics on the GPU (wgpu), networks with Burn.
//!
//!   cargo run --release --example train --features rl,gpu
//!   cargo run --release --example train --features rl,gpu -- --envs 4096 --iters 1000 --out policies/trot
//!
//! Progress goes to the terminal and to `<out>.csv`; the policy is saved to
//! `<out>.bpk` + `<out>.norm` every 50 iterations. Watch it with the `play` example.

use burn::prelude::Device;
use gaitkeeper::train::envs::VecEnv;
use gaitkeeper::train::gpu::GpuBatch;
use gaitkeeper::train::rl::{Ppo, PpoConfig, train};
use gaitkeeper::train::tasks::walk::QuadrupedWalk;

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
    let iters: usize = arg("--iters", 1000);
    let out: String = arg("--out", "policies/trot".to_string());

    let task = QuadrupedWalk::default();
    let sim = GpuBatch::new(task.model(), n_envs)?;
    let info = sim.adapter_info();
    println!("physics on: {} ({:?})", info.name, info.device_type);
    let mut env = VecEnv::new(sim, task, 0);

    let device = Device::default();
    println!("networks on: {device:?}");
    let mut ppo = Ppo::for_env(PpoConfig::default(), &env, device);
    train(&mut ppo, &mut env, iters, &out)
}
