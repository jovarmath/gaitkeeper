//! Export a trained policy for a robot: ONNX (onnxruntime, TensorRT, ...) and gaitkeeper's
//! own `.policy` file (pure Rust, `gaitkeeper::train::policy::Policy`).
//!
//!   cargo run --release --example export --features rl -- --policy policies/trot --out trot
//!
//! writes `trot.onnx`, `trot.policy`, and `trot.check.csv`: observations from a walk with
//! the actions the Rust policy gave, to check another runtime against.

use burn::prelude::Device;
use gaitkeeper::CpuBatch;
use gaitkeeper::train::envs::VecEnv;
use gaitkeeper::train::policy::Policy;
use gaitkeeper::train::rl::{Ppo, PpoConfig};
use gaitkeeper::train::tasks::walk::QuadrupedWalk;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().collect();
    let get = |name: &str| {
        args.iter()
            .position(|a| a == name)
            .and_then(|i| args.get(i + 1))
            .cloned()
    };
    let from = get("--policy").unwrap_or("policies/trot".into());
    let out = get("--out").unwrap_or("trot".into());

    let task = QuadrupedWalk::default();
    let model = task.model();
    let mut env = VecEnv::new(CpuBatch::new(model, 1), task, 1);
    let ppo = Ppo::load(PpoConfig::default(), &env, Device::flex(), &from)?;
    let policy = ppo.policy();
    policy.save_onnx(&format!("{out}.onnx"))?;
    policy.save(&format!("{out}.policy"))?;
    let policy = Policy::load(&format!("{out}.policy"))?; // what a robot would load

    // Walk with the exported policy alone; record what it saw and did.
    let (no, na) = (policy.obs_size(), policy.action_size());
    let mut rows = String::new();
    let mut worst: f32 = 0.0;
    for _ in 0..200 {
        let obs = env.obs.clone();
        let a = policy.act(&obs);
        let net: Vec<f32> = ppo.act_deterministic(&obs);
        for (x, y) in a.iter().zip(&net) {
            worst = worst.max((x - y.clamp(-1.0, 1.0)).abs());
        }
        let line: Vec<String> = obs.iter().chain(&a).map(|x| format!("{x:e}")).collect();
        rows += &(line.join(",") + "\n");
        env.step(&a);
    }
    std::fs::write(format!("{out}.check.csv"), rows)?;
    println!(
        "wrote {out}.onnx and {out}.policy ({no} observations -> {na} actions, {} layers)",
        policy.layers.len()
    );
    println!(
        "over a 200-step walk the exported policy differs from the network by at most {worst:.1e}"
    );
    Ok(())
}
