//! Step time on MJCF scenes, to compare with MuJoCo (`scripts/mujoco_bench.py`, same output).
//!
//!     cargo run --release --example vs_mujoco -- benches/scenes/*.xml [--steps N]
//!
//! Each scene runs from its initial state; the time is the best of 5 runs.

use gaitkeeper::io::mjcf::{MjcfOptions, load_mjcf_file};
use gaitkeeper::{Data, step};
use std::time::Instant;

fn main() {
    let mut args: Vec<String> = std::env::args().skip(1).collect();
    let mut steps = 2000;
    if let Some(i) = args.iter().position(|a| a == "--steps") {
        steps = args[i + 1].parse().expect("--steps N");
        args.drain(i..i + 2);
    }
    for path in &args {
        let model = load_mjcf_file(path, &MjcfOptions::default())
            .unwrap_or_else(|e| panic!("{path}: {e}"))
            .model;
        // Best of 5 runs (the same trajectory each time), as scripts/mujoco_bench.py.
        let mut us = f64::MAX;
        for _ in 0..5 {
            let mut data = Data::new(&model);
            let t = Instant::now();
            for _ in 0..steps {
                step(&model, &mut data);
            }
            us = us.min(t.elapsed().as_secs_f64() / steps as f64 * 1e6);
        }
        let mut data = Data::new(&model);
        let (mut ncon, mut nefc, mut nit) = (0, 0, 0);
        for _ in 0..steps {
            step(&model, &mut data);
            ncon += data.efc.contacts.len();
            nefc += data.efc.len();
            nit += data.efc.iterations;
        }
        let n = steps as f64;
        let name = path.rsplit('/').next().unwrap();
        println!(
            "{name:<18} nv={:<4} {us:8.1} µs/step  contacts {:6.1}  rows {:7.1}  iterations {:5.2}  final qpos[2] {:.3}",
            model.nv(),
            ncon as f64 / n,
            nefc as f64 / n,
            nit as f64 / n,
            data.qpos[2]
        );
    }
}
