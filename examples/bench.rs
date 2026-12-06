//! Step-time benchmark.   cargo run --release --example bench
//! Add `-- --phases` for a per-phase breakdown, `--features gpu` for the GPU backend.

use gaitkeeper::models::{pendulum_chain, quadruped};
use gaitkeeper::physics::dynamics::{
    bias_forces, contact_forces, factor_mass_matrix, implicit_mass_matrix, mass_matrix,
    solve_mass_matrix,
};
use gaitkeeper::physics::kinematics::{fwd_position, fwd_velocity};
use gaitkeeper::{BatchSim, CpuBatch, Data, Model, step};
use std::hint::black_box;
use std::time::Instant;

fn time_per_call(n: usize, mut f: impl FnMut()) -> f64 {
    for _ in 0..n / 10 {
        f(); // warm up
    }
    let t = Instant::now();
    for _ in 0..n {
        f();
    }
    t.elapsed().as_secs_f64() / n as f64 * 1e6
}

fn bench(name: &str, model: &Model, phases: bool) {
    let mut data = Data::new(model);
    data.qvel
        .iter_mut()
        .enumerate()
        .for_each(|(i, v)| *v = 0.1 * i as f64);
    let n = 100_000;
    let us = time_per_call(n, || step(model, black_box(&mut data)));
    println!(
        "{name:<18} nv={:<3} {us:>7.2} µs/step  {:>9.0} steps/s",
        model.nv(),
        1e6 / us
    );
    if phases {
        let d = &mut data;
        let parts = [
            (
                "position",
                time_per_call(n, || fwd_position(model, black_box(d))),
            ),
            (
                "velocity",
                time_per_call(n, || fwd_velocity(model, black_box(d))),
            ),
            (
                "mass matrix",
                time_per_call(n, || mass_matrix(model, black_box(d))),
            ),
            (
                "bias forces",
                time_per_call(n, || bias_forces(model, black_box(d))),
            ),
            (
                "contact",
                time_per_call(n, || contact_forces(model, black_box(d))),
            ),
            (
                "M + dt·C, factor",
                time_per_call(n, || {
                    implicit_mass_matrix(model, black_box(d));
                    factor_mass_matrix(model, d)
                }),
            ),
            ("solve", {
                let (qld, mut x) = (d.qld.clone(), d.qacc.clone());
                time_per_call(n, || solve_mass_matrix(model, &qld, black_box(&mut x)))
            }),
        ];
        for (phase, t) in parts {
            println!("    {phase:<14} {t:>7.2} µs  ({:>3.0}%)", 100.0 * t / us);
        }
    }
}

fn bench_batch(name: &str, batch: &mut dyn BatchSim) {
    let n_envs = batch.n_envs();
    batch.step(10); // warm up
    let n = 200;
    let t = Instant::now();
    batch.step(n);
    let secs = t.elapsed().as_secs_f64();
    println!(
        "{name:<18} {n_envs:>6} envs  {:>12.0} env-steps/s",
        (n * n_envs) as f64 / secs
    );
}

fn main() {
    let phases = std::env::args().any(|a| a == "--phases");
    bench("double pendulum", &pendulum_chain(2, 1e-4), phases);
    bench("quadruped", &quadruped(1e-4), phases);
    bench("30-link chain", &pendulum_chain(30, 1e-4), phases);

    println!("\nCPU batch ({} threads):", rayon::current_num_threads());
    for n_envs in [1, 12, 1024, 4096] {
        bench_batch("quadruped", &mut CpuBatch::new(quadruped(1e-4), n_envs));
    }

    #[cfg(feature = "gpu")]
    {
        use gaitkeeper::train::gpu::GpuBatch;
        match GpuBatch::new(quadruped(1e-4), 1) {
            Err(e) => println!("\nGPU: {e}"),
            Ok(g) => {
                let info = g.adapter_info();
                println!(
                    "\nGPU batch on {} ({:?}, {:?}):",
                    info.name, info.device_type, info.backend
                );
                for n_envs in [1024, 4096, 16384, 65536] {
                    bench_batch(
                        "quadruped",
                        &mut GpuBatch::new(quadruped(1e-4), n_envs).unwrap(),
                    );
                }
            }
        }
    }
}
