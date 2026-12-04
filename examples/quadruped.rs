//! A quadruped drops onto the ground, stands, then trots with an open-loop gait.
//!
//!   cargo run --release --example quadruped --features viz
//!   cargo run --release --example quadruped --features viz -- --save quadruped.rrd

use gaitkeeper::models::{QUADRUPED_STAND, quadruped};
use gaitkeeper::viz::Viewer;
use gaitkeeper::{Data, forward, step};
use std::f64::consts::PI;

/// PD gains for every leg joint: torque = KP·(target − q) − KD·q̇.
const KP: f64 = 100.0;
const KD: f64 = 2.0;
/// Trot: steps per second, hip swing amplitude (rad), extra knee bend while swinging (rad).
const FREQ: f64 = 2.0;
const SWING: f64 = 0.25;
const LIFT: f64 = 0.6;
/// Stand still for this long before trotting.
const STAND_TIME: f64 = 1.5;

/// Target angles for the 12 leg joints at time `t`.
fn gait_targets(t: f64) -> [f64; 12] {
    let mut target = QUADRUPED_STAND;
    if t < STAND_TIME {
        return target;
    }
    // Fade the gait in over half a second so it does not start with a jerk.
    let ramp = ((t - STAND_TIME) / 0.5).min(1.0);
    // Legs in order fl, fr, hl, hr. Diagonal pairs (fl+hr, fr+hl) move together.
    for (leg, phase) in [0.0, PI, PI, 0.0].into_iter().enumerate() {
        let a = 2.0 * PI * FREQ * t + phase;
        // Hip angle increasing = foot moving backward = stance (pushing the body forward).
        target[leg * 3 + 1] += ramp * SWING * a.sin();
        // While the hip angle decreases (cos < 0) the foot swings forward: lift it.
        target[leg * 3 + 2] -= ramp * LIFT * (-a.cos()).max(0.0);
    }
    target
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let model = quadruped(2e-4);
    let mut data = Data::new(&model);

    let args: Vec<String> = std::env::args().collect();
    let viewer = match args.iter().position(|a| a == "--save") {
        Some(i) => Viewer::save(&model, args.get(i + 1).map_or("quadruped.rrd", |s| s))?,
        None => Viewer::spawn(&model).unwrap_or_else(|e| {
            eprintln!("{e}\n\nOr skip the live viewer: add `-- --save out.rrd` and open it later.");
            std::process::exit(1);
        }),
    };

    let duration = 8.0;
    let log_every = (1.0 / 60.0 / model.timestep).round() as usize;
    let steps = (duration / model.timestep) as usize;
    for i in 0..steps {
        // PD control: free joint is qpos[0..7] / qvel[0..6]; leg joints follow.
        let target = gait_targets(data.time);
        for j in 0..12 {
            let (q, v) = (data.qpos[7 + j], data.qvel[6 + j]);
            data.qfrc_applied[6 + j] = KP * (target[j] - q) - KD * v;
        }

        if i % log_every == 0 {
            forward(&model, &mut data);
            viewer.log(&model, &data)?;
        }
        if i % (steps / 8) == 0 {
            let up = 1.0 - 2.0 * (data.qpos[4].powi(2) + data.qpos[5].powi(2)); // torso z-axis · world z
            println!(
                "t={:>4.1}s  torso x={:+.3} m  height={:.3} m  uprightness={:.3}",
                data.time, data.qpos[0], data.qpos[2], up
            );
        }
        step(&model, &mut data);
    }
    println!(
        "t={:>4.1}s  torso x={:+.3} m  height={:.3} m",
        data.time, data.qpos[0], data.qpos[2]
    );
    Ok(())
}
