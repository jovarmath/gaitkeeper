//! A chaotic double pendulum, streamed to Rerun.
//!
//!   cargo run --release --example double_pendulum --features viz
//!   cargo run --release --example double_pendulum --features viz -- --save pendulum.rrd

use gaitkeeper::ui::viz::Viewer;
use gaitkeeper::{BodyDesc, Data, JointKind, Model, WORLD, forward, step};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // ---- Build the model: two 1 m links hanging from hinges about the y axis ----
    let mut model = Model::new(0.0005);
    let link = |pos| BodyDesc {
        pos,
        mass: 1.0,
        ipos: [0.0, 0.0, -0.5],         // centre of mass halfway down the link
        inertia: [0.084, 0.084, 0.002], // thin 1 m rod: m l² / 12
        ..Default::default()
    };
    let upper = model.add_body("upper", WORLD, link([0.0, 0.0, 2.0]));
    model.add_joint(upper, JointKind::Hinge, [0.0, 1.0, 0.0]);
    let lower = model.add_body("lower", upper, link([0.0, 0.0, -1.0]));
    model.add_joint(lower, JointKind::Hinge, [0.0, 1.0, 0.0]);

    // ---- Initial state: almost upside down, so it goes chaotic ----
    let mut data = Data::new(&model);
    data.qpos.copy_from_slice(&[2.5, 0.5]);

    // ---- Viewer: live window, or a file with --save <path> ----
    let args: Vec<String> = std::env::args().collect();
    let viewer = match args.iter().position(|a| a == "--save") {
        Some(i) => Viewer::save(&model, args.get(i + 1).map_or("gaitkeeper.rrd", |s| s))?,
        None => Viewer::spawn(&model).unwrap_or_else(|e| {
            eprintln!("{e}\n\nOr skip the live viewer: add `-- --save out.rrd` and open it later.");
            std::process::exit(1);
        }),
    };

    // ---- Simulate 20 s, logging at 60 frames per second of sim time ----
    let log_every = (1.0 / 60.0 / model.timestep).round() as usize;
    let steps = (20.0 / model.timestep) as usize;
    for i in 0..steps {
        if i % log_every == 0 {
            forward(&model, &mut data);
            viewer.log(&model, &data)?;
        }
        step(&model, &mut data);
    }
    println!("simulated {:.1} s ({} steps)", data.time, steps);
    Ok(())
}
