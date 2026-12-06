//! Run a robot: a four-legged robot trots with a trained policy, in pure Rust.
//!
//!   cargo run --release --example run_robot                    # numbers only
//!   cargo run --release --example run_robot --features studio  # in the gaitkeeper app (egui)
//!   cargo run --release --example run_robot --features viz     # + 3D, in Rerun
//!   cargo run --release --example run_robot --features viz -- --save trot.rrd
//!   cargo run --release --example run_robot -- --seconds 20 --push 1.0
//!
//! With `studio`, the robot trots in the gaitkeeper app: shove it (Ctrl+drag a body),
//! throw balls at it, add stairs, or take the motors over from the policy (Controls).
//!
//! Otherwise, the whole loop of a real robot, printed as it goes. With the `viz` feature it is also
//! shown live in the Rerun viewer, in real time (install the viewer once:
//! `cargo install rerun-cli --version 0.45.0 --locked`); `--save` records instead. Every 20 ms (50 Hz) the robot
//!   1. senses: joint angles and speeds, body tilt and spin, the gait clock (`observe`),
//!   2. decides: the policy turns that into 12 numbers in [-1, 1] (`Policy::act`),
//!   3. acts: those become joint-angle targets for its 12 servos (`apply_action`),
//!
//! Then the physics runs 20 steps of 1 ms. Halfway through, the robot gets a sideways
//! shove: it takes 1.5 m/s and keeps going; at 2.5 m/s it falls and restarts.
//!
//! The policy (`policies/trot.policy`, not in git: `policies/` is ignored) comes from
//! `examples/train.rs`, exported with `examples/export.rs`; without it, this says how
//! to make it.

use gaitkeeper::prelude::*;
use gaitkeeper::train::tasks::walk::QuadrupedWalk;

fn main() {
    if let Err(e) = run() {
        eprintln!("run_robot: {e}");
        std::process::exit(1);
    }
}

fn run() -> Result<(), Box<dyn std::error::Error>> {
    // The robot and its task (what it senses, how its actions drive the motors).
    let task = QuadrupedWalk {
        max_episode_steps: u32::MAX, // no time limit
        ..Default::default()
    };
    // The brain.
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/policies/trot.policy");
    let policy = Policy::load(path).map_err(|e| {
        format!(
            "{e}\n\nNo trained policy yet. Train one and export it:\n  \
             cargo run --release --example train --features rl,gpu -- --out policies/trot\n  \
             cargo run --release --example export --features rl -- --policy policies/trot --out policies/trot"
        )
    })?;
    if cfg!(feature = "studio") {
        in_the_app(task, policy)
    } else {
        printed(task, policy)
    }
}

/// In the app: the policy drives the robot through the same task code, every 20 ms of
/// simulated time, while you watch and poke at it.
#[cfg(feature = "studio")]
fn in_the_app(task: QuadrupedWalk, policy: Policy) -> Result<(), Box<dyn std::error::Error>> {
    use gaitkeeper::train::policy::TaskPolicy;
    use gaitkeeper::ui::studio::{self, Start};
    use gaitkeeper::world::sandbox::Sandbox;
    let mut sandbox = Sandbox::new(task.model());
    sandbox.set_controller(Box::new(TaskPolicy::new(task, policy)?));
    studio::run(Start {
        sandbox,
        title: "trot policy".into(),
        ctrl0: None,
    })?;
    Ok(())
}

#[cfg(not(feature = "studio"))]
fn in_the_app(_: QuadrupedWalk, _: Policy) -> Result<(), Box<dyn std::error::Error>> {
    unreachable!()
}

/// The loop written out, printing what the robot does (and, with `viz`, showing it).
fn printed(task: QuadrupedWalk, policy: Policy) -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().collect();
    let get = |name: &str, default: f64| {
        args.iter()
            .position(|a| a == name)
            .and_then(|i| args.get(i + 1))
            .and_then(|v| v.parse().ok())
            .unwrap_or(default)
    };
    let seconds = get("--seconds", 12.0);
    let push = get("--push", 0.8); // m/s, sideways

    let model = task.model();
    let mut env = VecEnv::new(CpuBatch::new(model.clone(), 1), task, 1);
    env.reset(&[0]); // start the gait clock at 0
    assert_eq!(policy.obs_size(), env.obs.len(), "policy and task disagree");

    println!(
        "robot: {} bodies, {} joints, {} motors; policy: {} -> {} ({} layers)\n",
        model.nbody(),
        model.njoints(),
        model.nu(),
        policy.obs_size(),
        policy.action_size(),
        policy.layers.len()
    );
    // The 3D view (feature `viz`).
    #[cfg(feature = "viz")]
    let viewer = {
        use gaitkeeper::ui::viz::Viewer;
        let save = args
            .iter()
            .position(|a| a == "--save")
            .and_then(|i| args.get(i + 1));
        match save {
            Some(path) => Viewer::save(&model, path)?,
            None => Viewer::spawn(&model)?,
        }
    };
    #[cfg(feature = "viz")]
    let realtime = !args.iter().any(|a| a == "--save");
    #[cfg(not(feature = "viz"))]
    println!("(numbers only; for the 3D view add `--features viz`)\n");
    let start = std::time::Instant::now();

    println!("  time   x (m)   y (m)  height  speed (m/s)  tilt");

    let dt = env.control_dt(); // 0.02 s
    let torso = 1;
    let (mut qpos, mut qvel) = (vec![0.0; model.nq()], vec![0.0; model.nv()]);
    let mut pushed = false;
    let mut fell = false;
    let mut walked = 0.0; // forward speed × time (survives a restart)
    let steps = (seconds / dt).round() as usize;
    for i in 1..=steps {
        let t = i as f64 * dt;

        // Sense -> decide -> act -> physics.
        let action = policy.act(&env.obs);
        let r = env.step(&action);
        let (terminated, speed) = (r.terminated[0], r.info[0]); // info[0]: forward speed
        walked += speed as f64 * dt;
        if terminated {
            println!("  {t:5.2}  fell over: restarting");
            fell = true;
        }

        // A sideways shove halfway through.
        if !pushed && t >= seconds / 2.0 {
            env.sim.get_state(&mut qpos, &mut qvel);
            qvel[1] += push; // the free joint's y velocity
            env.sim.set_state(&qpos, &qvel);
            pushed = true;
            println!("  {t:5.2}  -- shoved sideways at {push} m/s --");
        }

        // Show it, at the pace of the simulated clock.
        #[cfg(feature = "viz")]
        {
            let mut data = env.data(0).clone();
            gaitkeeper::forward(&model, &mut data); // contact forces too, for the arrows
            data.time = t;
            viewer.log(&model, &data)?;
            let ahead = t - start.elapsed().as_secs_f64();
            if realtime && ahead > 0.0 {
                std::thread::sleep(std::time::Duration::from_secs_f64(ahead));
            }
        }

        // Report twice a second.
        if i % 25 == 0 {
            let d = env.data(0);
            let p = d.xpos[torso];
            let q = d.xquat[torso];
            // How far the torso's up axis leans from vertical.
            let up_z = 1.0 - 2.0 * (q[1] * q[1] + q[2] * q[2]);
            println!(
                "  {t:5.2}  {:6.2}  {:6.2}  {:6.3}  {:11.2}  {:4.0}°",
                p[0],
                p[1],
                p[2],
                speed,
                up_z.clamp(-1.0, 1.0).acos().to_degrees()
            );
        }
    }
    let _ = start;
    println!(
        "\nwalked {walked:.1} m in {seconds} s ({:.2} m/s){}",
        walked / seconds,
        if fell {
            ", with a fall"
        } else {
            ", without falling"
        }
    );
    Ok(())
}
