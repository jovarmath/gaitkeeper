//! A custom robot + custom task, start to finish: the template for your own.
//!
//! 1. The robot comes from a URDF file (`assets/cartpole.urdf`).
//! 2. `Balance` is the task: what the policy sees, what it controls, what it is rewarded for.
//! 3. PPO trains it (about a minute), then it plays in Rerun.
//!
//!   cargo run --release --example cartpole --features rl,viz
//!   cargo run --release --example cartpole --features rl,viz -- --iters 200 --save cartpole.rrd
//!   cargo run --release --example cartpole --features rl,viz -- --play-only

use burn::prelude::Device;
use gaitkeeper::envs::{Ctx, Outcome, Rng, Task, VecEnv};
use gaitkeeper::rl::{Ppo, PpoConfig, train};
use gaitkeeper::urdf::{Actuation, UrdfOptions, load_urdf_file};
use gaitkeeper::viz::Viewer;
use gaitkeeper::{CpuBatch, Model};

// ---------------------------------------------------------------------------
// 1. The robot
// ---------------------------------------------------------------------------

fn cartpole() -> Result<Model, Box<dyn std::error::Error>> {
    let robot = load_urdf_file(
        concat!(env!("CARGO_MANIFEST_DIR"), "/assets/cartpole.urdf"),
        &UrdfOptions {
            timestep: 2e-3,
            // A force motor on each joint: force = 20 N × ctrl (limited by <limit effort>).
            actuation: Actuation::Motor { gain: 20.0 },
            ..Default::default()
        },
    )?;
    for w in &robot.warnings {
        eprintln!("urdf: {w}");
    }
    let mut model = robot.model;
    // The URDF puts a motor on the pole hinge too; the classic problem only pushes the cart.
    // Give it no strength rather than removing it (keeps ctrl indices simple).
    let hinge = model.joint_id("hinge").expect("joint 'hinge'");
    let a = model.joint_actuator(hinge).unwrap();
    model.actuators.gain[a] = 0.0;
    Ok(model)
}

// ---------------------------------------------------------------------------
// 2. The task
// ---------------------------------------------------------------------------

/// Keep the pole upright and the cart near the middle of the rail.
struct Balance {
    cart: usize, // qpos/qvel index of the slider
    pole: usize, // ...and of the hinge
}

impl Balance {
    fn new(model: &Model) -> Self {
        let adr = |name: &str| model.joints.qpos_adr[model.joint_id(name).unwrap()];
        Self {
            cart: adr("slider"),
            pole: adr("hinge"),
        }
    }
}

impl Task for Balance {
    type State = (); // nothing to remember between steps

    fn obs_size(&self) -> usize {
        5
    }
    fn action_size(&self) -> usize {
        1
    }
    fn substeps(&self) -> usize {
        10 // 2 ms physics × 10 = 50 Hz control
    }
    fn max_episode_steps(&self) -> u32 {
        500 // 10 s
    }
    fn info_names(&self) -> Vec<String> {
        vec!["tilt_deg".into(), "cart_x".into()]
    }

    fn reset(&self, _: &Model, rng: &mut Rng, qpos: &mut [f64], qvel: &mut [f64], _: &mut ()) {
        qpos[self.cart] = rng.range(-0.5, 0.5);
        qpos[self.pole] = rng.range(-0.2, 0.2);
        qvel[self.cart] = rng.range(-0.2, 0.2);
        qvel[self.pole] = rng.range(-0.2, 0.2);
    }

    fn apply_action(&self, _: &Model, action: &[f32], ctrl: &mut [f64]) {
        ctrl[0] = action[0] as f64; // push the cart, ±20 N
        ctrl[1] = 0.0;
    }

    fn observe(&self, ctx: &Ctx, _: &(), obs: &mut [f32]) {
        let (q, v) = (&ctx.data.qpos, &ctx.data.qvel);
        let angle = q[self.pole];
        // sin/cos instead of the raw angle: no jump at ±180°.
        let o = [
            q[self.cart],
            v[self.cart],
            angle.sin(),
            angle.cos(),
            v[self.pole],
        ];
        for (dst, x) in obs.iter_mut().zip(o) {
            *dst = x as f32;
        }
    }

    fn evaluate(&self, ctx: &Ctx, _: &mut (), info: &mut [f32]) -> Outcome {
        let (q, v) = (&ctx.data.qpos, &ctx.data.qvel);
        let (x, angle) = (q[self.cart], q[self.pole]);
        let reward = angle.cos()                       // 1 when upright
            - 0.05 * x * x                             // stay near the middle
            - 0.005 * v[self.pole] * v[self.pole]      // no wild swinging
            - 0.01 * (ctx.action[0] as f64).powi(2); // gentle pushes
        info[0] = angle.abs().to_degrees() as f32;
        info[1] = x as f32;
        Outcome {
            reward: reward as f32,
            // Fell over, or ran off the rail.
            terminated: angle.abs() > 0.8 || x.abs() > 2.4,
        }
    }
}

// ---------------------------------------------------------------------------
// 3. Train, then watch
// ---------------------------------------------------------------------------

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().collect();
    let get = |name: &str| {
        args.iter()
            .position(|a| a == name)
            .and_then(|i| args.get(i + 1))
            .cloned()
    };
    let iters: usize = get("--iters").and_then(|v| v.parse().ok()).unwrap_or(150);
    let out = "policies/cartpole";
    let ppo_cfg = PpoConfig {
        hidden: vec![64, 64],
        horizon: 32,
        ..Default::default()
    };

    let model = cartpole()?;
    println!(
        "loaded cartpole: {} bodies, joints {:?}, {} actuators",
        model.nbody(),
        model.joints.name,
        model.nu()
    );

    if !args.iter().any(|a| a == "--play-only") {
        // 1024 copies on the CPU (tiny robot: the GPU would not help much).
        let task = Balance::new(&model);
        let mut env = VecEnv::new(CpuBatch::new(model.clone(), 1024), task, 0);
        let mut ppo = Ppo::for_env(ppo_cfg.clone(), &env, Device::default());
        train(&mut ppo, &mut env, iters, out)?;
    }

    // Watch one copy, in a 30 s episode.
    let viewer = match get("--save") {
        Some(path) => Viewer::save(&model, &path)?,
        None => Viewer::spawn(&model).unwrap_or_else(|e| {
            eprintln!("{e}\n\nOr skip the live viewer: add `--save out.rrd` and open it later.");
            std::process::exit(1);
        }),
    };
    let mut env = VecEnv::new(CpuBatch::new(model.clone(), 1), Balance::new(&model), 42);
    env.reset(&[0]);
    let ppo = Ppo::load(ppo_cfg, &env, Device::flex(), out)?;
    let dt = env.control_dt();
    let (mut worst, mut falls) = (0.0f32, 0);
    for i in 0..(30.0 / dt) as usize {
        let r = env.step(&ppo.act_deterministic(&env.obs));
        worst = worst.max(r.info[0]);
        if r.terminated[0] {
            falls += 1;
        }
        let mut data = env.data(0).clone();
        data.time = i as f64 * dt;
        viewer.log(&model, &data)?;
    }
    println!("30 s of balancing: {falls} falls, largest tilt {worst:.1}°");
    Ok(())
}
