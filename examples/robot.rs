//! A real robot (the Unitree Go2, from its URDF, meshes and all) in the playground world,
//! trotting where you steer it, in the gaitkeeper app. The same, in code, as
//! `gaitkeeper go2.urdf --trot`: this is how to put your own robot and controller together.
//!
//!   ./scripts/fetch_go2.sh                                   # once: the Go2's meshes
//!   cargo run --release --example robot --features studio   # Walk / Left / Right buttons
//!   cargo run --release --example robot --features studio -- --walk --at "4 left"
//!   cargo run --release --example robot -- --seconds 15 --at "5 left"   # no window
//!
//! Contacts are MuJoCo-style constraints at a 2 ms timestep. In the app, the command line
//! (under Messages) takes what the sandbox does: `ball pos=1,0,1`, `throw`, `left`, `help`.
//! The trot is `world::trot::Trot`, a `Controller`: write your own the same way.

use gaitkeeper::io::urdf::{Actuation, UrdfOptions, load_urdf_file};
use gaitkeeper::world::sandbox::Sandbox;
use gaitkeeper::world::trot::Trot;
use gaitkeeper::{GroundContact, Model};

const GO2: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/assets/robots/go2_description/urdf/go2_description.urdf"
);
const PLAYGROUND: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/assets/scenes/playground.scene"
);

fn main() {
    // Print errors as plain text (returning them from main would show them escaped).
    if let Err(e) = run() {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}

fn run() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().collect();
    let get = |name: &str| {
        args.iter()
            .position(|a| a == name)
            .and_then(|i| args.get(i + 1))
            .cloned()
    };

    // ---- The robot, in the playground, driven by the trot ----
    let mut sb = Sandbox::new(go2()?);
    sb.command(&format!("load {PLAYGROUND}"))?;
    sb.set_controller(Box::new(Trot::default()));
    if args.iter().any(|a| a == "--walk") {
        sb.command("walk")?;
    }
    // Commands at set times: --at "4 left" --at "7 straight"
    for (k, a) in args.iter().enumerate() {
        if a == "--at" {
            let (t, cmd) = args
                .get(k + 1)
                .and_then(|v| v.split_once(' '))
                .and_then(|(t, c)| Some((t.parse::<f64>().ok()?, c)))
                .ok_or("--at needs a time and a command, e.g. --at \"4 left\"")?;
            sb.at(t, cmd);
        }
    }

    match get("--seconds") {
        Some(s) => printed(sb, s.parse()?),
        None => in_the_app(sb),
    }
}

/// The Go2 from its URDF: a floating base, a position servo on every joint, standing.
fn go2() -> Result<Model, Box<dyn std::error::Error>> {
    let robot = load_urdf_file(
        GO2,
        &UrdfOptions {
            timestep: 2e-3,
            floating_base: true,
            base_pos: [0.0, 0.0, 0.45],
            actuation: Actuation::Position { kp: 60.0, kd: 2.0 },
            ground: Some(GroundContact::default()),
            ..Default::default()
        },
    )
    .map_err(|e| {
        format!("{e}\n\nRun ./scripts/fetch_go2.sh first to download the Go2's meshes.")
    })?;
    let mut model = robot.model;
    model.solver = gaitkeeper::Solver::Constraint(Default::default());
    Trot::stand_pose(&mut model); // URDF robots start straight-legged
    Ok(model)
}

#[cfg(feature = "studio")]
fn in_the_app(mut sb: Sandbox) -> Result<(), Box<dyn std::error::Error>> {
    use gaitkeeper::ui::studio::{self, Start};
    if !sb.drive.walking {
        println!("press Walk (or type `walk` under Messages)");
    }
    sb.paused = false;
    studio::run(Start {
        sandbox: sb,
        title: "Go2".into(),
        ctrl0: None,
    })?;
    Ok(())
}

#[cfg(not(feature = "studio"))]
fn in_the_app(_: Sandbox) -> Result<(), Box<dyn std::error::Error>> {
    Err("the app needs `--features studio` (or run without a window: --seconds 15)".into())
}

/// No window: run `seconds`, printing where the robot is.
fn printed(mut sb: Sandbox, seconds: f64) -> Result<(), Box<dyn std::error::Error>> {
    if !sb.drive.walking {
        sb.command("walk")?;
    }
    let mut next_print = 0.0;
    while sb.data.time < seconds {
        if sb.data.time >= next_print - 1e-9 {
            let [w, x, y, z] = sb.data.xquat[1];
            let heading = (2.0 * (w * z + x * y)).atan2(1.0 - 2.0 * (y * y + z * z));
            let q = &sb.data.qpos;
            println!(
                "t = {:>4.1} s  at ({:+.2}, {:+.2})  height {:.2} m  heading {:+4.0}°",
                sb.data.time,
                q[0],
                q[1],
                q[2],
                heading.to_degrees()
            );
            next_print += 1.0;
        }
        for m in sb.take_messages() {
            println!("  {m}");
        }
        sb.step();
    }
    Ok(())
}
