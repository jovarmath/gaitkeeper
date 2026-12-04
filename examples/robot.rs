//! A real robot (URDF or MJCF, meshes and all) in a world you can change while it runs,
//! live in Rerun.
//!
//!   ./scripts/fetch_go2.sh                                  # once: Unitree Go2 meshes
//!   cargo run --release --example robot --features viz      # type commands in the terminal
//!   cargo run --release --example robot --features gui -- --gui   # plus a control panel
//!   cargo run --release --example robot --features viz -- --urdf path/to/robot.urdf
//!   cargo run --release --example robot --features viz -- --save robot.rrd --seconds 15
//!
//!   # Start from another world: a scene file, an empty floor, and/or extra items
//!   cargo run --release --example robot --features viz -- --world my.scene
//!   cargo run --release --example robot --features viz -- --world empty \
//!       --add "stairs at=1,0 steps=8 rise=0.05" --add "ball pos=0.5,0,1 radius=0.15"
//!   cargo run --release --example robot --features viz -- --items   # what you can add
//!
//!   # MuJoCo models (MJCF), e.g. from MuJoCo Menagerie:
//!   ./scripts/fetch_menagerie.sh unitree_go2
//!   cargo run --release --example robot --features viz -- --mjcf assets/menagerie/unitree_go2/scene.xml
//!
//! While it runs, type `help` in the terminal: add things (`ball pos=0,0,2`), `throw`,
//! `remove ball1`, `pause`, `reset`, `save my.scene`... The `--gui` panel sends the same
//! commands from buttons. The world is a `gaitkeeper::sandbox::Sandbox`.
//!
//! A URDF robot gets a position servo on every joint; an MJCF robot keeps the file's own
//! actuators (torque motors get a PD loop here, like a real robot's low-level controller).
//! It starts in the MJCF's "home" keyframe if there is one. Unitree robots stand and do a
//! slow squat and sway; others hold their starting pose.

use gaitkeeper::mjcf::{MjcfOptions, load_mjcf_file};
use gaitkeeper::sandbox::{COMMANDS, Sandbox, SharedStatus, Status, is_object_joint};
use gaitkeeper::urdf::{Actuation, UrdfOptions, load_urdf_file};
use gaitkeeper::viz::Viewer;
use gaitkeeper::{ActuatorKind, GroundContact, Model, forward, scene};
use std::sync::mpsc::{Receiver, channel};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

const PLAYGROUND: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/assets/scenes/playground.scene"
);
const GO2: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/assets/robots/go2_description/urdf/go2_description.urdf"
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
    if args.iter().any(|a| a == "--items") {
        print!("{}", scene::help());
        return Ok(());
    }
    let get = |name: &str| {
        args.iter()
            .position(|a| a == name)
            .and_then(|i| args.get(i + 1))
            .cloned()
    };
    let mjcf_path = get("--mjcf");
    let urdf_path = get("--urdf").unwrap_or(GO2.into());
    let save = get("--save");
    let seconds: f64 = get("--seconds")
        .and_then(|v| v.parse().ok())
        .unwrap_or(20.0);
    let gui = args.iter().any(|a| a == "--gui");

    // ---- The robot ----
    let (model, path) = match &mjcf_path {
        Some(p) => (load_mjcf_robot(p)?, p.clone()),
        None => (load_urdf_robot(&urdf_path)?, urdf_path.clone()),
    };
    println!(
        "{}: {} bodies, {} actuators, {} contact spheres, {} meshes/shapes",
        path.rsplit('/').next().unwrap_or(""),
        model.nbody() - 1,
        model.nu(),
        model.spheres.body.len(),
        model.visuals.body.len()
    );

    // ---- The world: a scene file (default: the playground), then any --add items ----
    let mut sb = Sandbox::new(model);
    match get("--world").as_deref() {
        Some("empty") => {}
        Some(file) => {
            sb.command(&format!("load {file}"))?;
        }
        None => {
            sb.command(&format!("load {PLAYGROUND}"))?;
        }
    }
    for (k, a) in args.iter().enumerate() {
        if a == "--add" {
            let item = args
                .get(k + 1)
                .ok_or("--add needs an item, e.g. --add \"ball pos=1,0,1\"")?;
            sb.add(item)
                .map_err(|e| format!("--add: {e}\n\n{}", scene::help()))?;
        }
    }

    // ---- Recording to a file: no commands, a fixed duration ----
    if let Some(file) = &save {
        let mut viewer = Viewer::save(&sb.model, file)?;
        println!("recording...");
        simulate(&mut sb, &mut viewer, None, None, Some(seconds))?;
        return Ok(());
    }

    // ---- Live: commands from the terminal (and the panel) ----
    let viewer = Viewer::spawn(&sb.model).map_err(|e| {
        format!("{e}\n\nOr skip the live viewer: add `--save out.rrd` and open it later.")
    })?;
    let (tx, rx) = channel::<String>();
    let status: SharedStatus = Arc::new(Mutex::new(Status::default()));
    {
        let tx = tx.clone();
        std::thread::spawn(move || {
            for line in std::io::stdin().lines() {
                let Ok(line) = line else { break };
                if tx.send(line).is_err() {
                    break;
                }
            }
        });
    }
    println!("live: type commands here (`help`), Ctrl+C to stop");
    if gui {
        #[cfg(feature = "gui")]
        {
            // The panel needs the main thread; the simulation gets its own.
            let st = status.clone();
            std::thread::spawn(move || {
                let (mut sb, mut viewer) = (sb, viewer);
                if let Err(e) = simulate(&mut sb, &mut viewer, Some(rx), Some(st), None) {
                    eprintln!("error: {e}");
                }
                std::process::exit(0);
            });
            gaitkeeper::panel::run(tx, status)?;
            std::process::exit(0); // panel closed: stop everything
        }
        #[cfg(not(feature = "gui"))]
        return Err("--gui needs the panel built in: run with `--features gui`".into());
    }
    let mut viewer = viewer;
    simulate(&mut sb, &mut viewer, Some(rx), Some(status), None)
}

/// Run the robot's controller and the physics, show it, and handle commands. Real time when
/// live; `until` seconds of simulated time when recording.
fn simulate(
    sb: &mut Sandbox,
    viewer: &mut Viewer,
    commands: Option<Receiver<String>>,
    status: Option<SharedStatus>,
    until: Option<f64>,
) -> Result<(), Box<dyn std::error::Error>> {
    // The robot's actuators (the base model's) never change, whatever is added.
    let act = sb.model.actuators.clone();
    let joints = sb.model.joints.clone();
    let names: Vec<String> = act.joint.iter().map(|&j| joints.name[j].clone()).collect();
    let qpos_of = |k: usize| joints.qpos_adr[act.joint[k]];
    let dof_of = |k: usize| joints.dof_adr[act.joint[k]];
    // Standing targets: the starting pose.
    let stand: Vec<f64> = (0..act.joint.len())
        .map(|k| sb.model.qpos0[qpos_of(k)])
        .collect();

    let dt = sb.model.timestep;
    let log_every = (1.0 / 60.0 / dt).round().max(1.0) as usize;
    // Real-time pacing: sim time `anchor.1` was at wall time `anchor.0`.
    let mut anchor = (Instant::now(), sb.data.time);
    let mut version = sb.version;
    let mut i = 0usize;
    loop {
        if until.is_some_and(|t| sb.data.time >= t) {
            break;
        }
        // ---- Commands ----
        if let Some(rx) = &commands {
            while let Ok(cmd) = rx.try_recv() {
                let reply = match sb.command(&cmd) {
                    Ok(r) => r,
                    Err(e) => format!("error: {e}"),
                };
                if !reply.is_empty() {
                    println!("{reply}");
                }
                if let Some(st) = &status {
                    st.lock().unwrap().say(if cmd == "help" {
                        COMMANDS.into()
                    } else {
                        reply
                    });
                }
            }
        }
        if sb.version != version {
            version = sb.version;
            viewer.set_model(&sb.model)?;
            anchor = (Instant::now(), sb.data.time);
        }
        if sb.paused {
            forward(&sb.model, &mut sb.data);
            viewer.log(&sb.model, &sb.data)?;
            update_status(&status, sb);
            std::thread::sleep(Duration::from_millis(30));
            anchor = (Instant::now(), sb.data.time);
            continue;
        }

        // ---- The robot's controller: after 1.5 s, squat and sway ----
        let t = (sb.data.time - 1.5).max(0.0);
        let ramp_in = t.min(1.0);
        let squat = ramp_in * 0.25 * (2.0 * std::f64::consts::PI * 0.4 * t).sin();
        let sway = ramp_in * 0.15 * (2.0 * std::f64::consts::PI * 0.25 * t).sin();
        for k in 0..act.joint.len() {
            let n = &names[k];
            let target = stand[k]
                + if n.ends_with("thigh_joint") {
                    squat
                } else if n.ends_with("calf_joint") {
                    -2.0 * squat
                } else if n.ends_with("hip_joint") {
                    sway
                } else {
                    0.0
                };
            sb.data.ctrl[k] = match act.kind[k] {
                ActuatorKind::Position => target,
                // A torque motor: PD control towards the target, in torque units / gear.
                ActuatorKind::Motor => {
                    let (q, v) = (sb.data.qpos[qpos_of(k)], sb.data.qvel[dof_of(k)]);
                    (60.0 * (target - q) - 2.0 * v) / act.gain[k]
                }
            };
        }

        // ---- Show, and keep to real time when live ----
        if i.is_multiple_of(log_every) {
            forward(&sb.model, &mut sb.data);
            viewer.log(&sb.model, &sb.data)?;
            update_status(&status, sb);
            if until.is_none() {
                let ahead = (sb.data.time - anchor.1) - anchor.0.elapsed().as_secs_f64();
                if ahead > 0.0 {
                    std::thread::sleep(Duration::from_secs_f64(ahead));
                } else if ahead < -0.25 {
                    anchor = (Instant::now(), sb.data.time); // fell behind: don't rush
                }
            }
        }
        sb.step();
        i += 1;
        if until.is_some() && i.is_multiple_of((5.0 / dt) as usize) {
            println!(
                "t = {:.0} s, robot height {:.2} m",
                sb.data.time, sb.data.qpos[2]
            );
        }
    }
    report(sb);
    Ok(())
}

fn update_status(status: &Option<SharedStatus>, sb: &Sandbox) {
    if let Some(st) = status {
        let mut st = st.lock().unwrap();
        st.time = sb.data.time;
        st.paused = sb.paused;
        st.info = format!("robot height {:.2} m", sb.data.qpos[2]);
        if st.items.as_slice() != sb.items() {
            st.items = sb.items().to_vec();
        }
    }
}

fn load_urdf_robot(path: &str) -> Result<Model, Box<dyn std::error::Error>> {
    let robot = load_urdf_file(
        path,
        &UrdfOptions {
            timestep: 5e-4,
            floating_base: true,
            base_pos: [0.0, 0.0, 0.45],
            actuation: Actuation::Position { kp: 60.0, kd: 2.0 },
            ground: Some(GroundContact::default()),
            ..Default::default()
        },
    )
    .map_err(|e| {
        if path == GO2 {
            format!("{e}\n\nRun ./scripts/fetch_go2.sh first to download the Go2 robot.")
        } else {
            e.to_string()
        }
    })?;
    for w in &robot.warnings {
        eprintln!("urdf: {w}");
    }
    let mut model = robot.model;
    // Standing pose, by joint name (Unitree naming); other robots keep qpos0.
    for jnt in 0..model.njoints() {
        let name = &model.joints.name[jnt];
        let angle = if name.ends_with("thigh_joint") {
            Some(0.8)
        } else if name.ends_with("calf_joint") {
            Some(-1.5)
        } else if name.ends_with("hip_joint") {
            Some(0.0)
        } else {
            None
        };
        if let Some(a) = angle {
            let qa = model.joints.qpos_adr[jnt];
            model.qpos0[qa] = a;
        }
    }
    Ok(model)
}

fn load_mjcf_robot(path: &str) -> Result<Model, Box<dyn std::error::Error>> {
    let robot = load_mjcf_file(
        path,
        &MjcfOptions {
            timestep: Some(5e-4),
            ..Default::default()
        },
    )?;
    for w in &robot.warnings {
        eprintln!("mjcf: {w}");
    }
    let mut model = robot.model.clone();
    if model.ground.is_none() {
        model.ground = Some(GroundContact::default());
    }
    // Start in the "home" keyframe (Menagerie's standing pose), if there is one.
    if let Some(q) = robot.keyframe("home").and_then(|k| k.qpos.as_ref())
        && q.len() == model.nq()
    {
        model.qpos0.copy_from_slice(q);
    }
    Ok(model)
}

/// Where the robot and every added object ended up.
fn report(sb: &Sandbox) {
    let (model, data) = (&sb.model, &sb.data);
    println!(
        "done at t = {:.1} s, robot height {:.2} m",
        data.time, data.qpos[2]
    );
    for jnt in (0..model.njoints()).filter(|&j| is_object_joint(sb, j)) {
        let qa = model.joints.qpos_adr[jnt];
        let p = &data.qpos[qa..qa + 3];
        let name = &model.bodies.name[model.joints.body[jnt]];
        println!("  {name}: ({:.2}, {:.2}, {:.2})", p[0], p[1], p[2]);
    }
}
