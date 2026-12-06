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
//! Contacts are MuJoCo-style constraints at a 2 ms timestep; `--solver penalty` uses the
//! older penalty springs (0.5 ms), as the GPU backend does.
//!
//! While it runs, type `help` in the terminal: add things (`ball pos=0,0,2`), `throw`,
//! `remove ball1`, `pause`, `reset`, `save my.scene`... The `--gui` panel sends the same
//! commands from buttons. The world is a `gaitkeeper::world::sandbox::Sandbox`.
//!
//! A URDF robot gets a position servo on every joint; an MJCF robot keeps the file's own
//! actuators (torque motors get a PD loop here, like a real robot's low-level controller).
//! It starts in the MJCF's "home" keyframe if there is one. Four-legged robots with Unitree
//! joint names trot when told to (`walk`, `stop`, `left`, `right`, `straight`, or `--walk`
//! to start walking); others hold their starting pose.

use gaitkeeper::io::mjcf::{MjcfOptions, load_mjcf_file};
use gaitkeeper::io::urdf::{Actuation, UrdfOptions, load_urdf_file};
use gaitkeeper::ui::viz::Viewer;
use gaitkeeper::world::sandbox::{COMMANDS, Drive, Sandbox, SharedStatus, Status, is_object_joint};
use gaitkeeper::world::scene;
use gaitkeeper::{ActuatorKind, GroundContact, Model, Solver, forward};
use std::f64::consts::PI;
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
    // Contacts: MuJoCo-style constraints (default) or penalty springs.
    let constraint = match get("--solver").as_deref() {
        None | Some("constraint") => true,
        Some("penalty") => false,
        Some(o) => return Err(format!("--solver {o}: use constraint or penalty").into()),
    };

    // ---- The robot ----
    let (model, path) = match &mjcf_path {
        Some(p) => (load_mjcf_robot(p, constraint)?, p.clone()),
        None => (load_urdf_robot(&urdf_path, constraint)?, urdf_path.clone()),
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
    let mut model = model;
    add_imu(&mut model);
    model.solver = if constraint {
        match model.solver {
            Solver::Constraint(o) => Solver::Constraint(o), // the MJCF file's options
            Solver::Penalty => Solver::Constraint(Default::default()),
        }
    } else {
        Solver::Penalty
    };
    let mut sb = Sandbox::new(model);
    if args.iter().any(|a| a == "--walk") {
        sb.drive.walking = true;
    }
    // Commands at set times: --at "3 left" --at "6 straight"
    let mut script: Vec<(f64, String)> = Vec::new();
    for (k, a) in args.iter().enumerate() {
        if a == "--at" {
            let v = args.get(k + 1).map(String::as_str).unwrap_or("");
            let (t, cmd) = v
                .split_once(' ')
                .and_then(|(t, c)| Some((t.parse::<f64>().ok()?, c.to_string())))
                .ok_or("--at needs a time and a command, e.g. --at \"3 left\"")?;
            script.push((t, cmd));
        }
    }
    script.sort_by(|a, b| b.0.total_cmp(&a.0)); // soonest last, to pop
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
        simulate(&mut sb, &mut viewer, None, None, Some(seconds), script)?;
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
                if let Err(e) = simulate(&mut sb, &mut viewer, Some(rx), Some(st), None, script) {
                    eprintln!("error: {e}");
                }
                std::process::exit(0);
            });
            gaitkeeper::ui::panel::run(tx, status)?;
            std::process::exit(0); // panel closed: stop everything
        }
        #[cfg(not(feature = "gui"))]
        return Err("--gui needs the panel built in: run with `--features gui`".into());
    }
    let mut viewer = viewer;
    simulate(&mut sb, &mut viewer, Some(rx), Some(status), None, script)
}

/// Run the robot's controller and the physics, show it, and handle commands. Real time when
/// live; `until` seconds of simulated time when recording.
fn simulate(
    sb: &mut Sandbox,
    viewer: &mut Viewer,
    commands: Option<Receiver<String>>,
    status: Option<SharedStatus>,
    until: Option<f64>,
    mut script: Vec<(f64, String)>,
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
    let mut trot = Trot::default();
    let mut fallen: Option<f64> = None; // when it tipped over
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
        let mut due = Vec::new();
        while script.last().is_some_and(|(t, _)| *t <= sb.data.time) {
            due.push(script.pop().unwrap().1);
        }
        if let Some(rx) = &commands {
            due.extend(rx.try_iter());
        }
        {
            for cmd in due {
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

        // ---- The robot's controller: stand, or trot as the operator asks ----
        let offsets = trot.targets(&sb.drive, &sb.model, &sb.data, &names, dt);
        for k in 0..act.joint.len() {
            let target = stand[k] + offsets[k];
            sb.data.ctrl[k] = match act.kind[k] {
                // A torque motor: PD control towards the target, in torque units / gear.
                ActuatorKind::Motor => {
                    let (q, v) = (sb.data.qpos[qpos_of(k)], sb.data.qvel[dof_of(k)]);
                    (60.0 * (target - q) - 2.0 * v) / (act.gear[k] * act.gain[k][0])
                }
                _ => target,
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

        // ---- Fallen over? Stop, and after a moment stand it back up where it is ----
        let up = match sb.data.sensor(&sb.model, "imu_quat") {
            Some(&[_, x, y, _]) => 1.0 - 2.0 * (x * x + y * y), // z of the body's up axis
            _ => 1.0,
        };
        if up < 0.3 {
            let since = *fallen.get_or_insert(sb.data.time);
            if sb.data.time - since > 1.5 && sb.upright().is_ok() {
                let was = sb.drive.walking;
                sb.drive.walking = false;
                let msg = format!(
                    "it fell over: back on its feet{}",
                    if was { " (send walk to go on)" } else { "" }
                );
                println!("{msg}");
                if let Some(st) = &status {
                    st.lock().unwrap().say(msg);
                }
                fallen = None;
            }
        } else {
            fallen = None;
        }
        if until.is_some() && i.is_multiple_of((5.0 / dt) as usize) {
            let q = &sb.data.qpos;
            println!(
                "t = {:.0} s, robot at ({:.2}, {:.2}), height {:.2} m, heading {:.0}°",
                sb.data.time,
                q[0],
                q[1],
                q[2],
                heading(&sb.model, &sb.data).to_degrees()
            );
        }
    }
    report(sb);
    Ok(())
}

/// An IMU on the robot's base, like a real robot's: orientation, rate gyro, and velocity
/// in the base frame (a real robot estimates that last one; here it is exact).
fn add_imu(model: &mut Model) {
    use gaitkeeper::physics::sensor::{Frame, SensorKind, SiteShape};
    if model.nbody() < 2 || model.site_id("imu").is_some() {
        return;
    }
    let one = [1.0, 0.0, 0.0, 0.0];
    let imu = model.add_site("imu", 1, [0.0; 3], one, SiteShape::Box, [0.01; 3]);
    model.add_sensor("imu_quat", SensorKind::FrameQuat(Frame::Site(imu)));
    model.add_sensor("imu_gyro", SensorKind::Gyro(imu));
    model.add_sensor("imu_vel", SensorKind::Velocimeter(imu));
}

/// Which way the robot faces (rad, 0 = +x), from its IMU.
fn heading(model: &Model, data: &gaitkeeper::Data) -> f64 {
    match data.sensor(model, "imu_quat") {
        Some(&[w, x, y, z]) => (2.0 * (w * z + x * y)).atan2(1.0 - 2.0 * (y * y + z * z)),
        _ => 0.0,
    }
}

/// A trot for four-legged robots with Unitree joint names (`FL_`, `FR_`, `RL_`, `RR_` +
/// `hip`/`thigh`/`calf`): diagonal legs move together. Each leg swings its thigh back and
/// forth around the standing pose, and bends its knee to lift the foot while it swings
/// forward. Steering makes the strides on one side longer; going straight, the IMU's heading
/// keeps it on course.
#[derive(Default)]
struct Trot {
    /// Gait clock (rad).
    phase: f64,
    /// 0 = standing … 1 = full gait (faded in and out, so starting and stopping are smooth).
    amount: f64,
    /// The heading to keep while going straight.
    hold: Option<f64>,
}

impl Trot {
    /// Steps per second, thigh swing (rad) and knee bend to lift the foot (rad), at speed 1.
    /// Chosen by trying many on flat ground, a ramp and stairs: this one walks straight and
    /// climbs an 11° ramp. No open-loop setting climbed 6 cm stairs reliably (that takes
    /// feedback or a trained policy).
    const FREQ: f64 = 2.0;
    const SWING: f64 = 0.3;
    const LIFT: f64 = 0.6;

    /// Offsets from the standing pose for each actuator.
    fn targets(
        &mut self,
        drive: &Drive,
        model: &Model,
        data: &gaitkeeper::Data,
        names: &[String],
        dt: f64,
    ) -> Vec<f64> {
        let goal = if drive.walking { 1.0 } else { 0.0 };
        self.amount += (goal - self.amount).clamp(-2.0 * dt, 2.0 * dt);
        let mut out = vec![0.0; names.len()];
        if self.amount <= 0.0 {
            self.hold = None;
            return out;
        }
        self.phase = (self.phase + 2.0 * PI * Self::FREQ * dt) % (2.0 * PI);

        // Steering: as asked, or hold the heading when going straight.
        let yaw = heading(model, data);
        let turn = if drive.turn != 0.0 {
            self.hold = None;
            drive.turn
        } else {
            let hold = *self.hold.get_or_insert(yaw);
            let err = (hold - yaw + PI).rem_euclid(2.0 * PI) - PI;
            let rate = data.sensor(model, "imu_gyro").map_or(0.0, |g| g[2]);
            (1.0 * err - 0.2 * rate).clamp(-0.3, 0.3)
        };

        for (k, n) in names.iter().enumerate() {
            let (leg, joint) = n.split_once('_').unwrap_or(("", ""));
            let offset = match leg {
                "FL" | "RR" => 0.0,
                "FR" | "RL" => PI,
                _ => continue, // not a Unitree-style leg
            };
            let left = leg.ends_with('L');
            let a = self.phase + offset;
            // Longer strides on the outside of the turn.
            let side = if left {
                1.0 - 0.6 * turn
            } else {
                1.0 + 0.6 * turn
            };
            let stride = Self::SWING * drive.speed * side;
            // Thigh angle going up = foot moving back = pushing the body forward.
            // While the thigh angle decreases the foot swings forward: bend the knee to lift it.
            let swinging = (-a.cos()).max(0.0);
            out[k] = self.amount
                * match joint {
                    "thigh_joint" => stride * a.sin(),
                    "calf_joint" => -Self::LIFT * swinging,
                    _ => 0.0,
                };
        }
        out
    }
}

fn update_status(status: &Option<SharedStatus>, sb: &Sandbox) {
    if let Some(st) = status {
        let mut st = st.lock().unwrap();
        st.time = sb.data.time;
        st.paused = sb.paused;
        let speed = sb.data.sensor(&sb.model, "imu_vel").map_or(0.0, |v| v[0]);
        st.info = format!(
            "robot height {:.2} m, speed {speed:.2} m/s{}",
            sb.data.qpos[2],
            if sb.drive.walking { ", walking" } else { "" }
        );
        if st.items.as_slice() != sb.items() {
            st.items = sb.items().to_vec();
        }
    }
}

/// `constraint`: MuJoCo-style contacts, which are firm at MuJoCo's usual 2 ms timestep;
/// penalty springs need 0.5 ms.
fn load_urdf_robot(path: &str, constraint: bool) -> Result<Model, Box<dyn std::error::Error>> {
    let robot = load_urdf_file(
        path,
        &UrdfOptions {
            timestep: if constraint { 2e-3 } else { 5e-4 },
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

fn load_mjcf_robot(path: &str, constraint: bool) -> Result<Model, Box<dyn std::error::Error>> {
    let robot = load_mjcf_file(
        path,
        &MjcfOptions {
            // The file's timestep with MuJoCo-style contacts; penalty springs need 0.5 ms.
            timestep: if constraint { None } else { Some(5e-4) },
            constraint_solver: constraint,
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
    // What the robot is touching (body: what), e.g. to see why it got stuck.
    let mut touching = std::collections::BTreeSet::new();
    for c in &data.contacts {
        use gaitkeeper::collision::{Collider, tree_root};
        // Name the moving side (the robot's if it is one of the two), then what it touches.
        let [b0, b1] = c.contact.body;
        let first =
            b0 != gaitkeeper::WORLD && (tree_root(model, b0) == 1 || b1 == gaitkeeper::WORLD);
        let (b, other, what) = if first {
            (b0, b1, c.contact.pair[1])
        } else {
            (b1, b0, c.contact.pair[0])
        };
        let what = match what {
            Collider::Ground => "floor".into(),
            _ if other == gaitkeeper::WORLD => "terrain".into(),
            _ => model.bodies.name[other].clone(),
        };
        touching.insert(format!("{}: {what}", model.bodies.name[b]));
    }
    println!(
        "  touching: {}",
        touching.into_iter().collect::<Vec<_>>().join(", ")
    );
    for jnt in (0..model.njoints()).filter(|&j| is_object_joint(sb, j)) {
        let qa = model.joints.qpos_adr[jnt];
        let p = &data.qpos[qa..qa + 3];
        let name = &model.bodies.name[model.joints.body[jnt]];
        println!("  {name}: ({:.2}, {:.2}, {:.2})", p[0], p[1], p[2]);
    }
}
