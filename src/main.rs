//! `gaitkeeper`: the simulator app (build with `--features studio`).
//!
//!   cargo run --release --features studio                          # the built-in quadruped
//!   cargo run --release --features studio -- path/to/scene.xml     # an MJCF model
//!   cargo run --release --features studio -- robot.urdf [--fixed]  # a URDF robot
//!   cargo run --release --features studio -- scene.xml --world playground --add "ball pos=1,0,1"
//!   cargo run --release --features studio -- scene.xml --screenshot shot.png   # no window
//!   cargo run --release --features studio -- --walk --at "4 left" --at "7 straight"

use gaitkeeper::io::mjcf::{MjcfOptions, load_mjcf_file};
use gaitkeeper::io::urdf::{Actuation, UrdfOptions, load_urdf_file};
use gaitkeeper::ui::studio::{self, Start};
use gaitkeeper::world::sandbox::Sandbox;
use gaitkeeper::world::scene;
use gaitkeeper::world::trot::Trot;
use gaitkeeper::{GroundContact, Model, Solver, models};

const USAGE: &str = "\
usage: gaitkeeper [MODEL] [options]

MODEL                 an MJCF (.xml) or URDF (.urdf) file; without one, a built-in quadruped
options:
  --world FILE        start with the items of a scene file ('playground': the built-in one)
  --add ITEM          add a scene item, e.g. --add \"ball pos=1,0,1 radius=0.15\" (repeatable)
  --items             list the scene items you can add, and exit
  --fixed             URDF: bolt the robot's base to the world (arms)
  --trot              four-legged robots (Unitree-style joint names): a hand-made trot
                      that follows walk / stop / left / right (Drive buttons)
  --walk              --trot, and start walking
  --at \"T COMMAND\"    run a command at simulated time T s, e.g. --at \"4 left\" (repeatable)
  --paused            start paused
  --screenshot FILE   draw one frame to a PNG and exit (no window)
  --size WxH          screenshot size (default 1280x800)";

const PLAYGROUND: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/assets/scenes/playground.scene"
);

fn main() {
    if let Err(e) = run() {
        eprintln!("gaitkeeper: {e}");
        std::process::exit(1);
    }
}

fn run() -> Result<(), String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.iter().any(|a| a == "-h" || a == "--help") {
        println!("{USAGE}");
        return Ok(());
    }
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
    // The model: the first argument that is not an option or an option's value.
    let takes_value = ["--world", "--add", "--screenshot", "--size", "--at"];
    let mut path = None;
    let mut k = 0;
    while k < args.len() {
        let a = &args[k];
        if takes_value.contains(&a.as_str()) {
            k += 2;
            continue;
        }
        if a.starts_with("--") {
            if !["--fixed", "--paused", "--trot", "--walk"].contains(&a.as_str()) {
                return Err(format!("unknown option {a}\n\n{USAGE}"));
            }
        } else if path.is_none() {
            path = Some(a.clone());
        } else {
            return Err(format!("more than one model given ({a})\n\n{USAGE}"));
        }
        k += 1;
    }

    let (mut model, ctrl0, title) = match &path {
        Some(p) if p.to_lowercase().ends_with(".urdf") => {
            let m = load_urdf(p, args.iter().any(|a| a == "--fixed"))?;
            let c = servo_targets(&m);
            (m, Some(c), file_name(p))
        }
        Some(p) => {
            let (m, c) = load_mjcf(p)?;
            (m, c, file_name(p))
        }
        None => {
            let m = models::quadruped(2e-3);
            let c = servo_targets(&m);
            (m, Some(c), "quadruped".into())
        }
    };
    if let Solver::Penalty = model.solver {
        model.solver = Solver::Constraint(Default::default());
    }
    let walk = args.iter().any(|a| a == "--walk");
    let trot = walk || args.iter().any(|a| a == "--trot");
    if trot {
        if !Trot::fits(&model) {
            return Err("--trot: the robot needs four legs with joints named like \
                        FL_thigh_joint or fl_calf (Unitree style)"
                .into());
        }
        if path
            .as_deref()
            .is_some_and(|p| p.to_lowercase().ends_with(".urdf"))
        {
            Trot::stand_pose(&mut model); // URDF robots start straight-legged
        }
    }
    let ctrl0 = if trot { None } else { ctrl0 };

    let mut sb = Sandbox::new(model);
    match get("--world").as_deref() {
        None => {}
        Some("playground") => {
            sb.command(&format!("load {PLAYGROUND}"))?;
        }
        Some(file) => {
            sb.command(&format!("load {file}"))?;
        }
    }
    for (k, a) in args.iter().enumerate() {
        if a == "--add" {
            let item = args.get(k + 1).ok_or("--add needs an item")?;
            sb.add(item)
                .map_err(|e| format!("--add: {e}\n\n{}", scene::help()))?;
        }
    }
    sb.paused = args.iter().any(|a| a == "--paused");
    if trot {
        sb.set_controller(Box::new(Trot::default()));
        if walk {
            sb.command("walk")?;
        }
    }
    for (k, a) in args.iter().enumerate() {
        if a == "--at" {
            let spec = args.get(k + 1).ok_or("--at needs \"TIME COMMAND\"")?;
            let (t, cmd) = spec
                .trim()
                .split_once(char::is_whitespace)
                .ok_or("--at wants a time and a command, e.g. --at \"4 left\"")?;
            let t: f64 = t
                .parse()
                .map_err(|_| format!("--at: '{t}' is not a time"))?;
            sb.at(t, cmd.trim());
        }
    }
    let start = Start {
        sandbox: sb,
        title,
        ctrl0,
    };

    if let Some(file) = get("--screenshot") {
        let size = match get("--size") {
            Some(s) => {
                let (w, h) = s.split_once('x').ok_or("--size wants WxH, e.g. 1280x800")?;
                [
                    w.parse().map_err(|_| "--size: bad width")?,
                    h.parse().map_err(|_| "--size: bad height")?,
                ]
            }
            None => [1280, 800],
        };
        studio::screenshot(start, &file, size)?;
        println!("wrote {file}");
        return Ok(());
    }
    studio::run(start)
}

fn file_name(p: &str) -> String {
    std::path::Path::new(p)
        .file_name()
        .map_or(p.to_string(), |n| n.to_string_lossy().into_owned())
}

/// An MJCF model at the file's own options, starting from its "home" keyframe (or its first
/// one): positions as the starting pose, controls as the starting controls.
fn load_mjcf(path: &str) -> Result<(Model, Option<Vec<f64>>), String> {
    let mj = load_mjcf_file(
        path,
        &MjcfOptions {
            constraint_solver: true,
            ..Default::default()
        },
    )
    .map_err(|e| format!("{path}: {e}"))?;
    for w in &mj.warnings {
        eprintln!("mjcf: {w}");
    }
    let mut model = mj.model.clone();
    let key = mj.keyframe("home").or(mj.keyframes.first());
    if let Some(q) = key.and_then(|k| k.qpos.as_ref())
        && q.len() == model.nq()
    {
        model.qpos0.copy_from_slice(q);
    }
    let ctrl = key
        .and_then(|k| k.ctrl.clone())
        .filter(|c| c.len() == model.nu());
    Ok((model, ctrl))
}

/// A URDF robot with a position servo on every joint, standing on a floor.
fn load_urdf(path: &str, fixed: bool) -> Result<Model, String> {
    let robot = load_urdf_file(
        path,
        &UrdfOptions {
            timestep: 2e-3,
            floating_base: !fixed,
            base_pos: if fixed { [0.0; 3] } else { [0.0, 0.0, 0.45] },
            actuation: Actuation::Position { kp: 60.0, kd: 2.0 },
            ground: Some(GroundContact::default()),
            ..Default::default()
        },
    )
    .map_err(|e| format!("{path}: {e}"))?;
    for w in &robot.warnings {
        eprintln!("urdf: {w}");
    }
    Ok(robot.model)
}

/// Starting controls for position servos: hold each actuated joint at its starting angle.
fn servo_targets(m: &Model) -> Vec<f64> {
    let a = &m.actuators;
    (0..m.nu())
        .map(|i| {
            let j = a.joint[i];
            let on_joint = a.tendon[i].is_none() && a.site[i].is_none() && a.body[i].is_none();
            if on_joint && j < m.njoints() {
                m.qpos0[m.joints.qpos_adr[j]]
            } else {
                0.0
            }
        })
        .collect()
}
