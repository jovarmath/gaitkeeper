//! A real robot from URDF (meshes and all) in a world with stairs, a ramp, rough ground and
//! objects, live in Rerun.
//!
//!   ./scripts/fetch_go2.sh                                  # once: Unitree Go2 meshes
//!   cargo run --release --example robot --features viz
//!   cargo run --release --example robot --features viz -- --urdf path/to/robot.urdf
//!   cargo run --release --example robot --features viz -- --save robot.rrd --seconds 15
//!
//!   # MuJoCo models (MJCF), e.g. from MuJoCo Menagerie:
//!   ./scripts/fetch_menagerie.sh unitree_go2
//!   cargo run --release --example robot --features viz -- --mjcf assets/menagerie/unitree_go2/scene.xml
//!
//! A URDF robot gets a position servo on every joint; an MJCF robot keeps the file's own
//! actuators (torque motors get a PD loop here, like a real robot's low-level controller).
//! It starts in the MJCF's "home" keyframe if there is one. Unitree robots stand and do a
//! slow squat and sway; others hold their starting pose. Runs in real time until Ctrl+C (or
//! records `--seconds` with `--save`).

use gaitkeeper::mjcf::{MjcfOptions, load_mjcf_file};
use gaitkeeper::urdf::{Actuation, UrdfOptions, load_urdf_file};
use gaitkeeper::viz::Viewer;
use gaitkeeper::{ActuatorKind, GroundContact, Model, forward, step, world};
use std::time::{Duration, Instant};

const GO2: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/assets/robots/go2_description/urdf/go2_description.urdf"
);

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().collect();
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

    // ---- The robot ----
    let (mut model, path) = match &mjcf_path {
        Some(p) => (load_mjcf_robot(p)?, p.clone()),
        None => (load_urdf_robot(&urdf_path)?, urdf_path.clone()),
    };
    let robot_bodies = model.nbody();
    println!(
        "{}: {} bodies, {} actuators, {} contact spheres, {} meshes/shapes",
        path.rsplit('/').next().unwrap_or(""),
        robot_bodies - 1,
        model.nu(),
        model.spheres.body.len(),
        model.visuals.body.len()
    );

    // ---- The world ----
    world::stairs(&mut model, [1.2, -0.6], 0.0, 5, 0.06, 0.3, 1.2);
    world::ramp(&mut model, [-1.0, 1.2], std::f64::consts::PI, 0.2, 2.0, 1.0);
    world::rough_ground(&mut model, [-3.5, -2.5], [2.5, 2.0], 0.1, 3);
    world::wall(&mut model, [0.0, -2.0], 0.0, 4.0, 0.1, 0.4);
    world::add_crate(&mut model, "crate_a", [0.7, 1.0, 0.15], [0.15; 3], 2.0);
    world::add_crate(&mut model, "crate_b", [0.7, 1.0, 0.5], [0.12; 3], 1.0); // stacked
    world::add_crate(&mut model, "crate_c", [1.65, -0.4, 0.6], [0.1; 3], 0.5); // on the stairs
    world::add_ball(&mut model, "ball_a", [-1.2, 1.2, 0.5], 0.08, 0.5); // rolls down the ramp
    world::add_ball(&mut model, "ball_b", [-0.5, 0.4, 0.1], 0.1, 1.0); // thrown at t = 3 s
    let ball_b = model.joint_id("ball_b").unwrap();
    let (ball_b_q, ball_b_v) = (model.joints.qpos_adr[ball_b], model.joints.dof_adr[ball_b]);

    // ---- Simulate and show ----
    let viewer = match &save {
        Some(path) => Viewer::save(&model, path)?,
        None => Viewer::spawn(&model).unwrap_or_else(|e| {
            eprintln!("{e}\n\nOr skip the live viewer: add `--save out.rrd` and open it later.");
            std::process::exit(1);
        }),
    };
    let mut data = gaitkeeper::Data::new(&model);
    let mut thrown = false;
    let act = &model.actuators;
    let joint_name = |i: usize| model.joints.name[act.joint[i]].clone();
    let qpos_of = |i: usize| model.joints.qpos_adr[act.joint[i]];
    let dof_of = |i: usize| model.joints.dof_adr[act.joint[i]];
    // Standing targets: the starting pose.
    let stand: Vec<f64> = (0..model.nu()).map(|k| model.qpos0[qpos_of(k)]).collect();

    let (dt, log_every) = (
        model.timestep,
        (1.0 / 60.0 / model.timestep).round() as usize,
    );
    let start = Instant::now();
    let mut i = 0usize;
    println!(
        "{}",
        if save.is_none() {
            "live: Ctrl+C to stop"
        } else {
            "recording..."
        }
    );
    while save.is_none() || data.time < seconds {
        // After 1.5 s: squat (thighs and calves bend together) and sway side to side.
        let t = (data.time - 1.5).max(0.0);
        let ramp_in = t.min(1.0);
        let squat = ramp_in * 0.25 * (2.0 * std::f64::consts::PI * 0.4 * t).sin();
        let sway = ramp_in * 0.15 * (2.0 * std::f64::consts::PI * 0.25 * t).sin();
        for k in 0..model.nu() {
            let n = joint_name(k);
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
            data.ctrl[k] = match act.kind[k] {
                ActuatorKind::Position => target,
                // A torque motor: PD control towards the target, in torque units / gear.
                ActuatorKind::Motor => {
                    let (q, v) = (data.qpos[qpos_of(k)], data.qvel[dof_of(k)]);
                    (60.0 * (target - q) - 2.0 * v) / act.gain[k]
                }
            };
        }
        // At 3 s, throw ball_b at the top crate of the stack.
        if !thrown && data.time >= 3.0 {
            thrown = true;
            data.qpos[ball_b_q..ball_b_q + 3].copy_from_slice(&[0.15, 1.0, 0.47]);
            data.qvel[ball_b_v..ball_b_v + 6].copy_from_slice(&[4.0, 0.0, 0.6, 0.0, 0.0, 0.0]);
        }
        if i.is_multiple_of(log_every) {
            forward(&model, &mut data);
            viewer.log(&model, &data)?;
            if save.is_none() {
                let ahead = data.time - start.elapsed().as_secs_f64();
                if ahead > 0.0 {
                    std::thread::sleep(Duration::from_secs_f64(ahead));
                }
            }
        }
        step(&model, &mut data);
        i += 1;
        if i.is_multiple_of((5.0 / dt) as usize) {
            println!("t = {:.0} s, robot height {:.2} m", data.time, data.qpos[2]);
        }
    }
    report(&model, &data);
    Ok(())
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

fn report(model: &Model, data: &gaitkeeper::Data) {
    println!(
        "done at t = {:.1} s, robot height {:.2} m",
        data.time, data.qpos[2]
    );
    for name in ["crate_a", "crate_b", "crate_c", "ball_a", "ball_b"] {
        let qa = model.joints.qpos_adr[model.joint_id(name).unwrap()];
        let p = &data.qpos[qa..qa + 3];
        println!("  {name}: ({:.2}, {:.2}, {:.2})", p[0], p[1], p[2]);
    }
}
