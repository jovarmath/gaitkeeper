//! SLAM and navigation on a four-legged robot: a Unitree Go2 trots through a random office
//! (rooms, doorways, loops, furniture, tables it walks under, clutter on the floor and,
//! with `--people N`, people walking) visiting every room and coming back to where it
//! started (so a SLAM system gets loop closures). It carries a 3D lidar on its back (a
//! VLP-16, or a planar lidar with `--2d`), an IMU, a camera at its nose (`--camera`), and
//! computes legged odometry (leg kinematics and the gyro), which drifts as a real robot's.
//!
//! The robot takes velocity commands (forward, sideways, turning: `cmd_vel`) from a path
//! follower that steers on the true pose; put your localization and planner in its place.
//! It writes, in the formats SLAM and navigation tools read:
//!
//! - `map.yaml` + `map.pgm`: the office's ground truth, sliced at the heights the robot
//!   meets (feet, body, sensor);
//! - `truth.tum`, `odom.tum`: the true and the leg-odometry trajectories (evo);
//! - `scans/NNNNNN.pcd`: every lidar scan (sensor frame, per-point times);
//! - `imu.csv`: every IMU reading;
//! - `joints.csv`: joint angles and which feet are down, for your own leg odometry;
//! - with `--camera`: `rgb/`, `depth/`, `seg/` at 2 frames a second;
//! - `mapped_truth.*`, `mapped_odom.*`: occupancy maps from the scans, at the true poses
//!   and at the odometry's;
//!
//! and scores the drive (rooms reached, SPL, collisions, clearance, people, falls), the
//! odometry (ATE, RPE) and both maps against the truth.
//!
//!     cargo run --release --example quad_office -- [out_dir] [--2d] [--camera]
//!         [--people N] [--seed N] [--rooms N]
//!
//! To watch it instead, see `quad_office_viz`.

mod tour;

use gaitkeeper::nav::export;
use gaitkeeper::nav::map::score;
use gaitkeeper::nav::scenario::NavResult;
use gaitkeeper::nav::trajectory::{Align, ate, rpe};
use std::io::Write;
use tour::{Options, Tour};

fn main() -> std::io::Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let opts = Options::from_args(&args);
    let out = std::path::PathBuf::from(
        args.iter()
            .find(|a| !a.starts_with("--") && a.parse::<u64>().is_err())
            .cloned()
            .unwrap_or_else(|| "target/quad_office".into()),
    );
    std::fs::create_dir_all(out.join("scans"))?;
    if opts.camera {
        for d in ["rgb", "depth", "seg"] {
            std::fs::create_dir_all(out.join(d))?;
        }
    }

    let mut tour = Tour::new(&opts);
    let n_legs = tour.legs.len();
    println!(
        "office {:.0} × {:.0} m: {} rooms, {} doors, {} pieces; tour of {n_legs} legs, {:.1} m",
        tour.office.size[0],
        tour.office.size[1],
        tour.office.rooms.len(),
        tour.office.doors.len(),
        tour.office.geoms.len(),
        tour.legs
            .iter()
            .flat_map(|l| l.windows(2))
            .map(|w| (w[1][0] - w[0][0]).hypot(w[1][1] - w[0][1]))
            .sum::<f64>()
    );
    let mut imu_csv = std::io::BufWriter::new(std::fs::File::create(out.join("imu.csv"))?);
    writeln!(imu_csv, "time,wx,wy,wz,ax,ay,az")?;
    let mut joints_csv = std::io::BufWriter::new(std::fs::File::create(out.join("joints.csv"))?);
    write!(joints_csv, "time")?;
    for leg in &tour.robot.legs {
        write!(joints_csv, ",{0}_hip,{0}_thigh,{0}_calf,{0}_down", leg.name)?;
    }
    writeln!(joints_csv)?;

    // Walk the tour, leg by leg, each scored as Nav2's benchmarks score a goal.
    let (mut scans, mut frames) = (0, 0);
    let wall_clock = std::time::Instant::now();
    tour.stand_up();
    while !tour.done() {
        let r = tour.step();
        if let Some(scan) = r.scan {
            export::write_pcd(out.join(format!("scans/{scans:06}.pcd")), &scan.points())?;
            scans += 1;
        }
        if let Some(img) = r.image {
            img.write_png(out.join(format!("rgb/{frames:06}.png")))?;
            img.write_depth_png(out.join(format!("depth/{frames:06}.png")), 1000.0)?;
            img.write_segmentation_png(out.join(format!("seg/{frames:06}.png")))?;
            frames += 1;
        }
        if let Some(r) = r.imu {
            let (w, a) = (r.angular_velocity, r.linear_acceleration);
            writeln!(
                imu_csv,
                "{},{},{},{},{},{},{}",
                r.time, w[0], w[1], w[2], a[0], a[1], a[2]
            )?;
            write!(joints_csv, "{}", r.time)?;
            for (leg, down) in tour.robot.legs.iter().zip(tour.gait.stance()) {
                for j in leg.joints {
                    write!(
                        joints_csv,
                        ",{}",
                        tour.data.qpos[tour.model.joints.qpos_adr[j]]
                    )?;
                }
                write!(joints_csv, ",{}", down as u8)?;
            }
            writeln!(joints_csv)?;
        }
    }
    let wall = wall_clock.elapsed().as_secs_f64();

    // Scores.
    let results = &tour.results;
    let reached = results.iter().filter(|r| r.reached).count();
    if tour.fell {
        let p = tour.data.xpos[tour.robot.base];
        println!(
            "fell at {:.1} s, at ({:.2}, {:.2})",
            tour.data.time, p[0], p[1]
        );
    }
    println!(
        "{reached} of {n_legs} goals reached{} in {:.0} s simulated, {:.1} s on the clock ({:.0}× real time); \
         {scans} scans, {:.2} ms each",
        if tour.fell { ", then fell" } else { "" },
        tour.data.time,
        wall,
        tour.data.time / wall,
        1e3 * tour.scan_time / scans.max(1) as f64
    );
    let n = results.len().max(1) as f64;
    let sum = |f: fn(&NavResult) -> f64| results.iter().map(f).sum::<f64>();
    println!(
        "drive: mean SPL {:.2}, walked {:.1} m (shortest {:.1} m); {} collisions ({:.1} s); \
         clearance min {:.2} m",
        sum(|r| r.spl) / n,
        sum(|r| r.path_length),
        sum(|r| r.optimal_length),
        results.iter().map(|r| r.collisions).sum::<usize>(),
        sum(|r| r.collision_time),
        results
            .iter()
            .map(|r| r.min_clearance)
            .fold(f64::INFINITY, f64::min),
    );
    if !tour.people.is_empty() {
        println!(
            "people: {} walking; closest {:.2} m, {:.1} s inside personal space",
            tour.people.len(),
            results
                .iter()
                .map(|r| r.min_person_distance)
                .fold(f64::INFINITY, f64::min),
            sum(|r| r.personal_space_time)
        );
    }
    if opts.camera {
        println!("camera: {frames} RGB-D frames");
    }
    tour.truth.write_tum(out.join("truth.tum"))?;
    tour.est.write_tum(out.join("odom.tum"))?;
    tour.truth_map.save_ros(out.join("map"))?;
    let a = ate(&tour.est, &tour.truth, Align::None, 1e-3);
    let (rt, rr) = rpe(&tour.est, &tour.truth, 1.0, 1e-3);
    let walked = sum(|r| r.path_length);
    println!(
        "leg odometry: ATE rmse {:.3} m (max {:.3}, {:.1}% of the walk); RPE per second {:.4} m, {:.2}°",
        a.rmse,
        a.max,
        100.0 * a.max / walked.max(1e-9),
        rt.rmse,
        rr.rmse.to_degrees()
    );
    for (name, stem, m) in [
        ("true poses", "mapped_truth", &tour.map_true),
        ("odometry", "mapped_odom", &tour.map_odom),
    ] {
        let g = m.to_grid();
        let s = score(&g, &tour.truth_map, 1);
        println!(
            "map from {name}: precision {:.2}, recall {:.2}, explored {:.0}%",
            s.precision,
            s.recall,
            100.0 * s.coverage
        );
        g.save_ros(out.join(stem))?;
    }
    println!("written to {}", out.display());
    Ok(())
}
