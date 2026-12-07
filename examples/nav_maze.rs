//! Navigation and SLAM test data from a simulated maze, with what Gazebo would give: a
//! differential-drive robot with a rolling 2D lidar (or a VLP-16 with `--3d`), an IMU and
//! wheel odometry drives an A* path through a random maze. It writes, in the formats SLAM
//! and navigation tools read:
//!
//! - `map.yaml` + `map.pgm`: the maze's ground-truth map (Nav2's map_server);
//! - `truth.tum`, `odom.tum`: the true and the wheel-odometry trajectories (evo);
//! - `scans/NNNNNN.pcd`: every lidar scan, in the sensor frame with per-point times;
//! - `imu.csv`: every IMU reading;
//! - `gnss.csv`: every GNSS fix (the maze is placed in Zurich);
//! - with `--camera`: `rgb/`, `depth/`, `seg/`: RGB-D and segmentation at 2 frames a second;
//!
//! - `mapped_truth.*`, `mapped_odom.*`: occupancy maps built from the scans at the true
//!   and at the odometry's poses;
//!
//! and scores the drive (success, SPL, collisions, clearance, people), the odometry
//! against the truth (ATE, RPE), and both maps against the maze. `--people N` puts N people walking the maze, who do not avoid the robot (nor it them).
//!
//!     cargo run --release --example nav_maze -- [out_dir] [--3d] [--camera] [--people N] [--seed N]

use gaitkeeper::nav::actors::{Person, PersonDesc, apply_all};
use gaitkeeper::nav::camera::{Camera, CameraSensor};
use gaitkeeper::nav::drive::{
    DiffDrive, DiffDriveDesc, Imu, ImuSensor, WheelOdometry, add_diff_drive,
};
use gaitkeeper::nav::gnss::{Fix, Geodetic, NavSat, NavSatSensor};
use gaitkeeper::nav::lidar::{Lidar, LidarSensor};
use gaitkeeper::nav::map::{OccupancyGrid, score};
use gaitkeeper::nav::mapping::OccupancyMapper;
use gaitkeeper::nav::scenario::NavMonitor;
use gaitkeeper::nav::trajectory::{Align, Trajectory, ate, rpe};
use gaitkeeper::nav::{Pose, export, ground_truth};
use gaitkeeper::prelude::*;
use std::io::Write;

fn main() -> std::io::Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let three_d = args.iter().any(|a| a == "--3d");
    let camera = args.iter().any(|a| a == "--camera");
    let number = |flag: &str, default: u64| {
        args.iter()
            .position(|a| a == flag)
            .and_then(|i| args.get(i + 1)?.parse().ok())
            .unwrap_or(default)
    };
    let seed = number("--seed", 1);
    let n_people = number("--people", 0) as usize;
    let out = std::path::PathBuf::from(
        args.iter()
            .find(|a| !a.starts_with("--") && a.parse::<u64>().is_err())
            .cloned()
            .unwrap_or_else(|| "target/nav_maze".into()),
    );
    for dir in ["scans", "rgb", "depth", "seg"] {
        if dir == "scans" || camera {
            std::fs::create_dir_all(out.join(dir))?;
        }
    }

    // The world: a 5 × 5 maze of 0.6 m corridors, 0.5 m walls.
    let res = 0.15;
    let maze = OccupancyGrid::maze(5, 5, 4, 1, res, seed);
    let mut model = Model::new(0.002);
    model.ground = Some(Default::default());
    let walls = maze.build_walls(&mut model, 0.5);
    let start = maze.center(2, 2);
    let goal = maze.center(maze.width - 3, maze.height - 3);
    let desc = DiffDriveDesc::default();
    let robot = add_diff_drive(&mut model, "bot", start, 0.0, &desc);

    // People, walking back and forth between random places in the maze (A* routes).
    let free = maze.inflate(0.2);
    let mut rng = gaitkeeper::train::envs::Rng::new(seed ^ 0xbeef);
    let mut people = Vec::new();
    while people.len() < n_people {
        let mut cell = || {
            let (i, j) = (rng.range(0.0, 5.0) as usize, rng.range(0.0, 5.0) as usize);
            maze.center(2 + 5 * i, 2 + 5 * j)
        };
        let (a, b) = (cell(), cell());
        if let Some(route) = free.plan(a, b).filter(|r| r.len() > 4) {
            let mut d = PersonDesc::new(route);
            d.speed = 0.6; // strolling
            people.push(Person::add(
                &mut model,
                &format!("person{}", people.len()),
                d,
            ));
        }
    }
    let mut data = Data::new(&model);
    println!(
        "maze {} × {} cells ({:.1} × {:.1} m) as {} wall boxes",
        maze.width,
        maze.height,
        maze.width as f64 * res,
        maze.height as f64 * res,
        walls.len()
    );

    // The path: A* on the map grown by the robot's radius and a margin, straightened.
    let grown = maze.inflate(0.16);
    let path = grown
        .plan(start, goal)
        .expect("the maze connects start and goal");
    let path = grown.shortcut(&path);
    println!("path: {} waypoints", path.len());

    // Sensors.
    let lidar = if three_d {
        Lidar::vlp16(robot.lidar_site)
    } else {
        let mut l = Lidar::planar(robot.lidar_site, 360, 8.0);
        l.rolling = true;
        l
    };
    let mut lidar = LidarSensor::new(lidar, seed);
    let mut imu = ImuSensor::new(Imu::mems(robot.imu_site), seed);
    let zurich = Geodetic::new(47.3769, 8.5417, 408.0, 0.0);
    let mut gnss = NavSatSensor::new(NavSat::consumer(robot.imu_site, zurich, seed), seed);
    let mut gnss_csv = std::io::BufWriter::new(std::fs::File::create(out.join("gnss.csv"))?);
    writeln!(
        gnss_csv,
        "time,fix,latitude,longitude,altitude,satellites,hdop"
    )?;
    let mut cam = CameraSensor::new(
        {
            let mut c = Camera::rgbd(robot.lidar_site);
            (c.width, c.height, c.rate) = (320, 240, 2.0);
            c.lens = gaitkeeper::nav::camera::Lens::pinhole(320, 240, 69.0);
            c
        },
        seed,
    );
    let mut frames = 0;
    let size = [maze.width as f64 * res, maze.height as f64 * res];
    let mut map_true = OccupancyMapper::new(maze.origin, size, 0.05);
    let mut map_odom = map_true.clone();
    // Where the lidar sits on the base, to place scans at the odometry's pose.
    let (lidar_pos, lidar_quat) = (
        model.sites.pos[robot.lidar_site],
        model.sites.quat[robot.lidar_site],
    );
    let base_z = ground_truth(&model, &mut data, robot.base).pos[2];
    let mut watch = NavMonitor::new(&model, robot.base, goal, 0.05, 0.12).with_people(&people);
    watch.optimal = Some(
        path.windows(2)
            .map(|w| (w[1][0] - w[0][0]).hypot(w[1][1] - w[0][1]))
            .sum(),
    );
    let mut odom = WheelOdometry::new(&robot, desc.wheel_radius * 1.01, desc.wheel_separation);
    odom.ticks_per_turn = 4096;
    let mut drive = DiffDrive::new(&robot, &desc);
    let (mut truth, mut est) = (Trajectory::default(), Trajectory::default());
    let mut imu_csv = std::io::BufWriter::new(std::fs::File::create(out.join("imu.csv"))?);
    writeln!(imu_csv, "time,wx,wy,wz,ax,ay,az")?;
    let p0 = ground_truth(&model, &mut data, robot.base).to_2d();

    // Drive each straight segment to its corner, turn there, go on; on the true pose (put
    // your localization here).
    let (mut target, mut scans, mut scan_time) = (0, 0, 0.0);
    let wall_clock = std::time::Instant::now();
    while data.time < 120.0 {
        if watch.update(&model, &mut data) {
            break;
        }
        let p = ground_truth(&model, &mut data, robot.base).to_2d();
        while target + 1 < path.len() && (path[target][0] - p.x).hypot(path[target][1] - p.y) < 0.04
        {
            target += 1;
        }
        let [gx, gy] = path[target];
        let dist = (gx - p.x).hypot(gy - p.y);
        if target + 1 == path.len() && dist < 0.05 {
            break;
        }
        let heading = (gy - p.y).atan2(gx - p.x);
        let err = gaitkeeper::nav::drive::wrap(heading - p.yaw);
        // Turn on the spot unless facing the corner, then drive at it (slowing near it).
        let v = if err.abs() > 0.3 {
            0.0
        } else {
            (0.25 * err.cos()).min(1.5 * dist).max(0.03)
        };
        drive.set_command(v, (2.5 * err).clamp(-2.0, 2.0));
        drive.apply(&model, &mut data);
        apply_all(&people, &mut data);
        step(&model, &mut data);

        // Odometry starts where the robot does (as if its frame were the map's).
        let o = odom.update(&model, &data);
        let (c, s) = (p0.yaw.cos(), p0.yaw.sin());
        let o = gaitkeeper::nav::drive::Pose2 {
            x: p0.x + c * o.x - s * o.y,
            y: p0.y + s * o.x + c * o.y,
            yaw: p0.yaw + o.yaw,
        };
        let t0 = std::time::Instant::now();
        if let Some(scan) = lidar.update(&model, &mut data) {
            scan_time += t0.elapsed().as_secs_f64();
            map_true.insert_scan(&scan);
            let b = Pose::from_2d(o);
            let p = gaitkeeper::math::quat_rotate(b.quat, lidar_pos);
            let q = gaitkeeper::math::quat_mul(b.quat, lidar_quat);
            map_odom.insert_scan_at(&scan, [b.pos[0] + p[0], b.pos[1] + p[1], base_z + p[2]], q);
            export::write_pcd(out.join(format!("scans/{scans:06}.pcd")), &scan.points())?;
            scans += 1;
        } else {
            scan_time += t0.elapsed().as_secs_f64();
        }
        if let Some(g) = gnss.update(&model, &mut data) {
            writeln!(
                gnss_csv,
                "{},{},{},{},{},{},{}",
                g.time,
                (g.fix == Fix::Fix) as u8,
                g.latitude,
                g.longitude,
                g.altitude,
                g.satellites,
                g.hdop
            )?;
        }
        if camera && let Some(img) = cam.update(&model, &mut data) {
            img.write_png(out.join(format!("rgb/{frames:06}.png")))?;
            img.write_depth_png(out.join(format!("depth/{frames:06}.png")), 1000.0)?;
            img.write_segmentation_png(out.join(format!("seg/{frames:06}.png")))?;
            frames += 1;
        }
        if let Some(r) = imu.update(&model, &mut data) {
            let (w, a) = (r.angular_velocity, r.linear_acceleration);
            writeln!(
                imu_csv,
                "{},{},{},{},{},{},{}",
                r.time, w[0], w[1], w[2], a[0], a[1], a[2]
            )?;
            truth.push(r.time, ground_truth(&model, &mut data, robot.base));
            est.push(r.time, Pose::from_2d(o));
        }
    }
    let wall = wall_clock.elapsed().as_secs_f64();
    let r = watch.result();
    let reached = r.reached;
    println!(
        "{} after {:.1} s simulated in {:.2} s ({:.0}× real time); {scans} scans, {:.2} ms each",
        if reached {
            "goal reached"
        } else {
            "out of time"
        },
        data.time,
        wall,
        data.time / wall,
        1e3 * scan_time / scans.max(1) as f64,
    );

    println!(
        "drive: SPL {:.2} (path {:.2} m, shortest {:.2} m); {} collisions ({:.1} s); \
         clearance min {:.2} m, mean {:.2} m",
        r.spl,
        r.path_length,
        r.optimal_length,
        r.collisions,
        r.collision_time,
        r.min_clearance,
        r.mean_clearance
    );
    if !people.is_empty() {
        println!(
            "people: {} walking; closest {:.2} m, {:.1} s inside personal space",
            people.len(),
            r.min_person_distance,
            r.personal_space_time
        );
    }
    if camera {
        println!("camera: {frames} RGB-D frames");
    }

    // Files, and the odometry's score.
    let mut flat_truth = truth.clone();
    for p in &mut flat_truth.poses {
        p.pos[2] = 0.0; // odometry is planar
    }
    truth.write_tum(out.join("truth.tum"))?;
    est.write_tum(out.join("odom.tum"))?;
    maze.save_ros(out.join("map"))?;
    let a = ate(&est, &flat_truth, Align::None, 1e-3);
    let (rt, rr) = rpe(&est, &flat_truth, 1.0, 1e-3);
    println!(
        "wheel odometry: ATE rmse {:.3} m (max {:.3}); RPE per second {:.4} m, {:.3}°",
        a.rmse,
        a.max,
        rt.rmse,
        rr.rmse.to_degrees()
    );
    for (name, m) in [("true poses", &map_true), ("odometry", &map_odom)] {
        let g = m.to_grid();
        let s = score(&g, &maze, 1);
        println!(
            "map from {name}: precision {:.2}, recall {:.2}, explored {:.0}%",
            s.precision,
            s.recall,
            100.0 * s.coverage
        );
        let stem = if name == "odometry" {
            "mapped_odom"
        } else {
            "mapped_truth"
        };
        g.save_ros(out.join(stem))?;
    }
    println!("written to {}", out.display());
    Ok(())
}
