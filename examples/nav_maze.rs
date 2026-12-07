//! Navigation and SLAM test data from a simulated maze, with what Gazebo would give: a
//! differential-drive robot with a rolling 2D lidar (or a VLP-16 with `--3d`), an IMU and
//! wheel odometry drives an A* path through a random maze. It writes, in the formats SLAM
//! and navigation tools read:
//!
//! - `map.yaml` + `map.pgm`: the maze's ground-truth map (Nav2's map_server);
//! - `truth.tum`, `odom.tum`: the true and the wheel-odometry trajectories (evo);
//! - `scans/NNNNNN.pcd`: every lidar scan, in the sensor frame with per-point times;
//! - `imu.csv`: every IMU reading;
//!
//! and scores the odometry against the truth (ATE, RPE).
//!
//!     cargo run --release --example nav_maze -- [out_dir] [--3d] [--seed N]

use gaitkeeper::nav::drive::{
    DiffDrive, DiffDriveDesc, Imu, ImuSensor, WheelOdometry, add_diff_drive,
};
use gaitkeeper::nav::lidar::{Lidar, LidarSensor};
use gaitkeeper::nav::map::OccupancyGrid;
use gaitkeeper::nav::trajectory::{Align, Trajectory, ate, rpe};
use gaitkeeper::nav::{Pose, export, ground_truth};
use gaitkeeper::prelude::*;
use std::io::Write;

fn main() -> std::io::Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let three_d = args.iter().any(|a| a == "--3d");
    let seed = args
        .iter()
        .position(|a| a == "--seed")
        .and_then(|i| args.get(i + 1)?.parse().ok())
        .unwrap_or(1);
    let out = std::path::PathBuf::from(
        args.iter()
            .find(|a| !a.starts_with("--") && a.parse::<u64>().is_err())
            .cloned()
            .unwrap_or_else(|| "target/nav_maze".into()),
    );
    std::fs::create_dir_all(out.join("scans"))?;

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
    let mut data = Data::new(&model);
    println!(
        "maze {} × {} cells ({:.1} × {:.1} m) as {} wall boxes",
        maze.width,
        maze.height,
        maze.width as f64 * res,
        maze.height as f64 * res,
        walls.len()
    );

    // The path: A* on the map grown by the robot's radius and a margin.
    let path = maze
        .inflate(0.16)
        .plan(start, goal)
        .expect("the maze connects start and goal");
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
    let mut odom = WheelOdometry::new(&robot, desc.wheel_radius * 1.01, desc.wheel_separation);
    odom.ticks_per_turn = 4096;
    let mut drive = DiffDrive::new(&robot, &desc);
    let (mut truth, mut est) = (Trajectory::default(), Trajectory::default());
    let mut imu_csv = std::io::BufWriter::new(std::fs::File::create(out.join("imu.csv"))?);
    writeln!(imu_csv, "time,wx,wy,wz,ax,ay,az")?;
    let p0 = ground_truth(&model, &mut data, robot.base).to_2d();

    // Drive: pure pursuit along the path, on the true pose (put your localization here).
    let (mut target, mut scans, mut scan_time) = (0, 0, 0.0);
    let wall_clock = std::time::Instant::now();
    while data.time < 120.0 {
        let p = ground_truth(&model, &mut data, robot.base).to_2d();
        while target + 1 < path.len() && (path[target][0] - p.x).hypot(path[target][1] - p.y) < 0.25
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
        // Turn on the spot when facing away, else follow the arc.
        let v = if err.abs() > 0.8 {
            0.0
        } else {
            0.25 * err.cos()
        };
        drive.set_command(v, (2.5 * err).clamp(-2.0, 2.0));
        drive.apply(&model, &mut data);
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
            export::write_pcd(out.join(format!("scans/{scans:06}.pcd")), &scan.points())?;
            scans += 1;
        } else {
            scan_time += t0.elapsed().as_secs_f64();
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
    let reached = target + 1 == path.len();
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
    println!("written to {}", out.display());
    Ok(())
}
