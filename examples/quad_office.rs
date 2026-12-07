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

use gaitkeeper::math::{quat_mul, quat_rotate};
use gaitkeeper::nav::actors::{Person, PersonDesc, Yielding};
use gaitkeeper::nav::camera::{Camera, CameraSensor, Lens};
use gaitkeeper::nav::drive::{Imu, ImuSensor, wrap};
use gaitkeeper::nav::legged::{LegOdometry, Quadruped, TrotGait, fallen};
use gaitkeeper::nav::lidar::{Lidar, LidarSensor};
use gaitkeeper::nav::map::{FREE, OCCUPIED, OccupancyGrid, score};
use gaitkeeper::nav::mapping::OccupancyMapper;
use gaitkeeper::nav::office::{Office, OfficeDesc};
use gaitkeeper::nav::scenario::{NavMonitor, NavResult};
use gaitkeeper::nav::trajectory::{Align, Trajectory, ate, rpe};
use gaitkeeper::nav::{export, ground_truth};
use gaitkeeper::prelude::*;
use std::io::Write;

/// A free spot near `c` on `grid` (spiralling out).
fn free_near(grid: &OccupancyGrid, c: [f64; 2]) -> Option<[f64; 2]> {
    (0..400)
        .map(|k| {
            let (a, r) = (k as f64 * 2.4, 0.01 * k as f64);
            [c[0] + r * a.cos(), c[1] + r * a.sin()]
        })
        .find(|p| grid.at(p[0], p[1]) == FREE)
}

/// Mark a disc occupied.
fn stamp(grid: &mut OccupancyGrid, c: [f64; 2], r: f64) {
    let res = grid.resolution;
    let n = (r / res).ceil() as i64;
    let i0 = ((c[0] - grid.origin[0]) / res).floor() as i64;
    let j0 = ((c[1] - grid.origin[1]) / res).floor() as i64;
    for j in j0 - n..=j0 + n {
        for i in i0 - n..=i0 + n {
            if i < 0 || j < 0 || i as usize >= grid.width || j as usize >= grid.height {
                continue;
            }
            let p = grid.center(i as usize, j as usize);
            if (p[0] - c[0]).hypot(p[1] - c[1]) <= r {
                grid.set(i as usize, j as usize, OCCUPIED);
            }
        }
    }
}

fn main() -> std::io::Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let flag = |f: &str| args.iter().any(|a| a == f);
    let number = |f: &str, default: u64| {
        args.iter()
            .position(|a| a == f)
            .and_then(|i| args.get(i + 1)?.parse().ok())
            .unwrap_or(default)
    };
    let (planar, camera) = (flag("--2d"), flag("--camera"));
    let seed = number("--seed", 1);
    let n_people = number("--people", 0) as usize;
    let n_rooms = number("--rooms", 3) as usize;
    let out = std::path::PathBuf::from(
        args.iter()
            .find(|a| !a.starts_with("--") && a.parse::<u64>().is_err())
            .cloned()
            .unwrap_or_else(|| "target/quad_office".into()),
    );
    std::fs::create_dir_all(out.join("scans"))?;
    if camera {
        for d in ["rgb", "depth", "seg"] {
            std::fs::create_dir_all(out.join(d))?;
        }
    }

    // The office, built around the robot; its map tells where the robot can stand.
    let desc = OfficeDesc {
        seed,
        rooms: [n_rooms, n_rooms],
        ..Default::default()
    };
    let mut office = None;
    let (mut model, robot) = Quadruped::go2([0.0; 2], 0.0, |m| {
        office = Some(Office::build(m, &desc));
    })
    .expect("the Go2 loads");
    let office = office.unwrap();
    let mut data = Data::new(&model);
    let truth_map = office.truth_map(&model, &mut data, 0.05);
    // Plan with room for the robot: half its length, as it turns on the spot.
    let grown = truth_map.inflate(0.33);
    let spots: Vec<[f64; 2]> = office
        .rooms
        .iter()
        .map(|&c| free_near(&grown, c).expect("every room has space to stand"))
        .collect();
    // Visit the rooms nearest first, then come home.
    let mut order = vec![0];
    while order.len() < spots.len() {
        let last = spots[*order.last().unwrap()];
        let next = (0..spots.len())
            .filter(|k| !order.contains(k))
            .min_by(|&a, &b| {
                let d = |k: usize| (spots[k][0] - last[0]).hypot(spots[k][1] - last[1]);
                d(a).total_cmp(&d(b))
            })
            .unwrap();
        order.push(next);
    }
    order.push(0);
    let legs: Vec<Vec<[f64; 2]>> = order
        .windows(2)
        .map(|w| {
            let p = grown.plan(spots[w[0]], spots[w[1]]).expect("rooms connect");
            grown.shortcut(&p)
        })
        .collect();
    // The robot starts in the first room, facing along its first path.
    let first = &legs[0];
    let yaw0 = (first[1][1] - first[0][1]).atan2(first[1][0] - first[0][0]);
    robot.stand(&mut model, spots[0], yaw0);

    // People walking between rooms (they do not avoid the robot, nor it them).
    let walkers = truth_map.inflate(0.25);
    let mut rng = gaitkeeper::train::envs::Rng::new(seed ^ 0xbeef);
    let mut people = Vec::new();
    while people.len() < n_people {
        let pick = |r: &mut gaitkeeper::train::envs::Rng| {
            let k = (r.uniform() * office.rooms.len() as f64) as usize % office.rooms.len();
            free_near(&walkers, office.rooms[k])
        };
        let (Some(a), Some(b)) = (pick(&mut rng), pick(&mut rng)) else {
            continue;
        };
        if let Some(route) = walkers.plan(a, b).filter(|r| r.len() > 10) {
            let mut d = PersonDesc::new(walkers.shortcut(&route));
            d.speed = 0.7;
            people.push(Person::add(
                &mut model,
                &format!("person{}", people.len()),
                d,
            ));
        }
    }
    let mut crowd = Yielding::new(&people);
    let mut data = Data::new(&model);
    gaitkeeper::forward(&model, &mut data);
    println!(
        "office {:.0} × {:.0} m: {} rooms, {} doors, {} pieces; tour of {} legs, {:.1} m",
        office.size[0],
        office.size[1],
        office.rooms.len(),
        office.doors.len(),
        office.geoms.len(),
        legs.len(),
        legs.iter()
            .flat_map(|l| l.windows(2))
            .map(|w| (w[1][0] - w[0][0]).hypot(w[1][1] - w[0][1]))
            .sum::<f64>()
    );

    // Sensors. The lidar sees its own legs below it: drop returns nearer than 0.5 m, as
    // the drivers' crop boxes do.
    let lidar = if planar {
        let mut l = Lidar::planar(robot.lidar_site, 720, 12.0);
        l.range[0] = 0.4;
        l.rolling = true;
        l
    } else {
        Lidar::vlp16(robot.lidar_site)
    };
    let mut lidar = LidarSensor::new(lidar, seed);
    let mut imu = ImuSensor::new(Imu::mems(robot.imu_site), seed);
    imu.imu.rate = 250.0;
    let mut cam = CameraSensor::new(
        {
            let mut c = Camera::rgbd(robot.camera_site);
            (c.width, c.height, c.rate) = (320, 240, 2.0);
            c.lens = Lens::pinhole(320, 240, 80.0);
            c
        },
        seed,
    );
    let margin = office.desc.wall + 0.1;
    let mut map_true = OccupancyMapper::new(
        [-margin; 2],
        [office.size[0] + 2.0 * margin, office.size[1] + 2.0 * margin],
        0.05,
    )
    // Obstacles are what the robot could walk into: from the floor up to its sensor.
    .with_band(0.03, 0.6, 0.1);
    let mut map_odom = map_true.clone();
    let (lidar_pos, lidar_quat) = (
        model.sites.pos[robot.lidar_site],
        model.sites.quat[robot.lidar_site],
    );

    let mut gait = TrotGait::new(&robot);
    let mut odom = LegOdometry::new(&model, &data, &robot);
    // A 1% error in the legs' calibrated length, as real robots have.
    odom.leg_scale = 1.01;
    let mut gyro = [0.0; 3];
    let (mut truth, mut est) = (Trajectory::default(), Trajectory::default());
    let mut imu_csv = std::io::BufWriter::new(std::fs::File::create(out.join("imu.csv"))?);
    writeln!(imu_csv, "time,wx,wy,wz,ax,ay,az")?;
    let mut joints_csv = std::io::BufWriter::new(std::fs::File::create(out.join("joints.csv"))?);
    write!(joints_csv, "time")?;
    for leg in &robot.legs {
        write!(joints_csv, ",{0}_hip,{0}_thigh,{0}_calf,{0}_down", leg.name)?;
    }
    writeln!(joints_csv)?;

    // Walk the tour, leg by leg, each scored as Nav2's benchmarks score a goal.
    let (mut scans, mut frames, mut scan_time) = (0, 0, 0.0);
    let mut results: Vec<NavResult> = Vec::new();
    let mut fell = false;
    let wall_clock = std::time::Instant::now();
    // Stand up first.
    for _ in 0..500 {
        gait.apply(&model, &mut data);
        step(&model, &mut data);
    }
    'tour: for planned in &legs {
        let goal = *planned.last().unwrap();
        let mut path = planned.clone();
        let mut next_plan = 0.0;
        let mut watch = NavMonitor::new(&model, robot.base, goal, 0.2, 0.2).with_people(&people);
        watch.optimal = Some(
            planned
                .windows(2)
                .map(|w| (w[1][0] - w[0][0]).hypot(w[1][1] - w[0][1]))
                .sum(),
        );
        let mut target = 1;
        let started = data.time;
        loop {
            if watch.update(&model, &mut data) || data.time - started > 90.0 {
                break;
            }
            if fallen(&data, &robot, 0.15, 0.8) {
                fell = true;
                let p = data.xpos[robot.base];
                println!("fell at {:.1} s, at ({:.2}, {:.2})", data.time, p[0], p[1]);
                results.push(watch.result());
                break 'tour;
            }
            // The follower: turn towards the next corner, walk at it once facing it,
            // slow down near it; sideways steps correct drift off the line.
            let p = ground_truth(&model, &mut data, robot.base).to_2d();
            // Local avoidance (a stand-in for your planner, on the people's true places):
            // with someone near, replan four times a second around where they are and
            // where they are going; too close to plan, back away from them.
            let near: Vec<([f64; 2], f64, bool)> = people
                .iter()
                .enumerate()
                .map(|(k, person)| {
                    let (at, heading) = person.at(crowd.clocks[k]);
                    (at, heading, crowd.waiting[k])
                })
                .filter(|(at, _, _)| (at[0] - p.x).hypot(at[1] - p.y) < 2.5)
                .collect();
            let mut back_off = None;
            if !near.is_empty() && data.time >= next_plan {
                next_plan = data.time + 0.25;
                let mut grid = grown.clone();
                for &(at, heading, waiting) in &near {
                    let ahead = if waiting { 0.0 } else { 0.6 };
                    for f in [0.0, 0.5, 1.0] {
                        let c = [
                            at[0] + f * ahead * heading.cos(),
                            at[1] + f * ahead * heading.sin(),
                        ];
                        stamp(&mut grid, c, 0.17 + 0.33 + 0.1);
                    }
                }
                match grid.plan([p.x, p.y], goal) {
                    Some(route) if grid.at(p.x, p.y) == FREE => {
                        path = grid.shortcut(&route);
                        target = 1.min(path.len() - 1);
                    }
                    _ => {
                        let (at, _, _) = near
                            .iter()
                            .min_by(|a, b| {
                                let d = |q: &[f64; 2]| (q[0] - p.x).hypot(q[1] - p.y);
                                d(&a.0).total_cmp(&d(&b.0))
                            })
                            .unwrap();
                        back_off = Some([p.x - at[0], p.y - at[1]]);
                    }
                }
            }
            while target + 1 < path.len()
                && (path[target][0] - p.x).hypot(path[target][1] - p.y) < 0.15
            {
                target += 1;
            }
            let [gx, gy] = path[target];
            let (dx, dy) = (gx - p.x, gy - p.y);
            let err = wrap(dy.atan2(dx) - p.yaw);
            let dist = dx.hypot(dy);
            let (s, c) = p.yaw.sin_cos();
            if let Some([ax, ay]) = back_off {
                // Step straight away from them (in the robot's frame), not turning.
                let n = ax.hypot(ay).max(1e-9);
                gait.set_command(
                    0.25 * (c * ax + s * ay) / n,
                    0.25 * (c * ay - s * ax) / n,
                    0.0,
                );
            } else {
                let side = c * dy - s * dx; // to the left, in the robot's frame
                let ahead = if err.abs() > 0.5 {
                    0.0
                } else {
                    (0.5 * err.cos()).min(dist)
                };
                let sideways = if err.abs() < 0.5 {
                    (0.5 * side).clamp(-0.1, 0.1)
                } else {
                    0.0
                };
                gait.set_command(ahead, sideways, (2.0 * err).clamp(-1.0, 1.0));
            }
            gait.apply(&model, &mut data);
            let me = data.xpos[robot.base];
            crowd.apply(&people, &mut data, &[[me[0], me[1]]]);
            step(&model, &mut data);
            odom.update(&model, &data, gyro, data.xquat[robot.base], gait.stance());

            let t0 = std::time::Instant::now();
            let scan = lidar.update(&model, &mut data);
            scan_time += t0.elapsed().as_secs_f64();
            if let Some(scan) = scan {
                // At the odometry's pose; roll and pitch as the IMU's attitude filter has them.
                let tilt = data.xquat[robot.base];
                let up_yaw = (2.0 * (tilt[0] * tilt[3] + tilt[1] * tilt[2]))
                    .atan2(1.0 - 2.0 * (tilt[2] * tilt[2] + tilt[3] * tilt[3]));
                let level = quat_mul(
                    gaitkeeper::math::quat_from_axis_angle([0.0, 0.0, 1.0], -up_yaw),
                    tilt,
                );
                let b = quat_mul(odom.pose().quat, level);
                let at = quat_rotate(b, lidar_pos);
                let sensor = [
                    odom.pos[0] + at[0],
                    odom.pos[1] + at[1],
                    odom.pos[2] + at[2],
                ];
                // Both maps at once (each scan crosses about a million cells).
                rayon::join(
                    || map_true.insert_scan(&scan),
                    || map_odom.insert_scan_at(&scan, sensor, quat_mul(b, lidar_quat)),
                );
                export::write_pcd(out.join(format!("scans/{scans:06}.pcd")), &scan.points())?;
                scans += 1;
            }
            if camera && let Some(img) = cam.update(&model, &mut data) {
                img.write_png(out.join(format!("rgb/{frames:06}.png")))?;
                img.write_depth_png(out.join(format!("depth/{frames:06}.png")), 1000.0)?;
                img.write_segmentation_png(out.join(format!("seg/{frames:06}.png")))?;
                frames += 1;
            }
            if let Some(r) = imu.update(&model, &mut data) {
                gyro = r.angular_velocity;
                let (w, a) = (r.angular_velocity, r.linear_acceleration);
                writeln!(
                    imu_csv,
                    "{},{},{},{},{},{},{}",
                    r.time, w[0], w[1], w[2], a[0], a[1], a[2]
                )?;
                write!(joints_csv, "{}", r.time)?;
                for (leg, down) in robot.legs.iter().zip(gait.stance()) {
                    for j in leg.joints {
                        write!(joints_csv, ",{}", data.qpos[model.joints.qpos_adr[j]])?;
                    }
                    write!(joints_csv, ",{}", down as u8)?;
                }
                writeln!(joints_csv)?;
                truth.push(r.time, ground_truth(&model, &mut data, robot.base));
                // Odometry's heading, with roll and pitch from the attitude filter.
                let tilt = data.xquat[robot.base];
                let ty = (2.0 * (tilt[0] * tilt[3] + tilt[1] * tilt[2]))
                    .atan2(1.0 - 2.0 * (tilt[2] * tilt[2] + tilt[3] * tilt[3]));
                let level = quat_mul(
                    gaitkeeper::math::quat_from_axis_angle([0.0, 0.0, 1.0], -ty),
                    tilt,
                );
                let mut pose = odom.pose();
                pose.quat = quat_mul(pose.quat, level);
                est.push(r.time, pose);
            }
        }
        results.push(watch.result());
    }
    let wall = wall_clock.elapsed().as_secs_f64();

    // Scores.
    let reached = results.iter().filter(|r| r.reached).count();
    println!(
        "{reached} of {} goals reached{} in {:.0} s simulated, {:.1} s on the clock ({:.0}× real time); \
         {scans} scans, {:.2} ms each",
        legs.len(),
        if fell { ", then fell" } else { "" },
        data.time,
        wall,
        data.time / wall,
        1e3 * scan_time / scans.max(1) as f64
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
    if !people.is_empty() {
        println!(
            "people: {} walking; closest {:.2} m, {:.1} s inside personal space",
            people.len(),
            results
                .iter()
                .map(|r| r.min_person_distance)
                .fold(f64::INFINITY, f64::min),
            sum(|r| r.personal_space_time)
        );
    }
    if camera {
        println!("camera: {frames} RGB-D frames");
    }
    truth.write_tum(out.join("truth.tum"))?;
    est.write_tum(out.join("odom.tum"))?;
    truth_map.save_ros(out.join("map"))?;
    let a = ate(&est, &truth, Align::None, 1e-3);
    let (rt, rr) = rpe(&est, &truth, 1.0, 1e-3);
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
        ("true poses", "mapped_truth", &map_true),
        ("odometry", "mapped_odom", &map_odom),
    ] {
        let g = m.to_grid();
        let s = score(&g, &truth_map, 1);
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
