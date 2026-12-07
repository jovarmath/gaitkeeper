#![allow(dead_code)] // shared by two examples, each using part of it
//! The Go2's tour of an office, step by step: the world, the robot, its sensors, the maps
//! built from its scans, and a path follower. Shared by `quad_office` (which records it)
//! and `quad_office_viz` (which shows it).

use gaitkeeper::math::{Quat, Vec3, quat_from_axis_angle, quat_mul, quat_rotate};
use gaitkeeper::nav::actors::{Person, PersonDesc, Yielding};
use gaitkeeper::nav::camera::{Camera, CameraImage, CameraSensor, Lens};
use gaitkeeper::nav::drive::{Imu, ImuReading, ImuSensor, Pose2, wrap};
use gaitkeeper::nav::legged::{LegOdometry, Quadruped, TrotGait, fallen};
use gaitkeeper::nav::lidar::{Lidar, LidarSensor, Scan};
use gaitkeeper::nav::map::{FREE, OCCUPIED, OccupancyGrid};
use gaitkeeper::nav::mapping::OccupancyMapper;
use gaitkeeper::nav::office::{Office, OfficeDesc};
use gaitkeeper::nav::scenario::{NavMonitor, NavResult};
use gaitkeeper::nav::trajectory::Trajectory;
use gaitkeeper::nav::{Pose, ground_truth};
use gaitkeeper::prelude::*;

/// What to build.
#[derive(Debug, Clone)]
pub struct Options {
    pub seed: u64,
    pub rooms: usize,
    pub people: usize,
    /// A planar lidar instead of a VLP-16.
    pub planar: bool,
    /// The nose camera, and how often it takes a picture (Hz).
    pub camera: bool,
    pub camera_rate: f64,
}

impl Options {
    /// From the command line: `--seed N --rooms N --people N --2d --camera`.
    pub fn from_args(args: &[String]) -> Self {
        let number = |f: &str, default: u64| {
            args.iter()
                .position(|a| a == f)
                .and_then(|i| args.get(i + 1)?.parse().ok())
                .unwrap_or(default)
        };
        Self {
            seed: number("--seed", 1),
            rooms: number("--rooms", 3) as usize,
            people: number("--people", 0) as usize,
            planar: args.iter().any(|a| a == "--2d"),
            camera: args.iter().any(|a| a == "--camera"),
            camera_rate: 2.0,
        }
    }
}

/// A free spot near `c` on `grid` (spiralling out).
pub fn free_near(grid: &OccupancyGrid, c: [f64; 2]) -> Option<[f64; 2]> {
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

fn length(path: &[[f64; 2]]) -> f64 {
    path.windows(2)
        .map(|w| (w[1][0] - w[0][0]).hypot(w[1][1] - w[0][1]))
        .sum()
}

fn yaw_of(q: Quat) -> f64 {
    (2.0 * (q[0] * q[3] + q[1] * q[2])).atan2(1.0 - 2.0 * (q[2] * q[2] + q[3] * q[3]))
}

/// What the sensors gave in one step.
#[derive(Default)]
pub struct Readings {
    pub scan: Option<Scan>,
    pub image: Option<CameraImage>,
    pub imu: Option<ImuReading>,
}

/// The whole run.
pub struct Tour {
    pub model: Model,
    pub data: Data,
    pub robot: Quadruped,
    pub office: Office,
    /// The truth, and the map planned on (grown by the robot's size).
    pub truth_map: OccupancyGrid,
    pub grown: OccupancyGrid,
    pub people: Vec<Person>,
    pub crowd: Yielding,
    pub gait: TrotGait,
    pub odom: LegOdometry,
    pub lidar: LidarSensor,
    pub imu: ImuSensor,
    pub camera: Option<CameraSensor>,
    /// Maps from the scans at the true poses and at the odometry's.
    pub map_true: OccupancyMapper,
    pub map_odom: OccupancyMapper,
    /// The rooms' standing spots, and the paths between them still to walk (the first
    /// being walked now).
    pub spots: Vec<[f64; 2]>,
    pub legs: Vec<Vec<[f64; 2]>>,
    /// The path being followed now (replanned round people) and the corner aimed at.
    pub path: Vec<[f64; 2]>,
    pub target: usize,
    /// Steer on the leg odometry's pose instead of the truth (as a robot with no SLAM).
    pub steer_on_odometry: bool,
    /// Scores of the legs walked.
    pub results: Vec<NavResult>,
    pub fell: bool,
    /// Every IMU tick: the true pose and the odometry's.
    pub truth: Trajectory,
    pub est: Trajectory,
    /// The sensor's pose by the odometry, at the last scan.
    pub scan_pose_odom: (Vec3, Quat),
    /// Seconds spent in the lidar.
    pub scan_time: f64,
    watch: Option<NavMonitor>,
    started: f64,
    next_plan: f64,
    /// Blocked by someone: step away in this direction (world; zero: stand still) until
    /// the next replan.
    give_way: Option<[f64; 2]>,
    gyro: Vec3,
    lidar_mount: (Vec3, Quat),
}

impl Tour {
    pub fn new(opts: &Options) -> Self {
        // The office, built around the robot; its map tells where the robot can stand.
        let desc = OfficeDesc {
            seed: opts.seed,
            rooms: [opts.rooms, opts.rooms],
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

        // People walking between rooms, who stop for the robot.
        let walkers = truth_map.inflate(0.25);
        let mut rng = gaitkeeper::train::envs::Rng::new(opts.seed ^ 0xbeef);
        let mut people = Vec::new();
        while people.len() < opts.people {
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
                let name = format!("person{}", people.len());
                people.push(Person::add(&mut model, &name, d));
            }
        }
        let crowd = Yielding::new(&people);
        let mut data = Data::new(&model);
        gaitkeeper::forward(&model, &mut data);

        // Sensors. The lidar sees its own legs below it: drop returns nearer than 0.4 m,
        // as the drivers' crop boxes do (the VLP-16's own minimum is 0.5 m).
        let lidar = if opts.planar {
            let mut l = Lidar::planar(robot.lidar_site, 720, 12.0);
            l.range[0] = 0.4;
            l.rolling = true;
            l
        } else {
            Lidar::vlp16(robot.lidar_site)
        };
        let lidar = LidarSensor::new(lidar, opts.seed);
        let mut imu = ImuSensor::new(Imu::mems(robot.imu_site), opts.seed);
        imu.imu.rate = 250.0;
        let camera = opts.camera.then(|| {
            let mut c = Camera::rgbd(robot.camera_site);
            (c.width, c.height, c.rate) = (320, 240, opts.camera_rate);
            c.lens = Lens::pinhole(320, 240, 80.0);
            CameraSensor::new(c, opts.seed)
        });
        let margin = office.desc.wall + 0.1;
        let map_true = OccupancyMapper::new(
            [-margin; 2],
            [office.size[0] + 2.0 * margin, office.size[1] + 2.0 * margin],
            0.05,
        )
        // Obstacles are what the robot could walk into: from the floor up to its sensor.
        .with_band(0.03, 0.6, 0.1);
        let map_odom = map_true.clone();
        let lidar_mount = (
            model.sites.pos[robot.lidar_site],
            model.sites.quat[robot.lidar_site],
        );
        let gait = TrotGait::new(&robot);
        let mut odom = LegOdometry::new(&model, &data, &robot);
        // A 1% error in the legs' calibrated length, as real robots have.
        odom.leg_scale = 1.01;
        let path = legs[0].clone();
        Self {
            model,
            data,
            robot,
            office,
            truth_map,
            grown,
            people,
            crowd,
            gait,
            odom,
            lidar,
            imu,
            camera,
            map_true,
            map_odom,
            spots,
            legs,
            path,
            target: 1,
            steer_on_odometry: false,
            results: Vec::new(),
            fell: false,
            truth: Trajectory::default(),
            est: Trajectory::default(),
            scan_pose_odom: ([0.0; 3], [1.0, 0.0, 0.0, 0.0]),
            scan_time: 0.0,
            watch: None,
            started: 0.0,
            next_plan: 0.0,
            give_way: None,
            gyro: [0.0; 3],
            lidar_mount,
        }
    }

    /// Whether the tour is over: every leg walked, or the robot down.
    pub fn done(&self) -> bool {
        self.legs.is_empty() || self.fell
    }

    /// The goal of the leg being walked.
    pub fn goal(&self) -> Option<[f64; 2]> {
        self.legs.first().and_then(|l| l.last().copied())
    }

    /// Walk to `goal` now instead of going on with the tour (`false` if it cannot be
    /// reached). The tour's other legs are dropped.
    pub fn go_to(&mut self, goal: [f64; 2]) -> bool {
        let p = self.true_pose();
        let Some(route) = self.grown.plan([p.x, p.y], goal) else {
            return false;
        };
        if let Some(w) = self.watch.take() {
            self.results.push(w.result());
        }
        self.legs = vec![self.grown.shortcut(&route)];
        self.path = self.legs[0].clone();
        self.target = 1.min(self.path.len() - 1);
        self.fell = false;
        true
    }

    /// The base's true pose (2D).
    pub fn true_pose(&mut self) -> Pose2 {
        ground_truth(&self.model, &mut self.data, self.robot.base).to_2d()
    }

    /// The leg odometry's pose (2D).
    pub fn odom_pose(&self) -> Pose2 {
        Pose2 {
            x: self.odom.pos[0],
            y: self.odom.pos[1],
            yaw: self.odom.yaw,
        }
    }

    /// Where each person is: position, heading, and whether they are waiting.
    pub fn people_now(&self) -> Vec<([f64; 2], f64, bool)> {
        self.people
            .iter()
            .enumerate()
            .map(|(k, person)| {
                let (at, heading) = person.at(self.crowd.clocks[k]);
                (at, heading, self.crowd.waiting[k])
            })
            .collect()
    }

    /// Stand up (before walking).
    pub fn stand_up(&mut self) {
        for _ in 0..500 {
            self.gait.apply(&self.model, &mut self.data);
            step(&self.model, &mut self.data);
        }
    }

    /// One physics step: steer, step, read the sensors, map.
    pub fn step(&mut self) -> Readings {
        let mut out = Readings::default();
        if self.done() {
            // Stand still where it is.
            self.gait.set_command(0.0, 0.0, 0.0);
        } else {
            if self.watch.is_none() {
                let goal = self.goal().unwrap();
                let mut w = NavMonitor::new(&self.model, self.robot.base, goal, 0.2, 0.2)
                    .with_people(&self.people);
                w.optimal = Some(length(&self.legs[0]));
                self.watch = Some(w);
                self.started = self.data.time;
                self.path = self.legs[0].clone();
                self.target = 1.min(self.path.len() - 1);
            }
            let reached = self
                .watch
                .as_mut()
                .unwrap()
                .update(&self.model, &mut self.data);
            if reached || self.data.time - self.started > 90.0 {
                self.results.push(self.watch.take().unwrap().result());
                self.legs.remove(0);
                return self.step();
            }
            if fallen(&self.data, &self.robot, 0.15, 0.8) {
                self.fell = true;
                self.results.push(self.watch.take().unwrap().result());
            } else {
                self.steer();
            }
        }
        self.gait.apply(&self.model, &mut self.data);
        let me = self.data.xpos[self.robot.base];
        self.crowd
            .apply(&self.people, &mut self.data, &[[me[0], me[1]]]);
        step(&self.model, &mut self.data);
        self.odom.update(
            &self.model,
            &self.data,
            self.gyro,
            self.data.xquat[self.robot.base],
            self.gait.stance(),
        );

        let t0 = std::time::Instant::now();
        let scan = self.lidar.update(&self.model, &mut self.data);
        self.scan_time += t0.elapsed().as_secs_f64();
        if let Some(scan) = scan {
            // At the odometry's pose; roll and pitch as the IMU's attitude filter has them.
            let b = self.odom_attitude();
            let (pos, quat) = self.lidar_mount;
            let at = quat_rotate(b, pos);
            let sensor = [0, 1, 2].map(|k| self.odom.pos[k] + at[k]);
            self.scan_pose_odom = (sensor, quat_mul(b, quat));
            // Both maps at once (each scan crosses about a million cells).
            let (mt, mo, pose) = (&mut self.map_true, &mut self.map_odom, self.scan_pose_odom);
            rayon::join(
                || mt.insert_scan(&scan),
                || mo.insert_scan_at(&scan, pose.0, pose.1),
            );
            out.scan = Some(scan);
        }
        if let Some(cam) = &mut self.camera {
            out.image = cam.update(&self.model, &mut self.data);
        }
        if let Some(r) = self.imu.update(&self.model, &mut self.data) {
            self.gyro = r.angular_velocity;
            let truth = ground_truth(&self.model, &mut self.data, self.robot.base);
            self.truth.push(r.time, truth);
            let quat = self.odom_attitude();
            self.est.push(
                r.time,
                Pose {
                    pos: self.odom.pos,
                    quat,
                },
            );
            out.imu = Some(r);
        }
        out
    }

    /// The odometry's heading, with roll and pitch from the attitude filter.
    fn odom_attitude(&self) -> Quat {
        let tilt = self.data.xquat[self.robot.base];
        let level = quat_mul(quat_from_axis_angle([0.0, 0.0, 1.0], -yaw_of(tilt)), tilt);
        quat_mul(self.odom.pose().quat, level)
    }

    /// The follower: turn towards the next corner, walk at it once facing it, slow down
    /// near it; sideways steps correct drift off the line. With people near, replan round
    /// them (a stand-in for your planner, on their true places).
    fn steer(&mut self) {
        let p = if self.steer_on_odometry {
            self.odom_pose()
        } else {
            self.true_pose()
        };
        let goal = self.goal().unwrap();
        let near: Vec<([f64; 2], f64, bool)> = self
            .people_now()
            .into_iter()
            .filter(|(at, _, _)| (at[0] - p.x).hypot(at[1] - p.y) < 2.5)
            .collect();
        if near.is_empty() {
            // Having stepped aside, it is off its path: plan again from here.
            if self.give_way.take().is_some()
                && let Some(route) = self.grown.plan([p.x, p.y], goal)
            {
                self.path = self.grown.shortcut(&route);
                self.target = 1.min(self.path.len() - 1);
            }
        } else if self.data.time >= self.next_plan {
            // Four times a second, round where they are and where they are going; too
            // close to plan, back away from them.
            self.next_plan = self.data.time + 0.25;
            let mut grid = self.grown.clone();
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
            self.give_way = None;
            match grid.plan([p.x, p.y], goal) {
                Some(route) if grid.at(p.x, p.y) == FREE => {
                    self.path = grid.shortcut(&route);
                    self.target = 1.min(self.path.len() - 1);
                }
                _ => {
                    // No way past: step back from the nearest, if there is room behind.
                    let (at, _, _) = near
                        .iter()
                        .min_by(|a, b| {
                            let d = |q: &[f64; 2]| (q[0] - p.x).hypot(q[1] - p.y);
                            d(&a.0).total_cmp(&d(&b.0))
                        })
                        .unwrap();
                    let away = [p.x - at[0], p.y - at[1]];
                    let n = away[0].hypot(away[1]).max(1e-9);
                    let behind = [p.x + 0.4 * away[0] / n, p.y + 0.4 * away[1] / n];
                    self.give_way = Some(if self.grown.at(behind[0], behind[1]) == FREE {
                        away
                    } else {
                        [0.0; 2]
                    });
                }
            }
        }
        let path = &self.path;
        while self.target + 1 < path.len()
            && (path[self.target][0] - p.x).hypot(path[self.target][1] - p.y) < 0.15
        {
            self.target += 1;
        }
        let [gx, gy] = path[self.target];
        let (dx, dy) = (gx - p.x, gy - p.y);
        let err = wrap(dy.atan2(dx) - p.yaw);
        let dist = dx.hypot(dy);
        let (s, c) = p.yaw.sin_cos();
        if let Some([ax, ay]) = self.give_way {
            // Step straight away from them (in the robot's frame), not turning; or wait.
            let n = ax.hypot(ay).max(1e-9);
            self.gait.set_command(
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
            self.gait
                .set_command(ahead, sideways, (2.0 * err).clamp(-1.0, 1.0));
        }
    }
}
