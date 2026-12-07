//! Four-legged robots for navigation: a robot that walks where a velocity command says
//! (forward, sideways, turning on the spot, as ROS's `cmd_vel` drives Spot or a Go2), and
//! the odometry a legged robot has (from its leg kinematics and gyro, drifting as a real
//! one does).
//!
//! - `Quadruped`: a Unitree-style robot's legs, found by joint names (`FL_hip_joint`,
//!   `FL_thigh_joint`, `FL_calf_joint`, ... as Go1, Go2, A1), with sites for a lidar and a
//!   camera. `Quadruped::go2` builds the Unitree Go2 (collision shapes, MuJoCo's contacts).
//! - `TrotGait`: an omnidirectional trot. Diagonal legs step together; each stance foot
//!   moves under its hip exactly against the commanded body twist there, and swing feet
//!   arc forward to land as far ahead. An integral on the measured twist makes up for
//!   feet that slip. Inverse kinematics from the robot's own leg geometry; PD on the
//!   motors with the stance legs' share of the weight fed forward.
//! - `LegOdometry`: velocity from the stance feet (encoder kinematics), heading from the
//!   integrated gyro, height from the feet: it drifts with foot slip, gyro noise and bias,
//!   the gait's bounce and errors in the legs' calibrated length.
//!
//! ```no_run
//! use gaitkeeper::prelude::*;
//! use gaitkeeper::nav::legged::{Quadruped, TrotGait};
//!
//! let (model, robot) = Quadruped::go2([0.0, 0.0], 0.0, |_| {}).unwrap();
//! let mut data = Data::new(&model);
//! let mut gait = TrotGait::new(&robot);
//! gait.set_command(0.3, 0.0, 0.5); // 0.3 m/s ahead, turning left at 0.5 rad/s
//! for _ in 0..2000 {
//!     gait.apply(&model, &mut data);
//!     step(&model, &mut data);
//! }
//! ```

use crate::math::{Quat, Vec3, add, quat_from_axis_angle, quat_rotate, sub};
use crate::physics::data::Data;
use crate::physics::model::Model;
use crate::physics::sensor::SiteShape;
use std::f64::consts::PI;

/// One leg: its joints (abduction, hip, knee), motors, and geometry in its hip's frame.
#[derive(Debug, Clone, PartialEq)]
pub struct Leg {
    pub name: &'static str,
    pub joints: [usize; 3],
    pub actuators: [usize; 3],
    /// Where the abduction joint is on the base (base frame).
    pub hip: Vec3,
    /// The hip pitch joint's sideways offset from the abduction axis (+ left legs).
    pub offset: f64,
    /// Thigh and calf: length and the angle each link leans when its joint is at 0.
    pub thigh: (f64, f64),
    pub calf: (f64, f64),
    /// The foot sphere's radius: `foot` gives its centre.
    pub foot_radius: f64,
}

impl Leg {
    /// Where the foot is (hip frame) at joint angles `q`.
    pub fn foot(&self, q: [f64; 3]) -> Vec3 {
        let (l1, d1) = self.thigh;
        let (l2, d2) = self.calf;
        let (a2, a23) = (q[1] + d1, q[1] + d1 + q[2] + d2 - d1);
        let x = -l1 * a2.sin() - l2 * a23.sin();
        let zp = -l1 * a2.cos() - l2 * a23.cos();
        let (s, c) = q[0].sin_cos();
        [x, self.offset * c - zp * s, self.offset * s + zp * c]
    }

    /// The joint angles that put the foot at `p` (hip frame), knee bent backwards, or
    /// `None` out of reach.
    pub fn ik(&self, p: Vec3) -> Option<[f64; 3]> {
        let (l1, d1) = self.thigh;
        let (l2, d2) = self.calf;
        let r2 = p[1] * p[1] + p[2] * p[2] - self.offset * self.offset;
        if r2 <= 0.0 {
            return None;
        }
        let zp = -r2.sqrt();
        let q1 = p[2].atan2(p[1]) - zp.atan2(self.offset);
        let (a, b) = (-p[0], -zp);
        let c3 = (a * a + b * b - l1 * l1 - l2 * l2) / (2.0 * l1 * l2);
        if !(-1.0..=1.0).contains(&c3) {
            return None;
        }
        // The angle between the links (negative: knee backwards, as Unitree's).
        let rel = -c3.acos();
        let (k1, k2) = (l1 + l2 * rel.cos(), l2 * rel.sin());
        let a2 = a.atan2(b) - k2.atan2(k1);
        let q2 = a2 - d1;
        let q3 = rel - (d2 - d1);
        Some([wrap(q1), wrap(q2), wrap(q3)])
    }
}

fn wrap(a: f64) -> f64 {
    (a + PI).rem_euclid(2.0 * PI) - PI
}

/// A four-legged robot in a model.
#[derive(Debug, Clone, PartialEq)]
pub struct Quadruped {
    /// The base, which carries the free joint.
    pub base: usize,
    /// Front left, front right, rear left, rear right.
    pub legs: [Leg; 4],
    /// Sites (x forward, z up): on the back for a lidar, at the nose for a camera, and
    /// the IMU.
    pub lidar_site: usize,
    pub camera_site: usize,
    pub imu_site: usize,
    /// Standing: the feet's centres this far below the hips, and the base this high (m).
    pub stand_height: f64,
    pub base_height: f64,
}

/// The Go2's MJCF (MuJoCo Menagerie's, meshes removed; BSD-3-Clause, see
/// tests/fixtures/LICENSE-go2).
const GO2_XML: &str = include_str!("../../tests/fixtures/go2_floor.xml");

impl Quadruped {
    /// Find a Unitree-style robot's legs in `model` (joints named `FL_hip_joint`,
    /// `FL_thigh_joint`, `FL_calf_joint`, ...; `HL`/`HR` for hind legs too, any case),
    /// each with a motor, and add its sensor sites: a lidar 6 cm above the base's top at
    /// its middle, a camera at the front, and an IMU at the base's origin unless
    /// `imu_site` is given. The foot is the calf's lowest collision sphere.
    pub fn find(model: &mut Model, base: usize, imu_site: Option<usize>) -> Result<Self, String> {
        let names = ["FL", "FR", "RL", "RR"];
        let mut legs = Vec::new();
        for leg in names {
            // Rear legs may be called hind legs: RL or HL.
            let hind = leg.replacen('R', "H", usize::from(leg.starts_with('R')));
            let find = |part: &str| {
                (0..model.njoints()).find(|&j| {
                    let n = model.joints.name[j].to_ascii_uppercase();
                    (n.starts_with(&format!("{leg}_")) || n.starts_with(&format!("{hind}_")))
                        && n[3..].starts_with(part)
                })
            };
            let joints = [find("HIP"), find("THIGH"), find("CALF")];
            let [Some(j0), Some(j1), Some(j2)] = joints else {
                return Err(format!("no {leg}_hip/thigh/calf joints"));
            };
            let act = |j: usize| {
                (0..model.nu())
                    .find(|&a| model.actuators.joint[a] == j)
                    .ok_or(format!("joint {} has no motor", model.joints.name[j]))
            };
            let actuators = [act(j0)?, act(j1)?, act(j2)?];
            let (hb, tb, cb) = (
                model.joints.body[j0],
                model.joints.body[j1],
                model.joints.body[j2],
            );
            let hip = model.bodies.pos[hb];
            let tpos = model.bodies.pos[tb];
            let cpos = model.bodies.pos[cb];
            // The foot: the sphere furthest down the calf (a collision sphere, or a geom).
            let spheres = (0..model.spheres.body.len())
                .filter(|&s| model.spheres.body[s] == cb && model.spheres.used_by[s].constraint())
                .map(|s| (model.spheres.pos[s], model.spheres.radius[s]));
            let geoms = (0..model.geoms.body.len())
                .filter(|&g| model.geoms.body[g] == cb)
                .filter_map(|g| match model.geoms.shape[g] {
                    crate::physics::model::GeomShape::Sphere { radius } => {
                        Some((model.geoms.pos[g], radius))
                    }
                    _ => None,
                });
            let (foot, foot_radius) = spheres
                .chain(geoms)
                .min_by(|a, b| a.0[2].total_cmp(&b.0[2]))
                .ok_or(format!("{leg}: no foot sphere on the calf"))?;
            let link = |v: Vec3| ((v[0] * v[0] + v[2] * v[2]).sqrt(), (-v[0]).atan2(-v[2]));
            legs.push(Leg {
                name: leg,
                joints: [j0, j1, j2],
                actuators,
                hip,
                offset: tpos[1],
                thigh: link(cpos),
                calf: link(foot),
                foot_radius,
            });
        }
        let legs: [Leg; 4] = legs.try_into().unwrap();
        // The base's top, from its collision boxes.
        let top = (0..model.geoms.body.len())
            .filter(|&g| model.geoms.body[g] == base)
            .filter_map(|g| match model.geoms.shape[g] {
                crate::physics::model::GeomShape::Box { half } => {
                    Some(model.geoms.pos[g][2] + half[2])
                }
                _ => None,
            })
            .fold(0.05f64, f64::max);
        let front = legs[0].hip[0] + 0.1;
        let id = [1.0, 0.0, 0.0, 0.0];
        let lidar_site = model.add_site(
            "lidar",
            base,
            [0.0, 0.0, top + 0.06],
            id,
            SiteShape::Sphere,
            [0.03; 3],
        );
        let camera_site = model.add_site(
            "camera",
            base,
            [front, 0.0, 0.02],
            id,
            SiteShape::Box,
            [0.01; 3],
        );
        let imu_site = imu_site.unwrap_or_else(|| {
            model.add_site("imu", base, [0.0; 3], id, SiteShape::Sphere, [0.01; 3])
        });
        // Standing: feet 0.3 m below the hips if the legs reach (else 80% of their reach).
        let reach = legs[0].thigh.0 + legs[0].calf.0;
        let stand_height = 0.3f64.min(0.8 * reach);
        let base_height = stand_height + legs[0].foot_radius - legs[0].hip[2];
        Ok(Self {
            base,
            legs,
            lidar_site,
            camera_site,
            imu_site,
            stand_height,
            base_height,
        })
    }

    /// The Unitree Go2 (12 kg, MuJoCo Menagerie's collision shapes and contacts) standing at
    /// `xy` facing `yaw`. `world` adds the rest of the world to the model before it is
    /// returned (walls, furniture, people...).
    pub fn go2(
        xy: [f64; 2],
        yaw: f64,
        world: impl FnOnce(&mut Model),
    ) -> Result<(Model, Self), String> {
        let opts = crate::io::mjcf::MjcfOptions::default();
        let mut model = crate::io::mjcf::load_mjcf(GO2_XML, None, &opts)
            .map_err(|e| e.to_string())?
            .model;
        let base = model.body_id("base").ok_or("no base body")?;
        let imu = model.sites.name.iter().position(|n| n == "imu");
        let robot = Self::find(&mut model, base, imu)?;
        robot.stand(&mut model, xy, yaw);
        world(&mut model);
        Ok((model, robot))
    }

    /// Start the robot standing at `xy`, facing `yaw` (its `qpos0`).
    pub fn stand(&self, model: &mut Model, xy: [f64; 2], yaw: f64) {
        let j = model.bodies.jnt_adr[self.base];
        let qa = model.joints.qpos_adr[j];
        let q = quat_from_axis_angle([0.0, 0.0, 1.0], yaw);
        model.qpos0[qa..qa + 7].copy_from_slice(&[
            xy[0],
            xy[1],
            self.base_height + 0.01,
            q[0],
            q[1],
            q[2],
            q[3],
        ]);
        for leg in &self.legs {
            let p = [0.0, leg.offset, -self.stand_height];
            let q = leg.ik(p).expect("standing pose in reach");
            for k in 0..3 {
                model.qpos0[model.joints.qpos_adr[leg.joints[k]]] = q[k];
            }
        }
    }
}

/// An omnidirectional trot (see the module docs).
#[derive(Debug, Clone)]
pub struct TrotGait {
    robot: Quadruped,
    /// Body velocity command: forward and left (m/s), turning left (rad/s); and the
    /// limits it is clipped to, and how fast it may change (per second).
    pub command: [f64; 3],
    pub max: [f64; 3],
    pub max_accel: [f64; 3],
    /// Steps per second (a full cycle of both diagonal pairs), and foot lift (m).
    pub frequency: f64,
    pub lift: f64,
    /// Raibert's gain: swing feet land further ahead by this times the speed error (s);
    /// 0 by default, as `track` holds the speed.
    pub raibert: f64,
    /// Integral gain of command tracking (1/s; 0: open loop).
    pub track: f64,
    /// Motor gains (N·m/rad, N·m·s/rad).
    pub kp: f64,
    pub kd: f64,
    /// Where the base is commanded to go now (after limits).
    pub twist: [f64; 3],
    phase: f64,
    amount: f64,
    last: Option<f64>,
    last_q: [Option<[f64; 3]>; 4],
    mass: Option<f64>,
    trim: [f64; 3],
}

impl TrotGait {
    pub fn new(robot: &Quadruped) -> Self {
        Self {
            robot: robot.clone(),
            command: [0.0; 3],
            max: [0.6, 0.3, 1.2],
            max_accel: [1.0, 1.0, 2.5],
            frequency: 2.5,
            lift: 0.07,
            raibert: 0.0,
            track: 1.5,
            trim: [0.0; 3],
            kp: 100.0,
            kd: 2.0,
            twist: [0.0; 3],
            phase: 0.0,
            amount: 0.0,
            last: None,
            last_q: [None; 4],
            mass: None,
        }
    }

    /// Ask for a body velocity: forward and left (m/s), turning left (rad/s).
    pub fn set_command(&mut self, vx: f64, vy: f64, wz: f64) {
        self.command = [vx, vy, wz];
    }

    /// Where each foot should be now (hip frames), and which are on the ground.
    fn targets(&mut self, model: &Model, data: &Data, dt: f64) -> ([Vec3; 4], [bool; 4]) {
        // Limits and ramps.
        for k in 0..3 {
            let c = self.command[k].clamp(-self.max[k], self.max[k]);
            let step = self.max_accel[k] * dt;
            self.twist[k] += (c - self.twist[k]).clamp(-step, step);
        }
        let moving = self.command.iter().any(|c| c.abs() > 1e-3)
            || self.twist.iter().any(|c| c.abs() > 1e-3);
        let goal = if moving { 1.0 } else { 0.0 };
        self.amount += (goal - self.amount).clamp(-3.0 * dt, 3.0 * dt);
        if self.amount > 0.0 {
            self.phase = (self.phase + self.frequency * dt).fract();
        } else {
            self.phase = 0.0;
        }
        // The base's measured velocity in its own heading frame, for Raibert's term.
        let b = self.robot.base;
        let jv = model.joints.dof_adr[model.bodies.jnt_adr[b]];
        let q = data.xquat[b];
        let lin_world = [data.qvel[jv], data.qvel[jv + 1]];
        let yaw =
            (2.0 * (q[0] * q[3] + q[1] * q[2])).atan2(1.0 - 2.0 * (q[2] * q[2] + q[3] * q[3]));
        let (s, c) = yaw.sin_cos();
        let v_meas = [
            c * lin_world[0] + s * lin_world[1],
            -s * lin_world[0] + c * lin_world[1],
        ];
        let stance_time = 0.5 / self.frequency;
        // Track the command: an integral of the error (as a locomotion controller does
        // with its state estimate) makes up for feet that slip.
        let wz_meas = data.qvel[jv + 5] * {
            // The free joint's angular velocity is in the base frame; its z, turned up.
            let up = quat_rotate(q, [0.0, 0.0, 1.0]);
            up[2]
        };
        let meas = [v_meas[0], v_meas[1], wz_meas];
        for k in 0..3 {
            if self.amount >= 1.0 {
                self.trim[k] += self.track * (self.twist[k] - meas[k]) * dt;
                let lim = 0.5 * self.max[k];
                self.trim[k] = self.trim[k].clamp(-lim, lim);
            } else {
                self.trim[k] *= 1.0 - (3.0 * dt).min(1.0);
            }
        }
        let [vx, vy, wz] = [0, 1, 2].map(|k| self.twist[k] + self.trim[k]);
        let mut feet = [[0.0; 3]; 4];
        let mut down = [true; 4];
        for (i, leg) in self.robot.legs.iter().enumerate() {
            // Diagonal pairs half a cycle apart: FL+RR, then FR+RL.
            let ph = (self.phase + if i == 0 || i == 3 { 0.0 } else { 0.5 }).fract();
            let nominal = [0.0, leg.offset, -self.robot.stand_height];
            // The body twist at this foot (base frame).
            let r = add(leg.hip, nominal);
            let v_foot = [vx - wz * r[1], vy + wz * r[0]];
            let stride = [v_foot[0] * stance_time, v_foot[1] * stance_time];
            let a = self.amount;
            let (x, y, z) = if ph < 0.5 {
                // Stance: from half a stride ahead to half behind.
                let s = ph / 0.5;
                (0.5 - s, 0.5 - s, 0.0)
            } else {
                // Swing: back ahead along a smooth arc, landing with Raibert's correction.
                down[i] = false;
                let s = (ph - 0.5) / 0.5;
                let e = 0.5 - 0.5 * (PI * s).cos();
                (-0.5 + e, -0.5 + e, (PI * s).sin())
            };
            let corr = if ph >= 0.5 {
                let e = 0.5 - 0.5 * (PI * (ph - 0.5) / 0.5).cos();
                [
                    e * self.raibert * (v_meas[0] - vx),
                    e * self.raibert * (v_meas[1] - vy),
                ]
            } else {
                [0.0; 2]
            };
            feet[i] = [
                nominal[0] + a * (x * stride[0] + corr[0]),
                nominal[1] + a * (y * stride[1] + corr[1]),
                nominal[2] + a * self.lift * z,
            ];
        }
        (feet, down)
    }

    /// Set the motors (`data.ctrl`): call before every step.
    pub fn apply(&mut self, model: &Model, data: &mut Data) {
        let dt = match self.last {
            Some(t) if data.time > t => data.time - t,
            _ => model.timestep,
        };
        self.last = Some(data.time);
        let (feet, down) = self.targets(model, data, dt);
        let weight = 9.81 * self.mass(model);
        let n_down = down.iter().filter(|d| **d).count().max(1) as f64;
        for (i, (leg, foot)) in self.robot.legs.iter().zip(feet).enumerate() {
            let Some(q) = leg.ik(foot) else { continue };
            // Joint speeds the foot's path asks for (from the last target).
            let qd = match self.last_q[i] {
                Some(prev) => std::array::from_fn(|k| wrap(q[k] - prev[k]) / dt),
                None => [0.0; 3],
            };
            self.last_q[i] = Some(q);
            // A stance foot carries its share of the weight: τ = Jᵀ f, f pushing down.
            let ff = if down[i] {
                let f = [0.0, 0.0, -weight / n_down];
                let h = 1e-6;
                let p0 = leg.foot(q);
                std::array::from_fn(|k| {
                    let mut qk = q;
                    qk[k] += h;
                    let col = sub(leg.foot(qk), p0).map(|x| x / h);
                    col[0] * f[0] + col[1] * f[1] + col[2] * f[2]
                })
            } else {
                [0.0; 3]
            };
            for k in 0..3 {
                let j = leg.joints[k];
                let (qa, da) = (model.joints.qpos_adr[j], model.joints.dof_adr[j]);
                let a = leg.actuators[k];
                // PD on the path, plus what the joint's own damping will take, plus weight.
                let torque = self.kp * (q[k] - data.qpos[qa])
                    + self.kd * (qd[k] - data.qvel[da])
                    + model.dof_damping[da] * qd[k]
                    + ff[k];
                data.ctrl[a] = match model.actuators.kind[a] {
                    crate::ActuatorKind::Motor => {
                        torque / (model.actuators.gear[a] * model.actuators.gain[a][0])
                    }
                    _ => q[k],
                };
            }
        }
    }

    /// The robot's mass (its base and everything on it).
    fn mass(&mut self, model: &Model) -> f64 {
        *self.mass.get_or_insert_with(|| {
            (0..model.nbody())
                .filter(|&b| {
                    let mut c = Some(b);
                    while let Some(x) = c {
                        if x == self.robot.base {
                            return true;
                        }
                        c = model.bodies.parent[x];
                    }
                    false
                })
                .map(|b| model.bodies.mass[b])
                .sum()
        })
    }

    /// Which feet the gait has on the ground now (FL, FR, RL, RR).
    pub fn stance(&self) -> [bool; 4] {
        let mut out = [true; 4];
        if self.amount > 0.0 {
            for (i, o) in out.iter_mut().enumerate() {
                let ph = (self.phase + if i == 0 || i == 3 { 0.0 } else { 0.5 }).fract();
                *o = ph < 0.5;
            }
        }
        out
    }
}

/// Whether the robot is down: its base below `height`, or tilted past `tilt` rad.
pub fn fallen(data: &Data, robot: &Quadruped, height: f64, tilt: f64) -> bool {
    let p = data.xpos[robot.base];
    let q = data.xquat[robot.base];
    let up = quat_rotate(q, [0.0, 0.0, 1.0]);
    p[2] < height || up[2] < tilt.cos()
}

/// Legged odometry: base velocity from the stance feet's motion under the base (joint
/// encoders and leg kinematics), turned by the heading from the integrated gyro (roll and
/// pitch as a tilt filter would give them). Its pose starts at the robot's.
#[derive(Debug, Clone)]
pub struct LegOdometry {
    robot: Quadruped,
    /// Estimated pose (world frame).
    pub pos: Vec3,
    pub yaw: f64,
    /// What the odometry believes the legs' length is, over the truth: a calibration
    /// error that scales every step (1.0: exact).
    pub leg_scale: f64,
    last_feet: Option<[Vec3; 4]>,
    last_time: f64,
    ground: Option<f64>,
}

impl LegOdometry {
    /// Starting from the robot's pose in `data`.
    pub fn new(model: &Model, data: &Data, robot: &Quadruped) -> Self {
        let _ = model;
        let q = data.xquat[robot.base];
        Self {
            robot: robot.clone(),
            pos: data.xpos[robot.base],
            yaw: (2.0 * (q[0] * q[3] + q[1] * q[2])).atan2(1.0 - 2.0 * (q[2] * q[2] + q[3] * q[3])),
            leg_scale: 1.0,
            last_feet: None,
            last_time: data.time,
            ground: None,
        }
    }

    /// Update with the joint angles in `data`, the gyro's reading (rad/s, base frame:
    /// from an `ImuSensor`, so with its noise and bias), the base's tilt (`quat`, of which
    /// only roll and pitch are used, as an attitude filter knows them), and which feet are
    /// down (`TrotGait::stance`).
    pub fn update(
        &mut self,
        model: &Model,
        data: &Data,
        gyro: Vec3,
        tilt: Quat,
        stance: [bool; 4],
    ) {
        // The turn about the vertical: the gyro's rates turned into the world.
        let yaw_rate = quat_rotate(tilt, gyro)[2];
        let dt = data.time - self.last_time;
        self.last_time = data.time;
        // Feet in the base frame, from the encoders.
        let feet: [Vec3; 4] = std::array::from_fn(|i| {
            let leg = &self.robot.legs[i];
            let q = leg.joints.map(|j| data.qpos[model.joints.qpos_adr[j]]);
            add(leg.hip, leg.foot(q)).map(|x| x * self.leg_scale)
        });
        if let Some(prev) = self.last_feet
            && dt > 0.0
        {
            // A planted foot is still in the world: the base moves against it.
            let mut v = [0.0; 3];
            let mut n = 0.0;
            for i in 0..4 {
                if stance[i] {
                    let rel = sub(feet[i], prev[i]);
                    // ... and the body's turning swings the foot round the base.
                    let w = [-yaw_rate * feet[i][1], yaw_rate * feet[i][0], 0.0];
                    for k in 0..3 {
                        v[k] -= rel[k] / dt + w[k];
                    }
                    n += 1.0;
                }
            }
            if n > 0.0 {
                v = v.map(|x| x / n);
                // Base frame to the world: tilt from the attitude filter, heading ours.
                let tilt_yaw = (2.0 * (tilt[0] * tilt[3] + tilt[1] * tilt[2]))
                    .atan2(1.0 - 2.0 * (tilt[2] * tilt[2] + tilt[3] * tilt[3]));
                let level =
                    crate::math::quat_mul(quat_from_axis_angle([0.0, 0.0, 1.0], -tilt_yaw), tilt);
                let q =
                    crate::math::quat_mul(quat_from_axis_angle([0.0, 0.0, 1.0], self.yaw), level);
                let vw = quat_rotate(q, v);
                for k in 0..2 {
                    self.pos[k] += vw[k] * dt;
                }
                // Height: how far the planted feet are below the base (integrating the
                // vertical speed would wander off), above the ground it started on.
                let mut h = 0.0;
                for i in (0..4).filter(|&i| stance[i]) {
                    h += self.robot.legs[i].foot_radius - quat_rotate(level, feet[i])[2];
                }
                let h = h / n;
                let ground = *self.ground.get_or_insert(self.pos[2] - h);
                self.pos[2] = ground + h;
            }
            self.yaw = wrap(self.yaw + yaw_rate * dt);
        }
        self.last_feet = Some(feet);
    }

    /// The estimate as a pose.
    pub fn pose(&self) -> crate::nav::Pose {
        crate::nav::Pose {
            pos: self.pos,
            quat: quat_from_axis_angle([0.0, 0.0, 1.0], self.yaw),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::step;

    #[test]
    fn leg_kinematics_match_the_simulator_and_invert() {
        let (model, robot) = Quadruped::go2([0.0, 0.0], 0.0, |_| {}).unwrap();
        let mut d = Data::new(&model);
        // Fix the base in place and pose the legs; compare our forward kinematics with
        // the simulator's foot positions.
        for (k, q) in [[0.1, 0.7, -1.4], [-0.2, 1.0, -2.0], [0.0, 0.4, -1.0]]
            .into_iter()
            .enumerate()
        {
            for leg in &robot.legs {
                for i in 0..3 {
                    d.qpos[model.joints.qpos_adr[leg.joints[i]]] = q[i];
                }
            }
            crate::forward(&model, &mut d);
            for leg in &robot.legs {
                let calf = model.joints.body[leg.joints[2]];
                // The foot sphere's centre in the world, then in the base frame.
                let sp = (0..model.spheres.body.len())
                    .filter(|&s| model.spheres.body[s] == calf)
                    .min_by(|&a, &b| model.spheres.pos[a][2].total_cmp(&model.spheres.pos[b][2]))
                    .unwrap();
                let pw = add(
                    d.xpos[calf],
                    quat_rotate(d.xquat[calf], model.spheres.pos[sp]),
                );
                let qb = d.xquat[robot.base];
                let rel = quat_rotate([qb[0], -qb[1], -qb[2], -qb[3]], sub(pw, d.xpos[robot.base]));
                let ours = add(leg.hip, leg.foot(q));
                assert!(
                    (0..3).all(|i| (rel[i] - ours[i]).abs() < 1e-9),
                    "{k} {}: {rel:?} {ours:?}",
                    leg.name
                );
                let back = leg.ik(leg.foot(q)).unwrap();
                assert!(
                    (0..3).all(|i| (back[i] - q[i]).abs() < 1e-9),
                    "{back:?} {q:?}"
                );
            }
        }
    }

    /// Walk with a command for `secs` after standing up: (distance along x and y in the
    /// starting frame, yaw turned, lowest base height).
    fn walk(cmd: [f64; 3], secs: f64) -> (f64, f64, f64, f64) {
        let (model, robot) = Quadruped::go2([0.0, 0.0], 0.0, |_| {}).unwrap();
        let mut d = Data::new(&model);
        let mut gait = TrotGait::new(&robot);
        let n = |s: f64| (s / model.timestep).round() as usize;
        for _ in 0..n(1.0) {
            gait.apply(&model, &mut d);
            step(&model, &mut d);
        }
        let p0 = d.xpos[robot.base];
        gait.set_command(cmd[0], cmd[1], cmd[2]);
        let (mut yaw, mut prev, mut zmin) = (0.0, 0.0, 1.0f64);
        for _ in 0..n(secs) {
            gait.apply(&model, &mut d);
            step(&model, &mut d);
            let q = d.xquat[robot.base];
            let y =
                (2.0 * (q[0] * q[3] + q[1] * q[2])).atan2(1.0 - 2.0 * (q[2] * q[2] + q[3] * q[3]));
            yaw += wrap(y - prev);
            prev = y;
            zmin = zmin.min(d.xpos[robot.base][2]);
            assert!(!fallen(&d, &robot, 0.15, 0.8), "fell at {}", d.time);
        }
        let p = d.xpos[robot.base];
        (p[0] - p0[0], p[1] - p0[1], yaw, zmin)
    }

    #[test]
    fn it_walks_where_it_is_told() {
        // 5 s after a 0.4 s ramp: within 10% of what was asked, and on course.
        let (x, y, yaw, z) = walk([0.4, 0.0, 0.0], 5.0);
        assert!(
            (x - 1.92).abs() < 0.2 && y.abs() < 0.1 && yaw.abs() < 0.1 && z > 0.25,
            "{x} {y} {yaw} {z}"
        );
        let (x, y, _, _) = walk([0.0, 0.2, 0.0], 5.0);
        assert!((y - 0.96).abs() < 0.1 && x.abs() < 0.1, "{x} {y}");
        // Turning on the spot.
        let (x, y, yaw, _) = walk([0.0, 0.0, 0.8], 5.0);
        assert!(
            (yaw - 3.84).abs() < 0.4 && x.hypot(y) < 0.1,
            "{x} {y} {yaw}"
        );
        // Full speed ahead and an arc.
        let (x, _, _, _) = walk([0.6, 0.0, 0.0], 5.0);
        assert!(x > 2.4, "{x}");
        let (_, _, yaw, _) = walk([0.3, 0.0, 0.5], 4.0);
        assert!((yaw - 1.9).abs() < 0.3, "{yaw}");
    }

    #[test]
    fn it_stops_and_survives_changing_commands() {
        let (model, robot) = Quadruped::go2([0.0, 0.0], 0.0, |_| {}).unwrap();
        let mut d = Data::new(&model);
        let mut gait = TrotGait::new(&robot);
        let mut rng = crate::train::envs::Rng::new(4);
        for k in 0..15_000 {
            if k % 1000 == 0 {
                gait.set_command(
                    rng.range(-0.6, 0.6),
                    rng.range(-0.3, 0.3),
                    rng.range(-1.2, 1.2),
                );
            }
            gait.apply(&model, &mut d);
            step(&model, &mut d);
            assert!(!fallen(&d, &robot, 0.18, 0.6), "fell at {}", d.time);
        }
        // Stop: it settles and stands still.
        gait.set_command(0.0, 0.0, 0.0);
        for _ in 0..1000 {
            gait.apply(&model, &mut d);
            step(&model, &mut d);
        }
        let p = d.xpos[robot.base];
        for _ in 0..1000 {
            gait.apply(&model, &mut d);
            step(&model, &mut d);
        }
        let q = d.xpos[robot.base];
        assert!(
            (q[0] - p[0]).hypot(q[1] - p[1]) < 0.01 && q[2] > 0.28,
            "{p:?} {q:?}"
        );
    }

    #[test]
    fn leg_odometry_follows_the_robot_and_drifts_a_little() {
        use crate::nav::drive::{Imu, ImuSensor};
        let (model, robot) = Quadruped::go2([1.0, 2.0], 0.5, |_| {}).unwrap();
        let mut d = Data::new(&model);
        crate::forward(&model, &mut d);
        let mut gait = TrotGait::new(&robot);
        let mut imu = ImuSensor::new(Imu::mems(robot.imu_site), 1);
        imu.imu.rate = 500.0;
        let mut odom = LegOdometry::new(&model, &d, &robot);
        let mut path = 0.0;
        let mut last = d.xpos[robot.base];
        for k in 0..10_000 {
            // A square-ish loop: ahead, turn, ahead, sideways.
            let c = match (k / 2500) % 4 {
                0 => [0.4, 0.0, 0.0],
                1 => [0.2, 0.0, 0.6],
                2 => [0.4, 0.0, 0.0],
                _ => [0.0, 0.2, -0.3],
            };
            gait.set_command(c[0], c[1], c[2]);
            gait.apply(&model, &mut d);
            step(&model, &mut d);
            let r = imu.update(&model, &mut d).unwrap();
            odom.update(
                &model,
                &d,
                r.angular_velocity,
                d.xquat[robot.base],
                gait.stance(),
            );
            let p = d.xpos[robot.base];
            path += (p[0] - last[0]).hypot(p[1] - last[1]);
            last = p;
        }
        let truth = d.xpos[robot.base];
        let err = (odom.pos[0] - truth[0]).hypot(odom.pos[1] - truth[1]);
        eprintln!(
            "walked {path:.2} m; odometry off by {err:.3} m ({:.1}%)",
            100.0 * err / path
        );
        assert!(path > 5.0);
        // Legged odometry drifts by a few percent of the distance, as on real robots.
        assert!(err / path < 0.1 && err > 1e-3, "{err} {path}");
    }
}
