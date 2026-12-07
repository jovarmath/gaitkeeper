//! A differential-drive robot and what Gazebo gives one: the `DiffDrive` system (velocity
//! commands to wheel speeds, with limits), wheel odometry from the wheel joints (which
//! drifts as real odometry does: from slip, and from a wheel size you got slightly wrong),
//! an IMU with Gazebo's noise, and the ground-truth pose to score against.
//!
//! ```
//! use gaitkeeper::prelude::*;
//! use gaitkeeper::nav::drive::{DiffDrive, DiffDriveDesc, WheelOdometry, add_diff_drive};
//!
//! let mut model = Model::new(0.002);
//! model.ground = Some(Default::default());
//! let desc = DiffDriveDesc::default();
//! let robot = add_diff_drive(&mut model, "bot", [0.0, 0.0], 0.0, &desc);
//! let mut data = Data::new(&model);
//! let mut drive = DiffDrive::new(&robot, &desc);
//! let mut odom = WheelOdometry::new(&robot, desc.wheel_radius, desc.wheel_separation);
//! drive.set_command(0.5, 0.0); // 0.5 m/s ahead: ROS's cmd_vel
//! for _ in 0..1000 {
//!     drive.apply(&model, &mut data);
//!     step(&model, &mut data);
//!     odom.update(&model, &data);
//! }
//! let truth = gaitkeeper::nav::ground_truth(&model, &mut data, robot.base);
//! assert!(truth.pos[0] > 0.8 && (odom.pose.x - truth.pos[0]).abs() < 0.05);
//! ```

use crate::math::{Quat, Vec3, quat_from_axis_angle};
use crate::nav::noise::{Noise, NoiseChannel};
use crate::physics::data::Data;
use crate::physics::model::{GeomShape, JointKind, Model, Solver, UsedBy};
use crate::physics::sensor::{Frame, SiteShape, frame_pose};
use crate::{BodyDesc, WORLD};

/// A planar pose: position and heading (rad, counter-clockwise from +x).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Pose2 {
    pub x: f64,
    pub y: f64,
    pub yaw: f64,
}

/// Sizes and limits of a differential-drive robot: a box base on two driven wheels, with a
/// frictionless caster ball front and back.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DiffDriveDesc {
    pub wheel_radius: f64,
    /// Between the wheels' centres (m).
    pub wheel_separation: f64,
    pub wheel_width: f64,
    pub wheel_mass: f64,
    /// Half sizes of the base box, which sits on the axle.
    pub base_half: [f64; 3],
    pub base_mass: f64,
    /// Most torque each wheel motor gives (N·m), and its velocity gain (N·m per rad/s).
    pub max_wheel_torque: f64,
    pub wheel_kv: f64,
    /// The motor's rotor inertia seen at the wheel through its gearbox (kg·m², joint
    /// armature). Real geared motors have plenty; it also keeps the velocity servo stable:
    /// keep `wheel_kv · timestep / wheel_armature` well under 1.
    pub wheel_armature: f64,
    /// Tyre friction.
    pub friction: f64,
    /// The lidar's height above the top of the base (m).
    pub lidar_height: f64,
    /// Most speed (m/s, rad/s) and acceleration (m/s², rad/s²) of the controller, as
    /// Gazebo DiffDrive's `max_linear_velocity` and so on.
    pub max_linear: [f64; 2],
    pub max_angular: [f64; 2],
}

impl Default for DiffDriveDesc {
    /// About a TurtleBot 3: 3.3 cm wheels 16 cm apart, a 1 kg base.
    fn default() -> Self {
        Self {
            wheel_radius: 0.033,
            wheel_separation: 0.16,
            wheel_width: 0.018,
            wheel_mass: 0.03,
            base_half: [0.09, 0.07, 0.04],
            base_mass: 1.0,
            max_wheel_torque: 1.0,
            wheel_kv: 0.2,
            wheel_armature: 2e-3,
            friction: 1.0,
            lidar_height: 0.03,
            max_linear: [0.5, 1.0],
            max_angular: [2.5, 5.0],
        }
    }
}

/// What `add_diff_drive` made.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DiffDriveRobot {
    /// The base, which carries the free joint.
    pub base: usize,
    /// The free joint, and the left and right wheel joints.
    pub root_joint: usize,
    pub wheel_joints: [usize; 2],
    /// The wheel velocity actuators (`data.ctrl` index): target wheel speed (rad/s).
    pub actuators: [usize; 2],
    /// A site on top for a lidar, and one at the base's centre for an IMU (x forward,
    /// z up).
    pub lidar_site: usize,
    pub imu_site: usize,
}

/// Add a differential-drive robot standing at `xy`, facing `yaw`. Wheels need the
/// constraint solver: the model is switched to it if it uses the penalty solver.
pub fn add_diff_drive(
    model: &mut Model,
    name: &str,
    xy: [f64; 2],
    yaw: f64,
    desc: &DiffDriveDesc,
) -> DiffDriveRobot {
    if matches!(model.solver, Solver::Penalty) {
        model.solver = Solver::Constraint(Default::default());
    }
    let d = desc;
    let [hx, hy, hz] = d.base_half;
    let box_inertia = |m: f64, a: f64, b: f64| m * (a * a + b * b) / 3.0;
    let base = model.add_body(
        name,
        WORLD,
        BodyDesc {
            mass: d.base_mass,
            ipos: [-0.25 * hx, 0.0, hz],
            inertia: [
                box_inertia(d.base_mass, hy, hz),
                box_inertia(d.base_mass, hx, hz),
                box_inertia(d.base_mass, hx, hy),
            ],
            ..Default::default()
        },
    );
    let root_joint = model.add_joint(base, JointKind::Free, [0.0, 0.0, 1.0]);
    let ground = model.ground.map_or(0.0, |g| g.height);
    let q = quat_from_axis_angle([0.0, 0.0, 1.0], yaw);
    let adr = model.joints.qpos_adr[root_joint];
    // Resting on its wheels.
    model.qpos0[adr..adr + 7].copy_from_slice(&[
        xy[0],
        xy[1],
        ground + d.wheel_radius,
        q[0],
        q[1],
        q[2],
        q[3],
    ]);
    let body_geom = model.add_geom(
        base,
        [0.0, 0.0, hz],
        [1.0, 0.0, 0.0, 0.0],
        GeomShape::Box { half: d.base_half },
        UsedBy::Constraint,
    );
    model.geoms.rgba[body_geom] = [0.2, 0.3, 0.5, 1.0];
    // Casters: frictionless balls. The rear one is on the ground, and the centre of mass
    // between it and the axle, so the robot stands still on three points (a centre of mass
    // above the axle would rock on the motors' reaction torque). The front one is 2 mm up,
    // catching the nose when braking. Their priority makes their frictionless contact win
    // over the floor's friction (MuJoCo otherwise takes the larger of the two).
    let rc = 0.5 * d.wheel_radius;
    for (x, lift) in [(-(hx - rc), 0.0), (hx - rc, 2e-3)] {
        let g = model.add_geom(
            base,
            [x, 0.0, rc - d.wheel_radius + lift],
            [1.0, 0.0, 0.0, 0.0],
            GeomShape::Sphere { radius: rc },
            UsedBy::Constraint,
        );
        let s = &mut model.geoms.surface[g];
        s.condim = 1;
        s.priority = 1;
    }
    // Wheels: cylinders turned so their axis is y.
    let to_y = quat_from_axis_angle([1.0, 0.0, 0.0], -std::f64::consts::FRAC_PI_2);
    let (r, w, m) = (d.wheel_radius, 0.5 * d.wheel_width, d.wheel_mass);
    let mut wheel_joints = [0; 2];
    let mut actuators = [0; 2];
    for (k, (side, y)) in [
        ("left", 0.5 * d.wheel_separation),
        ("right", -0.5 * d.wheel_separation),
    ]
    .into_iter()
    .enumerate()
    {
        let wheel = model.add_body(
            &format!("{name}_{side}_wheel"),
            base,
            BodyDesc {
                pos: [0.0, y, 0.0],
                mass: m,
                // A disc about its axle (y), and across it.
                inertia: [
                    m * (3.0 * r * r + 4.0 * w * w) / 12.0,
                    0.5 * m * r * r,
                    m * (3.0 * r * r + 4.0 * w * w) / 12.0,
                ],
                ..Default::default()
            },
        );
        let j = model.add_joint(wheel, JointKind::Hinge, [0.0, 1.0, 0.0]);
        model.set_joint_name(j, &format!("{name}_{side}_wheel"));
        model.set_joint_armature(j, d.wheel_armature);
        let g = model.add_geom(
            wheel,
            [0.0; 3],
            to_y,
            GeomShape::Cylinder {
                radius: r,
                half_length: w,
            },
            UsedBy::Constraint,
        );
        model.geoms.surface[g].friction[0] = d.friction;
        model.geoms.rgba[g] = [0.1, 0.1, 0.1, 1.0];
        wheel_joints[k] = j;
        actuators[k] = model.add_velocity_actuator(j, d.wheel_kv, d.max_wheel_torque);
    }
    let identity = [1.0, 0.0, 0.0, 0.0];
    let lidar_site = model.add_site(
        &format!("{name}_lidar"),
        base,
        [0.0, 0.0, 2.0 * hz + d.lidar_height],
        identity,
        SiteShape::Cylinder,
        [0.03, 0.5 * d.lidar_height, 0.0],
    );
    let imu_site = model.add_site(
        &format!("{name}_imu"),
        base,
        [0.0, 0.0, hz],
        identity,
        SiteShape::Box,
        [0.01; 3],
    );
    DiffDriveRobot {
        base,
        root_joint,
        wheel_joints,
        actuators,
        lidar_site,
        imu_site,
    }
}

/// Gazebo's `DiffDrive` system: a velocity command `(v, ω)` (ROS's `cmd_vel`) turned into
/// wheel speeds, its changes limited to the robot's speeds and accelerations.
#[derive(Debug, Clone, PartialEq)]
pub struct DiffDrive {
    pub actuators: [usize; 2],
    pub wheel_radius: f64,
    pub wheel_separation: f64,
    pub max_linear: [f64; 2],
    pub max_angular: [f64; 2],
    /// The command, and the velocities after the limits (what the wheels are told).
    pub command: (f64, f64),
    pub current: (f64, f64),
}

impl DiffDrive {
    pub fn new(robot: &DiffDriveRobot, desc: &DiffDriveDesc) -> Self {
        Self {
            actuators: robot.actuators,
            wheel_radius: desc.wheel_radius,
            wheel_separation: desc.wheel_separation,
            max_linear: desc.max_linear,
            max_angular: desc.max_angular,
            command: (0.0, 0.0),
            current: (0.0, 0.0),
        }
    }

    /// Forward speed (m/s) and turn rate (rad/s, counter-clockwise).
    pub fn set_command(&mut self, linear: f64, angular: f64) {
        self.command = (linear, angular);
    }

    /// Before every step: move the limited velocities towards the command by one time
    /// step, and set the wheel speeds.
    pub fn apply(&mut self, model: &Model, data: &mut Data) {
        let dt = model.timestep;
        let limit = |cur: f64, cmd: f64, [vmax, amax]: [f64; 2]| {
            let target = cmd.clamp(-vmax, vmax);
            cur + (target - cur).clamp(-amax * dt, amax * dt)
        };
        let v = limit(self.current.0, self.command.0, self.max_linear);
        let w = limit(self.current.1, self.command.1, self.max_angular);
        self.current = (v, w);
        let half = 0.5 * self.wheel_separation;
        data.ctrl[self.actuators[0]] = (v - w * half) / self.wheel_radius;
        data.ctrl[self.actuators[1]] = (v + w * half) / self.wheel_radius;
    }
}

/// Odometry from the wheel joints, as Gazebo's `DiffDrive` and ROS's
/// `diff_drive_controller` compute it: the pose integrated from how far each wheel
/// turned, with the wheel radius and separation you believe (give slightly wrong ones to
/// see calibration drift) and an optional encoder resolution.
#[derive(Debug, Clone, PartialEq)]
pub struct WheelOdometry {
    pub wheel_joints: [usize; 2],
    pub wheel_radius: f64,
    pub wheel_separation: f64,
    /// Encoder counts per wheel turn (0: exact angles).
    pub ticks_per_turn: u32,
    /// The estimate, starting at the origin, and its last speed (m/s, rad/s).
    pub pose: Pose2,
    pub twist: (f64, f64),
    last: Option<([f64; 2], f64)>,
}

impl WheelOdometry {
    pub fn new(robot: &DiffDriveRobot, wheel_radius: f64, wheel_separation: f64) -> Self {
        Self {
            wheel_joints: robot.wheel_joints,
            wheel_radius,
            wheel_separation,
            ticks_per_turn: 0,
            pose: Pose2::default(),
            twist: (0.0, 0.0),
            last: None,
        }
    }

    /// The wheel angles as the encoders report them.
    fn angles(&self, model: &Model, data: &Data) -> [f64; 2] {
        self.wheel_joints.map(|j| {
            let a = data.qpos[model.joints.qpos_adr[j]];
            if self.ticks_per_turn > 0 {
                let tick = std::f64::consts::TAU / self.ticks_per_turn as f64;
                (a / tick).floor() * tick
            } else {
                a
            }
        })
    }

    /// After every step (or at the odometry rate): integrate since the last call.
    pub fn update(&mut self, model: &Model, data: &Data) -> Pose2 {
        let now = self.angles(model, data);
        let Some((before, t0)) = self.last.replace((now, data.time)) else {
            return self.pose;
        };
        let dl = (now[0] - before[0]) * self.wheel_radius;
        let dr = (now[1] - before[1]) * self.wheel_radius;
        let (ds, dth) = (0.5 * (dl + dr), (dr - dl) / self.wheel_separation);
        // Second-order Runge–Kutta: advance along the mid-step heading.
        let mid = self.pose.yaw + 0.5 * dth;
        self.pose.x += ds * mid.cos();
        self.pose.y += ds * mid.sin();
        self.pose.yaw = wrap(self.pose.yaw + dth);
        let dt = data.time - t0;
        if dt > 0.0 {
            self.twist = (ds / dt, dth / dt);
        }
        self.pose
    }
}

/// An angle into (−π, π].
pub fn wrap(a: f64) -> f64 {
    let t = std::f64::consts::TAU;
    let x = (a + std::f64::consts::PI).rem_euclid(t) - std::f64::consts::PI;
    if x == -std::f64::consts::PI { -x } else { x }
}

/// An IMU at a site, as Gazebo's `imu` sensor: angular velocity and linear acceleration
/// in the site's frame, each axis with its own noise, and the true orientation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Imu {
    pub site: usize,
    pub gyro: Noise,
    pub accel: Noise,
    /// Readings per second.
    pub rate: f64,
}

impl Imu {
    /// A MEMS IMU with the noise of Gazebo's example IMUs, 100 readings a second: gyro
    /// 0.2 mrad/s noise and a 7.5 µrad/s bias; accelerometer 0.017 m/s² noise and a 0.1 m/s²
    /// bias.
    pub fn mems(site: usize) -> Self {
        Self {
            site,
            gyro: Noise {
                stddev: 2e-4,
                bias_mean: 7.5e-6,
                bias_stddev: 8e-7,
                ..Noise::NONE
            },
            accel: Noise {
                stddev: 1.7e-2,
                bias_mean: 0.1,
                bias_stddev: 1e-3,
                ..Noise::NONE
            },
            rate: 100.0,
        }
    }
}

/// One IMU reading.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ImuReading {
    pub time: f64,
    /// The site's true orientation in the world (w, x, y, z).
    pub orientation: Quat,
    /// rad/s and m/s², in the site's frame; at rest the accelerometer reads +g upwards.
    pub angular_velocity: Vec3,
    pub linear_acceleration: Vec3,
}

/// A working IMU.
#[derive(Debug, Clone)]
pub struct ImuSensor {
    pub imu: Imu,
    gyro: [NoiseChannel; 3],
    accel: [NoiseChannel; 3],
    next: Option<f64>,
}

impl ImuSensor {
    /// The same `seed` gives the same noise.
    pub fn new(imu: Imu, seed: u64) -> Self {
        let ch = |n: Noise, k: u64| NoiseChannel::new(n, seed.wrapping_mul(6).wrapping_add(k));
        Self {
            imu,
            gyro: [0, 1, 2].map(|k| ch(imu.gyro, k)),
            accel: [3, 4, 5].map(|k| ch(imu.accel, k)),
            next: None,
        }
    }

    /// A reading now. Velocities are those at `data.time`; the acceleration is the one of
    /// the last step.
    pub fn read_now(&mut self, model: &Model, data: &mut Data) -> ImuReading {
        use crate::physics::support::{object_acceleration, object_velocity};
        crate::nav::lidar::sync(model, data);
        let f = Frame::Site(self.imu.site);
        let v = object_velocity(model, data, f, true);
        let a = object_acceleration(model, data, f, true);
        let dt = 1.0 / self.imu.rate;
        ImuReading {
            time: data.time,
            orientation: frame_pose(model, data, f).2,
            angular_velocity: [0, 1, 2].map(|k| self.gyro[k].apply(v[k], dt)),
            linear_acceleration: [0, 1, 2].map(|k| self.accel[k].apply(a[3 + k], dt)),
        }
    }

    /// Call after every step: a reading `rate` times a second.
    pub fn update(&mut self, model: &Model, data: &mut Data) -> Option<ImuReading> {
        let next = *self.next.get_or_insert(data.time);
        if data.time + 1e-9 < next {
            return None;
        }
        self.next = Some(next + 1.0 / self.imu.rate);
        Some(self.read_now(model, data))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nav::ground_truth;
    use crate::step;

    fn world() -> (Model, DiffDriveRobot, DiffDriveDesc) {
        let mut m = Model::new(0.002);
        m.ground = Some(Default::default());
        let desc = DiffDriveDesc::default();
        let r = add_diff_drive(&mut m, "bot", [0.0, 0.0], 0.0, &desc);
        (m, r, desc)
    }

    fn run(m: &Model, d: &mut Data, drive: &mut DiffDrive, odom: &mut WheelOdometry, s: f64) {
        for _ in 0..(s / m.timestep).round() as usize {
            drive.apply(m, d);
            step(m, d);
            odom.update(m, d);
        }
    }

    #[test]
    fn it_rests_on_its_wheels_and_casters() {
        let (m, r, _) = world();
        let mut d = Data::new(&m);
        for _ in 0..500 {
            step(&m, &mut d);
        }
        let p = ground_truth(&m, &mut d, r.base);
        assert!((p.pos[2] - 0.033).abs() < 2e-3, "{:?}", p.pos);
        assert!(p.pos[0].abs() < 1e-3 && p.pos[1].abs() < 1e-3);
    }

    #[test]
    fn it_drives_straight_and_turns_and_odometry_follows() {
        let (m, r, desc) = world();
        let mut d = Data::new(&m);
        let mut drive = DiffDrive::new(&r, &desc);
        let mut odom = WheelOdometry::new(&r, desc.wheel_radius, desc.wheel_separation);
        drive.set_command(0.3, 0.0);
        run(&m, &mut d, &mut drive, &mut odom, 3.0);
        let p = ground_truth(&m, &mut d, r.base);
        assert!(p.pos[0] > 0.8 && p.pos[0] < 0.92, "{:?}", p.pos);
        assert!(p.pos[1].abs() < 0.01);
        assert!((odom.pose.x - p.pos[0]).abs() < 0.02 && odom.pose.y.abs() < 0.01);
        assert!((odom.twist.0 - 0.3).abs() < 0.01, "{:?}", odom.twist);

        // A quarter turn on the spot.
        drive.set_command(0.0, 1.0);
        // The ramp up and the ramp down cancel: π/2 s at 1 rad/s.
        run(
            &m,
            &mut d,
            &mut drive,
            &mut odom,
            std::f64::consts::FRAC_PI_2,
        );
        drive.set_command(0.0, 0.0);
        run(&m, &mut d, &mut drive, &mut odom, 0.5);
        let p = ground_truth(&m, &mut d, r.base);
        let yaw = p.yaw();
        assert!((yaw - std::f64::consts::FRAC_PI_2).abs() < 0.15, "{yaw}");
        assert!(
            (odom.pose.yaw - yaw).abs() < 0.05,
            "{} {yaw}",
            odom.pose.yaw
        );
    }

    #[test]
    fn limits_shape_the_command_and_a_wrong_wheel_size_drifts() {
        let (m, r, desc) = world();
        let mut d = Data::new(&m);
        let mut drive = DiffDrive::new(&r, &desc);
        // Believes the wheels are 2% bigger than they are.
        let mut odom = WheelOdometry::new(&r, desc.wheel_radius * 1.02, desc.wheel_separation);
        drive.set_command(5.0, 0.0);
        drive.apply(&m, &mut d);
        assert!((drive.current.0 - desc.max_linear[1] * m.timestep).abs() < 1e-12);
        run(&m, &mut d, &mut drive, &mut odom, 2.0);
        assert_eq!(drive.current.0, desc.max_linear[0]);
        let p = ground_truth(&m, &mut d, r.base);
        let ratio = odom.pose.x / p.pos[0];
        assert!((ratio - 1.02).abs() < 0.01, "{ratio}");
    }

    #[test]
    fn encoders_quantize() {
        let (m, r, desc) = world();
        let mut d = Data::new(&m);
        let mut drive = DiffDrive::new(&r, &desc);
        let mut odom = WheelOdometry::new(&r, desc.wheel_radius, desc.wheel_separation);
        odom.ticks_per_turn = 64;
        drive.set_command(0.2, 0.0);
        run(&m, &mut d, &mut drive, &mut odom, 1.0);
        let tick = std::f64::consts::TAU / 64.0 * desc.wheel_radius;
        let n = odom.pose.x / tick;
        assert!((n - n.round()).abs() < 1e-9 && n > 10.0, "{n}");
    }

    #[test]
    fn the_imu_feels_gravity_at_rest_and_the_turn_rate() {
        let (m, r, desc) = world();
        let mut d = Data::new(&m);
        let mut imu = ImuSensor::new(Imu::mems(r.imu_site), 1);
        for _ in 0..500 {
            step(&m, &mut d);
        }
        let g = imu.read_now(&m, &mut d);
        let n = crate::math::dot(m.gravity, m.gravity).sqrt();
        assert!((g.linear_acceleration[2] - n).abs() < 0.3, "{g:?}");
        assert!(g.angular_velocity.iter().all(|w| w.abs() < 0.01));
        let mut drive = DiffDrive::new(&r, &desc);
        let mut odom = WheelOdometry::new(&r, desc.wheel_radius, desc.wheel_separation);
        drive.set_command(0.0, 1.0);
        run(&m, &mut d, &mut drive, &mut odom, 1.0);
        let g = imu.read_now(&m, &mut d);
        assert!((g.angular_velocity[2] - 1.0).abs() < 0.05, "{g:?}");
        // Readings at its rate.
        let mut count = 0;
        for _ in 0..500 {
            step(&m, &mut d);
            count += imu.update(&m, &mut d).is_some() as usize;
        }
        assert_eq!(count, 100);
    }

    #[test]
    fn wrap_angles() {
        use std::f64::consts::PI;
        assert!((wrap(3.0 * PI) - PI).abs() < 1e-12);
        assert!((wrap(-0.5) + 0.5).abs() < 1e-12);
        assert!((wrap(2.0 * PI + 0.1) - 0.1).abs() < 1e-12);
    }
}
