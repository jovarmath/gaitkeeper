//! Sensors: what a real robot can measure, computed the way MuJoCo does.
//!
//! A **site** is a named point (with its own orientation and a small volume) fixed on a body:
//! where an IMU is mounted, a foot's touch pad, a camera. A **sensor** reads something about
//! a joint, an actuator, a site or a body, and writes its numbers into `Data::sensordata`
//! at `model.sensors.adr[i]`, every time `forward` (and so `step`) runs.
//!
//! ```
//! use gaitkeeper::sensor::{Frame, SensorKind, SiteShape};
//! use gaitkeeper::{BodyDesc, Data, JointKind, Model, WORLD, forward};
//!
//! let mut model = Model::new(1e-3);
//! let torso = model.add_body("torso", WORLD, BodyDesc { mass: 1.0, inertia: [0.1; 3], ..Default::default() });
//! model.add_joint(torso, JointKind::Free, [0.0, 0.0, 1.0]);
//! let imu = model.add_site("imu", torso, [0.0, 0.0, 0.05], [1.0, 0.0, 0.0, 0.0], SiteShape::Sphere, [0.01; 3]);
//! model.add_sensor("accel", SensorKind::Accelerometer(imu));
//! model.add_sensor("height", SensorKind::FramePos(Frame::Site(imu)));
//!
//! let mut data = Data::new(&model);
//! forward(&model, &mut data);
//! // Falling freely, an accelerometer feels nothing (like a real one).
//! assert!(data.sensor(&model, "accel").unwrap().iter().all(|a| a.abs() < 1e-9));
//! ```
//!
//! Readings are exact: add noise, delay or bias yourself when training a policy for a real
//! robot. Sensors run on the CPU (`forward`/`step`, `CpuBatch`), not in the GPU backend.

use crate::data::Data;
use crate::math::*;
use crate::model::{JointKind, Model};

/// The volume of a site (for touch sensors, and for drawing). `size` holds half-sizes as in
/// MuJoCo: radius for a sphere; radius and half-length for capsules and cylinders (along z);
/// three half-sizes for boxes and ellipsoids.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SiteShape {
    Sphere,
    Capsule,
    Cylinder,
    Box,
    Ellipsoid,
}

/// Named frames fixed on bodies (see the module docs).
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Sites {
    pub name: Vec<String>,
    pub body: Vec<usize>,
    /// Position and orientation in the body's frame.
    pub pos: Vec<Vec3>,
    pub quat: Vec<Quat>,
    pub shape: Vec<SiteShape>,
    pub size: Vec<Vec3>,
}

/// A frame that frame sensors measure.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Frame {
    Site(usize),
    /// A body's own frame (MuJoCo's `xbody`).
    Body(usize),
    /// A body's centre of mass and principal axes of inertia (MuJoCo's `body`).
    Inertial(usize),
}

/// What a sensor measures. Vectors are in the world frame unless the name says otherwise
/// (gyro, velocimeter and accelerometer read in their site's frame, like the real thing).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SensorKind {
    /// Position of a hinge or slide joint (rad or m). 1 number.
    JointPos(usize),
    /// Velocity of a hinge or slide joint. 1 number.
    JointVel(usize),
    /// Orientation of a ball joint, as a quaternion `[w x y z]`. 4 numbers.
    BallQuat(usize),
    /// Angular velocity of a ball joint, in the child's frame. 3 numbers.
    BallAngVel(usize),
    /// An actuator's force in its own units (the joint torque divided by its `gear`). 1 number.
    ActuatorForce(usize),
    /// The total actuator torque/force on a hinge or slide joint. 1 number.
    JointActuatorForce(usize),
    /// Position of a frame. 3 numbers.
    FramePos(Frame),
    /// Orientation of a frame, `[w x y z]`. 4 numbers.
    FrameQuat(Frame),
    /// A frame's x, y or z axis in world coordinates. 3 numbers each.
    FrameXAxis(Frame),
    FrameYAxis(Frame),
    FrameZAxis(Frame),
    /// Linear velocity of a frame's origin. 3 numbers.
    FrameLinVel(Frame),
    /// Angular velocity of a frame. 3 numbers.
    FrameAngVel(Frame),
    /// Linear acceleration of a frame's origin, *plus gravity's reaction* (what an
    /// accelerometer feels: +9.81 up when standing still). 3 numbers.
    FrameLinAcc(Frame),
    /// Angular acceleration of a frame. 3 numbers.
    FrameAngAcc(Frame),
    /// An IMU's rate gyro: angular velocity in the site's frame (rad/s). 3 numbers.
    Gyro(usize),
    /// Linear velocity in the site's frame. 3 numbers.
    Velocimeter(usize),
    /// An IMU's accelerometer: `FrameLinAcc` in the site's frame (m/s²). 3 numbers.
    Accelerometer(usize),
    /// Total normal contact force through the site's volume on its body (N, ≥ 0). Make the
    /// site enclose where the body touches things, e.g. a sphere around a foot. 1 number.
    Touch(usize),
    /// Centre of mass of a body and everything attached below it. 3 numbers.
    SubtreeCom(usize),
    /// Simulation time. 1 number.
    Clock,
}

impl SensorKind {
    /// How many numbers the sensor writes.
    pub fn dim(&self) -> usize {
        use SensorKind::*;
        match self {
            JointPos(_)
            | JointVel(_)
            | ActuatorForce(_)
            | JointActuatorForce(_)
            | Touch(_)
            | Clock => 1,
            BallQuat(_) | FrameQuat(_) => 4,
            _ => 3,
        }
    }

    /// Unit vectors and quaternions are not clipped by `cutoff`.
    fn is_direction(&self) -> bool {
        use SensorKind::*;
        matches!(
            self,
            BallQuat(_) | FrameQuat(_) | FrameXAxis(_) | FrameYAxis(_) | FrameZAxis(_)
        )
    }
}

/// The sensors of a model, in the order of `Data::sensordata`.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Sensors {
    pub name: Vec<String>,
    pub kind: Vec<SensorKind>,
    /// Where each sensor's numbers start in `sensordata`.
    pub adr: Vec<usize>,
    /// If > 0, readings are clipped to `±cutoff` (touch: to `cutoff`), like a sensor's range.
    pub cutoff: Vec<f64>,
}

impl Sensors {
    /// Length of `Data::sensordata`.
    pub fn ndata(&self) -> usize {
        self.kind
            .last()
            .map_or(0, |k| self.adr[self.adr.len() - 1] + k.dim())
    }
}

impl Model {
    /// Add a site called `name` on `body` (pose in the body's frame). Returns its index.
    pub fn add_site(
        &mut self,
        name: &str,
        body: usize,
        pos: Vec3,
        quat: Quat,
        shape: SiteShape,
        size: Vec3,
    ) -> usize {
        assert!(body < self.nbody(), "body {body} does not exist");
        let s = &mut self.sites;
        s.name.push(name.to_string());
        s.body.push(body);
        s.pos.push(pos);
        s.quat.push(quat_normalize(quat));
        s.shape.push(shape);
        s.size.push(size);
        s.name.len() - 1
    }

    pub fn site_id(&self, name: &str) -> Option<usize> {
        self.sites.name.iter().position(|n| n == name)
    }

    /// Add a sensor; its readings go to `data.sensor(model, name)`. Returns its index.
    pub fn add_sensor(&mut self, name: &str, kind: SensorKind) -> usize {
        use SensorKind::*;
        let hinge_or_slide =
            |j: usize| matches!(self.joints.kind[j], JointKind::Hinge | JointKind::Slide);
        match kind {
            JointPos(j) | JointVel(j) | JointActuatorForce(j) => assert!(
                hinge_or_slide(j),
                "sensor '{name}': needs a hinge or slide joint"
            ),
            BallQuat(j) | BallAngVel(j) => assert!(
                self.joints.kind[j] == JointKind::Ball,
                "sensor '{name}': needs a ball joint"
            ),
            ActuatorForce(a) => assert!(a < self.nu(), "sensor '{name}': no actuator {a}"),
            Gyro(s) | Velocimeter(s) | Accelerometer(s) | Touch(s) => {
                assert!(s < self.sites.name.len(), "sensor '{name}': no site {s}")
            }
            SubtreeCom(b) => assert!(b < self.nbody(), "sensor '{name}': no body {b}"),
            _ => {}
        }
        let adr = self.sensors.ndata();
        let s = &mut self.sensors;
        s.name.push(name.to_string());
        s.kind.push(kind);
        s.adr.push(adr);
        s.cutoff.push(0.0);
        s.name.len() - 1
    }

    pub fn sensor_id(&self, name: &str) -> Option<usize> {
        self.sensors.name.iter().position(|n| n == name)
    }
}

impl Data {
    /// The readings of the sensor called `name` (after `forward` or `step`).
    pub fn sensor(&self, model: &Model, name: &str) -> Option<&[f64]> {
        let i = model.sensor_id(name)?;
        let adr = model.sensors.adr[i];
        Some(&self.sensordata[adr..adr + model.sensors.kind[i].dim()])
    }
}

/// World position and orientation of a frame (needs `fwd_position`).
pub fn frame_pose(model: &Model, data: &Data, f: Frame) -> (usize, Vec3, Quat) {
    match f {
        Frame::Body(b) => (b, data.xpos[b], data.xquat[b]),
        Frame::Inertial(b) => (
            b,
            data.xipos[b],
            quat_mul(data.xquat[b], model.bodies.iquat[b]),
        ),
        Frame::Site(s) => {
            let b = model.sites.body[s];
            let (p, q) = (data.xpos[b], data.xquat[b]);
            (
                b,
                add(p, quat_rotate(q, model.sites.pos[s])),
                quat_mul(q, model.sites.quat[s]),
            )
        }
    }
}

fn ang(s: &Spatial) -> Vec3 {
    [s[0], s[1], s[2]]
}

fn lin(s: &Spatial) -> Vec3 {
    [s[3], s[4], s[5]]
}

fn quat_conj(q: Quat) -> Quat {
    [q[0], -q[1], -q[2], -q[3]]
}

/// Fill `data.sensordata`. Called at the end of `forward`, so everything (`qacc` included)
/// is up to date.
pub fn compute_sensors(model: &Model, data: &mut Data) {
    let s = &model.sensors;
    if s.kind.is_empty() {
        return;
    }
    use SensorKind::*;
    // Body accelerations with the actual `qacc` (cacc from the bias pass assumed qacc = 0),
    // only if a sensor needs them. Spatial, at the world origin, gravity included.
    let needs_acc = s
        .kind
        .iter()
        .any(|k| matches!(k, FrameLinAcc(_) | FrameAngAcc(_) | Accelerometer(_)));
    let mut acc = Vec::new();
    if needs_acc {
        acc = vec![[0.0; 6]; model.nbody()];
        let g = model.gravity;
        acc[0] = [0.0, 0.0, 0.0, -g[0], -g[1], -g[2]];
        for body in 1..model.nbody() {
            let mut a = acc[model.bodies.parent[body].unwrap()];
            for d in model.body_dofs(body) {
                sp_add_scaled(&mut a, &data.cdof_dot[d], data.qvel[d]);
                sp_add_scaled(&mut a, &data.cdof[d], data.qacc[d]);
            }
            acc[body] = a;
        }
    }
    // Velocity and (classical) acceleration of a point p moving with body b.
    let point_vel = |b: usize, p: Vec3| add(lin(&data.cvel[b]), cross(ang(&data.cvel[b]), p));
    let point_acc = |b: usize, p: Vec3| {
        let a = &acc[b];
        let w = ang(&data.cvel[b]);
        add(add(lin(a), cross(ang(a), p)), cross(w, point_vel(b, p)))
    };

    for i in 0..s.kind.len() {
        let mut out = [0.0f64; 4];
        let kind = s.kind[i];
        let j = &model.joints;
        match kind {
            JointPos(jn) => out[0] = data.qpos[j.qpos_adr[jn]],
            JointVel(jn) => out[0] = data.qvel[j.dof_adr[jn]],
            BallQuat(jn) => {
                let a = j.qpos_adr[jn];
                let q = quat_normalize([
                    data.qpos[a],
                    data.qpos[a + 1],
                    data.qpos[a + 2],
                    data.qpos[a + 3],
                ]);
                out = q;
            }
            BallAngVel(jn) => {
                let a = j.dof_adr[jn];
                out[..3].copy_from_slice(&data.qvel[a..a + 3]);
            }
            ActuatorForce(a) => {
                out[0] = data.actuator_force[a] / model.actuators.gear[a];
            }
            JointActuatorForce(jn) => out[0] = data.qfrc_actuator[j.dof_adr[jn]],
            FramePos(f) => out[..3].copy_from_slice(&frame_pose(model, data, f).1),
            FrameQuat(f) => out = frame_pose(model, data, f).2,
            FrameXAxis(f) | FrameYAxis(f) | FrameZAxis(f) => {
                let k = match kind {
                    FrameXAxis(_) => 0,
                    FrameYAxis(_) => 1,
                    _ => 2,
                };
                let mut e = [0.0; 3];
                e[k] = 1.0;
                let q = frame_pose(model, data, f).2;
                out[..3].copy_from_slice(&quat_rotate(q, e));
            }
            FrameLinVel(f) => {
                let (b, p, _) = frame_pose(model, data, f);
                out[..3].copy_from_slice(&point_vel(b, p));
            }
            FrameAngVel(f) => {
                let b = frame_pose(model, data, f).0;
                out[..3].copy_from_slice(&ang(&data.cvel[b]));
            }
            FrameLinAcc(f) => {
                let (b, p, _) = frame_pose(model, data, f);
                out[..3].copy_from_slice(&point_acc(b, p));
            }
            FrameAngAcc(f) => {
                let b = frame_pose(model, data, f).0;
                out[..3].copy_from_slice(&ang(&acc[b]));
            }
            Gyro(site) | Velocimeter(site) | Accelerometer(site) => {
                let (b, p, q) = frame_pose(model, data, Frame::Site(site));
                let world = match kind {
                    Gyro(_) => ang(&data.cvel[b]),
                    Velocimeter(_) => point_vel(b, p),
                    _ => point_acc(b, p),
                };
                out[..3].copy_from_slice(&quat_rotate(quat_conj(q), world));
            }
            Touch(site) => out[0] = touch(model, data, site),
            SubtreeCom(body) => {
                let (mut m, mut c) = (0.0, [0.0; 3]);
                // Bodies come after their parents: the subtree is a run of descendants.
                for b in body..model.nbody() {
                    if b == body || is_below(model, b, body) {
                        m += model.bodies.mass[b];
                        c = add(c, scale(data.xipos[b], model.bodies.mass[b]));
                    }
                }
                if m > 0.0 {
                    out[..3].copy_from_slice(&scale(c, 1.0 / m));
                } else {
                    out[..3].copy_from_slice(&data.xipos[body]);
                }
            }
            Clock => out[0] = data.time,
        }
        let n = kind.dim();
        let cut = s.cutoff[i];
        if cut > 0.0 && !kind.is_direction() {
            for x in &mut out[..n] {
                *x = x.clamp(if matches!(kind, Touch(_)) { 0.0 } else { -cut }, cut);
            }
        }
        data.sensordata[s.adr[i]..s.adr[i] + n].copy_from_slice(&out[..n]);
    }
}

fn is_below(model: &Model, mut b: usize, ancestor: usize) -> bool {
    while let Some(p) = model.bodies.parent[b] {
        if p == ancestor {
            return true;
        }
        b = p;
    }
    false
}

/// Normal force of every contact on the site's body whose point is inside the site.
fn touch(model: &Model, data: &Data, site: usize) -> f64 {
    let (b, p, q) = frame_pose(model, data, Frame::Site(site));
    let size = model.sites.size[site];
    let shape = model.sites.shape[site];
    let mut total = 0.0;
    for cf in &data.contacts {
        let c = &cf.contact;
        if model.spheres.body[c.sphere] != b && c.body != b {
            continue;
        }
        if inside(shape, size, quat_rotate(quat_conj(q), sub(c.pos, p))) {
            total += dot(cf.force, c.normal).abs();
        }
    }
    total
}

/// Is point `x` (in the site's frame) inside the site's volume?
fn inside(shape: SiteShape, s: Vec3, x: Vec3) -> bool {
    let sq = |v: f64| v * v;
    match shape {
        SiteShape::Sphere => dot(x, x) <= sq(s[0]),
        SiteShape::Box => (0..3).all(|k| x[k].abs() <= s[k]),
        SiteShape::Ellipsoid => (0..3).map(|k| sq(x[k] / s[k])).sum::<f64>() <= 1.0,
        SiteShape::Cylinder => sq(x[0]) + sq(x[1]) <= sq(s[0]) && x[2].abs() <= s[1],
        SiteShape::Capsule => {
            let z = x[2].clamp(-s[1], s[1]);
            sq(x[0]) + sq(x[1]) + sq(x[2] - z) <= sq(s[0])
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{BodyDesc, GroundContact, WORLD};
    use crate::{forward, step};

    fn ball(model: &mut Model) -> usize {
        let b = model.add_body(
            "ball",
            WORLD,
            BodyDesc {
                mass: 1.0,
                inertia: [0.004; 3],
                ..Default::default()
            },
        );
        model.add_joint(b, JointKind::Free, [0.0, 0.0, 1.0]);
        model.add_sphere(b, [0.0; 3], 0.1);
        b
    }

    #[test]
    fn imu_at_rest_feels_gravity_and_touch_feels_weight() {
        let mut m = Model::new(1e-3);
        m.ground = Some(GroundContact::default());
        let b = ball(&mut m);
        m.qpos0[2] = 0.1;
        // An IMU turned 90° about x: its own y axis points up.
        let q = quat_from_axis_angle([1.0, 0.0, 0.0], std::f64::consts::FRAC_PI_2);
        let imu = m.add_site("imu", b, [0.0; 3], q, SiteShape::Sphere, [0.01; 3]);
        let pad = m.add_site(
            "pad",
            b,
            [0.0, 0.0, -0.1],
            [1.0, 0.0, 0.0, 0.0],
            SiteShape::Sphere,
            [0.03; 3],
        );
        let top = m.add_site(
            "top",
            b,
            [0.0, 0.0, 0.1],
            [1.0, 0.0, 0.0, 0.0],
            SiteShape::Sphere,
            [0.03; 3],
        );
        m.add_sensor("acc", SensorKind::Accelerometer(imu));
        m.add_sensor("gyro", SensorKind::Gyro(imu));
        m.add_sensor("pad", SensorKind::Touch(pad));
        m.add_sensor("top", SensorKind::Touch(top));
        m.add_sensor("t", SensorKind::Clock);
        let mut d = Data::new(&m);
        for _ in 0..3000 {
            step(&m, &mut d);
        }
        forward(&m, &mut d);
        let acc = d.sensor(&m, "acc").unwrap();
        assert!(
            (acc[1] - 9.81).abs() < 1e-3 && acc[0].abs() < 1e-3,
            "{acc:?}"
        );
        assert!(d.sensor(&m, "gyro").unwrap().iter().all(|w| w.abs() < 1e-6));
        assert!((d.sensor(&m, "pad").unwrap()[0] - 9.81).abs() < 1e-3);
        assert_eq!(d.sensor(&m, "top").unwrap()[0], 0.0);
        assert!((d.sensor(&m, "t").unwrap()[0] - 3.0).abs() < 1e-9);
    }

    #[test]
    fn spinning_site_velocity_and_centripetal_acceleration() {
        // A hinge about z spinning at w; a site 0.5 m out moves at 0.5 w and accelerates
        // towards the axis at 0.5 w². No gravity.
        let mut m = Model::new(1e-3);
        m.gravity = [0.0; 3];
        let arm = m.add_body(
            "arm",
            WORLD,
            BodyDesc {
                mass: 1.0,
                inertia: [0.1; 3],
                ..Default::default()
            },
        );
        let j = m.add_joint(arm, JointKind::Hinge, [0.0, 0.0, 1.0]);
        let tip = m.add_site(
            "tip",
            arm,
            [0.5, 0.0, 0.0],
            [1.0, 0.0, 0.0, 0.0],
            SiteShape::Sphere,
            [0.01; 3],
        );
        m.add_sensor("v", SensorKind::FrameLinVel(Frame::Site(tip)));
        m.add_sensor("a", SensorKind::FrameLinAcc(Frame::Site(tip)));
        m.add_sensor("vel", SensorKind::Velocimeter(tip));
        m.add_sensor("q", SensorKind::JointVel(j));
        m.add_sensor("com", SensorKind::SubtreeCom(WORLD));
        let mut d = Data::new(&m);
        d.qvel[0] = 2.0;
        forward(&m, &mut d);
        let close = |a: &[f64], b: &[f64]| a.iter().zip(b).all(|(x, y)| (x - y).abs() < 1e-12);
        assert!(close(d.sensor(&m, "v").unwrap(), &[0.0, 1.0, 0.0]));
        assert!(close(d.sensor(&m, "a").unwrap(), &[-2.0, 0.0, 0.0]));
        assert!(close(d.sensor(&m, "vel").unwrap(), &[0.0, 1.0, 0.0]));
        assert!(close(d.sensor(&m, "q").unwrap(), &[2.0]));
        assert!(close(d.sensor(&m, "com").unwrap(), &[0.0; 3]));
        assert_eq!(d.sensordata.len(), 13);
    }
}
