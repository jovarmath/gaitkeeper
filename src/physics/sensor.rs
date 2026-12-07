//! Sensors: what a real robot can measure, computed the way MuJoCo does.
//!
//! A **site** is a named point (with its own orientation and a small volume) fixed on a body:
//! where an IMU is mounted, a foot's touch pad, a camera. A **sensor** reads something about
//! a joint, an actuator, a site or a body, and writes its numbers into `Data::sensordata`
//! at `model.sensors.adr[i]`, every time `forward` (and so `step`) runs.
//!
//! ```
//! use gaitkeeper::physics::sensor::{Frame, SensorKind, SiteShape};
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

use crate::math::*;
use crate::physics::data::Data;
use crate::physics::model::{JointKind, Model};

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

/// What a sensor measures, as MuJoCo's sensors of the same names. Vectors are in the
/// world frame unless the name says otherwise (gyro, velocimeter, accelerometer, force,
/// torque and magnetometer read in their site's frame, like the real thing); frame
/// sensors can be given a reference frame instead (`Model::add_sensor_in_frame`).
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
    /// Length and lengthening speed of a tendon. 1 number each.
    TendonPos(usize),
    TendonVel(usize),
    /// An actuator's length and velocity (gear × joint position, or tendon length). 1 each.
    ActuatorPos(usize),
    ActuatorVel(usize),
    /// An actuator's force in its own units (the joint torque divided by its `gear`). 1 number.
    ActuatorForce(usize),
    /// The total actuator torque/force on a hinge or slide joint. 1 number.
    JointActuatorForce(usize),
    /// The total actuator force along a tendon. 1 number.
    TendonActuatorForce(usize),
    /// A joint's limit (constraint solver): distance from the limit minus its margin, the
    /// speed towards it and the force holding it; 0 while the limit is inactive. 1 each.
    JointLimitPos(usize),
    JointLimitVel(usize),
    JointLimitForce(usize),
    /// The same for a tendon's length range.
    TendonLimitPos(usize),
    TendonLimitVel(usize),
    TendonLimitForce(usize),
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
    /// The model's magnetic field (`Model::magnetic`) in the site's frame. 3 numbers.
    Magnetometer(usize),
    /// Distance along the site's z axis to the first thing it sees (other than its own
    /// body), −1 if nothing. 1 number.
    Rangefinder(usize),
    /// Force and torque the site's body gets from its parent (what a force/torque sensor
    /// between them measures), in the site's frame, torque about the site. 3 numbers each.
    Force(usize),
    Torque(usize),
    /// Total normal contact force on the site's body through the site's volume (N, ≥ 0):
    /// contacts whose normal, from the contact point, goes through the site. Make the site
    /// enclose where the body touches things, e.g. a sphere around a foot. 1 number.
    Touch(usize),
    /// Centre of mass, its velocity and the angular momentum about it of a body and
    /// everything attached below it. 3 numbers each.
    SubtreeCom(usize),
    SubtreeLinVel(usize),
    SubtreeAngMom(usize),
    /// Potential (gravity and springs) and kinetic energy of the whole model. 1 each.
    PotentialEnergy,
    KineticEnergy,
    /// Simulation time. 1 number.
    Clock,
    /// **Coming soon.** Where a site appears in a camera's image, in pixels (MuJoCo's
    /// `camprojection`). 2 numbers.
    #[cfg(feature = "planned")]
    CamProjection {
        site: usize,
        camera: usize,
    },
    /// **Coming soon.** 1 if a frame's origin is inside a site's volume, else 0 (MuJoCo's
    /// `insidesite`). 1 number.
    #[cfg(feature = "planned")]
    InsideSite {
        frame: Frame,
        site: usize,
    },
    /// **Coming soon.** Signed distance between two geoms (or the closest of two bodies'),
    /// up to `cutoff` (MuJoCo's `geomdist`). 1 number.
    #[cfg(feature = "planned")]
    GeomDist(GeomPair),
    /// **Coming soon.** The unit normal between them (`geomnormal`). 3 numbers.
    #[cfg(feature = "planned")]
    GeomNormal(GeomPair),
    /// **Coming soon.** The closest points, from and to (`geomfromto`). 6 numbers.
    #[cfg(feature = "planned")]
    GeomFromTo(GeomPair),
    /// **Coming soon.** Contacts matching a filter, reduced and reported field by field
    /// (MuJoCo's `contact` sensor).
    #[cfg(feature = "planned")]
    Contact(ContactSensor),
    /// **Coming soon.** A tactile skin: contact pressure at the vertices of a mesh on a geom
    /// (MuJoCo's `tactile`).
    #[cfg(feature = "planned")]
    Tactile {
        geom: usize,
        mesh: usize,
    },
    /// **Coming soon.** A reading written by a plugin (`physics::plugin`). `dim` numbers.
    #[cfg(feature = "planned")]
    Plugin {
        plugin: usize,
        dim: usize,
    },
    /// **Coming soon.** A reading written by your code (MuJoCo's `user` sensor). `dim` numbers.
    #[cfg(feature = "planned")]
    User {
        dim: usize,
    },
}

/// **Coming soon.** What a distance sensor measures between: geoms or bodies (their
/// closest geoms), and the largest distance it reports.
#[cfg(feature = "planned")]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GeomPair {
    pub a: GeomOrBody,
    pub b: GeomOrBody,
    pub cutoff: f64,
}

#[cfg(feature = "planned")]
impl Eq for GeomPair {}

/// **Coming soon.**
#[cfg(feature = "planned")]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GeomOrBody {
    Geom(usize),
    Body(usize),
}

/// **Coming soon.** MuJoCo's contact sensor: which contacts (`geom1`/`body1`/`subtree1`
/// against the same for 2, or anything), how many (`num`), how they are reduced (none,
/// min distance, max force, net force), and which fields each reports.
#[cfg(feature = "planned")]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ContactSensor {
    pub side1: Option<ContactMatch>,
    pub side2: Option<ContactMatch>,
    pub num: usize,
    pub reduce: ContactReduce,
    /// MuJoCo's `mjtConDataField` bits: found, force, torque, dist, pos, normal, tangent,
    /// linvel, angvel.
    pub fields: u32,
}

/// **Coming soon.**
#[cfg(feature = "planned")]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ContactMatch {
    Geom(usize),
    Body(usize),
    Subtree(usize),
    Site(usize),
}

/// **Coming soon.**
#[cfg(feature = "planned")]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ContactReduce {
    None,
    MinDistance,
    MaxForce,
    NetForce,
}

impl SensorKind {
    /// How many numbers the sensor writes.
    pub fn dim(&self) -> usize {
        use SensorKind::*;
        match self {
            JointPos(_)
            | JointVel(_)
            | TendonPos(_)
            | TendonVel(_)
            | ActuatorPos(_)
            | ActuatorVel(_)
            | ActuatorForce(_)
            | JointActuatorForce(_)
            | TendonActuatorForce(_)
            | JointLimitPos(_)
            | JointLimitVel(_)
            | JointLimitForce(_)
            | TendonLimitPos(_)
            | TendonLimitVel(_)
            | TendonLimitForce(_)
            | Rangefinder(_)
            | Touch(_)
            | PotentialEnergy
            | KineticEnergy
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

    /// Frame sensors that can be read in another frame.
    fn takes_reference(&self) -> bool {
        use SensorKind::*;
        matches!(
            self,
            FramePos(_)
                | FrameQuat(_)
                | FrameXAxis(_)
                | FrameYAxis(_)
                | FrameZAxis(_)
                | FrameLinVel(_)
                | FrameAngVel(_)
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
    /// If > 0, readings are clipped to `±cutoff` (touch: to at most `cutoff`), like a
    /// sensor's range.
    pub cutoff: Vec<f64>,
    /// The frame a frame sensor reads in (`None`: the world).
    pub reference: Vec<Option<Frame>>,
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
            JointLimitPos(j) | JointLimitVel(j) | JointLimitForce(j) => assert!(
                hinge_or_slide(j) || self.joints.kind[j] == JointKind::Ball,
                "sensor '{name}': needs a hinge, slide or ball joint"
            ),
            BallQuat(j) | BallAngVel(j) => assert!(
                self.joints.kind[j] == JointKind::Ball,
                "sensor '{name}': needs a ball joint"
            ),
            ActuatorForce(a) | ActuatorPos(a) | ActuatorVel(a) => {
                assert!(a < self.nu(), "sensor '{name}': no actuator {a}")
            }
            TendonPos(t)
            | TendonVel(t)
            | TendonActuatorForce(t)
            | TendonLimitPos(t)
            | TendonLimitVel(t)
            | TendonLimitForce(t) => {
                assert!(t < self.tendons.len(), "sensor '{name}': no tendon {t}")
            }
            Gyro(s) | Velocimeter(s) | Accelerometer(s) | Magnetometer(s) | Rangefinder(s)
            | Force(s) | Torque(s) | Touch(s) => {
                assert!(s < self.sites.name.len(), "sensor '{name}': no site {s}")
            }
            SubtreeCom(b) | SubtreeLinVel(b) | SubtreeAngMom(b) => {
                assert!(b < self.nbody(), "sensor '{name}': no body {b}")
            }
            _ => {}
        }
        let adr = self.sensors.ndata();
        let s = &mut self.sensors;
        s.name.push(name.to_string());
        s.kind.push(kind);
        s.adr.push(adr);
        s.cutoff.push(0.0);
        s.reference.push(None);
        s.name.len() - 1
    }

    /// A frame sensor (position, orientation, axes, velocities) that reads in `reference`'s
    /// frame instead of the world's, e.g. a foot's position relative to the torso.
    pub fn add_sensor_in_frame(&mut self, name: &str, kind: SensorKind, reference: Frame) -> usize {
        assert!(
            kind.takes_reference(),
            "sensor '{name}': only frame position, orientation, axis and velocity sensors take a reference frame"
        );
        let i = self.add_sensor(name, kind);
        self.sensors.reference[i] = Some(reference);
        i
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
        Frame::Body(b) => {
            let o = model.bodies.origin[b];
            let p = add(data.xpos[b], quat_rotate(data.xquat[b], o));
            (b, p, data.xquat[b])
        }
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

/// `Rᵀ v` for a row-major rotation matrix.
fn mat_t_vec(m: &[f64; 9], v: Vec3) -> Vec3 {
    [
        m[0] * v[0] + m[3] * v[1] + m[6] * v[2],
        m[1] * v[0] + m[4] * v[1] + m[7] * v[2],
        m[2] * v[0] + m[5] * v[1] + m[8] * v[2],
    ]
}

/// Fill `data.sensordata`. Called at the end of `forward`, so everything (`qacc` and the
/// constraint forces included) is up to date.
pub fn compute_sensors(model: &Model, data: &mut Data) {
    let s = &model.sensors;
    if s.kind.is_empty() {
        return;
    }
    use SensorKind::*;
    // Body accelerations with the actual `qacc` (cacc from the bias pass assumed qacc = 0),
    // only if a sensor needs them. Spatial, at the world origin, gravity included.
    let needs_force = s.kind.iter().any(|k| matches!(k, Force(_) | Torque(_)));
    let needs_acc = needs_force
        || s.kind
            .iter()
            .any(|k| matches!(k, FrameLinAcc(_) | FrameAngAcc(_) | Accelerometer(_)));
    let acc = if needs_acc {
        body_accelerations(model, data)
    } else {
        Vec::new()
    };
    let cfrc_int = if needs_force {
        interaction_forces(model, data, &acc)
    } else {
        Vec::new()
    };
    let needs_subtree = s
        .kind
        .iter()
        .any(|k| matches!(k, SubtreeLinVel(_) | SubtreeAngMom(_)));
    let subtree = if needs_subtree {
        subtree_velocity(model, data)
    } else {
        (Vec::new(), Vec::new())
    };
    // Velocity and (classical) acceleration of a point p moving with body b.
    let point_vel = |b: usize, p: Vec3| add(lin(&data.cvel[b]), cross(ang(&data.cvel[b]), p));
    let point_acc = |b: usize, p: Vec3| {
        let a = &acc[b];
        let w = ang(&data.cvel[b]);
        add(add(lin(a), cross(ang(a), p)), cross(w, point_vel(b, p)))
    };
    // A constraint row of `kind` for object `id`, if active.
    let limit_row = |kind: crate::physics::constraint::RowKind, id: usize| {
        (0..data.efc.len()).find(|&r| data.efc.kind[r] == kind && data.efc.id[r] == id)
    };
    let row_vel = |r: usize| data.efc.jac_dot(r, &data.qvel);

    for i in 0..s.kind.len() {
        let mut out = [0.0f64; 4];
        let kind = s.kind[i];
        let j = &model.joints;
        let site = |st: usize| {
            let (b, p, q) = frame_pose(model, data, Frame::Site(st));
            (b, p, crate::collision::narrowphase::quat_to_mat(q))
        };
        let reference = s.reference[i].map(|f| {
            let (b, p, q) = frame_pose(model, data, f);
            (b, p, q, crate::collision::narrowphase::quat_to_mat(q))
        });
        use crate::physics::constraint::RowKind as RK;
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
            TendonPos(t) => out[0] = data.ten_length[t],
            TendonVel(t) => out[0] = data.ten_velocity[t],
            ActuatorPos(a) => out[0] = data.actuator_length[a],
            ActuatorVel(a) => out[0] = data.actuator_velocity[a],
            ActuatorForce(a) => out[0] = data.actuator_force[a],
            JointActuatorForce(jn) => out[0] = data.qfrc_actuator[j.dof_adr[jn]],
            TendonActuatorForce(t) => {
                out[0] = (0..model.nu())
                    .filter(|&a| model.actuators.tendon[a] == Some(t))
                    .map(|a| data.actuator_force[a])
                    .sum();
            }
            JointLimitPos(id) | TendonLimitPos(id) => {
                let rk = if matches!(kind, JointLimitPos(_)) {
                    RK::Limit
                } else {
                    RK::TendonLimit
                };
                if let Some(r) = limit_row(rk, id) {
                    out[0] = data.efc.pos[r] - data.efc.margin[r];
                }
            }
            JointLimitVel(id) | TendonLimitVel(id) => {
                let rk = if matches!(kind, JointLimitVel(_)) {
                    RK::Limit
                } else {
                    RK::TendonLimit
                };
                if let Some(r) = limit_row(rk, id) {
                    out[0] = row_vel(r);
                }
            }
            JointLimitForce(id) | TendonLimitForce(id) => {
                let rk = if matches!(kind, JointLimitForce(_)) {
                    RK::Limit
                } else {
                    RK::TendonLimit
                };
                if let Some(r) = limit_row(rk, id) {
                    out[0] = data.efc.force[r];
                }
            }
            FramePos(f) => {
                let p = frame_pose(model, data, f).1;
                let v = match reference {
                    Some((_, pr, _, mr)) => mat_t_vec(&mr, sub(p, pr)),
                    None => p,
                };
                out[..3].copy_from_slice(&v);
            }
            FrameQuat(f) => {
                let q = frame_pose(model, data, f).2;
                out = match reference {
                    Some((_, _, qr, _)) => quat_mul(quat_conj(qr), q),
                    None => q,
                };
            }
            FrameXAxis(f) | FrameYAxis(f) | FrameZAxis(f) => {
                let k = match kind {
                    FrameXAxis(_) => 0,
                    FrameYAxis(_) => 1,
                    _ => 2,
                };
                let m = crate::collision::narrowphase::quat_to_mat(frame_pose(model, data, f).2);
                let axis = [m[k], m[3 + k], m[6 + k]];
                let v = match reference {
                    Some((_, _, _, mr)) => mat_t_vec(&mr, axis),
                    None => axis,
                };
                out[..3].copy_from_slice(&v);
            }
            FrameLinVel(f) | FrameAngVel(f) => {
                let (b, p, _) = frame_pose(model, data, f);
                let (mut w, mut v) = (ang(&data.cvel[b]), point_vel(b, p));
                if let Some((br, pr, _, mr)) = reference {
                    let (wr, vr) = (ang(&data.cvel[br]), point_vel(br, pr));
                    let rel_v = add(sub(v, vr), cross(sub(p, pr), wr));
                    w = mat_t_vec(&mr, sub(w, wr));
                    v = mat_t_vec(&mr, rel_v);
                }
                let x = if matches!(kind, FrameLinVel(_)) { v } else { w };
                out[..3].copy_from_slice(&x);
            }
            FrameLinAcc(f) => {
                let (b, p, _) = frame_pose(model, data, f);
                out[..3].copy_from_slice(&point_acc(b, p));
            }
            FrameAngAcc(f) => {
                let b = frame_pose(model, data, f).0;
                out[..3].copy_from_slice(&ang(&acc[b]));
            }
            Gyro(st) | Velocimeter(st) | Accelerometer(st) => {
                let (b, p, m) = site(st);
                let world = match kind {
                    Gyro(_) => ang(&data.cvel[b]),
                    Velocimeter(_) => point_vel(b, p),
                    _ => point_acc(b, p),
                };
                out[..3].copy_from_slice(&mat_t_vec(&m, world));
            }
            Magnetometer(st) => {
                out[..3].copy_from_slice(&mat_t_vec(&site(st).2, model.magnetic));
            }
            Rangefinder(st) => {
                let (b, p, m) = site(st);
                let z = [m[2], m[5], m[8]];
                out[0] =
                    crate::physics::ray::cast(model, data, p, z, Some(b)).map_or(-1.0, |h| h.dist);
            }
            Force(st) | Torque(st) => {
                let (b, p, m) = site(st);
                let f = &cfrc_int[b];
                let v = if matches!(kind, Force(_)) {
                    lin(f)
                } else {
                    sub(ang(f), cross(p, lin(f)))
                };
                out[..3].copy_from_slice(&mat_t_vec(&m, v));
            }
            Touch(st) => out[0] = touch(model, data, st),
            SubtreeCom(body) => out[..3].copy_from_slice(&subtree_com(model, data, body)),
            SubtreeLinVel(body) => out[..3].copy_from_slice(&subtree.0[body]),
            SubtreeAngMom(body) => out[..3].copy_from_slice(&subtree.1[body]),
            PotentialEnergy => out[0] = potential_energy(model, data),
            KineticEnergy => {
                let nv = model.nv();
                let mut e = 0.0;
                for r in 0..nv {
                    let mv: f64 = (0..nv).map(|c| data.qm[r * nv + c] * data.qvel[c]).sum();
                    e += mv * data.qvel[r];
                }
                out[0] = 0.5 * e;
            }
            Clock => out[0] = data.time,
            #[cfg(feature = "planned")]
            _ => crate::planned::not_yet("this sensor kind"),
        }
        let n = kind.dim();
        let cut = s.cutoff[i];
        if cut > 0.0 && !kind.is_direction() {
            for x in &mut out[..n] {
                *x = if matches!(kind, Touch(_)) {
                    x.min(cut)
                } else {
                    x.clamp(-cut, cut)
                };
            }
        }
        data.sensordata[s.adr[i]..s.adr[i] + n].copy_from_slice(&out[..n]);
    }
}

/// Bodies of a subtree: `body` and everything below it (bodies come after their parents).
fn subtree_bodies(model: &Model, body: usize) -> impl Iterator<Item = usize> + '_ {
    (body..model.nbody()).filter(move |&b| b == body || is_below(model, b, body))
}

fn subtree_com(model: &Model, data: &Data, body: usize) -> Vec3 {
    let (mut m, mut c) = (0.0, [0.0; 3]);
    for b in subtree_bodies(model, body) {
        m += model.bodies.mass[b];
        c = add(c, scale(data.xipos[b], model.bodies.mass[b]));
    }
    if m >= 1e-15 {
        scale(c, 1.0 / m)
    } else {
        data.xipos[body]
    }
}

/// Each subtree's centre-of-mass velocity and angular momentum about its centre of mass
/// (MuJoCo's `mj_subtreeVel`).
fn subtree_velocity(model: &Model, data: &Data) -> (Vec<Vec3>, Vec<Vec3>) {
    let nb = model.nbody();
    let bd = &model.bodies;
    let mut linvel = vec![[0.0; 3]; nb];
    let mut angmom = vec![[0.0; 3]; nb];
    let mut body_vel = vec![[0.0; 3]; nb];
    let mut mass = bd.mass.clone();
    let com: Vec<Vec3> = (0..nb).map(|b| subtree_com(model, data, b)).collect();
    for b in 0..nb {
        let w = ang(&data.cvel[b]);
        let v = add(lin(&data.cvel[b]), cross(w, data.xipos[b]));
        body_vel[b] = v;
        linvel[b] = scale(v, bd.mass[b]);
        let m = crate::collision::narrowphase::quat_to_mat(quat_mul(data.xquat[b], bd.iquat[b]));
        let local = mat_t_vec(&m, w);
        let l = [0, 1, 2].map(|k| local[k] * bd.inertia[b][k]);
        angmom[b] = [
            m[0] * l[0] + m[1] * l[1] + m[2] * l[2],
            m[3] * l[0] + m[4] * l[1] + m[5] * l[2],
            m[6] * l[0] + m[7] * l[1] + m[8] * l[2],
        ];
    }
    for b in (0..nb).rev() {
        if let Some(p) = bd.parent[b] {
            linvel[p] = add(linvel[p], linvel[b]);
            mass[p] += mass[b];
        }
        linvel[b] = scale(linvel[b], 1.0 / mass[b].max(1e-15));
    }
    for b in (1..nb).rev() {
        let p = bd.parent[b].unwrap();
        let dx = sub(data.xipos[b], com[b]);
        let dv = sub(body_vel[b], linvel[b]);
        angmom[b] = add(angmom[b], cross(dx, scale(dv, bd.mass[b])));
        angmom[p] = add(angmom[p], angmom[b]);
        let dx = sub(com[b], com[p]);
        let dv = scale(sub(linvel[b], linvel[p]), mass[b]);
        angmom[p] = add(angmom[p], cross(dx, dv));
    }
    (linvel, angmom)
}

/// Gravity and spring potential energy (MuJoCo's `mj_energyPos`).
pub fn potential_energy(model: &Model, data: &Data) -> f64 {
    let mut e = 0.0;
    for b in 1..model.nbody() {
        e -= model.bodies.mass[b] * dot(model.gravity, data.xipos[b]);
    }
    let j = &model.joints;
    for jnt in 0..model.njoints() {
        let k = j.stiffness[jnt];
        if k == 0.0 {
            continue;
        }
        let mut qa = j.qpos_adr[jnt];
        let q = &data.qpos;
        match j.kind[jnt] {
            JointKind::Hinge | JointKind::Slide => {
                let x = q[qa] - j.springref[jnt];
                e += 0.5 * k * x * x;
                continue;
            }
            JointKind::Free => {
                let d = sub(
                    [q[qa], q[qa + 1], q[qa + 2]],
                    [model.qpos0[qa], model.qpos0[qa + 1], model.qpos0[qa + 2]],
                );
                e += 0.5 * k * dot(d, d);
                qa += 3;
            }
            JointKind::Ball => {}
        }
        let quat = |v: &[f64]| quat_normalize([v[qa], v[qa + 1], v[qa + 2], v[qa + 3]]);
        let d = crate::physics::dynamics::sub_quat(quat(q), quat(&model.qpos0));
        e += 0.5 * k * dot(d, d);
    }
    for t in 0..model.tendons.len() {
        let x = crate::physics::tendon::spring_stretch(model, data, t);
        e += 0.5 * model.tendons.stiffness[t] * x * x;
    }
    e
}

/// The spatial force (world origin) each body gets from its parent, given body
/// accelerations `acc` (MuJoCo's `mj_rnePostConstraint`): what the body's motion needs,
/// minus the contact, equality and tendon forces acting on it, summed over its subtree.
fn interaction_forces(model: &Model, data: &Data, acc: &[Spatial]) -> Vec<Spatial> {
    let nb = model.nbody();
    let mut ext = vec![[0.0; 6]; nb];
    // Force `f` and torque `t` (world) acting at point `p` on body `b`, times `sign`.
    let mut add_ext = |b: usize, p: Vec3, t: Vec3, f: Vec3, sign: f64| {
        if b == crate::WORLD {
            return;
        }
        let tq = add(t, cross(p, f));
        for k in 0..3 {
            ext[b][k] += sign * tq[k];
            ext[b][3 + k] += sign * f[k];
        }
    };
    let rows = &data.efc;
    if rows.contacts.is_empty() {
        // Penalty contacts: the force on the second body.
        for cf in &data.contacts {
            let c = &cf.contact;
            add_ext(c.body[1], c.pos, [0.0; 3], cf.force, 1.0);
            add_ext(c.body[0], c.pos, [0.0; 3], cf.force, -1.0);
        }
    }
    for (i, con) in rows.contacts.iter().enumerate() {
        let w = crate::physics::constraint::contact_wrench(rows, i);
        let fr = &con.frame;
        let world = |o: usize| {
            [0, 1, 2].map(|k| fr[0][k] * w[o] + fr[1][k] * w[o + 1] + fr[2][k] * w[o + 2])
        };
        let (f, t) = (world(0), world(3));
        add_ext(con.body[0], con.pos, t, f, -1.0);
        add_ext(con.body[1], con.pos, t, f, 1.0);
    }
    // Equality constraints: connect and weld act on their bodies; tendon couplings pull
    // along their tendons (below).
    use crate::physics::constraint::RowKind;
    use crate::physics::model::EqualityKind;
    let eq = &model.equalities;
    let nt = model.tendons.len();
    let mut ten_frc = vec![0.0; nt];
    let mut r = 0;
    while r < rows.len() {
        if rows.kind[r] != RowKind::Equality {
            r += 1;
            continue;
        }
        let id = rows.id[r];
        let d = &data.eq_data[id];
        match eq.kind[id] {
            EqualityKind::Connect | EqualityKind::Weld => {
                let weld = eq.kind[id] == EqualityKind::Weld;
                let (b1, b2) = (eq.obj1[id], eq.obj2[id].unwrap_or(crate::WORLD));
                let f = [rows.force[r], rows.force[r + 1], rows.force[r + 2]];
                let mut t = [0.0; 3];
                if weld {
                    let q0 = quat_mul(data.xquat[b1], [d[6], d[7], d[8], d[9]]);
                    let q1 = data.xquat[b2];
                    let axis = [rows.force[r + 3], rows.force[r + 4], rows.force[r + 5]];
                    let q = quat_mul(
                        quat_mul(q1, [0.0, axis[0], axis[1], axis[2]]),
                        quat_conj(q0),
                    );
                    t = scale([q[1], q[2], q[3]], 0.5 * d[10]);
                }
                let local = |o: usize| [d[o], d[o + 1], d[o + 2]];
                let (o1, o2) = if weld { (3, 0) } else { (0, 3) };
                let at = |b: usize, o: Vec3| add(data.xpos[b], quat_rotate(data.xquat[b], o));
                add_ext(b1, at(b1, local(o1)), t, f, 1.0);
                add_ext(b2, at(b2, local(o2)), t, f, -1.0);
                r += if weld { 6 } else { 3 };
            }
            EqualityKind::Tendon => {
                let f = rows.force[r];
                ten_frc[eq.obj1[id]] += f;
                if let Some(t2) = eq.obj2[id] {
                    let x = data.ten_length[t2] - data.ten_length0[t2];
                    let deriv = d[1] + 2.0 * d[2] * x + 3.0 * d[3] * x * x + 4.0 * d[4] * x * x * x;
                    ten_frc[t2] -= deriv * f;
                }
                r += 1;
            }
            EqualityKind::Joint => r += 1,
            #[cfg(feature = "planned")]
            _ => crate::planned::not_yet("flex equality constraints"),
        }
    }
    if nt > 0 {
        for r in 0..rows.len() {
            let t = rows.id[r];
            match rows.kind[r] {
                RowKind::TendonFriction => ten_frc[t] += rows.force[r],
                RowKind::TendonLimit => {
                    // The row's Jacobian is ± the tendon's.
                    let s = rows.jac_dot(r, &data.ten_j[t]);
                    ten_frc[t] += s.signum() * rows.force[r];
                }
                _ => {}
            }
        }
        let a = &model.actuators;
        for u in 0..model.nu() {
            if let Some(t) = a.tendon[u] {
                ten_frc[t] += data.actuator_force[u] * a.gear[u];
            }
        }
        let tn = &model.tendons;
        for t in 0..nt {
            if tn.is_fixed(t) {
                continue;
            }
            ten_frc[t] += -crate::physics::tendon::spring_stretch(model, data, t) * tn.stiffness[t]
                - data.ten_velocity[t] * tn.damping[t];
            if ten_frc[t] == 0.0 {
                continue;
            }
            for &([b0, b1], [p0, p1], div) in &data.ten_segments[t] {
                let d = sub(p1, p0);
                let n = dot(d, d).sqrt();
                if n >= 1e-15 {
                    let f = scale(d, ten_frc[t] / (n * div));
                    add_ext(b1, p1, [0.0; 3], f, 1.0);
                    add_ext(b0, p0, [0.0; 3], f, -1.0);
                }
            }
        }
    }
    // Forward: the force each body's motion needs, minus what acts on it from outside;
    // backward: children's forces pass on to their parents.
    let mut int = vec![[0.0; 6]; nb];
    for b in 1..nb {
        let v = &data.cvel[b];
        let mut f = mat6_mul(&data.cinert[b], &acc[b]);
        let corr = cross_force(v, &mat6_mul(&data.cinert[b], v));
        for k in 0..6 {
            f[k] += corr[k];
            int[b][k] = f[k] - ext[b][k];
        }
    }
    for b in (1..nb).rev() {
        let p = model.bodies.parent[b].unwrap();
        for k in 0..6 {
            int[p][k] += int[b][k];
        }
    }
    int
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

/// Touch: with the constraint solver, as MuJoCo (contacts on the site's body whose normal
/// ray from the contact point passes through the site); with penalty contacts, those whose
/// point is inside the site.
fn touch(model: &Model, data: &Data, site: usize) -> f64 {
    let rows = &data.efc;
    if rows.contacts.is_empty() {
        return touch_penalty(model, data, site);
    }
    let (b, p, q) = frame_pose(model, data, Frame::Site(site));
    let m = crate::collision::narrowphase::quat_to_mat(q);
    let sz = model.sites.size[site];
    use crate::physics::ray::RayShape;
    let shape = match model.sites.shape[site] {
        SiteShape::Sphere => RayShape::Sphere(sz[0]),
        SiteShape::Capsule => RayShape::Capsule(sz[0], sz[1]),
        SiteShape::Cylinder => RayShape::Cylinder(sz[0], sz[1]),
        SiteShape::Box => RayShape::Box(sz),
        SiteShape::Ellipsoid => RayShape::Ellipsoid(sz),
    };
    let mut total = 0.0;
    for (i, con) in rows.contacts.iter().enumerate() {
        if con.body[0] != b && con.body[1] != b {
            continue;
        }
        let fnorm = crate::physics::constraint::contact_wrench(rows, i)[0];
        if fnorm <= 0.0 {
            continue;
        }
        let mut dir = con.frame[0];
        if b == con.body[1] {
            dir = scale(dir, -1.0);
        }
        if crate::physics::ray::ray_shape(p, &m, shape, con.pos, dir) >= 0.0 {
            total += fnorm;
        }
    }
    total
}

/// Normal force of every penalty contact on the site's body whose point is inside the site.
fn touch_penalty(model: &Model, data: &Data, site: usize) -> f64 {
    let (b, p, q) = frame_pose(model, data, Frame::Site(site));
    let size = model.sites.size[site];
    let shape = model.sites.shape[site];
    let mut total = 0.0;
    for cf in &data.contacts {
        let c = &cf.contact;
        if !c.involves(b) {
            continue;
        }
        if inside(shape, size, quat_rotate(quat_conj(q), sub(c.pos, p))) {
            total += dot(cf.force, c.normal).abs();
        }
    }
    total
}

/// Every body's spatial acceleration with the actual `qacc` (MuJoCo's `cacc` after
/// `mj_rnePostConstraint`): at the world origin, gravity included as an upward
/// acceleration of the world.
pub(crate) fn body_accelerations(model: &Model, data: &Data) -> Vec<Spatial> {
    // MuJoCo's qacc, with damping explicit (the integrator's implicit damping only shapes
    // the step, not what sensors read): the constraint solver's own answer, which is
    // M⁻¹ · (all forces) only as far as it converged; without it, M⁻¹ · (all forces).
    let qacc = if matches!(model.solver, crate::physics::model::Solver::Constraint(_)) {
        data.qacc_solver.clone()
    } else {
        let mut ld = data.qm.clone();
        crate::physics::dynamics::factor_ld(model, &mut ld);
        let mut qacc = data.qfrc_total.clone();
        crate::physics::dynamics::solve_mass_matrix(model, &ld, &mut qacc);
        qacc
    };
    let mut acc = vec![[0.0; 6]; model.nbody()];
    let g = model.gravity;
    acc[0] = [0.0, 0.0, 0.0, -g[0], -g[1], -g[2]];
    for body in 1..model.nbody() {
        let mut a = acc[model.bodies.parent[body].unwrap()];
        for d in model.body_dofs(body) {
            sp_add_scaled(&mut a, &data.cdof_dot[d], data.qvel[d]);
            sp_add_scaled(&mut a, &data.cdof[d], qacc[d]);
        }
        acc[body] = a;
    }
    acc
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
    use crate::physics::model::{BodyDesc, GroundContact, WORLD};
    use crate::{forward, step};

    /// A 2 kg weight hanging from the world on a hinge-free slide, a site at the hinge.
    fn hanging(stiffness: f64) -> (Model, usize) {
        let mut m = Model::new(0.001);
        let b = m.add_body(
            "weight",
            WORLD,
            BodyDesc {
                mass: 2.0,
                inertia: [0.01; 3],
                ..Default::default()
            },
        );
        let j = m.add_joint(b, JointKind::Slide, [0.0, 0.0, 1.0]);
        m.set_joint_spring(j, stiffness, 0.0);
        let s = m.add_site(
            "top",
            b,
            [0.0, 0.0, 0.1],
            [1.0, 0.0, 0.0, 0.0],
            SiteShape::Sphere,
            [0.01; 3],
        );
        (m, s)
    }

    #[test]
    fn spring_oscillates_at_its_natural_frequency() {
        // m = 2, k = 200: ω = 10 rad/s. Start 1 cm up, no gravity: back at the top after 2π/ω.
        let (mut m, _) = hanging(200.0);
        m.gravity = [0.0; 3];
        m.integrator = crate::physics::model::Integrator::RK4;
        let mut d = Data::new(&m);
        d.qpos[0] = 0.01;
        let period = 2.0 * std::f64::consts::PI / 10.0;
        let n = (period / m.timestep).round() as usize;
        for _ in 0..n {
            step(&m, &mut d);
        }
        assert!((d.qpos[0] - 0.01).abs() < 2e-5, "{}", d.qpos[0]);
        // And the energy sensors see spring energy turn into motion.
        let pe = m.add_sensor("pe", SensorKind::PotentialEnergy);
        let ke = m.add_sensor("ke", SensorKind::KineticEnergy);
        let mut d = Data::new(&m);
        d.qpos[0] = 0.01;
        forward(&m, &mut d);
        let (p, k) = (
            d.sensordata[m.sensors.adr[pe]],
            d.sensordata[m.sensors.adr[ke]],
        );
        assert!((p - 0.5 * 200.0 * 1e-4).abs() < 1e-12 && k == 0.0);
    }

    #[test]
    fn force_sensor_feels_the_weight_it_holds() {
        // Held still by its spring under gravity: the joint carries m·g, felt in the site frame.
        let (mut m, s) = hanging(1e4);
        m.add_sensor("f", SensorKind::Force(s));
        let mut d = Data::new(&m);
        d.qpos[0] = -2.0 * 9.81 / 1e4; // spring balances gravity
        forward(&m, &mut d);
        let r = d.sensor(&m, "f").unwrap();
        assert!(r[0].abs() < 1e-9 && r[1].abs() < 1e-9, "{r:?}");
        assert!((r[2] - 2.0 * 9.81).abs() < 1e-9, "{r:?}");
    }

    #[test]
    fn rangefinder_and_relative_frames() {
        let (mut m, s) = hanging(0.0);
        m.ground = Some(GroundContact::default());
        m.gravity = [0.0; 3];
        // A rangefinder on the weight looking down (its z axis flipped).
        let down = m.add_site(
            "eye",
            1,
            [0.0; 3],
            [0.0, 1.0, 0.0, 0.0],
            SiteShape::Sphere,
            [0.01; 3],
        );
        m.add_sensor("range", SensorKind::Rangefinder(down));
        m.add_sensor_in_frame(
            "top_in_body",
            SensorKind::FramePos(Frame::Site(s)),
            Frame::Body(1),
        );
        let mut d = Data::new(&m);
        d.qpos[0] = 0.7;
        forward(&m, &mut d);
        assert!((d.sensor(&m, "range").unwrap()[0] - 0.7).abs() < 1e-12);
        let p = d.sensor(&m, "top_in_body").unwrap();
        assert!((p[2] - 0.1).abs() < 1e-12 && p[0].abs() < 1e-12);
    }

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
