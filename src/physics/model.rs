/// Index of the world body. Every body has it
pub const WORLD: usize = 0;

#[derive(Debug, Copy, PartialEq, Clone)]
pub enum JointKind {
    Free,
    Ball,
    Hinge,
    Slide,
}

impl JointKind {
    pub fn nq(&self) -> usize {
        match self {
            JointKind::Free => 7,
            JointKind::Ball => 4,
            JointKind::Hinge | JointKind::Slide => 1,
        }
    }

    pub fn nv(&self) -> usize {
        match self {
            JointKind::Free => 6,
            JointKind::Ball => 3,
            JointKind::Hinge | JointKind::Slide => 1,
        }
    }
}

#[derive(Debug, Default, PartialEq, Clone)]
pub struct Bodies {
    pub name: Vec<String>,
    /// Parent body index, `None` only for the world body.
    pub parent: Vec<Option<usize>>,
    pub mass: Vec<f64>,
    pub pos: Vec<[f64; 3]>,
    pub quat: Vec<[f64; 4]>,
    pub ipos: Vec<[f64; 3]>,
    /// Orientation of the principal inertia axes in the body frame (`[w, x, y, z]`).
    pub iquat: Vec<[f64; 4]>,
    /// Principal moments of inertia about the centre of mass, along `iquat`'s axes.
    pub inertia: Vec<[f64; 3]>,
    /// First joint of each body; its joints are `jnt_adr..jnt_adr + jnt_num`.
    pub jnt_adr: Vec<usize>,
    pub jnt_num: Vec<usize>,
    /// First DOF of each body; its DOFs are `dof_adr..dof_adr + dof_num`.
    pub dof_adr: Vec<usize>,
    pub dof_num: Vec<usize>,
    /// Gravity compensation (MuJoCo's `gravcomp`): this fraction of the body's weight is
    /// cancelled by a force at its centre of mass (1 = floats; 0 by default). Goes into
    /// `qfrc_passive`, or `qfrc_actuator` for joints with `actgravcomp`.
    pub gravcomp: Vec<f64>,
    /// Where the body's frame as given (in MJCF) sits in its frame here, which turns about
    /// its joint (MJCF loading moves the frame to a joint away from the origin); zero for
    /// bodies built in code. Frame sensors of the body (`xbody`) report it.
    pub origin: Vec<[f64; 3]>,
    /// Mocap bodies (MuJoCo's `mocap`): moved by setting `data.mocap_pos`/`mocap_quat`
    /// instead of by forces. Their index into those, `None` for other bodies.
    pub mocap: Vec<Option<usize>>,
}

#[derive(Debug, PartialEq, Clone, Default)]
pub struct Joints {
    pub name: Vec<String>,
    pub kind: Vec<JointKind>,
    pub body: Vec<usize>,
    pub qpos_adr: Vec<usize>,
    pub dof_adr: Vec<usize>,
    pub axis: Vec<[f64; 3]>,
    /// Allowed position range `[lower, upper]`, if known (e.g. from a URDF or MJCF). Enforced
    /// as joint limits (a ball joint's by its rotation angle, up to `max(lower, upper)`);
    /// tasks also use it, e.g. to keep servo targets in range.
    pub range: Vec<Option<[f64; 2]>>,
    /// Constraint solver: how hard the limits are (MuJoCo's `solreflimit`, `solimplimit`)
    /// and how far before the limit they start (`margin`).
    pub limit_solref: Vec<[f64; 2]>,
    pub limit_solimp: Vec<[f64; 5]>,
    pub limit_margin: Vec<f64>,
    /// Gravity compensation reaches this joint through its actuators (MuJoCo's
    /// `actuatorgravcomp`): in `qfrc_actuator`, within `actfrcrange`, not `qfrc_passive`.
    pub actgravcomp: Vec<bool>,
    /// Limit on the total actuator force at this joint (MuJoCo's `actuatorfrcrange`,
    /// applied to its first DOF).
    pub actfrcrange: Vec<Option<[f64; 2]>>,
    /// Constraint solver: dry friction in the joint (N·m), MuJoCo's `frictionloss`, and
    /// how it is enforced (`solreffriction`, `solimpfriction`).
    pub frictionloss: Vec<f64>,
    pub friction_solref: Vec<[f64; 2]>,
    pub friction_solimp: Vec<[f64; 5]>,
    /// A spring in the joint (MuJoCo's `stiffness`): N·m/rad for hinges, N/m for slides.
    /// It pulls a hinge or slide towards `springref`, a ball or free joint towards its
    /// `qpos0` pose (set with `set_joint_spring`).
    pub stiffness: Vec<f64>,
    /// Where a hinge's or slide's spring is relaxed (MuJoCo's `springref`).
    pub springref: Vec<f64>,
    /// The value of a hinge or slide at which its body sits as built (MuJoCo's joint
    /// `ref`): the body turns by `qpos − ref`. 0 by default.
    pub reference: Vec<f64>,
    /// Where a hinge or ball joint turns, in its body's frame (MuJoCo's joint `pos`, made
    /// relative to the body origin). 0 by default: about the body origin.
    pub pos: Vec<[f64; 3]>,
}

/// MuJoCo's defaults for `solref` and `solimp`.
pub const SOLREF: [f64; 2] = [0.02, 1.0];
pub const SOLIMP: [f64; 5] = [0.9, 0.95, 0.001, 0.5, 2.0];

/// How a surface touches things, with the constraint solver (MuJoCo's geom contact
/// attributes). Two touching surfaces are mixed as MuJoCo does: the higher `priority` wins;
/// at equal priority friction takes the larger, condim the larger, solref/solimp the average,
/// and margins add.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Surface {
    /// Sliding, twisting (torsional) and rolling friction coefficients.
    pub friction: [f64; 3],
    /// 1 = frictionless, 3 = sliding friction, 4 = + twisting, 6 = + rolling.
    pub condim: usize,
    pub priority: i32,
    pub solref: [f64; 2],
    pub solimp: [f64; 5],
    /// Contacts start this far before the surfaces touch (m).
    pub margin: f64,
    /// Contacts are detected `gap` further out than `margin` but stay inactive until
    /// `margin` (MuJoCo's `gap`; for custom contact handling). 0 by default.
    pub gap: f64,
    /// MuJoCo's collision filter bits: two shapes can touch if `contype` of either shares a
    /// bit with `conaffinity` of the other.
    pub contype: u32,
    pub conaffinity: u32,
}

/// Two shapes that always touch, with their own contact parameters (MuJoCo's `<pair>`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ContactPair {
    pub pair: [crate::collision::Collider; 2],
    /// 1, 3, 4 or 6 (as `Surface::condim`).
    pub condim: usize,
    /// `[slide, slide, twist, roll, roll]`.
    pub friction: [f64; 5],
    pub solref: [f64; 2],
    pub solimp: [f64; 5],
    pub margin: f64,
    pub gap: f64,
}

impl ContactPair {
    /// A pair with MuJoCo's defaults for `<pair>` (they do not depend on the geoms):
    /// condim 3, friction `1 1 0.005 0.0001 0.0001`, the default solref and solimp, no
    /// margin or gap.
    pub fn with_defaults(pair: [crate::collision::Collider; 2]) -> Self {
        Self {
            pair,
            condim: 3,
            friction: [1.0, 1.0, 0.005, 0.0001, 0.0001],
            solref: SOLREF,
            solimp: SOLIMP,
            margin: 0.0,
            gap: 0.0,
        }
    }

    /// A pair with the parameters of its two surfaces as a contact between them would
    /// have: those of the higher-priority surface, else mixed (`max` friction and condim,
    /// averaged solref and solimp); the larger margin and gap.
    pub fn new(pair: [crate::collision::Collider; 2], a: &Surface, b: &Surface) -> Self {
        let m = crate::physics::constraint::mix(a, b);
        let f = m.friction;
        Self {
            pair,
            condim: m.condim,
            friction: [f[0], f[0], f[1], f[2], f[2]],
            solref: m.solref,
            solimp: m.solimp,
            margin: a.margin.max(b.margin),
            gap: a.gap.max(b.gap),
        }
    }
}

impl Default for Surface {
    fn default() -> Self {
        Self {
            friction: [1.0, 0.005, 0.0001],
            condim: 3,
            priority: 0,
            solref: SOLREF,
            solimp: SOLIMP,
            margin: 0.0,
            gap: 0.0,
            contype: 1,
            conaffinity: 1,
        }
    }
}

/// Which contact solver a collision shape is for. A box, capsule or cylinder on a moving
/// body is exact for the constraint solver (`Constraint`), and stood in for by spheres for
/// the penalty solver and GPU (`Penalty`), which only know spheres against boxes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum UsedBy {
    #[default]
    Both,
    Penalty,
    Constraint,
}

impl UsedBy {
    pub fn penalty(self) -> bool {
        self != UsedBy::Constraint
    }
    pub fn constraint(self) -> bool {
        self != UsedBy::Penalty
    }
}

/// Spheres attached to bodies: what touches the ground (e.g. feet).
#[derive(Debug, PartialEq, Clone, Default)]
pub struct Spheres {
    pub body: Vec<usize>,
    /// Centre in the body's frame.
    pub pos: Vec<[f64; 3]>,
    pub radius: Vec<f64>,
    /// How the sphere touches things with the constraint solver (see `Surface`).
    pub surface: Vec<Surface>,
    pub used_by: Vec<UsedBy>,
    /// When it was added, counting spheres and geoms together (from MJCF: MuJoCo's geom
    /// order, which orders contacts).
    pub order: Vec<usize>,
}

/// How contacts and joint limits push back.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Solver {
    /// A spring-damper at each contact and limit. Simple and fast, and what the GPU backend
    /// runs; contacts are springy and stiff ground needs a small timestep.
    Penalty,
    /// MuJoCo's soft constraints, solved together each step (see `constraint`). Contacts
    /// are firm at ordinary timesteps; friction is a cone. CPU only.
    Constraint(crate::physics::constraint::ConstraintOptions),
}

/// What kind of actuator it is (as MJCF names them). The behaviour is entirely in its
/// parameters (see `Actuators`); the kind is for reading and for the starting `ctrl`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ActuatorKind {
    /// A plain force: `ctrl` is the force (times `gain[0]`).
    Motor,
    /// A servo: `ctrl` is the target position (servos start holding the initial pose).
    Position,
    /// A velocity servo: `ctrl` is the target velocity.
    Velocity,
    /// A servo whose target position integrates `ctrl` (a target velocity).
    IntVelocity,
    /// A controllable damper: force `−kv · ctrl · velocity`.
    Damper,
    /// A pneumatic or hydraulic cylinder: pressure lags `ctrl` by a time constant.
    Cylinder,
    /// A muscle (MuJoCo's force-length-velocity model with activation dynamics).
    Muscle,
    /// Anything else in MuJoCo's general form.
    General,
    /// **Coming soon.** A DC motor (MuJoCo 4's `dcmotor`): voltage in, with winding
    /// resistance and inductance, back-EMF, cogging and LuGre friction.
    #[cfg(feature = "planned")]
    DcMotor,
    /// **Coming soon.** A PID servo (MuJoCo 4's `pid`): position and velocity setpoints,
    /// integral and slew-rate states.
    #[cfg(feature = "planned")]
    Pid,
    /// **Coming soon.** A geodesic servo on a ball or free joint's orientation (MuJoCo 4's
    /// `orientation` on an SO3 transmission): 3 or 4 controls (exponential map or quaternion).
    #[cfg(feature = "planned")]
    Orientation,
}

/// What an actuator drives.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Transmission {
    /// A hinge or slide joint.
    Joint(usize),
    /// A tendon (`tendon`).
    Tendon(usize),
    /// A force and torque at a site (see `SiteTrn`).
    Site(SiteTrn),
    /// Adhesion of a body (MuJoCo's `mjTRN_BODY`): pulls it along the normals of its
    /// contacts (their average; length 0). Needs contacts found before actuation.
    Body(usize),
    /// **Coming soon.** A ball or free joint driven about an axis given in its parent's
    /// frame (MuJoCo's `jointinparent`).
    #[cfg(feature = "planned")]
    JointInParent(usize),
    /// **Coming soon.** A slider-crank linkage (MuJoCo's `slidercrank`): a slider site pushed
    /// along its z axis by a rod of length `rod` to a crank site.
    #[cfg(feature = "planned")]
    SliderCrank {
        slider: usize,
        crank: usize,
        rod: f64,
    },
    /// **Coming soon.** Torque on the relative orientation of a ball or free joint (MuJoCo's
    /// `mjTRN_SO3`, 3 force outputs), for `ActuatorKind::Orientation`.
    #[cfg(feature = "planned")]
    So3(usize),
}

/// A site transmission (MuJoCo's `mjTRN_SITE`): the actuator pushes with force `gear[..3]`
/// and torque `gear[3..]`, in the site's frame, per unit of force. With a `refsite`, its
/// length is the site's position and rotation relative to the reference site (in that
/// frame, dotted with the gear) and the push acts between the two; without one, the
/// length is 0 (thrusters, propellers).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SiteTrn {
    pub site: usize,
    pub refsite: Option<usize>,
    pub gear: [f64; 6],
}

/// How an actuator's internal state, its activation `act`, evolves (MuJoCo's `dyntype`).
/// Actuators with state use `act` instead of `ctrl` as their input.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ActuatorDyn {
    /// No state: the force follows `ctrl` at once.
    None,
    /// `act' = ctrl`: the actuator integrates its input.
    Integrator,
    /// `act' = (ctrl − act) / tau`: a first-order lag (integrated like the rest).
    Filter(f64),
    /// The same lag, integrated exactly.
    FilterExact(f64),
    /// Muscle activation: time constants `[activation, deactivation, smoothing width]`.
    Muscle([f64; 3]),
    /// **Coming soon.** DC motor electrical dynamics (MuJoCo's `mjDYN_DCMOTOR`; parameters in
    /// MuJoCo's `dynprm` layout).
    #[cfg(feature = "planned")]
    DcMotor([f64; 10]),
    /// **Coming soon.** PID controller states, slew and integral (MuJoCo's `mjDYN_PID`).
    #[cfg(feature = "planned")]
    Pid([f64; 10]),
    /// **Coming soon.** Dynamics from a plugin (MuJoCo's `mjDYN_USER` / `mjcb_act_dyn`).
    #[cfg(feature = "planned")]
    User(usize),
}

/// A muscle's force-length-velocity curves (MuJoCo's muscle model): peak force `force`
/// (negative: `scale / acc0`, from how easily the muscle moves the model), operating length
/// `range` of the normalized length, curve shape `lmin`, `lmax`, `vmax`, `fpmax`, `fvmax`,
/// and the actuator lengths it spans, `lengthrange`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Muscle {
    pub range: [f64; 2],
    pub force: f64,
    pub scale: f64,
    pub lmin: f64,
    pub lmax: f64,
    pub vmax: f64,
    pub fpmax: f64,
    pub fvmax: f64,
    pub lengthrange: [f64; 2],
}

impl Default for Muscle {
    fn default() -> Self {
        Self {
            range: [0.75, 1.05],
            force: -1.0,
            scale: 200.0,
            lmin: 0.5,
            lmax: 1.6,
            vmax: 1.5,
            fpmax: 1.3,
            fvmax: 1.2,
            lengthrange: [0.0, 0.0],
        }
    }
}

/// An electric motor's torque–speed limit (its back-EMF line), in actuator units: turning
/// at speed `v` it can push along the motion with at most `peak · (1 − |v| / speed)`, and
/// against it (braking) with `peak`. Real motors fade this way; `forcerange` alone does
/// not (MuJoCo has no such limit built in).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TorqueSpeed {
    /// Most force at standstill (stall torque, or the driver's current limit).
    pub peak: f64,
    /// Speed at which no force is left (no-load speed).
    pub speed: f64,
}

impl TorqueSpeed {
    /// The most force available along `force`'s direction at velocity `v`.
    pub fn cap(&self, force: f64, v: f64) -> f64 {
        if force * v > 0.0 {
            self.peak * (1.0 - v.abs() / self.speed).max(0.0)
        } else {
            self.peak
        }
    }
}

/// One actuator, for `Model::add_actuator` (fields as in `Actuators`). The default is a
/// motor with gain 1 and no limits.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ActuatorDesc {
    pub kind: ActuatorKind,
    pub gear: f64,
    pub gain: [f64; 3],
    pub bias: [f64; 3],
    pub muscle: Option<Muscle>,
    pub dynamics: ActuatorDyn,
    pub ctrlrange: Option<[f64; 2]>,
    pub forcerange: Option<[f64; 2]>,
    pub actrange: Option<[f64; 2]>,
    pub actearly: bool,
    pub torque_speed: Option<TorqueSpeed>,
}

impl Default for ActuatorDesc {
    fn default() -> Self {
        Self {
            kind: ActuatorKind::Motor,
            gear: 1.0,
            gain: [1.0, 0.0, 0.0],
            bias: [0.0; 3],
            muscle: None,
            dynamics: ActuatorDyn::None,
            ctrlrange: None,
            forcerange: None,
            actrange: None,
            actearly: false,
            torque_speed: None,
        }
    }
}

/// Actuators, in MuJoCo's general form. With the actuator's length `l = gear · q` and
/// velocity `v = gear · q̇` (`q`: the joint position, or the tendon length) and its input `u`
/// (`ctrl` clamped to `ctrlrange`, or the activation `act` if it has `dynamics`):
///
/// `force = (gain[0] + gain[1]·l + gain[2]·v) · u + bias[0] + bias[1]·l + bias[2]·v`,
///
/// clamped to `forcerange`, and the joint (or tendon) feels `gear · force`. A motor has
/// `gain = [k, 0, 0]`; a position servo `gain = [kp, 0, 0]`, `bias = [0, −kp, −kv]`. A
/// `muscle` replaces gain and bias with its curves.
#[derive(Debug, PartialEq, Clone, Default)]
pub struct Actuators {
    pub kind: Vec<ActuatorKind>,
    /// The joint driven, or `usize::MAX` for a tendon actuator.
    pub joint: Vec<usize>,
    /// `Some(t)`: the actuator pulls on tendon `t` instead.
    pub tendon: Vec<Option<usize>>,
    /// Site transmissions (their gear is there; `gear` is then 1).
    pub site: Vec<Option<SiteTrn>>,
    /// Body (adhesion) transmissions.
    pub body: Vec<Option<usize>>,
    pub gear: Vec<f64>,
    pub gain: Vec<[f64; 3]>,
    pub bias: Vec<[f64; 3]>,
    pub muscle: Vec<Option<Muscle>>,
    pub dynamics: Vec<ActuatorDyn>,
    pub ctrlrange: Vec<Option<[f64; 2]>>,
    pub forcerange: Vec<Option<[f64; 2]>>,
    /// Limits on the activation.
    pub actrange: Vec<Option<[f64; 2]>>,
    /// Use the activation after this step's update (no one-step delay).
    pub actearly: Vec<bool>,
    /// Motor torque–speed limits (`TorqueSpeed`), after `forcerange`.
    pub torque_speed: Vec<Option<TorqueSpeed>>,
    /// Play in the gearbox (backlash), in the transmission's units (rad for a hinge, gear
    /// 1); 0 = none. See `Model::set_backlash`.
    pub backlash: Vec<f64>,
}

impl Actuators {
    /// Number of activation states (length of `Data::act`).
    pub fn na(&self) -> usize {
        self.dynamics
            .iter()
            .filter(|d| **d != ActuatorDyn::None)
            .count()
    }

    /// Index of actuator `i`'s activation in `Data::act`, if it has one.
    pub fn act_adr(&self, i: usize) -> Option<usize> {
        (self.dynamics[i] != ActuatorDyn::None).then(|| {
            self.dynamics[..i]
                .iter()
                .filter(|d| **d != ActuatorDyn::None)
                .count()
        })
    }

    /// What actuator `i` drives.
    pub fn transmission(&self, i: usize) -> Transmission {
        if let Some(s) = self.site[i] {
            return Transmission::Site(s);
        }
        if let Some(b) = self.body[i] {
            return Transmission::Body(b);
        }
        match self.tendon[i] {
            Some(t) => Transmission::Tendon(t),
            None => Transmission::Joint(self.joint[i]),
        }
    }
}

/// How `step` moves time forward (MuJoCo's integrators).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Integrator {
    /// Semi-implicit Euler, with joint damping taken implicitly (MuJoCo's default).
    Euler,
    /// Also every velocity-dependent force: actuator damping (servo `kv`), tendon damping,
    /// and the gyroscopic torque of free bodies. Stable with stiff servos at large time
    /// steps; this library's default for models built in code.
    ImplicitFast,
    /// Classic 4th-order Runge-Kutta: accurate for smooth motion, fully explicit.
    RK4,
    /// Like `ImplicitFast`, plus the Coriolis and centrifugal forces taken implicitly
    /// (MuJoCo's `implicit`): the most stable for fast-spinning, many-jointed systems. Its
    /// matrix is not symmetric, so it is factored as `LU` (along the tree, no fill-in).
    Implicit,
    /// **Coming soon.** MuJoCo 4's `discrete` integrator: the step as a discrete map, the
    /// constraint problem solved in the effective (implicit) metric; with IPC contact for
    /// flexes (`Flags::ipc`).
    #[cfg(feature = "planned")]
    Discrete,
}

/// A flat ground at `z = height`, with soft "penalty" contact.
/// A sphere sinking in by depth `d` at downward speed `v` gets pushed up with
/// `stiffness * d + damping * v` (never pulling down), plus friction of at most `friction` × that.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GroundContact {
    pub height: f64,
    /// N/m. Higher = harder ground, but needs a smaller timestep.
    pub stiffness: f64,
    /// N·s/m. Stops bouncing.
    pub damping: f64,
    /// Coulomb friction coefficient μ.
    pub friction: f64,
    /// Below this sliding speed (m/s) friction fades smoothly to zero, which keeps it stable.
    pub slip_velocity: f64,
    /// For the constraint solver (stiffness, damping, friction and slip_velocity above are
    /// the penalty solver's).
    pub surface: Surface,
}

impl Default for GroundContact {
    fn default() -> Self {
        Self {
            height: 0.0,
            stiffness: 2e4,
            damping: 300.0,
            friction: 1.0,
            slip_velocity: 0.01,
            surface: Surface::default(),
        }
    }
}

/// Shape of a geom. Every solver handles boxes and heightfields; spheres, capsules and
/// cylinders are for the constraint solver (`UsedBy::Constraint`).
#[derive(Debug, Clone, PartialEq)]
pub enum GeomShape {
    /// An infinite plane through the geom frame's origin, its normal along the local z axis:
    /// a tilted floor, a ramp, a wall. `half` is only how much of it to draw (0: a lot).
    /// Only on bodies that do not move by forces (the world, or a mocap body), as in MuJoCo.
    /// (`Model::ground` is the plain level floor.)
    Plane {
        half: [f64; 2],
    },
    /// A box with these half sizes, centred on the geom frame.
    Box {
        half: [f64; 3],
    },
    Sphere {
        radius: f64,
    },
    /// Along the local z axis, centred; `half_length` excludes the round ends (MuJoCo's size).
    Capsule {
        radius: f64,
        half_length: f64,
    },
    /// Along the local z axis, centred.
    Cylinder {
        radius: f64,
        half_length: f64,
    },
    /// Semi-axes along the local x, y, z axes.
    Ellipsoid {
        radii: [f64; 3],
    },
    /// A height grid: `heights[iy * nx + ix]` is the surface height at
    /// `(ix · cell, iy · cell)` relative to the geom frame's origin (its rotation is ignored).
    /// Smoothly interpolated in between: for rough or hilly ground. Only on the world body.
    Heightfield {
        nx: usize,
        ny: usize,
        cell: f64,
        heights: Vec<f64>,
    },
    /// The convex hull of a mesh (see `mesh::ConvexMesh`), whose vertices are given in the
    /// geom frame. Constraint solver only.
    Mesh(std::sync::Arc<crate::collision::mesh::ConvexMesh>),
    /// MuJoCo's heightfield (see `hfield::HField`): exact prism collision, constraint
    /// solver only. Unlike `Heightfield` it is centred on the geom and follows its rotation.
    HField(std::sync::Arc<crate::collision::hfield::HField>),
    /// **Coming soon.** A shape given by a signed distance function from a plugin
    /// (`physics::plugin::Sdf`; MuJoCo's `mjGEOM_SDF`), collided by gradient descent as
    /// MuJoCo does.
    #[cfg(feature = "planned")]
    Sdf(usize),
}

/// Geometry collision spheres can touch. On the world body it is static terrain (stairs,
/// ramps, walls, hills); on a moving body it is a solid object, e.g. a box to push.
#[derive(Debug, PartialEq, Clone, Default)]
pub struct Geoms {
    pub body: Vec<usize>,
    pub pos: Vec<[f64; 3]>,
    pub quat: Vec<[f64; 4]>,
    pub shape: Vec<GeomShape>,
    /// RGBA colour for the viewer.
    pub rgba: Vec<[f32; 4]>,
    /// How it touches things with the constraint solver.
    pub surface: Vec<Surface>,
    pub used_by: Vec<UsedBy>,
    /// When it was added, counting spheres and geoms together (see `Spheres::order`).
    pub order: Vec<usize>,
}

/// What a visual looks like. Visuals are only drawn, never simulated.
#[derive(Debug, Clone, PartialEq)]
pub enum VisualShape {
    Box {
        half: [f64; 3],
    },
    Sphere {
        radius: f64,
    },
    /// Along the local z axis, centred.
    Cylinder {
        radius: f64,
        length: f64,
    },
    /// Along the local z axis, centred; `length` excludes the round ends.
    Capsule {
        radius: f64,
        length: f64,
    },
    /// A mesh file (`.stl`, `.obj`, `.glb`, `.gltf`, `.dae`), scaled per axis.
    Mesh {
        path: String,
        scale: [f64; 3],
    },
}

/// How each body looks in the viewer (e.g. the meshes of a URDF).
#[derive(Debug, PartialEq, Clone, Default)]
pub struct Visuals {
    pub body: Vec<usize>,
    pub pos: Vec<[f64; 3]>,
    pub quat: Vec<[f64; 4]>,
    pub shape: Vec<VisualShape>,
    pub rgba: Vec<[f32; 4]>,
}

/// What an equality constraint holds together (MuJoCo's `<equality>` elements).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EqualityKind {
    /// A point of body 1 stays on a point of body 2: a ball joint closing a loop.
    Connect,
    /// Body 2 keeps its pose relative to body 1 (position and orientation).
    Weld,
    /// Joint 1 follows a polynomial of joint 2 (or stays at its `qpos0` offset alone).
    Joint,
    /// The same for tendon lengths (offsets from their length at `qpos0`).
    Tendon,
    /// **Coming soon.** Every edge of a flex keeps its length (MuJoCo's `mjEQ_FLEX`).
    #[cfg(feature = "planned")]
    Flex,
    /// **Coming soon.** Strain of a trilinear or quadratic flex held (MuJoCo's
    /// `mjEQ_FLEXSTRAIN`, B-bar).
    #[cfg(feature = "planned")]
    FlexStrain,
}

/// Equality constraints, one entry per constraint. `data` has MuJoCo's `eq_data` layout:
/// - connect: anchor in body 1's frame, then (computed at `qpos0`) the same point in body 2's;
/// - weld: anchor in body 2's frame, body 2's position and orientation (quaternion) relative
///   to body 1, torque scale; with `relpose_from_qpos0` the relative pose is taken from the
///   starting pose;
/// - joint: polynomial coefficients `c0..c4`: `q1 − q1₀ = c0 + c1·d + … + c4·d⁴`,
///   `d = q2 − q2₀`; tendon: the same with tendon lengths.
#[derive(Debug, Default, Clone, PartialEq)]
pub struct Equalities {
    pub name: Vec<String>,
    pub kind: Vec<EqualityKind>,
    /// Bodies (connect, weld; world = 0), joints (joint) or tendons (tendon).
    pub obj1: Vec<usize>,
    /// Second body, joint or tendon; `None` for a joint or tendon held on its own.
    pub obj2: Vec<Option<usize>>,
    pub data: Vec<[f64; 11]>,
    pub relpose_from_qpos0: Vec<bool>,
    /// Between sites (MuJoCo's site semantics): both anchors are given (not completed in
    /// the starting pose); for a weld, `data[6..10]` is site 1's orientation in body 1 and
    /// `frame2` site 2's in body 2, and the two site frames are held aligned.
    pub sites: Vec<bool>,
    /// Orientation on body 2's side of a weld (identity between bodies).
    pub frame2: Vec<[f64; 4]>,
    pub active: Vec<bool>,
    pub solref: Vec<[f64; 2]>,
    pub solimp: Vec<[f64; 5]>,
}

impl Equalities {
    pub fn len(&self) -> usize {
        self.kind.len()
    }

    pub fn is_empty(&self) -> bool {
        self.kind.is_empty()
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct Model {
    pub timestep: f64,
    pub gravity: [f64; 3],
    pub bodies: Bodies,
    pub joints: Joints,
    pub spheres: Spheres,
    pub actuators: Actuators,
    /// Ground plane, if any.
    pub ground: Option<GroundContact>,
    /// Terrain and objects that spheres can touch (see `Geoms`). They use the ground's
    /// stiffness, damping and friction (or the defaults if there is no ground).
    pub geoms: Geoms,
    /// What the viewer draws for each body.
    pub visuals: Visuals,
    /// Named frames on bodies, for sensors (see `sensor`).
    pub sites: crate::physics::sensor::Sites,
    /// Cameras, each on a site (see `camera`).
    pub cameras: crate::physics::camera::Cameras,
    /// What gets measured into `Data::sensordata` (see `sensor`).
    pub sensors: crate::physics::sensor::Sensors,
    /// Constraints that hold bodies or joints together: closed loops, welded parts, coupled
    /// joints (see `Equalities`). Enforced by the constraint solver only.
    pub equalities: Equalities,
    /// Tendons (see `tendon`).
    pub tendons: crate::physics::tendon::Tendons,
    /// How fast joints are pushed back inside their `range` (s). Smaller = stiffer stops.
    pub limit_timeconst: f64,
    /// The magnetic field magnetometers measure (world frame; MuJoCo's default).
    pub magnetic: [f64; 3],
    /// How `step` moves time forward (see `Integrator`).
    pub integrator: Integrator,
    /// Euler takes joint damping implicitly (MuJoCo's `eulerdamp` flag, on by default).
    pub euler_damping: bool,
    /// The fluid the world is in: drag, lift, added mass (see `fluid`). None by default.
    pub fluid: crate::physics::fluid::Fluid,
    /// How contacts and joint limits are resolved (see `Solver`).
    pub solver: Solver,
    /// Let one robot's collision spheres touch each other (never a parent and its child).
    /// Off by default: it costs time, and most robots are designed not to self-collide.
    /// Spheres of *different* robots and objects always touch (see
    /// `collision::sphere_pairs`).
    pub self_collision: bool,
    /// Body pairs that never touch each other (MuJoCo's `<contact><exclude>`), each stored
    /// as `[smaller, larger]`. Explicit `contact_pairs` still apply.
    pub contact_exclude: Vec<[usize; 2]>,
    /// Shape pairs always tested for contact, whatever their `contype`/`conaffinity`, the
    /// bodies they are on or `contact_exclude`, with their own contact parameters
    /// (MuJoCo's `<contact><pair>`). Constraint solver only.
    pub contact_pairs: Vec<ContactPair>,
    /// Starting joint positions used by `Data::new` (length `nq`). Edit to change the initial pose.
    pub qpos0: Vec<f64>,
    /// Damping per DOF: adds a force `-dof_damping * qvel` (length `nv`).
    pub dof_damping: Vec<f64>,
    /// Armature per DOF (length `nv`): extra inertia added to the mass matrix diagonal, as
    /// MuJoCo does. Models the spinning rotor of a geared motor (rotor inertia × gear²).
    pub dof_armature: Vec<f64>,
    /// For each velocity DOF, the body it moves (length `nv`).
    pub dof_body: Vec<usize>,
    /// For each DOF, the next DOF up the tree towards the root (`None` at the root).
    /// Always smaller than the DOF itself, which is what makes the sparse solver work.
    pub dof_parent: Vec<Option<usize>>,
    nq: usize,
    nv: usize,
}

impl Model {
    pub fn new(timestep: f64) -> Self {
        assert!(timestep > 0.0, "timestep must be positive");

        let mut model = Self {
            timestep,
            gravity: [0.0, 0.0, -9.81],
            bodies: Bodies::default(),
            joints: Joints::default(),
            spheres: Spheres::default(),
            actuators: Actuators::default(),
            ground: None,
            geoms: Geoms::default(),
            visuals: Visuals::default(),
            sites: Default::default(),
            cameras: Default::default(),
            sensors: Default::default(),
            equalities: Equalities::default(),
            tendons: Default::default(),
            limit_timeconst: 0.02,
            magnetic: [0.0, -0.5, 0.0],
            integrator: Integrator::ImplicitFast,
            euler_damping: true,
            fluid: Default::default(),
            self_collision: false,
            contact_exclude: Vec::new(),
            contact_pairs: Vec::new(),
            solver: Solver::Penalty,
            qpos0: Vec::new(),
            dof_damping: Vec::new(),
            dof_armature: Vec::new(),
            dof_body: Vec::new(),
            dof_parent: Vec::new(),
            nq: 0,
            nv: 0,
        };
        model.push_body("world", None, BodyDesc::default());
        model
    }

    /// Number of bodies including the world body.
    pub fn nbody(&self) -> usize {
        self.bodies.name.len()
    }

    /// Number of mocap bodies (`set_mocap`).
    pub fn nmocap(&self) -> usize {
        self.bodies.mocap.iter().flatten().count()
    }

    /// Make `body` a mocap body: placed each step wherever `data.mocap_pos[id]` and
    /// `data.mocap_quat[id]` say (they start at the body's own `pos`/`quat`), as a
    /// motion-capture marker or a hand guiding a robot through an equality constraint.
    /// It is not moved by forces but pushes what it touches. Like MuJoCo, it must be a
    /// child of the world without joints (its children may have joints). Returns its id.
    pub fn set_mocap(&mut self, body: usize) -> usize {
        assert!(
            body != WORLD && self.bodies.parent[body] == Some(WORLD),
            "a mocap body must be a child of the world"
        );
        assert!(self.bodies.jnt_num[body] == 0, "a mocap body has no joints");
        if let Some(id) = self.bodies.mocap[body] {
            return id;
        }
        // Ids in body order, as MuJoCo numbers them.
        let id = self.bodies.mocap[..body].iter().flatten().count();
        for m in self.bodies.mocap[body + 1..].iter_mut().flatten() {
            *m += 1;
        }
        self.bodies.mocap[body] = Some(id);
        id
    }

    /// Number of joints
    pub fn njoints(&self) -> usize {
        self.joints.kind.len()
    }

    ///Total number of position values (length of qpos)
    pub fn nq(&self) -> usize {
        self.nq
    }

    ///Total number of velocity values (length of qvel)
    pub fn nv(&self) -> usize {
        self.nv
    }

    /// The joints of `body`.
    pub fn body_joints(&self, body: usize) -> std::ops::Range<usize> {
        let adr = self.bodies.jnt_adr[body];
        adr..adr + self.bodies.jnt_num[body]
    }

    /// The velocity DOFs of `body`.
    pub fn body_dofs(&self, body: usize) -> std::ops::Range<usize> {
        let adr = self.bodies.dof_adr[body];
        adr..adr + self.bodies.dof_num[body]
    }

    /// Index of the body called `name`.
    pub fn body_id(&self, name: &str) -> Option<usize> {
        self.bodies.name.iter().position(|n| n == name)
    }

    pub(crate) fn push_equality(
        &mut self,
        kind: EqualityKind,
        obj1: usize,
        obj2: Option<usize>,
        data: [f64; 11],
    ) -> usize {
        let e = &mut self.equalities;
        e.name.push(String::new());
        e.kind.push(kind);
        e.obj1.push(obj1);
        e.obj2.push(obj2);
        e.data.push(data);
        e.relpose_from_qpos0.push(false);
        e.sites.push(false);
        e.frame2.push([1.0, 0.0, 0.0, 0.0]);
        e.active.push(true);
        e.solref.push([0.02, 1.0]);
        e.solimp.push([0.9, 0.95, 0.001, 0.5, 2.0]);
        e.kind.len() - 1
    }

    /// Keep point `anchor` (in `body1`'s frame) of `body1` on the point of `body2` where it
    /// is in the starting pose (`qpos0`): a ball joint, e.g. to close a four-bar linkage.
    pub fn add_connect(&mut self, body1: usize, body2: usize, anchor: [f64; 3]) -> usize {
        assert!(body1 < self.nbody() && body2 < self.nbody());
        let mut data = [0.0; 11];
        data[..3].copy_from_slice(&anchor);
        data[10] = 1.0;
        self.push_equality(EqualityKind::Connect, body1, Some(body2), data)
    }

    /// Connect two sites (a ball joint between them): site 2 is held on site 1.
    pub fn add_connect_sites(&mut self, site1: usize, site2: usize) -> usize {
        let s = &self.sites;
        let mut data = [0.0; 11];
        data[..3].copy_from_slice(&s.pos[site1]);
        data[3..6].copy_from_slice(&s.pos[site2]);
        data[10] = 1.0;
        let (b1, b2) = (s.body[site1], s.body[site2]);
        let e = self.push_equality(EqualityKind::Connect, b1, Some(b2), data);
        self.equalities.sites[e] = true;
        e
    }

    /// Weld two sites: their frames are held together (position and orientation).
    pub fn add_weld_sites(&mut self, site1: usize, site2: usize, torquescale: f64) -> usize {
        let s = &self.sites;
        let mut data = [0.0; 11];
        data[..3].copy_from_slice(&s.pos[site2]);
        data[3..6].copy_from_slice(&s.pos[site1]);
        data[6..10].copy_from_slice(&normalize(s.quat[site1]));
        data[10] = torquescale;
        let (b1, b2, q2) = (s.body[site1], s.body[site2], normalize(s.quat[site2]));
        let e = self.push_equality(EqualityKind::Weld, b1, Some(b2), data);
        self.equalities.sites[e] = true;
        self.equalities.frame2[e] = q2;
        e
    }

    /// Weld `body2` to `body1`: keep their relative pose, `relpose` (position, quaternion of
    /// body 2 in body 1's frame) or, if `None`, the one they have in the starting pose.
    /// `anchor` (body 2's frame) is the point whose position is held; `torquescale` weighs
    /// orientation against position (MuJoCo's default 1).
    pub fn add_weld(
        &mut self,
        body1: usize,
        body2: usize,
        relpose: Option<([f64; 3], [f64; 4])>,
        anchor: [f64; 3],
        torquescale: f64,
    ) -> usize {
        assert!(body1 < self.nbody() && body2 < self.nbody());
        let mut data = [0.0; 11];
        data[..3].copy_from_slice(&anchor);
        if let Some((p, q)) = relpose {
            data[3..6].copy_from_slice(&p);
            data[6..10].copy_from_slice(&normalize(q));
        }
        data[10] = torquescale;
        let e = self.push_equality(EqualityKind::Weld, body1, Some(body2), data);
        self.equalities.relpose_from_qpos0[e] = relpose.is_none();
        e
    }

    /// Couple hinge or slide `joint1` to `joint2`: `q1 − q1₀ = c0 + c1·d + c2·d² + c3·d³ +
    /// c4·d⁴` with `d = q2 − q2₀` (e.g. `[0, 1, 0, 0, 0]` makes them turn together). With no
    /// `joint2`, joint 1 is held at `q1₀ + c0`.
    pub fn add_joint_coupling(
        &mut self,
        joint1: usize,
        joint2: Option<usize>,
        polycoef: [f64; 5],
    ) -> usize {
        for j in std::iter::once(joint1).chain(joint2) {
            assert!(
                matches!(self.joints.kind[j], JointKind::Hinge | JointKind::Slide),
                "joint couplings need hinge or slide joints"
            );
        }
        let mut data = [0.0; 11];
        data[..5].copy_from_slice(&polycoef);
        self.push_equality(EqualityKind::Joint, joint1, joint2, data)
    }

    /// Index of the joint called `name`.
    pub fn joint_id(&self, name: &str) -> Option<usize> {
        self.joints.name.iter().position(|n| n == name)
    }

    /// Index of the actuator driving joint `jnt`, if any.
    pub fn joint_actuator(&self, jnt: usize) -> Option<usize> {
        self.actuators.joint.iter().position(|&j| j == jnt)
    }

    /// Rename joint `jnt` (joints are named after their body by default).
    pub fn set_joint_name(&mut self, jnt: usize, name: &str) {
        self.joints.name[jnt] = name.to_string();
    }

    /// Record the allowed range of a hinge/slide joint (see `Joints::range`). For a ball
    /// joint, the largest rotation angle away from its reference orientation is
    /// `max(lower, upper)` (radians, as MuJoCo); enforced by the constraint solver only.
    pub fn set_joint_range(&mut self, jnt: usize, lower: f64, upper: f64) {
        assert!(lower <= upper, "joint range must have lower <= upper");
        self.joints.range[jnt] = Some([lower, upper]);
    }

    /// Add a body attached to the parent and returns its index
    pub fn add_body(&mut self, name: &str, parent: usize, desc: BodyDesc) -> usize {
        assert!(parent < self.nbody(), "parent body {parent} does not exist");
        assert!(desc.mass >= 0.0, "mass must not be negative");
        assert!(
            desc.inertia.iter().all(|&i| i >= 0.0),
            "inertia must not be negative"
        );

        self.push_body(name, Some(parent), desc);

        self.nbody() - 1
    }

    pub fn add_joint(&mut self, body: usize, kind: JointKind, axis: [f64; 3]) -> usize {
        assert!(body != WORLD, "The world body cannot have a joint");
        assert!(
            self.bodies.mocap.get(body).is_none_or(Option::is_none),
            "a mocap body cannot have a joint"
        );
        assert!(body < self.nbody(), "body {body} does not exist");
        if kind == JointKind::Free {
            assert!(
                self.bodies.parent[body] == Some(WORLD),
                "a free joint's body must be a child of the world"
            );
        }
        // Keeping joints in body order means DOFs are numbered from the root outwards.
        if let Some(&last) = self.joints.body.last() {
            assert!(
                body >= last,
                "joints must be added in body order: body {body} comes before body {last}, which already has a joint"
            );
        }

        // Where this joint's DOFs hang in the tree: below the last DOF of this body,
        // or else below the last DOF of the nearest ancestor that has any.
        let above = self.body_last_dof(body);
        for k in 0..kind.nv() {
            self.dof_parent
                .push(if k == 0 { above } else { Some(self.nv + k - 1) });
        }

        let bodies = &mut self.bodies;
        if bodies.jnt_num[body] == 0 {
            bodies.jnt_adr[body] = self.joints.kind.len();
            bodies.dof_adr[body] = self.nv;
        }
        bodies.jnt_num[body] += 1;
        bodies.dof_num[body] += kind.nv();

        // Default name: the body's name, plus a number if the body has several joints.
        let n = self.bodies.jnt_num[body];
        let name = match n {
            1 => self.bodies.name[body].clone(),
            _ => format!("{}_{}", self.bodies.name[body], n - 1),
        };
        self.joints.name.push(name);
        self.joints.range.push(None);
        self.joints.limit_solref.push(SOLREF);
        self.joints.limit_solimp.push(SOLIMP);
        self.joints.limit_margin.push(0.0);
        self.joints.actgravcomp.push(false);
        self.joints.actfrcrange.push(None);
        self.joints.frictionloss.push(0.0);
        self.joints.friction_solref.push(SOLREF);
        self.joints.friction_solimp.push(SOLIMP);
        self.joints.stiffness.push(0.0);
        self.joints.springref.push(0.0);
        self.joints.reference.push(0.0);
        self.joints.pos.push([0.0; 3]);
        self.joints.kind.push(kind);
        self.joints.body.push(body);
        // This joints value starts where the previous joint ended.
        self.joints.qpos_adr.push(self.nq);
        self.joints.dof_adr.push(self.nv);
        self.joints.axis.push(normalize(axis));

        // Default pose: zero, except quaternions start at identity.
        match kind {
            JointKind::Free => self.qpos0.extend([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]),
            JointKind::Ball => self.qpos0.extend([1.0, 0.0, 0.0, 0.0]),
            JointKind::Hinge | JointKind::Slide => self.qpos0.push(0.0),
        }
        self.nq += kind.nq();
        self.nv += kind.nv();
        self.dof_body.extend(std::iter::repeat_n(body, kind.nv()));
        self.dof_damping.extend(std::iter::repeat_n(0.0, kind.nv()));
        self.dof_armature
            .extend(std::iter::repeat_n(0.0, kind.nv()));

        self.njoints() - 1
    }

    /// Number of actuators (length of `Data::ctrl`).
    pub fn nu(&self) -> usize {
        self.actuators.joint.len()
    }

    /// Add an actuator on a hinge/slide joint or a tendon. Returns its index in
    /// `Data::ctrl`.
    pub fn add_actuator(&mut self, target: Transmission, desc: ActuatorDesc) -> usize {
        let joint = match target {
            Transmission::Joint(jnt) => {
                assert!(
                    matches!(self.joints.kind[jnt], JointKind::Hinge | JointKind::Slide),
                    "actuators only drive hinge or slide joints"
                );
                jnt
            }
            Transmission::Tendon(t) => {
                assert!(t < self.tendons.len(), "no tendon {t}");
                usize::MAX
            }
            Transmission::Site(s) => {
                let ns = self.sites.name.len();
                assert!(
                    s.site < ns && s.refsite.is_none_or(|r| r < ns),
                    "no such site"
                );
                usize::MAX
            }
            Transmission::Body(b) => {
                assert!(b < self.nbody(), "no body {b}");
                usize::MAX
            }
            #[cfg(feature = "planned")]
            _ => crate::planned::not_yet("this transmission"),
        };
        for r in [desc.ctrlrange, desc.forcerange, desc.actrange]
            .into_iter()
            .flatten()
        {
            assert!(r[0] <= r[1], "a range must have lo <= hi");
        }
        let a = &mut self.actuators;
        a.kind.push(desc.kind);
        a.joint.push(joint);
        a.tendon.push(match target {
            Transmission::Tendon(t) => Some(t),
            _ => None,
        });
        a.site.push(match target {
            Transmission::Site(s) => Some(s),
            _ => None,
        });
        a.body.push(match target {
            Transmission::Body(b) => Some(b),
            _ => None,
        });
        a.gear.push(match target {
            Transmission::Site(_) | Transmission::Body(_) => 1.0,
            _ => desc.gear,
        });
        a.gain.push(desc.gain);
        a.bias.push(desc.bias);
        a.muscle.push(desc.muscle);
        a.dynamics.push(desc.dynamics);
        a.ctrlrange.push(desc.ctrlrange);
        a.forcerange.push(desc.forcerange);
        a.actrange.push(desc.actrange);
        a.actearly.push(desc.actearly);
        a.torque_speed.push(desc.torque_speed);
        a.backlash.push(0.0);
        a.kind.len() - 1
    }

    /// Give actuator `i` a motor's torque–speed limit (see `TorqueSpeed`): `peak` force at
    /// standstill, none left at `speed` (both in actuator units: N·m and rad/s for a hinge
    /// with gear 1).
    pub fn set_torque_speed(&mut self, i: usize, peak: f64, speed: f64) {
        assert!(
            peak > 0.0 && speed > 0.0,
            "a torque-speed limit needs peak > 0 and speed > 0"
        );
        self.actuators.torque_speed[i] = Some(TorqueSpeed { peak, speed });
    }

    /// Give actuator `i` a gearbox with `play` of backlash (total, in the transmission's
    /// units: rad for a hinge with gear 1). The motor is taken as light, as real ones
    /// behind a gearbox:
    ///
    /// - a **servo** (position-type: force falls as length grows, e.g.
    ///   `add_position_actuator`, MJCF `<position>`) rests where its own force vanishes
    ///   while that is inside the gap, so nothing reaches the joint; otherwise it presses on
    ///   the nearer side. Its force is `kp · deadzone(target − q, play/2) − kd · q̇`: a held
    ///   arm sags by half the play, and when the load reverses the joint swings across the
    ///   gap before the servo catches it.
    /// - a **torque motor** passes its force on whole (a light motor crosses the gap at
    ///   once); only its encoder (`actuator_length`) reads from the motor side, half the
    ///   play off in the direction it pushes. Controllers reading `qpos` see no backlash.
    ///
    /// `data.actuator_play` holds where each motor sits in its gap. CPU only.
    pub fn set_backlash(&mut self, i: usize, play: f64) {
        assert!(play >= 0.0, "backlash play must be ≥ 0");
        self.actuators.backlash[i] = play;
    }

    /// Add a position servo on hinge/slide joint `jnt`: `ctrl` is the target position,
    /// force `kp · (ctrl − q) − kd · q̇`, clamped to ±`force_limit`.
    /// Returns its index in `Data::ctrl`.
    pub fn add_position_actuator(
        &mut self,
        jnt: usize,
        kp: f64,
        kd: f64,
        force_limit: f64,
    ) -> usize {
        self.check_new_joint_actuator(jnt, force_limit);
        assert!(kp > 0.0 && kd >= 0.0, "a servo needs kp > 0 and kd >= 0");
        self.add_actuator(Transmission::Joint(jnt), servo(kp, kd, force_limit))
    }

    /// Add a velocity servo on hinge/slide joint `jnt`: `ctrl` is the target velocity,
    /// force `kv · (ctrl − q̇)`, clamped to ±`force_limit`.
    pub fn add_velocity_actuator(&mut self, jnt: usize, kv: f64, force_limit: f64) -> usize {
        self.check_new_joint_actuator(jnt, force_limit);
        let desc = ActuatorDesc {
            kind: ActuatorKind::Velocity,
            gain: [kv, 0.0, 0.0],
            bias: [0.0, 0.0, -kv],
            forcerange: Some([-force_limit, force_limit]),
            ..Default::default()
        };
        self.add_actuator(Transmission::Joint(jnt), desc)
    }

    /// Add a plain motor on hinge/slide joint `jnt`: force = `gain · ctrl` (clamped).
    /// Returns its index in `Data::ctrl`.
    pub fn add_motor(&mut self, jnt: usize, gain: f64, force_limit: f64) -> usize {
        self.check_new_joint_actuator(jnt, force_limit);
        let desc = ActuatorDesc {
            gain: [gain, 0.0, 0.0],
            forcerange: Some([-force_limit, force_limit]),
            ..Default::default()
        };
        self.add_actuator(Transmission::Joint(jnt), desc)
    }

    fn check_new_joint_actuator(&self, jnt: usize, limit: f64) {
        assert!(limit > 0.0, "force limit must be positive");
        assert!(
            self.joint_actuator(jnt).is_none(),
            "joint {jnt} already has an actuator"
        );
    }

    /// How `step` integrates (see `Integrator`).
    pub fn set_integrator(&mut self, integrator: Integrator) {
        self.integrator = integrator;
    }

    /// A spring in joint `jnt`: torque (force) `−stiffness · (q − springref)` for a hinge
    /// (slide); a ball or free joint is pulled back to its `qpos0` pose (`springref` unused).
    pub fn set_joint_spring(&mut self, jnt: usize, stiffness: f64, springref: f64) {
        assert!(stiffness >= 0.0, "stiffness must not be negative");
        self.joints.stiffness[jnt] = stiffness;
        self.joints.springref[jnt] = springref;
    }

    /// Set the damping of all DOFs of joint `jnt` (N·m·s/rad for hinges).
    pub fn set_joint_damping(&mut self, jnt: usize, damping: f64) {
        assert!(damping >= 0.0, "damping must not be negative");
        let adr = self.joints.dof_adr[jnt];
        self.dof_damping[adr..adr + self.joints.kind[jnt].nv()].fill(damping);
    }

    /// Set the armature (rotor inertia) of all DOFs of joint `jnt` (see `dof_armature`).
    pub fn set_joint_armature(&mut self, jnt: usize, armature: f64) {
        assert!(armature >= 0.0, "armature must not be negative");
        let adr = self.joints.dof_adr[jnt];
        self.dof_armature[adr..adr + self.joints.kind[jnt].nv()].fill(armature);
    }

    /// Contact stiffness, damping and friction for every contact.
    pub fn contact_params(&self) -> GroundContact {
        self.ground.unwrap_or_default()
    }

    /// Add a solid box spheres can touch. On `WORLD` it is fixed terrain (a step, wall,
    /// ramp...); on a moving body, it is that body's solid shape (give that body
    /// `add_box_points` too, so it rests on the ground and terrain itself).
    pub fn add_geom_box(
        &mut self,
        body: usize,
        pos: [f64; 3],
        quat: [f64; 4],
        half: [f64; 3],
    ) -> usize {
        assert!(body < self.nbody(), "body {body} does not exist");
        assert!(
            half.iter().all(|&h| h > 0.0),
            "box half sizes must be positive"
        );
        self.push_geom(
            body,
            pos,
            quat,
            GeomShape::Box { half },
            [0.55, 0.57, 0.6, 1.0],
        )
    }

    /// Add a convex mesh (see `mesh::ConvexMesh`) to `body`, its file frame placed at
    /// `pos`, `quat`: exact for the constraint solver, with stand-in spheres (`point_radius`)
    /// at its bounding box corners for the penalty solver. Returns the geom, whose pose is
    /// the mesh's own frame (centre of mass, principal axes), as in MuJoCo.
    ///
    /// ```
    /// use gaitkeeper::{Model, collision::mesh::ConvexMesh};
    /// let mut model = Model::new(0.002);
    /// let v = [0.0, 0.0, 0.0, 0.2, 0.0, 0.0, 0.0, 0.2, 0.0, 0.0, 0.0, 0.2];
    /// let tet = ConvexMesh::compile("tet", &v, &[], &Default::default()).unwrap();
    /// let g = model.add_mesh(gaitkeeper::WORLD, [0.0; 3], [1.0, 0.0, 0.0, 0.0], tet, 0.01);
    /// assert!((model.geoms.pos[g][0] - 0.05).abs() < 1e-7); // its centre of mass
    /// ```
    pub fn add_mesh(
        &mut self,
        body: usize,
        pos: [f64; 3],
        quat: [f64; 4],
        mesh: crate::collision::mesh::ConvexMesh,
        point_radius: f64,
    ) -> usize {
        let (p, q) = crate::collision::mesh::frame_accum(pos, normalize(quat), mesh.pos, mesh.quat);
        let shape = GeomShape::Mesh(std::sync::Arc::new(mesh));
        self.add_shape(body, p, q, shape, point_radius)
    }

    /// Add a MuJoCo heightfield (see `hfield::HField`) to `body`, centred at `pos` with
    /// orientation `quat`, for the constraint solver. Returns the geom.
    pub fn add_hfield(
        &mut self,
        body: usize,
        pos: [f64; 3],
        quat: [f64; 4],
        hfield: crate::collision::hfield::HField,
    ) -> usize {
        let shape = GeomShape::HField(std::sync::Arc::new(hfield));
        self.add_geom(body, pos, quat, shape, UsedBy::Constraint)
    }

    /// Add rough or hilly ground: a grid of `nx × ny` heights, `cell` m apart, with
    /// corner (0, 0) at `origin`. See `GeomShape::Heightfield`.
    pub fn add_heightfield(
        &mut self,
        origin: [f64; 3],
        cell: f64,
        nx: usize,
        ny: usize,
        heights: Vec<f64>,
    ) -> usize {
        assert!(
            nx >= 2 && ny >= 2 && cell > 0.0,
            "heightfield needs at least 2×2 points"
        );
        assert_eq!(heights.len(), nx * ny, "heights must have nx * ny values");
        let shape = GeomShape::Heightfield {
            nx,
            ny,
            cell,
            heights,
        };
        self.push_geom(
            crate::WORLD,
            origin,
            [1.0, 0.0, 0.0, 0.0],
            shape,
            [0.45, 0.5, 0.42, 1.0],
        )
    }

    fn push_geom(
        &mut self,
        body: usize,
        pos: [f64; 3],
        quat: [f64; 4],
        shape: GeomShape,
        rgba: [f32; 4],
    ) -> usize {
        let order = self.spheres.body.len() + self.geoms.body.len();
        let g = &mut self.geoms;
        g.order.push(order);
        g.body.push(body);
        g.pos.push(pos);
        g.quat.push(normalize(quat));
        g.shape.push(shape);
        g.rgba.push(rgba);
        g.surface.push(Surface::default());
        g.used_by.push(UsedBy::Both);
        g.body.len() - 1
    }

    /// Add a solid shape (box, sphere, capsule, cylinder, ellipsoid, mesh) to `body`, exact for the
    /// constraint solver (`UsedBy::Constraint`), with stand-in spheres for the penalty
    /// solver (`UsedBy::Penalty`; `point_radius` is the box corners' radius). Returns the
    /// geom.
    pub fn add_shape(
        &mut self,
        body: usize,
        pos: [f64; 3],
        quat: [f64; 4],
        shape: GeomShape,
        point_radius: f64,
    ) -> usize {
        assert!(body < self.nbody(), "body {body} does not exist");
        let s0 = self.spheres.body.len();
        let end = |z: f64| {
            let p = crate::math::quat_rotate(normalize(quat), [0.0, 0.0, z]);
            [pos[0] + p[0], pos[1] + p[1], pos[2] + p[2]]
        };
        match shape {
            GeomShape::Box { half } => self.add_box_points(body, pos, quat, half, point_radius),
            GeomShape::Sphere { radius } => {
                self.add_sphere(body, pos, radius);
            }
            GeomShape::Capsule {
                radius,
                half_length,
            } => {
                self.add_capsule_points(body, end(-half_length), end(half_length), radius);
            }
            GeomShape::Cylinder {
                radius,
                half_length,
            } => {
                // The flat ends get rounded off.
                let h = (half_length - radius).max(0.0);
                if h > 0.0 {
                    self.add_capsule_points(body, end(-h), end(h), radius);
                } else {
                    self.add_sphere(body, pos, radius);
                }
            }
            GeomShape::Ellipsoid { radii } => {
                // A sphere of the same volume.
                self.add_sphere(body, pos, (radii[0] * radii[1] * radii[2]).cbrt());
            }
            GeomShape::Heightfield { .. } => panic!("use add_heightfield"),
            GeomShape::HField(_) => panic!("a heightfield is not a solid shape: use add_geom"),
            GeomShape::Plane { .. } => panic!("a plane is not a solid shape: use add_geom"),
            GeomShape::Mesh(ref m) => {
                // Corner points of its bounding box.
                let a = m.aamm;
                let c = [0, 1, 2].map(|k| 0.5 * (a[k] + a[3 + k]));
                let half = [0, 1, 2].map(|k| 0.5 * (a[3 + k] - a[k]));
                let c = crate::math::quat_rotate(normalize(quat), c);
                let center = [pos[0] + c[0], pos[1] + c[1], pos[2] + c[2]];
                self.add_box_points(body, center, quat, half, point_radius);
            }
            #[cfg(feature = "planned")]
            _ => crate::planned::not_yet("SDF geoms"),
        }
        self.only_for(s0, UsedBy::Penalty);
        let g = self.push_geom(body, pos, quat, shape, [0.6, 0.6, 0.6, 1.0]);
        self.geoms.used_by[g] = UsedBy::Constraint;
        g
    }

    /// Add a geom to `body` with no stand-in spheres, for the solvers in `used_by`
    /// (spheres, capsules and cylinders only work with the constraint solver).
    pub fn add_geom(
        &mut self,
        body: usize,
        pos: [f64; 3],
        quat: [f64; 4],
        shape: GeomShape,
        used_by: UsedBy,
    ) -> usize {
        assert!(body < self.nbody(), "body {body} does not exist");
        let g = self.push_geom(body, pos, quat, shape, [0.6, 0.6, 0.6, 1.0]);
        self.geoms.used_by[g] = used_by;
        g
    }

    /// Mark spheres `from..` as used by one solver only.
    pub fn only_for(&mut self, from: usize, used_by: UsedBy) {
        self.spheres.used_by[from..].fill(used_by);
    }

    /// Make a box-shaped part of `body` touch things: a contact sphere of radius `r` in each
    /// corner (so the box's outer extent is exactly `half`).
    pub fn add_box_points(
        &mut self,
        body: usize,
        pos: [f64; 3],
        quat: [f64; 4],
        half: [f64; 3],
        r: f64,
    ) {
        let r = r.min(half[0]).min(half[1]).min(half[2]);
        for corner in 0..8 {
            let sign = |k: usize| if corner >> k & 1 == 1 { 1.0 } else { -1.0 };
            let local = [0, 1, 2].map(|k| sign(k) * (half[k] - r));
            let p = crate::math::quat_rotate(normalize(quat), local);
            self.add_sphere(body, [pos[0] + p[0], pos[1] + p[1], pos[2] + p[2]], r);
        }
    }

    /// Make a capsule (or cylinder) part of `body` touch things: spheres of radius `r` along
    /// the segment `a`–`b`, spaced at most one radius apart. Returns how many were added.
    pub fn add_capsule_points(&mut self, body: usize, a: [f64; 3], b: [f64; 3], r: f64) -> usize {
        let len = ((b[0] - a[0]).powi(2) + (b[1] - a[1]).powi(2) + (b[2] - a[2]).powi(2)).sqrt();
        let n = ((len / r).ceil() as usize + 1).max(2);
        for i in 0..n {
            let t = i as f64 / (n - 1) as f64;
            self.add_sphere(body, [0, 1, 2].map(|k| a[k] + t * (b[k] - a[k])), r);
        }
        n
    }

    /// Add something for the viewer to draw on `body`.
    pub fn add_visual(
        &mut self,
        body: usize,
        pos: [f64; 3],
        quat: [f64; 4],
        shape: VisualShape,
        rgba: [f32; 4],
    ) -> usize {
        assert!(body < self.nbody(), "body {body} does not exist");
        let v = &mut self.visuals;
        v.body.push(body);
        v.pos.push(pos);
        v.quat.push(normalize(quat));
        v.shape.push(shape);
        v.rgba.push(rgba);
        v.body.len() - 1
    }

    /// Attach a collision sphere to `body`, centred at `pos` in the body's frame.
    pub fn add_sphere(&mut self, body: usize, pos: [f64; 3], radius: f64) -> usize {
        assert!(body < self.nbody(), "body {body} does not exist");
        assert!(radius > 0.0, "radius must be positive");
        self.spheres.body.push(body);
        self.spheres.pos.push(pos);
        self.spheres.radius.push(radius);
        self.spheres.surface.push(Surface::default());
        self.spheres.used_by.push(UsedBy::Both);
        let order = self.spheres.body.len() + self.geoms.body.len() - 1;
        self.spheres.order.push(order);
        self.spheres.body.len() - 1
    }

    /// The last DOF that moves `body` (its own, or the nearest ancestor's).
    /// Following `dof_parent` from here visits every DOF that moves the body.
    /// `None` if the body is welded to the world.
    pub fn body_last_dof(&self, mut body: usize) -> Option<usize> {
        loop {
            if self.bodies.dof_num[body] > 0 {
                return Some(self.bodies.dof_adr[body] + self.bodies.dof_num[body] - 1);
            }
            body = self.bodies.parent[body]?;
        }
    }

    fn push_body(&mut self, name: &str, parent: Option<usize>, desc: BodyDesc) {
        self.bodies.name.push(name.to_string());
        self.bodies.parent.push(parent);
        self.bodies.pos.push(desc.pos);
        self.bodies.quat.push(normalize(desc.quat));
        self.bodies.mass.push(desc.mass);
        self.bodies.ipos.push(desc.ipos);
        self.bodies.iquat.push(normalize(desc.iquat));
        self.bodies.inertia.push(desc.inertia);
        self.bodies.jnt_adr.push(0);
        self.bodies.jnt_num.push(0);
        self.bodies.dof_adr.push(0);
        self.bodies.dof_num.push(0);
        self.bodies.gravcomp.push(0.0);
        self.bodies.origin.push([0.0; 3]);
        self.bodies.mocap.push(None);
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct BodyDesc {
    /// Position of the body frame in the parent's frame.
    pub pos: [f64; 3],

    /// Orientation of the body frame in the parent's frame, as [w, x, y, z]
    pub quat: [f64; 4],
    pub mass: f64,
    /// Center of mass in body's own frame
    pub ipos: [f64; 3],
    /// Principal moments of inertia about the centre of mass...
    pub inertia: [f64; 3],
    /// ...along these axes (orientation in the body frame, `[w, x, y, z]`).
    pub iquat: [f64; 4],
}

// We use this default because the #[derive(Default)] would make everything 0 for quaternion, so that is invalid
impl Default for BodyDesc {
    fn default() -> Self {
        Self {
            pos: [0.0; 3],
            quat: [1.0, 0.0, 0.0, 0.0],
            mass: 0.0,
            ipos: [0.0; 3],
            inertia: [0.0; 3],
            iquat: [1.0, 0.0, 0.0, 0.0],
        }
    }
}

fn normalize<const N: usize>(v: [f64; N]) -> [f64; N] {
    let norm = v.iter().map(|x| x * x).sum::<f64>().sqrt();
    assert!(norm > 1e-12, "cannot normalize a zero length vector");
    v.map(|x| x / norm)
}

/// A position servo `kp · (ctrl − l) − kd · v`, limited to ±`limit`.
pub(crate) fn servo(kp: f64, kd: f64, limit: f64) -> ActuatorDesc {
    ActuatorDesc {
        kind: ActuatorKind::Position,
        gain: [kp, 0.0, 0.0],
        bias: [0.0, -kp, -kd],
        forcerange: Some([-limit, limit]),
        ..Default::default()
    }
}

#[cfg(test)]
mod tests {

    use super::*;

    #[test]
    fn bodies_from_a_tree() {
        let mut model = Model::new(0.002);
        let base = model.add_body(
            "base",
            WORLD,
            BodyDesc {
                mass: 10.0,
                ..Default::default()
            },
        );
        let thigh = model.add_body(
            "thigh",
            base,
            BodyDesc {
                mass: 1.0,
                ..Default::default()
            },
        );

        assert_eq!(model.bodies.parent[base], Some(WORLD));
        assert_eq!(model.bodies.parent[thigh], Some(base));
    }

    #[test]
    fn dof_parents_follow_the_tree() {
        // world ─ base(free, dofs 0-5) ─┬─ left(hinge, dof 6)
        //                               └─ right(hinge, dof 7)
        let mut model = Model::new(0.002);
        let base = model.add_body("base", WORLD, BodyDesc::default());
        model.add_joint(base, JointKind::Free, [0.0, 0.0, 1.0]);
        let left = model.add_body("left", base, BodyDesc::default());
        model.add_joint(left, JointKind::Hinge, [0.0, 1.0, 0.0]);
        let right = model.add_body("right", base, BodyDesc::default());
        model.add_joint(right, JointKind::Hinge, [0.0, 1.0, 0.0]);

        assert_eq!(model.dof_parent[0], None);
        assert_eq!(model.dof_parent[5], Some(4));
        assert_eq!(model.dof_parent[6], Some(5));
        assert_eq!(model.dof_parent[7], Some(5)); // sibling, not dof 6
        assert_eq!(
            (model.bodies.dof_adr[right], model.bodies.dof_num[right]),
            (7, 1)
        );
    }

    #[test]
    #[should_panic(expected = "joints must be added in body order")]
    fn joints_out_of_body_order_panic() {
        let mut model = Model::new(0.002);
        let a = model.add_body("a", WORLD, BodyDesc::default());
        let b = model.add_body("b", a, BodyDesc::default());
        model.add_joint(b, JointKind::Hinge, [0.0, 1.0, 0.0]);
        model.add_joint(a, JointKind::Hinge, [0.0, 1.0, 0.0]);
    }

    #[test]
    fn all_joint_sizes() {
        assert_eq!(JointKind::Free.nq(), 7);
        assert_eq!(JointKind::Ball.nq(), 4);
        assert_eq!(JointKind::Hinge.nq(), 1);
        assert_eq!(JointKind::Slide.nq(), 1);

        assert_eq!(JointKind::Free.nv(), 6);
        assert_eq!(JointKind::Ball.nv(), 3);
        assert_eq!(JointKind::Hinge.nv(), 1);
        assert_eq!(JointKind::Slide.nv(), 1);
    }

    #[test]
    fn check_model() {
        let test_model = Model::new(0.002);
        assert_eq!(test_model.timestep, 0.002);
        assert_eq!(test_model.gravity, [0.0, 0.0, -9.81]);
    }

    #[test]
    #[should_panic(expected = "timestep must be positive")]
    fn zero_timestep_panics() {
        Model::new(0.0);
    }

    #[test]
    fn new_body_has_only_world() {
        let model = Model::new(0.002);
        assert_eq!(model.nbody(), 1);
        assert_eq!(model.bodies.name[WORLD], "world".to_string());
        assert_eq!(model.bodies.parent[WORLD], None);
    }

    #[test]
    fn new_model_has_no_joints() {
        let model = Model::new(0.002);
        assert_eq!(model.nq(), 0);
        assert_eq!(model.nv(), 0);
        assert_eq!(model.njoints(), 0);
    }
}
