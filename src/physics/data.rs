use crate::collision::Contact;
use crate::math::{Mat6, Quat, Spatial, Vec3};
use crate::physics::model::{ActuatorKind, Model};

/// A contact and the force it produces on the sphere's body (the touched body gets the
/// opposite force).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ContactForce {
    pub contact: Contact,
    pub force: Vec3,
    /// Damping across and along the normal (`force / velocity`), for the implicit solve.
    pub damping: [f64; 2],
}

/// A straight piece of a spatial tendon between two bodies: (bodies, end points, pulley
/// divisor).
pub type TendonSegment = ([usize; 2], [Vec3; 2], f64);

/// Everything that changes while a simulation runs.
/// Create one with `Data::new(&model)`; all memory is allocated here, once,
/// so stepping the simulation never allocates.
#[derive(Debug, Clone, PartialEq)]
pub struct Data {
    /// Simulation time in seconds.
    pub time: f64,

    // ---- State (you set these) ----
    /// Joint positions, length `model.nq()`.
    pub qpos: Vec<f64>,
    /// Joint velocities, length `model.nv()`.
    pub qvel: Vec<f64>,
    /// Generalized forces you apply (e.g. motor torques), length `nv`.
    pub qfrc_applied: Vec<f64>,
    /// Actuator targets (e.g. joint angles for position servos), length `model.nu()`.
    pub ctrl: Vec<f64>,

    // ---- Outputs (computed by `forward`) ----
    /// Joint accelerations, length `nv`.
    pub qacc: Vec<f64>,
    /// All forces together (applied + passive + actuator + contact − bias): what `qacc` is
    /// solved from. Length `nv`.
    pub qfrc_total: Vec<f64>,
    /// Scratch space for `dynamics::couple_contacts`, length `nv`.
    pub qfrc_coupling: Vec<f64>,
    /// Body frame positions in world, one per body.
    pub xpos: Vec<Vec3>,
    /// Body frame orientations in world `[w, x, y, z]`, one per body.
    pub xquat: Vec<Quat>,
    /// Body centre-of-mass positions in world, one per body.
    pub xipos: Vec<Vec3>,

    // ---- Internals (spatial quantities, world frame about the origin) ----
    /// Motion axis of each DOF (the "S" column), length `nv`.
    pub cdof: Vec<Spatial>,
    /// Time derivative of `cdof`, length `nv`.
    pub cdof_dot: Vec<Spatial>,
    /// Spatial velocity of each body.
    pub cvel: Vec<Spatial>,
    /// Spatial inertia of each body.
    pub cinert: Vec<Mat6>,
    /// Composite inertia: body plus all its descendants (scratch for the mass matrix).
    pub crb: Vec<Mat6>,
    /// Spatial acceleration of each body (scratch for RNEA).
    pub cacc: Vec<Spatial>,
    /// Spatial force transmitted into each body from its parent (scratch for RNEA).
    pub cfrc: Vec<Spatial>,
    /// Joint-space mass matrix, `nv * nv`, row-major.
    pub qm: Vec<f64>,
    /// Sparse `Lᵀ D L` factor of `qm + dt·C`, `nv * nv` (see `dynamics::factor_mass_matrix`).
    pub qld: Vec<f64>,
    /// Coriolis, centrifugal and gravity forces, length `nv`.
    pub qfrc_bias: Vec<f64>,
    /// Joint damping and joint-limit forces, length `nv`.
    pub qfrc_passive: Vec<f64>,
    /// Fluid forces (part of `qfrc_passive`; see `fluid`).
    pub qfrc_fluid: Vec<f64>,
    /// Gravity compensation forces (see `Bodies::gravcomp`).
    pub qfrc_gravcomp: Vec<f64>,
    /// Damping of each DOF's joint-limit spring while it is past a limit (for the implicit
    /// solve), length `nv`.
    pub limit_damping: Vec<f64>,
    /// Actuator torques mapped onto the joints, length `nv`.
    pub qfrc_actuator: Vec<f64>,
    /// Force of each actuator in its own units (before `gear`), after `forcerange`.
    pub actuator_force: Vec<f64>,
    /// Each actuator's length `gear · q` and its rate of change.
    pub actuator_length: Vec<f64>,
    pub actuator_velocity: Vec<f64>,
    /// Where each motor sits in its gearbox's play (`Model::set_backlash`): motor side
    /// minus joint side, in the transmission's units, within ±play/2. State, kept between
    /// steps.
    pub actuator_play: Vec<f64>,
    /// Activations of the actuators with dynamics (length `model.actuators.na()`), and
    /// their rates of change.
    pub act: Vec<f64>,
    pub act_dot: Vec<f64>,
    /// Cached `actuator::actuator_acc0` (computed on first use, for muscles).
    pub actuator_acc0: Vec<f64>,
    /// Ground contact forces mapped onto the joints, length `nv`.
    pub qfrc_contact: Vec<f64>,
    /// Inverse dynamics (`inverse`): the joint forces that give `qacc`, length `nv`.
    pub qfrc_inverse: Vec<f64>,
    /// Where each mocap body is (`Model::set_mocap`), in world coordinates: set these to
    /// move them. They start at the bodies' own poses.
    pub mocap_pos: Vec<Vec3>,
    /// Orientation of each mocap body `[w, x, y, z]` (need not be normalized).
    pub mocap_quat: Vec<Quat>,
    /// World position of each sphere's centre.
    pub sphere_xpos: Vec<Vec3>,
    /// Ground force on each sphere (zero when not touching), applied at its lowest point.
    pub sphere_force: Vec<Vec3>,
    /// Total contact damping `[tangential, normal]` per sphere (for inspection).
    pub sphere_damping: Vec<[f64; 2]>,
    /// Every contact this step, with its force (for the solver and the viewer).
    pub contacts: Vec<ContactForce>,
    /// Every sensor's readings (see `sensor`; read one with `data.sensor(&model, name)`).
    pub sensordata: Vec<f64>,
    /// The constraint rows of the last `forward` (with `Solver::Constraint`).
    pub efc: crate::physics::constraint::Rows,
    /// Unconstrained acceleration `M⁻¹ (forces without constraints)` (constraint solver).
    pub qacc_smooth: Vec<f64>,
    /// Where the constraint solver starts next step: the last step's `qacc`.
    pub qacc_warmstart: Vec<f64>,
    /// The acceleration the constraint solver found, `qacc_smooth + M⁻¹ qfrc_contact`, with
    /// the plain mass matrix (MuJoCo's `qacc`; `qacc` here is the integrator's, with damping
    /// taken implicitly). The next step's warm start, as in MuJoCo.
    pub qacc_solver: Vec<f64>,
    /// Cached `constraint::invweight0` of the model (computed on first use).
    pub invweight: (Vec<[f64; 2]>, Vec<f64>),
    /// Cached `constraint::equality_data0`: equality data completed at `qpos0`.
    pub eq_data: Vec<[f64; 11]>,

    // ---- Tendons (see `tendon`) ----
    /// Length of each tendon.
    pub ten_length: Vec<f64>,
    /// Rate of change of each tendon's length.
    pub ten_velocity: Vec<f64>,
    /// `∂L/∂q` of each tendon, `nv` numbers each.
    pub ten_j: Vec<Vec<f64>>,
    /// Each spatial tendon's path, as polylines (one per pulley branch), for drawing.
    pub ten_path: Vec<Vec<Vec<Vec3>>>,
    /// Each spatial tendon's straight pieces between different bodies: (bodies, end
    /// points, pulley divisor). Its tension pulls along them (force/torque sensors).
    pub ten_segments: Vec<Vec<TendonSegment>>,
    /// Cached length and `J M⁻¹ Jᵀ` of each tendon at `qpos0` (`tendon::tendon0`).
    pub ten_length0: Vec<f64>,
    pub ten_invweight0: Vec<f64>,
}

impl Data {
    /// The mocap bodies' starting poses: their own `pos` and `quat`.
    pub fn mocap0(model: &Model) -> (Vec<Vec3>, Vec<Quat>) {
        let b = &model.bodies;
        let mut pos = vec![[0.0; 3]; model.nmocap()];
        let mut quat = vec![[1.0, 0.0, 0.0, 0.0]; model.nmocap()];
        for (body, m) in b.mocap.iter().enumerate() {
            if let Some(m) = *m {
                pos[m] = b.pos[body];
                quat[m] = b.quat[body];
            }
        }
        (pos, quat)
    }

    pub fn new(model: &Model) -> Self {
        let (nq, nv, nb) = (model.nq(), model.nv(), model.nbody());
        let ns = model.spheres.body.len();
        assert_eq!(model.qpos0.len(), nq, "model.qpos0 must have length nq");
        Self {
            time: 0.0,
            qpos: model.qpos0.clone(),
            qvel: vec![0.0; nv],
            qfrc_applied: vec![0.0; nv],
            ctrl: vec![0.0; model.nu()],
            qacc: vec![0.0; nv],
            qfrc_total: vec![0.0; nv],
            qfrc_coupling: vec![0.0; nv],
            xpos: vec![[0.0; 3]; nb],
            xquat: vec![[1.0, 0.0, 0.0, 0.0]; nb],
            xipos: vec![[0.0; 3]; nb],
            cdof: vec![[0.0; 6]; nv],
            cdof_dot: vec![[0.0; 6]; nv],
            cvel: vec![[0.0; 6]; nb],
            cinert: vec![[[0.0; 6]; 6]; nb],
            crb: vec![[[0.0; 6]; 6]; nb],
            cacc: vec![[0.0; 6]; nb],
            cfrc: vec![[0.0; 6]; nb],
            qm: vec![0.0; nv * nv],
            qld: vec![0.0; nv * nv],
            qfrc_bias: vec![0.0; nv],
            qfrc_passive: vec![0.0; nv],
            qfrc_fluid: vec![0.0; nv],
            qfrc_gravcomp: vec![0.0; nv],
            qfrc_actuator: vec![0.0; nv],
            actuator_force: vec![0.0; model.nu()],
            actuator_length: vec![0.0; model.nu()],
            actuator_velocity: vec![0.0; model.nu()],
            actuator_play: vec![0.0; model.nu()],
            act: vec![0.0; model.actuators.na()],
            act_dot: vec![0.0; model.actuators.na()],
            actuator_acc0: Vec::new(),
            qfrc_contact: vec![0.0; nv],
            qfrc_inverse: vec![0.0; nv],
            mocap_pos: Self::mocap0(model).0,
            mocap_quat: Self::mocap0(model).1,
            sphere_xpos: vec![[0.0; 3]; ns],
            sphere_force: vec![[0.0; 3]; ns],
            sphere_damping: vec![[0.0; 2]; ns],
            contacts: Vec::new(),
            limit_damping: vec![0.0; nv],
            sensordata: vec![0.0; model.sensors.ndata()],
            efc: Default::default(),
            qacc_smooth: vec![0.0; nv],
            qacc_warmstart: vec![0.0; nv],
            qacc_solver: vec![0.0; nv],
            invweight: (Vec::new(), Vec::new()),
            eq_data: Vec::new(),
            ten_length: vec![0.0; model.tendons.len()],
            ten_velocity: vec![0.0; model.tendons.len()],
            ten_j: vec![vec![0.0; nv]; model.tendons.len()],
            ten_path: vec![Vec::new(); model.tendons.len()],
            ten_segments: vec![Vec::new(); model.tendons.len()],
            ten_length0: Vec::new(),
            ten_invweight0: Vec::new(),
        }
        .with_servos_holding(model)
    }

    /// Position servos start with their target at the starting pose (and integrating
    /// servos with their activation there), so a robot holds still instead of jumping.
    fn with_servos_holding(mut self, model: &Model) -> Self {
        let a = &model.actuators;
        let servos: Vec<usize> = (0..model.nu())
            .filter(|&i| {
                matches!(
                    a.kind[i],
                    ActuatorKind::Position | ActuatorKind::IntVelocity
                )
            })
            .collect();
        if servos.is_empty() {
            return self;
        }
        let sites = servos.iter().any(|&i| a.site[i].is_some());
        if !model.tendons.is_empty() || sites {
            crate::physics::kinematics::fwd_position(model, &mut self);
            crate::physics::tendon::lengths(model, &mut self);
        }
        for i in servos {
            let q = match a.transmission(i) {
                crate::physics::model::Transmission::Joint(j) => {
                    model.qpos0[model.joints.qpos_adr[j]]
                }
                crate::physics::model::Transmission::Tendon(t) => self.ten_length[t],
                crate::physics::model::Transmission::Site(s) => {
                    crate::physics::actuator::site_transmission(model, &self, &s).0
                }
                crate::physics::model::Transmission::Body(_) => 0.0,
                #[cfg(feature = "planned")]
                _ => crate::planned::not_yet("this transmission"),
            };
            let len = a.gear[i] * q;
            match a.act_adr(i) {
                Some(adr) if a.kind[i] == ActuatorKind::IntVelocity => self.act[adr] = len,
                None => self.ctrl[i] = len,
                Some(_) => {}
            }
        }
        self
    }
}
