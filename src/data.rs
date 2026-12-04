use crate::math::{Mat6, Quat, Spatial, Vec3};
use crate::model::{JointKind, Model};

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

    // ---- Outputs (computed by `forward`) ----
    /// Joint accelerations, length `nv`.
    pub qacc: Vec<f64>,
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
    /// Sparse `Lᵀ D L` factor of `qm`, `nv * nv` (see `dynamics::factor_mass_matrix`).
    pub qld: Vec<f64>,
    /// Coriolis, centrifugal and gravity forces, length `nv`.
    pub qfrc_bias: Vec<f64>,
}

impl Data {
    pub fn new(model: &Model) -> Self {
        let (nq, nv, nb) = (model.nq(), model.nv(), model.nbody());
        let mut qpos = vec![0.0; nq];

        // A zero quaternion is invalid: start ball and free joints at identity.
        for (j, kind) in model.joints.kind.iter().enumerate() {
            let adr = model.joints.qpos_adr[j];
            match kind {
                JointKind::Free => qpos[adr + 3] = 1.0,
                JointKind::Ball => qpos[adr] = 1.0,
                JointKind::Hinge | JointKind::Slide => {}
            }
        }

        Self {
            time: 0.0,
            qpos,
            qvel: vec![0.0; nv],
            qfrc_applied: vec![0.0; nv],
            qacc: vec![0.0; nv],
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
        }
    }
}
