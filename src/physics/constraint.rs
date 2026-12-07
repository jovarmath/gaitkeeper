//! Contacts and joint limits as **soft constraints**, the way MuJoCo does them.
//!
//! The penalty method (springs at every contact, `Solver::Penalty`) pushes back only once
//! things overlap, and needs a tiny timestep to be stiff. Here instead every contact and
//! every joint at its limit becomes a *constraint row*, and one convex optimization finds all
//! the forces together each step:
//!
//! ```text
//! minimize over qacc:  ½ (qacc − a0)ᵀ M (qacc − a0)  +  Σ_active ½ Dᵢ (Jᵢ qacc − arefᵢ)²
//! ```
//!
//! `a0` is the acceleration without constraints, `J` the constraint Jacobian, `aref` the
//! reference acceleration (a spring-damper pulling each row back to its surface, from
//! `solref`), and `D` how hard each row is enforced (from `solimp`). A row is *active* while
//! it is being violated (`J qacc < aref`); friction is a pyramid: for each tangent
//! direction two rows `normal ± μ·tangent`, each able to push only, which keeps the
//! friction force inside the cone `|f_t| ≤ μ f_n`.
//!
//! The formulas (impedance, regularization from the approximate diagonal, the pyramid's
//! `R = 2μ²R₀`, reference acceleration) follow MuJoCo 4.1 (`engine_core_constraint.c`), and
//! `tests/mujoco_match.rs` checks the result against MuJoCo itself. The problem is strictly
//! convex, so it has one answer: we find it with Newton steps and an exact line search
//! (MuJoCo's default solver does the same), warm-started from the last step and stopped
//! with MuJoCo's rules at `ConstraintOptions::tolerance`. For speed the Jacobian is
//! sparse, and the Hessian is factored once per step and then updated row by row (rank-1)
//! as rows switch on and off: dense below 60 DOFs, above with a sparse Cholesky whose
//! elimination order (whole trees by minimum degree, each tree leaves first) keeps fill-in
//! low, and whose symbolic analysis is reused while the same bodies touch.

// Row/DOF index loops read like the math they implement.
#![allow(clippy::needless_range_loop)]

use crate::collision::narrowphase::quat_to_mat;
use crate::math::*;
use crate::physics::data::Data;
use crate::physics::dynamics::{factor_mass_matrix, mass_matrix, solve_mass_matrix};
use crate::physics::kinematics::fwd_position;
use crate::physics::model::{EqualityKind, JointKind, Model, Surface};

/// Smallest value MuJoCo allows in divisions (`mjMINVAL`).
const MINVAL: f64 = 1e-15;
/// Bounds on the impedance (`mjMINIMP`, `mjMAXIMP`).
const MINIMP: f64 = 0.0001;
const MAXIMP: f64 = 0.9999;
/// Smallest friction coefficient (`mjMINMU`).
const MINMU: f64 = 1e-5;

/// Friction cone shape (MuJoCo's `cone` option).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Cone {
    /// Each friction direction becomes a pair of rows `normal ± μ·tangent` (MuJoCo's default).
    Pyramidal,
    /// The true circular cone `|f_t| ≤ μ f_n`.
    Elliptic,
}

/// Settings of the constraint solver (MuJoCo's `<option>`), with MuJoCo's defaults. How
/// hard each contact and limit is comes from its own `solref`/`solimp` (`model::Surface`,
/// the joint's `limit_solref`...).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ConstraintOptions {
    /// How the constraint forces are found (MuJoCo's `solver`).
    pub method: Method,
    pub cone: Cone,
    /// Friction is this many times harder to violate than the normal direction (elliptic
    /// cones; 1 = equal). Large values stop feet from creeping.
    pub impratio: f64,
    /// Iterations at most (Newton usually needs 1–5, CG tens, PGS sweeps tens to hundreds).
    pub iterations: usize,
    /// Stop once a Newton step would improve the cost, or the gradient is, below this,
    /// relative to the mass matrix's trace (MuJoCo's `tolerance`). 0: run to convergence.
    pub tolerance: f64,
    /// Sweeps of the noslip post-pass, which removes friction's softness so held objects
    /// don't creep (MuJoCo's `noslip_iterations`; 0 = off). See `noslip`.
    pub noslip_iterations: usize,
    /// Noslip stops once a sweep improves the cost by less than this (relative to the
    /// mass matrix's trace).
    pub noslip_tolerance: f64,
    /// Cost evaluations each line search may make (MuJoCo's `ls_iterations`).
    pub ls_iterations: usize,
    /// The line search stops once the slope is below `tolerance · ls_tolerance` (relative
    /// to the step and the mass matrix's trace; MuJoCo's `ls_tolerance`).
    pub ls_tolerance: f64,
}

impl Default for ConstraintOptions {
    fn default() -> Self {
        Self {
            method: Method::Newton,
            cone: Cone::Pyramidal,
            impratio: 1.0,
            iterations: 100,
            tolerance: 1e-8,
            noslip_iterations: 0,
            noslip_tolerance: 1e-6,
            ls_iterations: 50,
            ls_tolerance: 0.01,
        }
    }
}

/// The constraint solver's algorithm (MuJoCo's `<option solver>`). Newton and CG minimize
/// the same cost over accelerations and converge to the same answer; PGS works on the
/// forces instead.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Method {
    /// Newton's method: few iterations, each factoring `M + Jᵀ H J` (the default).
    #[default]
    Newton,
    /// Conjugate gradients preconditioned by `M`: cheap iterations, more of them. For
    /// many constraints on few DOFs.
    CG,
    /// Projected Gauss-Seidel on the forces (`physics::pgs`): many cheap sweeps, one
    /// constraint at a time.
    PGS,
}

/// What a constraint row is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RowKind {
    /// An equality constraint row, always enforced (`id` = equality).
    Equality,
    /// Dry friction in a joint DOF (`id` = DOF).
    Friction,
    /// A joint at its lower or upper limit (`id` = joint).
    Limit,
    /// Dry friction along a tendon (`id` = tendon).
    TendonFriction,
    /// A tendon at its shortest or longest (`id` = tendon).
    TendonLimit,
    /// A contact without friction (`id` = contact).
    Frictionless,
    /// One edge of a contact's friction pyramid (`id` = contact).
    Pyramidal,
    /// One row (normal, tangents, then twist/roll) of an elliptic contact (`id` = contact).
    Elliptic,
}

/// A contact in MuJoCo's form: body 2 is pushed along `frame[0]` away from body 1,
/// `dist < 0` when they overlap, `pos` is halfway between the surfaces.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ConContact {
    pub body: [usize; 2],
    pub pos: Vec3,
    /// Rows: normal, first and second tangent.
    pub frame: [Vec3; 3],
    pub dist: f64,
    /// Contact margin: the constraint acts from `dist < margin`.
    pub margin: f64,
    /// `[slide, slide, twist, roll, roll]`.
    pub friction: [f64; 5],
    /// 1, 3, 4 or 6 rows of force: normal, 2 sliding, twisting, 2 rolling.
    pub dim: usize,
    pub solref: [f64; 2],
    pub solimp: [f64; 5],
    /// Friction coefficient of the regularized cone (MuJoCo's `contact.mu`).
    pub mu: f64,
}

/// A group of rows enforced together: one row, a contact's pyramid or elliptic cone.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Group {
    start: usize,
    len: usize,
    kind: RowKind,
    solref: [f64; 2],
    solimp: [f64; 5],
    contact: Option<usize>,
    /// Violation the impedance is computed from, if not the first row's (connect, weld:
    /// the size of the whole error).
    imp_pos: Option<f64>,
}

/// The constraint rows of the current step (MuJoCo's `efc_*`), for inspection.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Rows {
    pub kind: Vec<RowKind>,
    pub id: Vec<usize>,
    pub pos: Vec<f64>,
    pub margin: Vec<f64>,
    pub diag_a: Vec<f64>,
    pub r: Vec<f64>,
    pub d: Vec<f64>,
    pub aref: Vec<f64>,
    /// Dry friction force bound of `Friction` rows.
    pub floss: Vec<f64>,
    pub force: Vec<f64>,
    pub contacts: Vec<ConContact>,
    /// Newton iterations the last `solve` took.
    pub iterations: usize,
    /// The acceleration the solver stopped at (MuJoCo's `qacc`): short of convergence it
    /// is not quite `qacc_smooth + M⁻¹ Jᵀ force`.
    pub qacc: Vec<f64>,
    groups: Vec<Group>,
    /// The Jacobian, sparse: row `i`'s columns and values at `sp_adr[i]..sp_adr[i + 1]`
    /// (see `jac_row`).
    sp_adr: Vec<usize>,
    sp_col: Vec<usize>,
    sp_val: Vec<f64>,
}

impl Rows {
    pub fn len(&self) -> usize {
        self.kind.len()
    }

    /// No rows, keeping the storage (the next step's rows reuse it).
    fn recycle(mut self) -> Self {
        self.kind.clear();
        self.id.clear();
        self.pos.clear();
        self.margin.clear();
        self.diag_a.clear();
        self.r.clear();
        self.d.clear();
        self.aref.clear();
        self.floss.clear();
        self.force.clear();
        self.contacts.clear();
        self.iterations = 0;
        self.qacc.clear();
        self.groups.clear();
        self.sp_adr.clear();
        self.sp_col.clear();
        self.sp_val.clear();
        self
    }

    pub fn is_empty(&self) -> bool {
        self.kind.is_empty()
    }

    /// Room for `rows` more rows with `nnz` more Jacobian entries.
    fn reserve(&mut self, rows: usize, nnz: usize) {
        self.kind.reserve(rows);
        self.id.reserve(rows);
        self.pos.reserve(rows);
        self.margin.reserve(rows);
        self.diag_a.reserve(rows);
        self.floss.reserve(rows);
        self.sp_adr.reserve(rows + 1);
        self.sp_col.reserve(nnz);
        self.sp_val.reserve(nnz);
    }

    /// Row `i` of the constraint Jacobian: its nonzero columns (DOFs, ascending) and values.
    pub fn jac_row(&self, i: usize) -> (&[usize], &[f64]) {
        self.row(i)
    }

    /// Row `i` of the constraint Jacobian as a dense vector of `nv`.
    pub fn jac_dense(&self, i: usize, nv: usize) -> Vec<f64> {
        let mut out = vec![0.0; nv];
        let (c, v) = self.row(i);
        for (&c, &v) in c.iter().zip(v) {
            out[c] = v;
        }
        out
    }

    /// `J x` for row `i`.
    pub fn jac_dot(&self, i: usize, x: &[f64]) -> f64 {
        let (c, v) = self.row(i);
        c.iter().zip(v).map(|(&c, v)| v * x[c]).sum()
    }

    fn row(&self, i: usize) -> (&[usize], &[f64]) {
        let r = self.sp_adr[i]..self.sp_adr[i + 1];
        (&self.sp_col[r.clone()], &self.sp_val[r])
    }

    /// `out = J x`.
    pub(crate) fn mul(&self, x: &[f64], out: &mut [f64]) {
        for (i, o) in out.iter_mut().enumerate() {
            let (c, v) = self.row(i);
            *o = c.iter().zip(v).map(|(&c, v)| v * x[c]).sum();
        }
    }

    /// `out += Jᵀ f`.
    pub(crate) fn mul_t_add(&self, f: &[f64], out: &mut [f64]) {
        for (i, &fi) in f.iter().enumerate() {
            if fi != 0.0 {
                let (c, v) = self.row(i);
                for (&c, v) in c.iter().zip(v) {
                    out[c] += v * fi;
                }
            }
        }
    }

    /// Push a row with a dense Jacobian (its nonzeros are kept).
    fn push(&mut self, kind: RowKind, id: usize, jac: &[f64], pos: f64, margin: f64, da: f64) {
        if self.sp_adr.is_empty() {
            self.sp_adr.push(0);
        }
        for (c, &v) in jac.iter().enumerate() {
            if v != 0.0 {
                self.sp_col.push(c);
                self.sp_val.push(v);
            }
        }
        self.push_sparse(kind, id, &[], &[], pos, margin, da);
    }

    /// A row over `cols` with the values `vals` (one per column), zeros kept.
    #[allow(clippy::too_many_arguments)]
    fn push_with(
        &mut self,
        kind: RowKind,
        id: usize,
        cols: &[usize],
        vals: impl Iterator<Item = f64>,
        pos: f64,
        margin: f64,
        da: f64,
    ) {
        if self.sp_adr.is_empty() {
            self.sp_adr.push(0);
        }
        self.sp_col.extend_from_slice(cols);
        self.sp_val.extend(vals);
        self.sp_adr.push(self.sp_col.len());
        self.kind.push(kind);
        self.id.push(id);
        self.pos.push(pos);
        self.margin.push(margin);
        self.diag_a.push(da);
        self.floss.push(0.0);
    }

    /// Push a row with Jacobian entries `vals` at the ascending DOFs `cols`.
    #[allow(clippy::too_many_arguments)]
    fn push_sparse(
        &mut self,
        kind: RowKind,
        id: usize,
        cols: &[usize],
        vals: &[f64],
        pos: f64,
        margin: f64,
        da: f64,
    ) {
        if self.sp_adr.is_empty() {
            self.sp_adr.push(0);
        }
        self.sp_col.extend_from_slice(cols);
        self.sp_val.extend_from_slice(vals);
        self.sp_adr.push(self.sp_col.len());
        self.kind.push(kind);
        self.id.push(id);
        self.pos.push(pos);
        self.margin.push(margin);
        self.diag_a.push(da);
        self.floss.push(0.0);
    }
}

/// MuJoCo's `body_invweight0` (translation, rotation) and `dof_invweight0`: how easily each
/// body and DOF accelerates in the starting pose. They set each row's softness scale.
pub fn invweight0(model: &Model) -> (Vec<[f64; 2]>, Vec<f64>) {
    let nv = model.nv();
    let mut d = Data::new(model);
    d.qpos.copy_from_slice(&model.qpos0);
    fwd_position(model, &mut d);
    mass_matrix(model, &mut d);
    d.qld.copy_from_slice(&d.qm);
    factor_mass_matrix(model, &mut d);
    // Columns of M⁻¹ Jᵀ for a set of Jacobian rows, then A = J M⁻¹ Jᵀ.
    let inv_quad = |rows: &[Vec<f64>]| -> Vec<Vec<f64>> {
        let sol: Vec<Vec<f64>> = rows
            .iter()
            .map(|r| {
                let mut x = r.clone();
                solve_mass_matrix(model, &d.qld, &mut x);
                x
            })
            .collect();
        rows.iter()
            .map(|r| sol.iter().map(|s| dot_n(r, s)).collect())
            .collect()
    };

    let mut body = vec![[0.0; 2]; model.nbody()];
    for (b, w) in body.iter_mut().enumerate().skip(1) {
        if model.body_last_dof(b).is_none() {
            continue;
        }
        // Jacobian of the centre of mass: 3 translation rows, 3 rotation rows.
        let mut rows = vec![vec![0.0; nv]; 6];
        let p = d.xipos[b];
        let mut dof = model.body_last_dof(b);
        while let Some(k) = dof {
            let c = &d.cdof[k];
            let jp = add([c[3], c[4], c[5]], cross([c[0], c[1], c[2]], p));
            for i in 0..3 {
                rows[i][k] = jp[i];
                rows[3 + i][k] = c[i];
            }
            dof = model.dof_parent[k];
        }
        let a = inv_quad(&rows);
        *w = [
            (a[0][0] + a[1][1] + a[2][2]) / 3.0,
            (a[3][3] + a[4][4] + a[5][5]) / 3.0,
        ];
    }

    let mut dof = vec![0.0; nv];
    for jnt in 0..model.njoints() {
        let (adr, n) = (model.joints.dof_adr[jnt], model.joints.kind[jnt].nv());
        let rows: Vec<Vec<f64>> = (0..n)
            .map(|k| {
                let mut r = vec![0.0; nv];
                r[adr + k] = 1.0;
                r
            })
            .collect();
        let a = inv_quad(&rows);
        match model.joints.kind[jnt] {
            JointKind::Free => {
                let t = (a[0][0] + a[1][1] + a[2][2]) / 3.0;
                let r = (a[3][3] + a[4][4] + a[5][5]) / 3.0;
                dof[adr..adr + 3].fill(t);
                dof[adr + 3..adr + 6].fill(r);
            }
            JointKind::Ball => dof[adr..adr + 3].fill((a[0][0] + a[1][1] + a[2][2]) / 3.0),
            _ => dof[adr] = a[0][0],
        }
    }
    (body, dof)
}

/// Equality data completed in the starting pose, as MuJoCo's `mj_setConst` does: where a
/// connect's anchor sits in body 2, and the relative pose of welds without `relpose`.
pub fn equality_data0(model: &Model) -> Vec<[f64; 11]> {
    let eqs = &model.equalities;
    let mut out = eqs.data.clone();
    if eqs.is_empty() {
        return out;
    }
    let mut d = Data::new(model);
    d.qpos.copy_from_slice(&model.qpos0);
    fwd_position(model, &mut d);
    for (e, dat) in out.iter_mut().enumerate() {
        if eqs.sites[e] {
            continue; // anchors given
        }
        let (b1, b2) = (eqs.obj1[e], eqs.obj2[e].unwrap_or(0));
        let global = |b: usize, v: Vec3| add(mat_vec(&quat_to_mat(d.xquat[b]), v), d.xpos[b]);
        let local = |b: usize, p: Vec3| mat_t_vec(&quat_to_mat(d.xquat[b]), sub(p, d.xpos[b]));
        match eqs.kind[e] {
            EqualityKind::Connect => {
                let p = global(b1, [dat[0], dat[1], dat[2]]);
                dat[3..6].copy_from_slice(&local(b2, p));
            }
            EqualityKind::Weld if eqs.relpose_from_qpos0[e] => {
                let p = global(b2, [dat[0], dat[1], dat[2]]);
                dat[3..6].copy_from_slice(&local(b1, p));
                let q = d.xquat[b1];
                dat[6..10].copy_from_slice(&mul_quat([q[0], -q[1], -q[2], -q[3]], d.xquat[b2]));
            }
            _ => {}
        }
    }
    out
}

/// `point_jac` over the DOFs that move `body` only: (DOF, translation, rotation).
fn chain_jac(model: &Model, data: &Data, body: usize, p: Vec3) -> Vec<(usize, Vec3, Vec3)> {
    let mut out = Vec::new();
    let mut dof = model.body_last_dof(body);
    while let Some(k) = dof {
        let c = &data.cdof[k];
        out.push((
            k,
            add([c[3], c[4], c[5]], cross([c[0], c[1], c[2]], p)),
            [c[0], c[1], c[2]],
        ));
        dof = model.dof_parent[k];
    }
    out
}

/// A unit vector along `v` and `|v|` (MuJoCo's `mju_normalize3`: `(1, 0, 0)` if `v ≈ 0`).
fn normalize3(v: Vec3) -> (Vec3, f64) {
    let n = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    if n < MINVAL {
        ([1.0, 0.0, 0.0], n)
    } else {
        (v.map(|x| x / n), n)
    }
}

pub(crate) fn mat_vec(m: &[f64; 9], v: Vec3) -> Vec3 {
    [
        m[0] * v[0] + m[1] * v[1] + m[2] * v[2],
        m[3] * v[0] + m[4] * v[1] + m[5] * v[2],
        m[6] * v[0] + m[7] * v[1] + m[8] * v[2],
    ]
}

pub(crate) fn mat_t_vec(m: &[f64; 9], v: Vec3) -> Vec3 {
    [
        m[0] * v[0] + m[3] * v[1] + m[6] * v[2],
        m[1] * v[0] + m[4] * v[1] + m[7] * v[2],
        m[2] * v[0] + m[5] * v[1] + m[8] * v[2],
    ]
}

/// MuJoCo's `mju_mulQuat`.
pub(crate) fn mul_quat(a: [f64; 4], b: [f64; 4]) -> [f64; 4] {
    [
        a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3],
        a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
        a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1],
        a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0],
    ]
}

/// MuJoCo's `mju_mulQuatAxis`: `q · (0, axis)`.
fn mul_quat_axis(q: [f64; 4], a: Vec3) -> [f64; 4] {
    [
        -q[1] * a[0] - q[2] * a[1] - q[3] * a[2],
        q[0] * a[0] + q[2] * a[2] - q[3] * a[1],
        q[0] * a[1] + q[3] * a[0] - q[1] * a[2],
        q[0] * a[2] + q[1] * a[1] - q[2] * a[0],
    ]
}

fn dot_n(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// MuJoCo's `mju_makeFrame`: two tangents for a contact normal.
pub fn make_frame(n: Vec3, tangent: Vec3) -> [Vec3; 3] {
    let n = scale(n, 1.0 / dot(n, n).sqrt());
    let mut y = if dot(tangent, tangent) >= 0.25 {
        tangent
    } else if n[1] < 0.5 && n[1] > -0.5 {
        [0.0, 1.0, 0.0]
    } else {
        [0.0, 0.0, 1.0]
    };
    let tmp = cross(n, y);
    let z;
    if dot(tmp, tmp) < MINVAL * MINVAL {
        let mut norm2 = n[1] * n[1] + n[2] * n[2];
        let mut zz = if norm2 >= MINVAL * MINVAL {
            [0.0, n[2], -n[1]]
        } else {
            norm2 = n[0] * n[0] + n[2] * n[2];
            [-n[2], 0.0, n[0]]
        };
        let inv = 1.0 / norm2.sqrt();
        zz = scale(zz, inv);
        y = cross(zz, n);
        z = zz;
    } else {
        y = cross(tmp, n);
        let inv = 1.0 / dot(y, y).sqrt();
        y = scale(y, inv);
        z = cross(n, y);
    }
    [n, y, z]
}

/// MuJoCo's impedance `d(pos)` from `solimp`.
fn impedance(si: &[f64; 5], dif: f64) -> f64 {
    if si[0] == si[1] || si[2] <= MINVAL {
        return 0.5 * (si[0] + si[1]);
    }
    if dif == 0.0 {
        return si[0];
    }
    let x = dif.abs() / si[2];
    if dif.abs() >= si[2] || x >= 1.0 {
        return si[1];
    }
    if x <= 0.0 {
        return si[0];
    }
    let (mid, p) = (si[3], si[4]);
    let y = if p == 1.0 {
        x
    } else if x <= mid {
        let a = if p == 2.0 && mid == 0.5 {
            2.0
        } else {
            1.0 / mid.powf(p - 1.0)
        };
        a * x.powf(p)
    } else {
        let b = if p == 2.0 && mid == 0.5 {
            2.0
        } else {
            1.0 / (1.0 - mid).powf(p - 1.0)
        };
        1.0 - b * (1.0 - x).powf(p)
    };
    si[0] + y * (si[1] - si[0])
}

/// Mix two surfaces as MuJoCo's `mj_contactParam` does (default `solmix`/`fricmix`).
pub(crate) fn mix(a: &Surface, b: &Surface) -> Surface {
    if a.priority != b.priority {
        return if a.priority > b.priority { *a } else { *b };
    }
    let mut m = *a;
    m.condim = a.condim.max(b.condim);
    m.solref = if a.solref[0] > 0.0 && b.solref[0] > 0.0 {
        [
            0.5 * (a.solref[0] + b.solref[0]),
            0.5 * (a.solref[1] + b.solref[1]),
        ]
    } else {
        [a.solref[0].min(b.solref[0]), a.solref[1].min(b.solref[1])]
    };
    for k in 0..5 {
        m.solimp[k] = 0.5 * (a.solimp[k] + b.solimp[k]);
    }
    for k in 0..3 {
        m.friction[k] = a.friction[k].max(b.friction[k]);
    }
    m
}

/// Contacts found by the collision pass (`data.contacts`), in MuJoCo's form.
fn mujoco_contacts(model: &Model, data: &Data, out: &mut Vec<ConContact>) {
    use crate::collision::Collider;
    let surface = |c: Collider| match c {
        Collider::Ground => model.ground.map(|g| g.surface).unwrap_or_default(),
        Collider::Sphere(s) => model.spheres.surface[s],
        Collider::Geom(g) => model.geoms.surface[g],
    };
    out.clear();
    out.extend(data.contacts.iter().map(|cf| {
        let c = &cf.contact;
        // An explicit `<pair>`'s own parameters, else the two surfaces mixed.
        let (friction, dim, solref, solimp) = match c.explicit {
            Some(p) => {
                let p = &model.contact_pairs[p];
                (p.friction, p.condim, p.solref, p.solimp)
            }
            None => {
                let m = mix(&surface(c.pair[0]), &surface(c.pair[1]));
                let f = m.friction;
                ([f[0], f[0], f[1], f[2], f[2]], m.condim, m.solref, m.solimp)
            }
        };
        let friction = friction.map(|x| x.max(MINMU));
        ConContact {
            body: c.body,
            pos: c.pos,
            frame: make_frame(c.normal, c.tangent),
            dist: c.margin - c.depth,
            margin: c.margin,
            friction,
            dim,
            solref,
            solimp,
            mu: friction[0],
        }
    }));
}

/// Build every constraint row for the current state (needs `fwd_position`,
/// `fwd_velocity`, `mass_matrix` and the collision pass): joint friction, limits, contacts.
pub fn make_rows(model: &Model, data: &mut Data, opts: &ConstraintOptions) -> Rows {
    if data.invweight.0.len() != model.nbody() {
        data.invweight = invweight0(model);
    }
    let nv = model.nv();
    // The last step's rows, emptied: their storage is reused.
    let mut rows = std::mem::take(&mut data.efc).recycle();
    let (body_w, dof_w) = &data.invweight;
    let j = &model.joints;
    let unit = |d: usize| {
        let mut jac = vec![0.0; nv];
        jac[d] = 1.0;
        jac
    };
    let group = |rows: &mut Rows, start: usize, kind, solref, solimp, contact| {
        let len = rows.len() - start;
        rows.groups.push(Group {
            start,
            len,
            kind,
            solref,
            solimp,
            contact,
            imp_pos: None,
        });
    };

    // ---- Equality constraints ----
    if data.eq_data.len() != model.equalities.len() {
        data.eq_data = equality_data0(model);
    }
    let eqs = &model.equalities;
    for e in 0..eqs.len() {
        if !eqs.active[e] {
            continue;
        }
        let dat = data.eq_data[e];
        let start = rows.len();
        let imp_pos = match eqs.kind[e] {
            EqualityKind::Connect | EqualityKind::Weld => {
                let weld = eqs.kind[e] == EqualityKind::Weld;
                let (b1, b2) = (eqs.obj1[e], eqs.obj2[e].unwrap_or(0));
                // Anchors (MuJoCo's mj_equalityAnchors).
                let (a1, a2) = if weld {
                    ([dat[3], dat[4], dat[5]], [dat[0], dat[1], dat[2]])
                } else {
                    ([dat[0], dat[1], dat[2]], [dat[3], dat[4], dat[5]])
                };
                let p1 = add(mat_vec(&quat_to_mat(data.xquat[b1]), a1), data.xpos[b1]);
                let p2 = add(mat_vec(&quat_to_mat(data.xquat[b2]), a2), data.xpos[b2]);
                let cpos = sub(p1, p2);
                // Only the DOFs moving either body: the union of their chains.
                let (c1, c2) = (
                    chain_jac(model, data, b1, p1),
                    chain_jac(model, data, b2, p2),
                );
                let mut cols: Vec<usize> = c1.iter().chain(&c2).map(|c| c.0).collect();
                cols.sort_unstable();
                cols.dedup();
                let at = |c: &[(usize, Vec3, Vec3)], d: usize| {
                    c.iter()
                        .find(|x| x.0 == d)
                        .map_or(([0.0; 3], [0.0; 3]), |x| (x.1, x.2))
                };
                let jac: Vec<(Vec3, Vec3, Vec3, Vec3)> = cols
                    .iter()
                    .map(|&d| {
                        let ((p1, r1), (p2, r2)) = (at(&c1, d), at(&c2, d));
                        (p1, r1, p2, r2)
                    })
                    .collect();
                let tran = body_w[b1][0] + body_w[b2][0];
                let mut nz_c = Vec::with_capacity(cols.len());
                let mut nz_v = Vec::with_capacity(cols.len());
                let mut push_nz =
                    |rows: &mut Rows, vals: &mut dyn Iterator<Item = f64>, pos: f64, da: f64| {
                        nz_c.clear();
                        nz_v.clear();
                        for (&c, v) in cols.iter().zip(vals) {
                            if v != 0.0 {
                                nz_c.push(c);
                                nz_v.push(v);
                            }
                        }
                        rows.push_sparse(RowKind::Equality, e, &nz_c, &nz_v, pos, 0.0, da);
                    };
                for k in 0..3 {
                    push_nz(
                        &mut rows,
                        &mut jac.iter().map(|x| x.0[k] - x.2[k]),
                        cpos[k],
                        tran,
                    );
                }
                if weld {
                    // Orientation error: neg(q2) · q1 · relpose (vector part), and its
                    // Jacobian 0.5 · neg(q2) · (jr1 − jr2) · q1 · relpose.
                    let ts = dat[10];
                    let quat = mul_quat(data.xquat[b1], [dat[6], dat[7], dat[8], dat[9]]);
                    let q = mul_quat(data.xquat[b2], eqs.frame2[e]);
                    let qn = [q[0], -q[1], -q[2], -q[3]];
                    let err = mul_quat(qn, quat);
                    let rj: Vec<Vec3> = jac
                        .iter()
                        .map(|x| {
                            let q3 = mul_quat(mul_quat_axis(qn, sub(x.1, x.3)), quat);
                            [0.5 * q3[1] * ts, 0.5 * q3[2] * ts, 0.5 * q3[3] * ts]
                        })
                        .collect();
                    let rot = body_w[b1][1] + body_w[b2][1];
                    for k in 0..3 {
                        push_nz(
                            &mut rows,
                            &mut rj.iter().map(|x| x[k]),
                            err[k + 1] * ts,
                            rot,
                        );
                    }
                }
                let n = rows.len() - start;
                Some(
                    (start..start + n)
                        .map(|i| rows.pos[i] * rows.pos[i])
                        .sum::<f64>()
                        .sqrt(),
                )
            }
            EqualityKind::Joint => {
                // One or two DOFs: joint 1, minus the polynomial's slope at joint 2.
                let (o1, d1) = (eqs.obj1[e], j.dof_adr[eqs.obj1[e]]);
                let qa1 = j.qpos_adr[o1];
                let (v1, r1, mut da) = (data.qpos[qa1], model.qpos0[qa1], dof_w[d1]);
                let mut ent = vec![(d1, 1.0)];
                let cpos = match eqs.obj2[e] {
                    Some(o2) => {
                        let (qa2, d2) = (j.qpos_adr[o2], j.dof_adr[o2]);
                        let dif = data.qpos[qa2] - model.qpos0[qa2];
                        let c = &dat;
                        let deriv = c[1]
                            + 2.0 * c[2] * dif
                            + 3.0 * c[3] * dif * dif
                            + 4.0 * c[4] * dif * dif * dif;
                        if d2 == d1 {
                            ent[0].1 += 1.0 * -deriv;
                        } else {
                            ent.push((d2, 0.0 + 1.0 * -deriv));
                        }
                        da += dof_w[d2];
                        v1 - r1
                            - c[0]
                            - (c[1] * dif
                                + c[2] * dif * dif
                                + c[3] * dif * dif * dif
                                + c[4] * dif * dif * dif * dif)
                    }
                    None => v1 - r1 - dat[0],
                };
                ent.sort_unstable_by_key(|x| x.0);
                ent.retain(|x| x.1 != 0.0);
                let (c, v): (Vec<usize>, Vec<f64>) = ent.into_iter().unzip();
                rows.push_sparse(RowKind::Equality, e, &c, &v, cpos, 0.0, da);
                None
            }
            EqualityKind::Tendon => {
                // Value, its value at qpos0, Jacobian and invweight of a joint or tendon.
                let obj = |o: usize| -> (f64, f64, Vec<f64>, f64) {
                    if eqs.kind[e] == EqualityKind::Tendon {
                        (
                            data.ten_length[o],
                            data.ten_length0[o],
                            data.ten_j[o].clone(),
                            data.ten_invweight0[o],
                        )
                    } else {
                        let (qa, d) = (j.qpos_adr[o], j.dof_adr[o]);
                        (data.qpos[qa], model.qpos0[qa], unit(d), dof_w[d])
                    }
                };
                let (v1, r1, mut jac, mut da) = obj(eqs.obj1[e]);
                let cpos = match eqs.obj2[e] {
                    Some(o2) => {
                        let (v2, r2, jac2, w2) = obj(o2);
                        let dif = v2 - r2;
                        let c = &dat;
                        let deriv = c[1]
                            + 2.0 * c[2] * dif
                            + 3.0 * c[3] * dif * dif
                            + 4.0 * c[4] * dif * dif * dif;
                        for (a, b) in jac.iter_mut().zip(&jac2) {
                            *a += b * -deriv;
                        }
                        da += w2;
                        v1 - r1
                            - c[0]
                            - (c[1] * dif
                                + c[2] * dif * dif
                                + c[3] * dif * dif * dif
                                + c[4] * dif * dif * dif * dif)
                    }
                    None => v1 - r1 - dat[0],
                };
                rows.push(RowKind::Equality, e, &jac, cpos, 0.0, da);
                None
            }
            #[cfg(feature = "planned")]
            _ => crate::planned::not_yet("flex equality constraints"),
        };
        group(
            &mut rows,
            start,
            RowKind::Equality,
            eqs.solref[e],
            eqs.solimp[e],
            None,
        );
        rows.groups.last_mut().unwrap().imp_pos = imp_pos;
    }

    // ---- Dry friction in joints ----
    for jnt in 0..model.njoints() {
        if j.frictionloss[jnt] <= 0.0 {
            continue;
        }
        for d in j.dof_adr[jnt]..j.dof_adr[jnt] + j.kind[jnt].nv() {
            let start = rows.len();
            rows.push_sparse(RowKind::Friction, d, &[d], &[1.0], 0.0, 0.0, dof_w[d]);
            rows.floss[start] = j.frictionloss[jnt];
            group(
                &mut rows,
                start,
                RowKind::Friction,
                j.friction_solref[jnt],
                j.friction_solimp[jnt],
                None,
            );
        }
    }

    // ---- Dry friction along tendons ----
    let tn = &model.tendons;
    for t in 0..tn.len() {
        if tn.frictionloss[t] <= 0.0 {
            continue;
        }
        let start = rows.len();
        rows.push(
            RowKind::TendonFriction,
            t,
            &data.ten_j[t],
            0.0,
            0.0,
            data.ten_invweight0[t],
        );
        rows.floss[start] = tn.frictionloss[t];
        group(
            &mut rows,
            start,
            RowKind::TendonFriction,
            tn.friction_solref[t],
            tn.friction_solimp[t],
            None,
        );
    }

    // ---- Joint limits ----
    for jnt in 0..model.njoints() {
        let Some(range) = j.range[jnt] else { continue };
        if j.kind[jnt] == JointKind::Ball {
            // One row on the rotation angle θ (MuJoCo): dist = max(range) − θ, pushing
            // back along the rotation axis.
            let a = j.qpos_adr[jnt];
            let mut q = [
                data.qpos[a],
                data.qpos[a + 1],
                data.qpos[a + 2],
                data.qpos[a + 3],
            ];
            let n = q.iter().map(|x| x * x).sum::<f64>().sqrt();
            if n >= MINVAL {
                q.iter_mut().for_each(|x| *x /= n);
            } else {
                q = [1.0, 0.0, 0.0, 0.0];
            }
            let (axis, s) = normalize3([q[1], q[2], q[3]]);
            let mut angle = 2.0 * s.atan2(q[0]);
            if angle > std::f64::consts::PI {
                angle -= 2.0 * std::f64::consts::PI;
            }
            let (axis, value) = normalize3(axis.map(|x| x * angle));
            let dist = range[0].max(range[1]) - value;
            let margin = j.limit_margin[jnt];
            if dist < margin {
                let d = j.dof_adr[jnt];
                let start = rows.len();
                let (cols, vals) = ([d, d + 1, d + 2], axis.map(|a| -a));
                let n = vals.iter().filter(|v| **v != 0.0).count();
                let (mut c, mut v) = ([0; 3], [0.0; 3]);
                for (k, (&ck, &vk)) in cols
                    .iter()
                    .zip(&vals)
                    .filter(|(_, v)| **v != 0.0)
                    .enumerate()
                {
                    (c[k], v[k]) = (ck, vk);
                }
                rows.push_sparse(
                    RowKind::Limit,
                    jnt,
                    &c[..n],
                    &v[..n],
                    dist,
                    margin,
                    dof_w[d],
                );
                group(
                    &mut rows,
                    start,
                    RowKind::Limit,
                    j.limit_solref[jnt],
                    j.limit_solimp[jnt],
                    None,
                );
            }
            continue;
        }
        if !matches!(j.kind[jnt], JointKind::Hinge | JointKind::Slide) {
            continue;
        }
        let (q, d, margin) = (
            data.qpos[j.qpos_adr[jnt]],
            j.dof_adr[jnt],
            j.limit_margin[jnt],
        );
        for side in [-1.0f64, 1.0] {
            let dist = side * (range[if side < 0.0 { 0 } else { 1 }] - q);
            if dist < margin {
                let start = rows.len();
                rows.push_sparse(RowKind::Limit, jnt, &[d], &[-side], dist, margin, dof_w[d]);
                group(
                    &mut rows,
                    start,
                    RowKind::Limit,
                    j.limit_solref[jnt],
                    j.limit_solimp[jnt],
                    None,
                );
            }
        }
    }

    // ---- Tendon limits ----
    for t in 0..tn.len() {
        let Some(range) = tn.range[t] else { continue };
        let (len, margin) = (data.ten_length[t], tn.margin[t]);
        for side in [-1.0f64, 1.0] {
            let dist = side * (range[if side < 0.0 { 0 } else { 1 }] - len);
            if dist < margin {
                let start = rows.len();
                let jac: Vec<f64> = data.ten_j[t].iter().map(|x| x * -side).collect();
                rows.push(
                    RowKind::TendonLimit,
                    t,
                    &jac,
                    dist,
                    margin,
                    data.ten_invweight0[t],
                );
                group(
                    &mut rows,
                    start,
                    RowKind::TendonLimit,
                    tn.limit_solref[t],
                    tn.limit_solimp[t],
                    None,
                );
            }
        }
    }

    // ---- Contacts ----
    let mut contacts = std::mem::take(&mut rows.contacts);
    mujoco_contacts(model, data, &mut contacts);
    let more: usize = contacts.iter().map(|c| 2 * c.dim.max(1) - 1).sum();
    rows.reserve(more, more * 12);
    let (mut chain, mut cols) = (Vec::new(), Vec::new());
    for (id, con) in contacts.iter().enumerate() {
        // Found within the gap: reported, but not a constraint yet (MuJoCo's `exclude`).
        if con.dist >= con.margin {
            continue;
        }
        // Relative velocity (and spin) of body 2 against body 1 at the contact, in the
        // contact frame. Walk both DOF chains down to their common ancestor, like MuJoCo.
        // (DOF, translation rows, rotation rows), DOFs descending.
        chain.clear();
        let mut da = [
            model.body_last_dof(con.body[0]),
            model.body_last_dof(con.body[1]),
        ];
        while da[0].is_some() || da[1].is_some() {
            if da[0] == da[1] {
                break;
            }
            let (side, dof) = if da[1] > da[0] {
                (1, da[1].unwrap())
            } else {
                (0, da[0].unwrap())
            };
            da[side] = model.dof_parent[dof];
            let c = &data.cdof[dof];
            let sgn = if side == 1 { 1.0 } else { -1.0 };
            let jp = scale(
                add([c[3], c[4], c[5]], cross([c[0], c[1], c[2]], con.pos)),
                sgn,
            );
            let f = &con.frame;
            // Rotation rows only for torsional and rolling friction.
            let rot = if con.dim > 3 {
                let w = scale([c[0], c[1], c[2]], sgn);
                [dot(f[0], w), dot(f[1], w), dot(f[2], w)]
            } else {
                [0.0; 3]
            };
            chain.push((dof, [dot(f[0], jp), dot(f[1], jp), dot(f[2], jp)], rot));
        }
        chain.reverse();
        cols.clear();
        cols.extend(chain.iter().map(|c| c.0));
        // Row k of the contact: 0 normal, 1-2 sliding, 3 twisting, 4-5 rolling.
        let dir = |k: usize, x: &(usize, Vec3, Vec3)| if k < 3 { x.1[k] } else { x.2[k - 3] };
        let tran = body_w[con.body[0]][0] + body_w[con.body[1]][0];
        let rot = body_w[con.body[0]][1] + body_w[con.body[1]][1];
        let start = rows.len();
        let (dim, f) = (con.dim, con.friction);
        let kind = if dim == 1 {
            rows.push_with(
                RowKind::Frictionless,
                id,
                &cols,
                chain.iter().map(|x| x.1[0]),
                con.dist,
                con.margin,
                tran,
            );
            RowKind::Frictionless
        } else if opts.cone == Cone::Pyramidal {
            for k in 1..dim {
                let da = tran + f[k - 1] * f[k - 1] * if k - 1 < 2 { tran } else { rot };
                for sign in [1.0, -1.0] {
                    let mu = sign * f[k - 1];
                    rows.push_with(
                        RowKind::Pyramidal,
                        id,
                        &cols,
                        chain.iter().map(|x| x.1[0] + dir(k, x) * mu),
                        con.dist,
                        con.margin,
                        da,
                    );
                }
            }
            RowKind::Pyramidal
        } else {
            for k in 0..dim {
                let (pos, margin) = if k == 0 {
                    (con.dist, con.margin)
                } else {
                    (0.0, 0.0)
                };
                rows.push_with(
                    RowKind::Elliptic,
                    id,
                    &cols,
                    chain.iter().map(|x| dir(k, x)),
                    pos,
                    margin,
                    if k < 3 { tran } else { rot },
                );
            }
            RowKind::Elliptic
        };
        group(&mut rows, start, kind, con.solref, con.solimp, Some(id));
    }
    rows.contacts = contacts;

    // ---- Softness of each row (MuJoCo's mj_makeImpedance, classic integrators) ----
    let n = rows.len();
    let h = model.timestep;
    rows.r.resize(n, 0.0);
    rows.d.resize(n, 0.0);
    rows.aref.resize(n, 0.0);
    let mut rk = Vec::new();
    for gi in 0..rows.groups.len() {
        let g = rows.groups[gi];
        let mut sr = g.solref;
        if sr[0] > 0.0 && sr[1] > 0.0 {
            sr[0] = sr[0].max(2.0 * h); // refsafe
        }
        let si = [
            g.solimp[0].clamp(MINIMP, MAXIMP),
            g.solimp[1].clamp(MINIMP, MAXIMP),
            g.solimp[2].max(0.0),
            g.solimp[3].clamp(MINIMP, MAXIMP),
            g.solimp[4].max(1.0),
        ];
        let k_spring = if sr[0] > 0.0 {
            1.0 / (si[1] * si[1] * sr[0] * sr[0] * sr[1] * sr[1]).max(MINVAL)
        } else {
            -sr[0] / (si[1] * si[1]).max(MINVAL)
        };
        let b_damp = if sr[1] > 0.0 {
            2.0 / (si[1] * sr[0]).max(MINVAL)
        } else {
            -sr[1] / si[1].max(MINVAL)
        };
        let i = g.start;
        let imp = impedance(&si, g.imp_pos.unwrap_or(rows.pos[i] - rows.margin[i]));
        let r_base = ((1.0 - imp) * rows.diag_a[i] / imp).max(MINVAL);
        // Per-row R and spring stiffness (friction directions have no spring).
        rk.clear();
        rk.resize(
            g.len,
            (
                r_base,
                if matches!(g.kind, RowKind::Friction | RowKind::TendonFriction) {
                    0.0
                } else {
                    k_spring
                },
            ),
        );
        let ratio = opts.impratio;
        match g.kind {
            RowKind::Equality => {
                // Each row its own weight (a weld's rotation rows use rotational inertia).
                for (k, x) in rk.iter_mut().enumerate() {
                    x.0 = ((1.0 - imp) * rows.diag_a[i + k] / imp).max(MINVAL);
                }
            }
            RowKind::Pyramidal => {
                let con = &mut rows.contacts[g.contact.unwrap()];
                let mu = if ratio == 1.0 {
                    con.friction[0]
                } else {
                    con.friction[0] * ((r_base / ratio.max(MINVAL)) / r_base).sqrt()
                };
                con.mu = mu;
                rk.fill((2.0 * mu * mu * r_base, k_spring));
            }
            RowKind::Elliptic => {
                let con = &mut rows.contacts[g.contact.unwrap()];
                let f = con.friction;
                let r1 = if ratio == 1.0 {
                    r_base
                } else {
                    r_base / ratio.max(MINVAL)
                };
                con.mu = if r1 == r_base {
                    f[0]
                } else {
                    f[0] * (r1 / r_base).sqrt()
                };
                if g.len > 1 {
                    rk[1] = (r1, 0.0);
                    let num = (r1 * f[0]) * f[0];
                    for jj in 1..g.len - 1 {
                        let fj = f[jj];
                        rk[jj + 1] = if f[0] == 1.0 && fj == 1.0 {
                            (r1, 0.0)
                        } else if jj > 1 && fj == f[jj - 1] {
                            rk[jj]
                        } else {
                            (num / (fj * fj), 0.0)
                        };
                    }
                }
            }
            _ => {}
        }
        for (k, &(r, kk)) in rk.iter().enumerate() {
            let row = i + k;
            rows.r[row] = r;
            rows.d[row] = 1.0 / r;
            rows.diag_a[row] = r * imp / (1.0 - imp);
            // Reference acceleration: a spring-damper back to the surface.
            let vel = rows.jac_dot(row, &data.qvel);
            rows.aref[row] = -b_damp * vel - kk * imp * (rows.pos[row] - rows.margin[row]);
        }
    }
    jdot_v(model, data, &mut rows);
    rows
}

/// Subtract `J̇·v` from the reference acceleration of connect and weld rows (MuJoCo's
/// `mj_Jdotv`): the anchors' Jacobians change as the bodies move, and without this the
/// constraint drifts on fast motion.
fn jdot_v(model: &Model, data: &Data, rows: &mut Rows) {
    let eqs = &model.equalities;
    for g in rows.groups.iter().filter(|g| g.kind == RowKind::Equality) {
        let e = rows.id[g.start];
        let weld = match eqs.kind[e] {
            EqualityKind::Connect => false,
            EqualityKind::Weld => true,
            EqualityKind::Joint | EqualityKind::Tendon => continue,
            #[cfg(feature = "planned")]
            _ => crate::planned::not_yet("flex equality constraints"),
        };
        let dat = data.eq_data[e];
        let (b1, b2) = (eqs.obj1[e], eqs.obj2[e].unwrap_or(0));
        let (a1, a2) = if weld {
            ([dat[3], dat[4], dat[5]], [dat[0], dat[1], dat[2]])
        } else {
            ([dat[0], dat[1], dat[2]], [dat[3], dat[4], dat[5]])
        };
        let p1 = add(mat_vec(&quat_to_mat(data.xquat[b1]), a1), data.xpos[b1]);
        let p2 = add(mat_vec(&quat_to_mat(data.xquat[b2]), a2), data.xpos[b2]);
        let (jdv1, jrdv1) = jac_dot_v(model, data, b1, p1);
        let (jdv2, jrdv2) = jac_dot_v(model, data, b2, p2);
        for k in 0..3 {
            rows.aref[g.start + k] -= jdv1[k] - jdv2[k];
        }
        if weld {
            let ts = dat[10];
            let rel = [dat[6], dat[7], dat[8], dat[9]];
            let q0r = mul_quat(data.xquat[b1], rel);
            let q1 = mul_quat(data.xquat[b2], eqs.frame2[e]);
            let negq1 = [q1[0], -q1[1], -q1[2], -q1[3]];
            let w1 = [data.cvel[b1][0], data.cvel[b1][1], data.cvel[b1][2]];
            let w2 = [data.cvel[b2][0], data.cvel[b2][1], data.cvel[b2][2]];
            let dw = sub(w1, w2);
            let qdot0r = mul_quat(deriv_quat(data.xquat[b1], w1), rel);
            let qd1 = deriv_quat(q1, w2);
            let negqdot1 = [qd1[0], -qd1[1], -qd1[2], -qd1[3]];
            let t1 = mul_quat(mul_quat_axis(negqdot1, dw), q0r);
            let t2 = mul_quat(mul_quat_axis(negq1, sub(jrdv1, jrdv2)), q0r);
            let t3 = mul_quat(mul_quat_axis(negq1, dw), qdot0r);
            for k in 0..3 {
                rows.aref[g.start + 3 + k] -= 0.5 * (t1[k + 1] + t2[k + 1] + t3[k + 1]) * ts;
            }
        }
    }
}

/// `J̇·qvel` (translation at point `p`, rotation) of `body` (MuJoCo's `mj_jacDot`).
fn jac_dot_v(model: &Model, data: &Data, body: usize, p: Vec3) -> (Vec3, Vec3) {
    let cv = &data.cvel[body];
    // Velocity of the point itself.
    let pvel = add([cv[3], cv[4], cv[5]], cross([cv[0], cv[1], cv[2]], p));
    let (mut jp, mut jr) = ([0.0; 3], [0.0; 3]);
    let mut dof = model.body_last_dof(body);
    while let Some(i) = dof {
        let b = model.dof_body[i];
        // Quaternion DOFs (ball, free rotation) turn with the body's own full velocity.
        let quat_dof = model.body_joints(b).any(|jn| {
            let (adr, kind) = (model.joints.dof_adr[jn], model.joints.kind[jn]);
            match kind {
                JointKind::Ball => (adr..adr + 3).contains(&i),
                JointKind::Free => (adr + 3..adr + 6).contains(&i),
                _ => false,
            }
        });
        let cd = if quat_dof {
            cross_motion(&data.cvel[b], &data.cdof[i])
        } else {
            data.cdof_dot[i]
        };
        let c = &data.cdof[i];
        let ang = [cd[0], cd[1], cd[2]];
        let t = add(
            add([cd[3], cd[4], cd[5]], cross(ang, p)),
            cross([c[0], c[1], c[2]], pvel),
        );
        let v = data.qvel[i];
        for k in 0..3 {
            jr[k] += ang[k] * v;
            jp[k] += t[k] * v;
        }
        dof = model.dof_parent[i];
    }
    (jp, jr)
}

/// MuJoCo's `mju_derivQuat`: time derivative of `q` turning at angular velocity `w`.
fn deriv_quat(q: [f64; 4], w: Vec3) -> [f64; 4] {
    [
        0.5 * (-w[0] * q[1] - w[1] * q[2] - w[2] * q[3]),
        0.5 * (w[0] * q[0] + w[1] * q[3] - w[2] * q[2]),
        0.5 * (-w[0] * q[3] + w[1] * q[0] + w[2] * q[1]),
        0.5 * (w[0] * q[2] - w[1] * q[1] + w[2] * q[0]),
    ]
}

/// The constraint cost at `jar = J a − aref`: each row's force into `force`, and each
/// active block of the cost's Hessian (in row space) to `block(first row, rows, values)`.
pub(crate) fn evaluate(
    rows: &Rows,
    jar: &[f64],
    force: &mut [f64],
    mut block: impl FnMut(usize, usize, &Block),
) -> f64 {
    let mut cost = 0.0;
    force.fill(0.0);
    #[inline(always)]
    fn quad<F: FnMut(usize, usize, &Block)>(
        rows: &Rows,
        jar: &[f64],
        i: usize,
        cost: &mut f64,
        force: &mut [f64],
        block: &mut F,
    ) {
        force[i] = -rows.d[i] * jar[i];
        *cost += 0.5 * rows.d[i] * jar[i] * jar[i];
        block(i, 1, &Block::Diag(rows.d[i]));
    }
    for g in &rows.groups {
        match g.kind {
            RowKind::Friction | RowKind::TendonFriction => {
                let i = g.start;
                let (r, fl) = (rows.r[i], rows.floss[i]);
                if jar[i] <= -r * fl {
                    force[i] = fl;
                    cost += -0.5 * r * fl * fl - fl * jar[i];
                } else if jar[i] >= r * fl {
                    force[i] = -fl;
                    cost += -0.5 * r * fl * fl + fl * jar[i];
                } else {
                    quad(rows, jar, i, &mut cost, force, &mut block);
                }
            }
            RowKind::Elliptic if g.len > 1 => {
                let con = &rows.contacts[g.contact.unwrap()];
                let (i, dim, mu, f) = (g.start, g.len, con.mu, con.friction);
                let n = jar[i] * mu;
                let mut u = [0.0; 5];
                for k in 1..dim {
                    u[k - 1] = jar[i + k] * f[k - 1];
                }
                let t = u[..dim - 1].iter().map(|x| x * x).sum::<f64>().sqrt();
                if n >= mu * t || (t <= 0.0 && n >= 0.0) {
                    // Inside the cone, moving apart: no force.
                } else if mu * n + t <= 0.0 || (t <= 0.0 && n < 0.0) {
                    for k in i..i + dim {
                        quad(rows, jar, k, &mut cost, force, &mut block);
                    }
                } else {
                    // On the cone's surface: cost ½ Dm (N − μT)².
                    let dm = rows.d[i] / (mu * mu * (1.0 + mu * mu));
                    let w = n - mu * t;
                    cost += 0.5 * dm * w * w;
                    let fnorm = -dm * w * mu;
                    force[i] = fnorm;
                    // ∂w/∂jar and ∂²w/∂jar² (tangential block).
                    let mut gw = [mu; 6];
                    for k in 1..dim {
                        force[i + k] = -fnorm * (u[k - 1] / t) * f[k - 1];
                        gw[k] = -mu * f[k - 1] * u[k - 1] / t;
                    }
                    block(
                        i,
                        dim,
                        &Block::Cone {
                            dim,
                            dm,
                            w,
                            mu,
                            t,
                            gw,
                            u,
                            f,
                        },
                    );
                }
            }
            RowKind::Equality => {
                for k in g.start..g.start + g.len {
                    quad(rows, jar, k, &mut cost, force, &mut block);
                }
            }
            _ => {
                // One-sided rows: push only while violated.
                for k in g.start..g.start + g.len {
                    if jar[k] < 0.0 {
                        quad(rows, jar, k, &mut cost, force, &mut block);
                    }
                }
            }
        }
    }
    cost
}

/// A group's block of the cost's Hessian in its rows, as `evaluate` reports it.
#[derive(Clone, Copy)]
pub(crate) enum Block {
    /// One quadratic row: its `D`.
    Diag(f64),
    /// An elliptic cone on its surface, cost ½ dm w² with w = N − μT: the Hessian is
    /// dm (∇w ∇wᵀ + w ∇²w).
    Cone {
        dim: usize,
        dm: f64,
        w: f64,
        mu: f64,
        t: f64,
        gw: [f64; 6],
        u: [f64; 5],
        f: [f64; 5],
    },
}

impl Block {
    /// The block, dense (`dim × dim`, row-major) into `out`.
    fn dense(&self, out: &mut Vec<f64>) {
        match *self {
            Block::Diag(d) => out.push(d),
            Block::Cone {
                dim,
                dm,
                w,
                mu,
                t,
                gw,
                u,
                f,
            } => {
                for a in 0..dim {
                    for b in 0..dim {
                        let mut v = gw[a] * gw[b];
                        if a > 0 && b > 0 {
                            let delta = if a == b { 1.0 / t } else { 0.0 };
                            let h2 = -mu
                                * f[a - 1]
                                * f[b - 1]
                                * (delta - u[a - 1] * u[b - 1] / (t * t * t));
                            v += w * h2;
                        }
                        out.push(dm * v);
                    }
                }
            }
        }
    }

    /// A cone block as `Vᵀ V`, V of rank `dim − 1` (row-major `dim` wide into `v`); returns
    /// V's rows (MuJoCo's `primalConeFactor`). Row 0 is √dm ∇w; the tangential curvature
    /// dm·s·F (I − ûûᵀ) F, s = −wμ/t > 0 on the surface, takes an orthonormal basis of û's
    /// complement (a Householder reflector's rows past the first).
    fn cone_factor(&self, v: &mut [f64; 30]) -> usize {
        let Block::Cone {
            dim,
            dm,
            w,
            mu,
            t,
            gw,
            u,
            f,
        } = *self
        else {
            unreachable!("only a cone has a factor")
        };
        let m = dim - 1;
        let sd = dm.sqrt();
        for k in 0..dim {
            v[k] = sd * gw[k];
        }
        let s = -w * mu / t;
        if s <= 0.0 || m < 2 {
            return 1;
        }
        let wt = (dm * s).sqrt();
        let mut h = [0.0; 5];
        for j in 0..m {
            h[j] = u[j] / t;
        }
        if m == 2 {
            v[3] = 0.0;
            v[4] = -wt * h[1] * f[0];
            v[5] = wt * h[0] * f[1];
            return 2;
        }
        h[0] += if h[0] >= 0.0 { 1.0 } else { -1.0 };
        let inv = 2.0 / h[..m].iter().map(|x| x * x).sum::<f64>();
        for k in 1..m {
            let sc = inv * h[k];
            let row = &mut v[k * dim..(k + 1) * dim];
            row[0] = 0.0;
            for j in 0..m {
                let e = if j == k { 1.0 } else { 0.0 };
                row[j + 1] = wt * (e - sc * h[j]) * f[j];
            }
        }
        m
    }
}

/// A friction row's zone at `v` (−1 linear below, 0 quadratic, 1 linear above) and cost.
#[inline(always)]
fn friction_zone(v: f64, r: f64, fl: f64, d: f64) -> (i8, f64) {
    if v <= -r * fl {
        (-1, -0.5 * r * fl * fl - fl * v)
    } else if v >= r * fl {
        (1, -0.5 * r * fl * fl + fl * v)
    } else {
        (0, 0.5 * d * v * v)
    }
}

/// An elliptic cone at `x` along `p`: its zone (as `cone_cost`), cost, and the cost's first
/// and second derivatives along `p`.
#[inline(always)]
fn cone_point(rows: &Rows, g: &Group, x: &[f64], p: &[f64]) -> (u8, f64, f64, f64) {
    let con = &rows.contacts[g.contact.unwrap()];
    let (dim, mu, f) = (g.len, con.mu, con.friction);
    let n = x[0] * mu;
    let mut u = [0.0; 5];
    for k in 1..dim {
        u[k - 1] = x[k] * f[k - 1];
    }
    let t = u[..dim - 1].iter().map(|v| v * v).sum::<f64>().sqrt();
    if n >= mu * t || (t <= 0.0 && n >= 0.0) {
        (0, 0.0, 0.0, 0.0)
    } else if mu * n + t <= 0.0 || (t <= 0.0 && n < 0.0) {
        let (mut c, mut d1, mut d2) = (0.0, 0.0, 0.0);
        for k in 0..dim {
            let d = rows.d[g.start + k];
            c += 0.5 * d * x[k] * x[k];
            d1 += d * x[k] * p[k];
            d2 += d * p[k] * p[k];
        }
        (2, c, d1, d2)
    } else {
        // Cost ½ dm w², w = N − μT: slope dm w (∇w·p), curvature pᵀ dm (∇w∇wᵀ + w∇²w) p.
        let dm = rows.d[g.start] / (mu * mu * (1.0 + mu * mu));
        let w = n - mu * t;
        let (mut fu, mut ff) = (0.0, 0.0);
        for k in 1..dim {
            let fp = f[k - 1] * p[k];
            fu += fp * u[k - 1];
            ff += fp * fp;
        }
        let gp = mu * p[0] - mu * fu / t;
        let d2 = dm * (gp * gp - w * mu * (ff / t - fu * fu / (t * t * t)));
        (1, 0.5 * dm * w * w, dm * w * gp, d2)
    }
}

/// An elliptic cone's zone (0 no force, 1 on the surface, 2 all rows quadratic) and cost.
fn cone_cost(rows: &Rows, g: &Group, jar: &[f64]) -> (u8, f64) {
    let con = &rows.contacts[g.contact.unwrap()];
    let (dim, mu, f) = (g.len, con.mu, con.friction);
    let n = jar[0] * mu;
    let t = (1..dim)
        .map(|k| (jar[k] * f[k - 1]).powi(2))
        .sum::<f64>()
        .sqrt();
    if n >= mu * t || (t <= 0.0 && n >= 0.0) {
        (0, 0.0)
    } else if mu * n + t <= 0.0 || (t <= 0.0 && n < 0.0) {
        let c = (0..dim)
            .map(|k| 0.5 * rows.d[g.start + k] * jar[k] * jar[k])
            .sum();
        (2, c)
    } else {
        let dm = rows.d[g.start] / (mu * mu * (1.0 + mu * mu));
        let w = n - mu * t;
        (1, 0.5 * dm * w * w)
    }
}

/// The solver's working vectors, kept per thread between calls (no allocation per step).
#[derive(Default)]
struct Work {
    ja: Vec<f64>,
    jar: Vec<f64>,
    jp: Vec<f64>,
    force: Vec<f64>,
    diff: Vec<f64>,
    mdiff: Vec<f64>,
    a: Vec<f64>,
    g: Vec<f64>,
    p: Vec<f64>,
    mp: Vec<f64>,
    minv: Vec<f64>,
    v: Vec<f64>,
    tmp: Vec<f64>,
    state: Vec<u8>,
    fstate: Vec<u8>,
    blocks: Vec<(usize, Block)>,
    base: Vec<(i8, f64)>,
}

/// `v` emptied and refilled with `n` copies of `x`.
fn refill<T: Clone>(mut v: Vec<T>, n: usize, x: T) -> Vec<T> {
    v.clear();
    v.resize(n, x);
    v
}

thread_local! {
    static WORK: std::cell::RefCell<Work> = std::cell::RefCell::new(Work::default());
    static HESS: std::cell::RefCell<Vec<f64>> = const { std::cell::RefCell::new(Vec::new()) };
    /// The sparse factor, whose analysis carries over to the next step on this thread.
    static FACTOR: std::cell::RefCell<Cholesky> = std::cell::RefCell::new(Cholesky::default());
}

/// Below this many DOFs the Newton Hessian is factored dense, above it sparse (MuJoCo's
/// `mjJAC_AUTO` switches at the same size).
const SPARSE_NV: usize = 60;

/// Solve for the constraint forces: fills `rows.force` and `rows.iterations`, and returns
/// the joint forces `Jᵀ f`. `a0` is the unconstrained acceleration, `M` is `data.qm`.
///
/// `opts.method` picks the algorithm (PGS: see `physics::pgs`). Newton and CG:
/// Newton's method on the convex cost (MuJoCo's `mj_solNewton`): starts from `warm` (the
/// last step's acceleration) when that costs less than `a0`, and stops with MuJoCo's
/// criteria at `opts.tolerance`: small improvement, gradient or Newton decrement, all
/// relative to the trace of `M`.
pub fn solve(
    model: &Model,
    data: &Data,
    rows: &mut Rows,
    a0: &[f64],
    warm: Option<&[f64]>,
    opts: &ConstraintOptions,
) -> Vec<f64> {
    if opts.method == Method::PGS {
        return crate::physics::pgs::solve(model, data, rows, a0, warm, opts);
    }
    let sparse = model.nv() >= SPARSE_NV;
    solve_with(model, data, rows, a0, warm, opts, sparse)
}

/// `solve`, with the Hessian factored sparse or dense.
fn solve_with(
    model: &Model,
    data: &Data,
    rows: &mut Rows,
    a0: &[f64],
    warm: Option<&[f64]>,
    opts: &ConstraintOptions,
    sparse: bool,
) -> Vec<f64> {
    let nv = model.nv();
    let n = rows.len();
    let m = &data.qm;
    let mul_m =
        |x: &[f64], out: &mut [f64]| crate::physics::dynamics::mul_mass_matrix(model, m, x, out);
    let mut w = WORK.with_borrow_mut(std::mem::take);
    let mut ja = refill(std::mem::take(&mut w.ja), n, 0.0);
    let mut jar = refill(std::mem::take(&mut w.jar), n, 0.0);
    let mut jp = refill(std::mem::take(&mut w.jp), n, 0.0);
    let mut force = refill(std::mem::take(&mut w.force), n, 0.0);
    let mut diff = refill(std::mem::take(&mut w.diff), nv, 0.0);
    let mut mdiff = refill(std::mem::take(&mut w.mdiff), nv, 0.0);
    let mut a = std::mem::take(&mut w.a);
    a.clear();
    a.extend_from_slice(a0);
    rows.iterations = 0;
    if n > 0 {
        // `jar` = J a − aref and `mdiff` = M (a − a0) at the start; afterwards both follow
        // `a` along each step (as MuJoCo's Jaref and Ma), with no product recomputed.
        rows.mul(a0, &mut ja);
        for i in 0..n {
            jar[i] = ja[i] - rows.aref[i];
        }
        // Start from the last step's answer if it is better (cost relative to a0's).
        if let Some(warm) = warm.filter(|w| w.len() == nv) {
            rows.mul(warm, &mut ja);
            for i in 0..n {
                ja[i] -= rows.aref[i];
            }
            let mut cw = evaluate(rows, &ja, &mut force, |_, _, _| {});
            for k in 0..nv {
                diff[k] = warm[k] - a0[k];
            }
            mul_m(&diff, &mut mdiff);
            cw += 0.5 * dot_n(&diff, &mdiff);
            let c0 = evaluate(rows, &jar, &mut force, |_, _, _| {});
            if cw <= c0 {
                a.copy_from_slice(warm);
                std::mem::swap(&mut ja, &mut jar);
            } else {
                diff.fill(0.0);
                mdiff.fill(0.0);
            }
        }
        let trace: f64 = (0..nv).map(|i| m[i * nv + i]).sum();
        let scale = 1.0 / trace.max(MINVAL);
        let tol = opts.tolerance;
        // The Hessian's dense storage, kept per thread between steps (it is reset before
        // use, and only the entries the factorization reads are).
        let mut hess = HESS.with_borrow_mut(std::mem::take);
        hess.resize(nv * nv, 0.0);
        let mut last_cost: Option<f64> = None;
        let mut factor = FACTOR.with_borrow_mut(std::mem::take);
        if sparse {
            factor.analyze(model, rows);
        }
        // Each row's part in the Hessian (0 none, 1 its own `D`, 2 a cone block), now and
        // when it was last factored: the factor is kept, or updated row by row, while
        // few rows change (MuJoCo's `HessianIncremental`).
        let mut state = refill(std::mem::take(&mut w.state), n, 0u8);
        let mut fstate = refill(std::mem::take(&mut w.fstate), n, 0u8);
        let mut factored = false;
        let mut blocks = std::mem::take(&mut w.blocks);
        blocks.clear();
        let mut v = refill(std::mem::take(&mut w.v), nv, 0.0);
        let mut tmp = std::mem::take(&mut w.tmp);
        let mut g = std::mem::take(&mut w.g);
        let mut p = std::mem::take(&mut w.p);
        let mut mp = refill(std::mem::take(&mut w.mp), nv, 0.0);
        let mut minv_g = std::mem::take(&mut w.minv);
        let mut base = std::mem::take(&mut w.base);
        // CG: the search direction, and the last (minus) gradient and its M⁻¹ multiple.
        let cg = opts.method == Method::CG;
        let (mut gold, mut mgold) = (vec![0.0; if cg { nv } else { 0 }], Vec::new());
        mgold.resize(gold.len(), 0.0);
        let mut search = vec![0.0; gold.len()];
        loop {
            // Cost, gradient M(a − a0) − Jᵀf and Hessian M + Jᵀ H J at `a`.
            blocks.clear();
            state.fill(0);
            let cost = 0.5 * dot_n(&diff, &mdiff)
                + evaluate(rows, &jar, &mut force, |s, len, hb| {
                    blocks.push((s, *hb));
                    state[s..s + len].fill(if len == 1 { 1 } else { 2 });
                });
            g.clear();
            g.extend(mdiff.iter().map(|x| -x));
            rows.mul_t_add(&force, &mut g);
            // `g` is now minus the gradient; the Newton direction p = H⁻¹ (−gradient).
            let gradient = scale * g.iter().map(|x| x * x).sum::<f64>().sqrt();
            // MuJoCo's stopping rules that need no Hessian: small improvement or gradient
            // (and before the first step, also a small gap `½ gᵀ M⁻¹ g`).
            let done = match last_cost {
                // CG stops on the gap alone (its answers are accurate in cost; Newton's
                // also need the gradient, as MuJoCo).
                None => {
                    (cg || gradient < tol) && {
                        minv_g.clear();
                        minv_g.extend_from_slice(&g);
                        solve_mass_matrix(model, &data.qld, &mut minv_g);
                        (0.5 * scale * dot_n(&g, &minv_g)).max(0.0) < tol
                    }
                }
                Some(c) => {
                    let improvement = scale * (c - cost);
                    (improvement > 0.0 && improvement < tol) || gradient < tol
                }
            };
            if done || rows.iterations >= opts.iterations.max(1) {
                break;
            }
            if cg {
                // p = M⁻¹ g (g is minus the gradient), turned conjugate to the last
                // directions by Hager and Zhang's rule (MuJoCo's CG).
                p.clear();
                p.extend_from_slice(&g);
                solve_mass_matrix(model, &data.qld, &mut p);
                if last_cost.is_none() {
                    search.copy_from_slice(&p);
                } else {
                    // In MuJoCo's signs: grad = −g, Mgrad = −p, y = grad − gradold.
                    let (mut d_y, mut y_my, mut y_mgrad, mut d_grad) = (0.0, 0.0, 0.0, 0.0);
                    for k in 0..nv {
                        let y = -(g[k] - gold[k]);
                        let my = -(p[k] - mgold[k]);
                        d_y += search[k] * y;
                        y_my += y * my;
                        y_mgrad += y * -p[k];
                        d_grad += search[k] * -g[k];
                    }
                    let beta = if d_y < MINVAL {
                        0.0
                    } else {
                        let hz = (y_mgrad - 2.0 * (y_my / d_y) * d_grad) / d_y;
                        let d_norm = dot_n(&search, &search).sqrt();
                        let g_norm = dot_n(&g, &g).sqrt();
                        let eta_k = -1.0 / (d_norm * g_norm.min(0.01)).max(MINVAL);
                        hz.max(eta_k)
                    };
                    for k in 0..nv {
                        search[k] = p[k] + beta * search[k];
                    }
                }
                gold.copy_from_slice(&g);
                mgold.copy_from_slice(&p);
                p.copy_from_slice(&search);
            }
            let cones = state.contains(&2) || fstate.contains(&2);
            let same = cg || (factored && !cones && state == fstate);
            if !same {
                let changed = (0..n).filter(|&i| state[i] != fstate[i]).count();
                let limit = if sparse { nv / 4 } else { RANK1_UPDATES };
                let mut updated = factored && !cones && changed <= limit;
                if updated {
                    for i in (0..n).filter(|&i| state[i] != fstate[i]) {
                        // ± D_i J_iᵀ J_i, as the rank-1 update of v = √D_i J_iᵀ.
                        let sd = rows.d[i].sqrt();
                        let (c, val) = rows.row(i);
                        let ok = if sparse {
                            factor.update(c, val, sd, state[i] == 1)
                        } else {
                            v.fill(0.0);
                            for (&c, x) in c.iter().zip(val) {
                                v[c] = sd * x;
                            }
                            cholesky_rank1(&mut hess, nv, &mut v, state[i] == 1)
                        };
                        if !ok {
                            updated = false;
                            break;
                        }
                    }
                }
                if !updated {
                    // Rebuild the lower triangle of M + Jᵀ H J and factor it.
                    if sparse {
                        factor.reset(&mut hess, m);
                    } else {
                        hess.copy_from_slice(m);
                    }
                    add_blocks(rows, &blocks, &mut hess, nv, &mut tmp);
                    if sparse {
                        factor.factor(&hess);
                    } else {
                        cholesky_factor(&mut hess, nv);
                    }
                }
                fstate.copy_from_slice(&state);
                factored = true;
            }
            if !cg {
                p.clear();
                p.extend_from_slice(&g);
                if sparse {
                    factor.solve(&mut p);
                } else {
                    cholesky_solve_factored(&hess, nv, &mut p);
                }
                // The Newton decrement `½ gᵀ H⁻¹ g`: the improvement the next step promises
                // (before the first step, only together with a small gradient, as MuJoCo).
                let decrement = (0.5 * scale * dot_n(&g, &p)).max(0.0);
                if decrement < tol && (last_cost.is_some() || gradient < tol) {
                    break;
                }
            }
            let pn = p.iter().fold(0.0f64, |s, x| s.max(x.abs()));
            let an = a.iter().fold(1.0f64, |s, x| s.max(x.abs()));
            if pn.is_nan() || pn <= 1e-15 * an {
                break;
            }
            rows.mul(&p, &mut jp);
            mul_m(&p, &mut mp);
            // MuJoCo's line search tolerance: `tolerance · ls_tolerance · |p| / scale`.
            let pnorm = p.iter().map(|x| x * x).sum::<f64>().sqrt();
            let gtol = tol * opts.ls_tolerance * pnorm / scale;
            let mut search = LineSearch::new(
                rows,
                dot_n(&p, &mp),
                dot_n(&mp, &diff),
                &jar,
                &jp,
                std::mem::take(&mut base),
            );
            let alpha = search.run(gtol, opts.ls_iterations);
            base = search.base;
            rows.iterations += 1;
            for k in 0..nv {
                a[k] += alpha * p[k];
                diff[k] += alpha * p[k];
                mdiff[k] += alpha * mp[k];
            }
            for i in 0..n {
                jar[i] += alpha * jp[i];
            }
            last_cost = Some(cost);
            if alpha == 0.0 || alpha * pn <= 1e-16 * an {
                break;
            }
        }
        HESS.with_borrow_mut(|h| *h = hess);
        FACTOR.with_borrow_mut(|f| *f = factor);
        (w.state, w.fstate, w.blocks, w.v, w.tmp) = (state, fstate, blocks, v, tmp);
        (w.g, w.p, w.mp, w.minv, w.base) = (g, p, mp, minv_g, base);
    }
    evaluate(rows, &jar, &mut force, |_, _, _| {});
    rows.force.clear();
    rows.force.extend_from_slice(&force);
    rows.qacc.clear();
    rows.qacc.extend_from_slice(&a);
    let mut qfrc = vec![0.0; nv];
    rows.mul_t_add(&rows.force, &mut qfrc);
    (w.ja, w.jar, w.jp, w.force, w.diff, w.mdiff, w.a) = (ja, jar, jp, force, diff, mdiff, a);
    WORK.with_borrow_mut(|x| *x = w);
    qfrc
}

/// Add `Jᵀ H J` of each block `(first row, block)` to the lower triangle of the dense
/// `hess` (`nv × nv`).
fn add_blocks(
    rows: &Rows,
    blocks: &[(usize, Block)],
    hess: &mut [f64],
    nv: usize,
    tmp: &mut Vec<f64>,
) {
    let mut idx = 0;
    while idx < blocks.len() {
        let (s, b) = blocks[idx];
        idx += 1;
        match b {
            Block::Diag(_) => {
                // The single rows that follow over the same columns (a pyramidal contact's,
                // a connect's) go in together.
                let c = rows.row(s).0;
                let first = idx - 1;
                while idx < blocks.len()
                    && idx - first < 10
                    && matches!(blocks[idx].1, Block::Diag(_))
                    && rows.row(blocks[idx].0).0 == c
                {
                    idx += 1;
                }
                let batch = &blocks[first..idx];
                match batch.len() {
                    1 => add_rows::<1>(rows, batch, hess, nv, tmp),
                    2 => add_rows::<2>(rows, batch, hess, nv, tmp),
                    3 => add_rows::<3>(rows, batch, hess, nv, tmp),
                    4 => add_rows::<4>(rows, batch, hess, nv, tmp),
                    5 => add_rows::<5>(rows, batch, hess, nv, tmp),
                    6 => add_rows::<6>(rows, batch, hess, nv, tmp),
                    7 => add_rows::<7>(rows, batch, hess, nv, tmp),
                    8 => add_rows::<8>(rows, batch, hess, nv, tmp),
                    9 => add_rows::<9>(rows, batch, hess, nv, tmp),
                    _ => add_rows::<10>(rows, batch, hess, nv, tmp),
                }
            }
            Block::Cone { dim, .. } => {
                let (c0, _) = rows.row(s);
                if (1..dim).all(|x| rows.row(s + x).0 == c0) {
                    // A cone's rows share their columns: Jᵀ VᵀV J = (VJ)ᵀ(VJ).
                    let mut vf = [0.0; 30];
                    let nrow = b.cone_factor(&mut vf);
                    match dim {
                        3 => add_cone::<3, 2>(rows, s, &vf, nrow, hess, nv, tmp),
                        4 => add_cone::<4, 3>(rows, s, &vf, nrow, hess, nv, tmp),
                        _ => add_cone::<6, 5>(rows, s, &vf, nrow, hess, nv, tmp),
                    }
                } else {
                    let mut bval = Vec::new();
                    b.dense(&mut bval);
                    add_dense_block(rows, s, dim, &bval, hess, nv);
                }
            }
        }
    }
}

/// Add `Σ_q D_q J_qᵀ J_q` for `R` single rows `batch` over the same columns to the lower
/// triangle of `hess`: each entry a dot product over the rows, scattered once.
fn add_rows<const R: usize>(
    rows: &Rows,
    batch: &[(usize, Block)],
    hess: &mut [f64],
    nv: usize,
    tmp: &mut Vec<f64>,
) {
    let cols = rows.row(batch[0].0).0;
    let k = cols.len();
    if k == 0 {
        return;
    }
    // Column by column: J (first half) and D J (second half).
    tmp.clear();
    tmp.resize(2 * k * R, 0.0);
    let (jt, wt) = tmp.split_at_mut(k * R);
    for (q, &(s, b)) in batch.iter().enumerate() {
        let Block::Diag(d) = b else { unreachable!() };
        for (a, &v) in rows.row(s).1.iter().enumerate() {
            jt[a * R + q] = v;
            wt[a * R + q] = d * v;
        }
    }
    let (jt, wt) = (jt.as_chunks::<R>().0, wt.as_chunks::<R>().0);
    let lo = cols[0];
    let contiguous = cols[k - 1] - lo + 1 == k;
    for (a, &r) in cols.iter().enumerate() {
        let wa = wt[a];
        let row = &mut hess[r * nv..=r * nv + r];
        let dot = |jb: &[f64; R]| {
            let mut acc = 0.0;
            for q in 0..R {
                acc += wa[q] * jb[q];
            }
            acc
        };
        if contiguous {
            for (h, jb) in row[lo..].iter_mut().zip(&jt[..=a]) {
                *h += dot(jb);
            }
        } else {
            for (&c, jb) in cols[..=a].iter().zip(&jt[..=a]) {
                row[c] += dot(jb);
            }
        }
    }
}

/// Add a cone's `(VJ)ᵀ(VJ)` (`V`: its first `nrow` of `R` rows, `D` wide; the cone's
/// rows `s..s + D` share their columns) to the lower triangle of `hess`, in one pass
/// over the columns for `VJ` (kept column by column) and one over the triangle.
#[allow(clippy::too_many_arguments)]
fn add_cone<const D: usize, const R: usize>(
    rows: &Rows,
    s: usize,
    vf: &[f64; 30],
    nrow: usize,
    hess: &mut [f64],
    nv: usize,
    tmp: &mut Vec<f64>,
) {
    let cols = rows.row(s).0;
    let k = cols.len();
    if k == 0 {
        return;
    }
    let mut js: [&[f64]; D] = [&[]; D];
    for (c, j) in js.iter_mut().enumerate() {
        *j = &rows.row(s + c).1[..k];
    }
    let mut v = [[0.0; D]; R];
    for (r, vr) in v.iter_mut().enumerate().take(nrow) {
        vr.copy_from_slice(&vf[r * D..(r + 1) * D]);
    }
    tmp.clear();
    tmp.resize(k * R, 0.0);
    for (kk, out) in tmp.as_chunks_mut::<R>().0.iter_mut().enumerate() {
        let mut x = [0.0; D];
        for c in 0..D {
            x[c] = js[c][kk];
        }
        for r in 0..R {
            let mut acc = 0.0;
            for c in 0..D {
                acc += v[r][c] * x[c];
            }
            out[r] = acc;
        }
    }
    let lt: &[[f64; R]] = tmp.as_chunks::<R>().0;
    let lo = cols[0];
    let contiguous = cols[k - 1] - lo + 1 == k;
    for (a, &r) in cols.iter().enumerate() {
        let la = lt[a];
        let row = &mut hess[r * nv..=r * nv + r];
        let dot = |lb: &[f64; R]| {
            let mut acc = 0.0;
            for q in 0..R {
                acc += la[q] * lb[q];
            }
            acc
        };
        if contiguous {
            for (h, lb) in row[lo..].iter_mut().zip(&lt[..=a]) {
                *h += dot(lb);
            }
        } else {
            for (&c, lb) in cols[..=a].iter().zip(&lt[..=a]) {
                row[c] += dot(lb);
            }
        }
    }
}

/// Add `Jᵀ B J` for a dense block `B` (`len × len`) over rows `s..s + len` that may not
/// share their columns.
fn add_dense_block(rows: &Rows, s: usize, len: usize, bval: &[f64], hess: &mut [f64], nv: usize) {
    for x in 0..len {
        let (cx, vx) = rows.row(s + x);
        for y in 0..len {
            let hxy = bval[x * len + y];
            if hxy == 0.0 {
                continue;
            }
            let (cy, vy) = rows.row(s + y);
            for (&r, jr) in cx.iter().zip(vx) {
                let row = &mut hess[r * nv..=r * nv + r];
                let jh = jr * hxy;
                for (&c, jc) in cy.iter().zip(vy) {
                    if c > r {
                        break;
                    }
                    row[c] += jh * jc;
                }
            }
        }
    }
}

/// A point of the line search: the step, the cost there relative to the start, and the
/// cost's first and second derivatives along the search direction.
#[derive(Clone, Copy)]
struct Pnt {
    alpha: f64,
    cost: f64,
    d1: f64,
    d2: f64,
}

/// The lower cost of two points (ties: the smaller slope), MuJoCo's `primalBetterPnt`.
fn better(a: Pnt, b: Pnt) -> Pnt {
    if a.cost < b.cost || (a.cost == b.cost && a.d1.abs() <= b.d1.abs()) {
        a
    } else {
        b
    }
}

/// The cost along a search direction `p`: `φ(α) = ½α²·pMp + α·pMd + constraint cost`,
/// convex. MuJoCo's `PrimalSearch` finds its minimum, at most `ls_iterations` evaluations.
struct LineSearch<'a> {
    rows: &'a Rows,
    pmp: f64,
    pmd: f64,
    jar: &'a [f64],
    jp: &'a [f64],
    /// Each friction row's and cone's zone and cost at α = 0, by group.
    base: Vec<(i8, f64)>,
    /// Evaluations made.
    evals: usize,
}

impl<'a> LineSearch<'a> {
    fn new(
        rows: &'a Rows,
        pmp: f64,
        pmd: f64,
        jar: &'a [f64],
        jp: &'a [f64],
        mut base: Vec<(i8, f64)>,
    ) -> Self {
        base.clear();
        base.extend(rows.groups.iter().map(|g| match g.kind {
            RowKind::Friction | RowKind::TendonFriction => {
                let i = g.start;
                friction_zone(jar[i], rows.r[i], rows.floss[i], rows.d[i])
            }
            RowKind::Elliptic if g.len > 1 => {
                let (z, c) = cone_cost(rows, g, &jar[g.start..g.start + g.len]);
                (z as i8, c)
            }
            _ => (0, 0.0),
        }));
        Self {
            rows,
            pmp,
            pmd,
            jar,
            jp,
            base,
            evals: 0,
        }
    }

    /// The point at `alpha`, in one pass over the rows: the cost's change from α = 0
    /// (each row's own, so no large costs cancel) and its derivatives along `jp`.
    fn eval(&mut self, alpha: f64) -> Pnt {
        self.evals += 1;
        let (rows, jar, jp) = (self.rows, self.jar, self.jp);
        let (mut dc, mut d1, mut d2) = (0.0, alpha * self.pmp + self.pmd, self.pmp);
        // A quadratic row's change, ½ D (x² − s²) = ½ D·step·(s + x).
        let quad = |k: usize| {
            let step = alpha * jp[k];
            0.5 * rows.d[k] * step * (2.0 * jar[k] + step)
        };
        for (g, &(zs, cs)) in rows.groups.iter().zip(&self.base) {
            match g.kind {
                RowKind::Friction | RowKind::TendonFriction => {
                    let i = g.start;
                    let (s, p) = (jar[i], jp[i]);
                    let x = s + alpha * p;
                    let (r, fl, d) = (rows.r[i], rows.floss[i], rows.d[i]);
                    let (zx, cx) = friction_zone(x, r, fl, d);
                    match zx {
                        -1 => d1 -= fl * p,
                        1 => d1 += fl * p,
                        _ => {
                            d1 += d * x * p;
                            d2 += d * p * p;
                        }
                    }
                    dc += match (zs, zx) {
                        (0, 0) => quad(i),
                        (-1, -1) => -fl * (x - s),
                        (1, 1) => fl * (x - s),
                        _ => cx - cs,
                    };
                }
                RowKind::Elliptic if g.len > 1 => {
                    let (i, dim) = (g.start, g.len);
                    let mut x = [0.0; 6];
                    for k in 0..dim {
                        x[k] = jar[i + k] + alpha * jp[i + k];
                    }
                    let (zx, cx, e1, e2) = cone_point(rows, g, &x[..dim], &jp[i..i + dim]);
                    d1 += e1;
                    d2 += e2;
                    dc += match (zs, zx) {
                        (0, 0) => 0.0,
                        (2, 2) => (i..i + dim).map(quad).sum(),
                        _ => cx - cs,
                    };
                }
                RowKind::Equality => {
                    for k in g.start..g.start + g.len {
                        let x = jar[k] + alpha * jp[k];
                        d1 += rows.d[k] * x * jp[k];
                        d2 += rows.d[k] * jp[k] * jp[k];
                        dc += quad(k);
                    }
                }
                _ => {
                    for k in g.start..g.start + g.len {
                        let (s, p) = (jar[k], jp[k]);
                        let x = s + alpha * p;
                        if x < 0.0 {
                            d1 += rows.d[k] * x * p;
                            d2 += rows.d[k] * p * p;
                            dc += if s < 0.0 {
                                quad(k)
                            } else {
                                0.5 * rows.d[k] * x * x
                            };
                        } else if s < 0.0 {
                            dc -= 0.5 * rows.d[k] * s * s;
                        }
                    }
                }
            }
        }
        Pnt {
            alpha,
            cost: 0.5 * alpha * alpha * self.pmp + alpha * self.pmd + dc,
            d1,
            d2: if d2 > 0.0 { d2 } else { MINVAL },
        }
    }

    /// The step: Newton steps from 0 until the minimum is bracketed, then a bracketed
    /// Newton / Illinois secant / bisection search; done once |φ'| < `gtol` with the cost
    /// lowered, or out of evaluations (the best point found; 0 if none lowers the cost).
    fn run(&mut self, gtol: f64, max: usize) -> f64 {
        let max = max.max(1);
        let p0 = self.eval(0.0);
        let mut p1 = self.eval(-p0.d1 / p0.d2);
        if p1.d1.abs() < gtol && (p1.alpha == 0.0 || p1.cost < 0.0) {
            return p1.alpha;
        }
        let dir = if p1.d1 < 0.0 { 1.0 } else { -1.0 };
        let opposite = |a: &Pnt, b: &Pnt| (a.d1 < 0.0 && b.d1 > 0.0) || (a.d1 > 0.0 && b.d1 < 0.0);
        let bracketed = opposite(&p0, &p1);
        // One-sided Newton steps (on overshoot, at most two inside (0, p1)).
        let mut p2 = p0;
        let mut nstep = 0;
        while p1.d1 * dir <= -gtol && self.evals < max {
            let next = p1.alpha - p1.d1 / p1.d2;
            if bracketed {
                let inside = if p1.alpha > 0.0 {
                    next > 0.0 && next < p1.alpha
                } else {
                    next < 0.0 && next > p1.alpha
                };
                if !inside || nstep >= 2 {
                    break;
                }
            }
            p2 = p1;
            nstep += 1;
            p1 = self.eval(next);
            if p1.d1.abs() < gtol && p1.cost < 0.0 {
                return p1.alpha;
            }
        }
        if bracketed && p1.d1 * dir < 0.0 {
            p2 = p0;
        }
        if !bracketed && p1.d1 * dir < 0.0 && self.evals >= max {
            return p1.alpha; // could not bracket
        }
        self.bracket(p1, p2, gtol, max)
    }

    /// MuJoCo's `primalSearchBracket`.
    fn bracket(&mut self, p1: Pnt, p2: Pnt, gtol: f64, max: usize) -> f64 {
        let accept = |p: Pnt| if p.cost < 0.0 { p.alpha } else { 0.0 };
        if !((p1.d1 < 0.0 && p2.d1 > 0.0) || (p1.d1 > 0.0 && p2.d1 < 0.0)) {
            return accept(better(p1, p2));
        }
        // pl.d1 < 0 < pr.d1; p2's Newton step has been tried.
        let (mut pl, mut pr, mut tried_l, mut tried_r) = if p1.alpha < p2.alpha {
            (p1, p2, false, true)
        } else {
            (p2, p1, true, false)
        };
        #[derive(PartialEq)]
        enum Tier {
            Newton,
            Secant,
            Midpoint,
        }
        let (mut wl, mut wr) = (1.0, 1.0);
        let mut tier = Tier::Newton;
        let mut streak = 0;
        while self.evals < max {
            let (lo, hi) = (pl.alpha, pr.alpha);
            let width = hi - lo;
            let mid = 0.5 * (lo + hi);
            if width <= 0.0 || mid <= lo || mid >= hi {
                return accept(better(pl, pr));
            }
            let mut alpha = mid;
            let (mut used_mid, mut used_newton, mut from_left) = (false, false, false);
            let mut prev_slope = 0.0;
            if tier == Tier::Newton {
                let al = pl.alpha - pl.d1 / pl.d2;
                let vl = !tried_l && al > lo && al < hi;
                let ar = pr.alpha - pr.d1 / pr.d2;
                let vr = !tried_r && ar > lo && ar < hi;
                if vl && (!vr || -pl.d1 <= pr.d1) {
                    (alpha, tried_l, used_newton, from_left, prev_slope) =
                        (al, true, true, true, -pl.d1);
                } else if vr {
                    (alpha, tried_r, used_newton, from_left, prev_slope) =
                        (ar, true, true, false, pr.d1);
                } else {
                    tier = Tier::Secant;
                }
            }
            if tier == Tier::Secant {
                // Illinois-weighted secant, kept 10% inside the bracket.
                let (gl, gr) = (wl * pl.d1, wr * pr.d1);
                let denom = gr - gl;
                used_mid = true;
                alpha = mid;
                if denom > MINVAL {
                    let cand = lo + (-gl / denom).clamp(0.1, 0.9) * (hi - lo);
                    if cand > lo && cand < hi {
                        alpha = cand;
                        used_mid = false;
                    }
                }
            } else if tier == Tier::Midpoint {
                alpha = mid;
                used_mid = true;
            }
            let pn = self.eval(alpha);
            if pn.d1.abs() < gtol || pn.d1 == 0.0 {
                return accept(pn);
            }
            // The slope must rise along α: if not, rounding has the last word.
            if pn.d1 <= pl.d1 || pn.d1 >= pr.d1 {
                if used_mid || alpha == mid {
                    return accept(pn);
                }
                tier = Tier::Midpoint;
                continue;
            }
            if pn.d1 < 0.0 {
                (pl, tried_l, wl) = (pn, false, 1.0);
                if wr > MINVAL {
                    wr *= 0.5;
                }
            } else {
                (pr, tried_r, wr) = (pn, false, 1.0);
                if wl > MINVAL {
                    wl *= 0.5;
                }
            }
            if used_mid || pr.alpha - pl.alpha <= 0.5 * width {
                tier = Tier::Newton;
                streak = 0;
            } else if used_newton {
                streak += 1;
                let flipped = if from_left { pn.d1 > 0.0 } else { pn.d1 < 0.0 };
                if !(flipped || pn.d1.abs() <= 0.5 * prev_slope) || streak >= 3 {
                    tier = Tier::Secant;
                }
            } else {
                tier = Tier::Midpoint;
            }
        }
        accept(better(pl, pr))
    }
}

/// Above this many rows changing state between Newton steps, the dense Hessian is
/// rebuilt and refactored instead of updated row by row.
const RANK1_UPDATES: usize = 8;

/// Cholesky factor `L` (lower triangle, in place) of the symmetric positive definite `a`;
/// only its lower triangle is read.
fn cholesky_factor(a: &mut [f64], n: usize) {
    for j in 0..n {
        let (above, rest) = a.split_at_mut((j + 1) * n);
        let rj = &mut above[j * n..];
        let l = (rj[j] - dotn(&rj[..j], &rj[..j])).max(MINVAL).sqrt();
        rj[j] = l;
        let rj = &rj[..j];
        for ri in rest.chunks_exact_mut(n) {
            ri[j] = (ri[j] - dotn(&ri[..j], rj)) / l;
        }
    }
}

/// `a · b`, in four independent partial sums (as MuJoCo's `mju_dot`), so the adds
/// overlap and vectorize instead of waiting on one another.
#[inline]
fn dotn(a: &[f64], b: &[f64]) -> f64 {
    let n = a.len().min(b.len());
    let (a, b) = (&a[..n], &b[..n]);
    let ((ac, ar), (bc, br)) = (a.as_chunks::<4>(), b.as_chunks::<4>());
    let mut acc = [0.0; 4];
    for (x, y) in ac.iter().zip(bc) {
        for k in 0..4 {
            acc[k] += x[k] * y[k];
        }
    }
    let mut s = (acc[0] + acc[1]) + (acc[2] + acc[3]);
    for (x, y) in ar.iter().zip(br) {
        s += x * y;
    }
    s
}

/// Solve `L Lᵀ x = b` in place, `L` from `cholesky_factor`.
fn cholesky_solve_factored(a: &[f64], n: usize, b: &mut [f64]) {
    for i in 0..n {
        b[i] = (b[i] - dotn(&a[i * n..i * n + i], &b[..i])) / a[i * n + i];
    }
    // Lᵀ x = y by columns of Lᵀ (rows of L): contiguous, no running sum.
    for i in (0..n).rev() {
        let bi = b[i] / a[i * n + i];
        b[i] = bi;
        for (bk, lik) in b[..i].iter_mut().zip(&a[i * n..i * n + i]) {
            *bk -= lik * bi;
        }
    }
}

/// Update the factor `L` of `A` to that of `A + v vᵀ` (`plus`) or `A − v vᵀ`; `v` is
/// used up. `false` if a downdate would lose positive definiteness (then refactor).
fn cholesky_rank1(l: &mut [f64], n: usize, v: &mut [f64], plus: bool) -> bool {
    let sign = if plus { 1.0 } else { -1.0 };
    for k in 0..n {
        if v[k] == 0.0 {
            continue;
        }
        let lkk = l[k * n + k];
        let r2 = lkk * lkk + sign * v[k] * v[k];
        if r2 < MINVAL {
            return false;
        }
        let r = r2.sqrt();
        let (c, s) = (r / lkk, v[k] / lkk);
        l[k * n + k] = r;
        for i in k + 1..n {
            let lik = (l[i * n + k] + sign * s * v[i]) / c;
            v[i] = c * v[i] - s * lik;
            l[i * n + k] = lik;
        }
    }
    true
}

/// Sparse Cholesky factor `L Lᵀ` of the Newton Hessian `M + Jᵀ H J`, for large models.
///
/// `analyze` (once per solve, every row as if active; reused while the rows' DOF sets
/// stay the same) picks the elimination order, whole kinematic trees by minimum degree in
/// the graph of trees the rows couple (a pile of objects fills in little), each tree's
/// DOFs children before parents (its mass matrix factors without fill-in), and finds L's
/// structure from the cliques the Hessian is a sum of (each row's DOFs, each DOF with its
/// ancestors) along the elimination tree. `factor`, `update` (rank-1, along the tree,
/// Davis' `cs_updown`) and `solve` then work on flat arrays of that structure.
#[derive(Default)]
struct Cholesky {
    n: usize,
    /// Elimination order: `dof[k]` is eliminated `k`-th; `elim` is its inverse.
    dof: Vec<usize>,
    elim: Vec<usize>,
    /// Elimination tree.
    parent: Vec<usize>,
    /// Column `j` of `L`: rows `row[colptr[j]..colptr[j + 1]]` ascending (the diagonal
    /// first), values in `val`.
    colptr: Vec<usize>,
    row: Vec<usize>,
    val: Vec<f64>,
    /// Supernodes: columns `sup[s]..sup[s + 1]`, each with the rows of the one before
    /// but its diagonal (so their entries below the supernode line up).
    sup: Vec<usize>,
    /// `1 / L[j][j]`, kept with the diagonal.
    inv: Vec<f64>,
    /// Scratch: dense, all zero between calls.
    x: Vec<f64>,
    /// What the analysis was made for (see `analyze`).
    key: Vec<usize>,
}

/// Whether every DOF in `cols` is the deepest one of them or one of its ancestors (DOF
/// parents come before their children).
fn on_one_chain(model: &Model, cols: &[usize]) -> bool {
    let Some(&deepest) = cols.iter().max() else {
        return true;
    };
    cols.iter().all(|&c| {
        let mut d = deepest;
        while d > c {
            match model.dof_parent[d] {
                Some(p) => d = p,
                None => return false,
            }
        }
        d == c
    })
}

impl Cholesky {
    const NONE: usize = usize::MAX;

    fn analyze(&mut self, model: &Model, rows: &Rows) {
        let n = model.nv();
        // The distinct DOF sets of the rows (each couples its DOFs pairwise), and with
        // the DOF tree, the key of this analysis.
        let mut cliques: Vec<&[usize]> = Vec::with_capacity(rows.len());
        let mut last: &[usize] = &[];
        for r in 0..rows.len() {
            let cols = rows.row(r).0;
            // Not the next row of the same contact, and not one whose DOFs all lie on one
            // chain from a DOF to the root: the mass matrix couples those already, so it
            // adds nothing to L's structure (a contact with the world, a joint limit).
            // Leaving them out keeps the analysis while only such rows come and go.
            if cols != last && !on_one_chain(model, cols) {
                cliques.push(cols);
            }
            last = cols;
        }
        cliques.sort_unstable();
        cliques.dedup();
        let mut key = Vec::with_capacity(2 * n + rows.sp_col.len() / 2);
        key.extend(model.dof_parent.iter().map(|p| p.unwrap_or(usize::MAX)));
        for set in &cliques {
            key.push(usize::MAX - set.len());
            key.extend_from_slice(set);
        }
        if key == self.key {
            return;
        }
        self.key = key;
        self.n = n;

        // Kinematic trees, by their root DOF.
        let mut tree = vec![0; n];
        let mut nt = 0;
        for i in 0..n {
            tree[i] = match model.dof_parent[i] {
                Some(p) => tree[p],
                None => {
                    nt += 1;
                    nt - 1
                }
            };
        }
        // Trees the rows couple, then minimum degree elimination of the tree graph.
        let mut adj = vec![false; nt * nt];
        for &cols in cliques.iter().filter(|c| !c.is_empty()) {
            let (t0, t1) = (tree[cols[0]], tree[cols[cols.len() - 1]]);
            for &c in cols {
                let t = tree[c];
                for u in [t0, t1] {
                    if u != t {
                        adj[t * nt + u] = true;
                        adj[u * nt + t] = true;
                    }
                }
            }
        }
        let mut deg: Vec<usize> = (0..nt)
            .map(|t| adj[t * nt..(t + 1) * nt].iter().filter(|&&x| x).count())
            .collect();
        let mut done = vec![false; nt];
        let mut order = Vec::with_capacity(nt);
        let mut nbr = Vec::new();
        for _ in 0..nt {
            let t = (0..nt)
                .filter(|&t| !done[t])
                .min_by_key(|&t| deg[t])
                .unwrap();
            done[t] = true;
            order.push(t);
            nbr.clear();
            nbr.extend((0..nt).filter(|&u| adj[t * nt + u]));
            for &u in &nbr {
                adj[t * nt + u] = false;
                adj[u * nt + t] = false;
                deg[u] -= 1;
            }
            // Eliminating `t` joins its neighbours to each other.
            for &u in &nbr {
                for &v in &nbr {
                    if u != v && !adj[u * nt + v] {
                        adj[u * nt + v] = true;
                        deg[u] += 1;
                    }
                }
            }
        }
        let mut members: Vec<Vec<usize>> = vec![Vec::new(); nt];
        for i in (0..n).rev() {
            members[tree[i]].push(i);
        }
        self.dof.clear();
        for t in order {
            self.dof.extend_from_slice(&members[t]);
        }
        self.elim.resize(n, 0);
        for (k, &d) in self.dof.iter().enumerate() {
            self.elim[d] = k;
        }

        // Cliques in elimination indices, each filed under its first-eliminated member
        // (linked lists `head`/`next` of starts in `flat`): every row's DOFs, and every
        // leaf DOF with its ancestors (the mass matrix).
        let (mut head, mut next) = (vec![Self::NONE; n], Vec::new());
        let mut flat = Vec::new();
        let mut leaf = vec![true; n];
        for i in 0..n {
            if let Some(p) = model.dof_parent[i] {
                leaf[p] = false;
            }
        }
        let mut starts = Vec::new();
        for i in (0..n).filter(|&i| leaf[i]) {
            let start = flat.len();
            let chain = std::iter::successors(Some(i), |&d| model.dof_parent[d]);
            flat.extend(chain.map(|d| self.elim[d]));
            starts.push((start, flat.len()));
        }
        for &cols in cliques.iter().filter(|c| !c.is_empty()) {
            let start = flat.len();
            flat.extend(cols.iter().map(|&d| self.elim[d]));
            starts.push((start, flat.len()));
        }
        let mut ranges = Vec::with_capacity(starts.len());
        for &(a, b) in &starts {
            let min = *flat[a..b].iter().min().unwrap();
            next.push(head[min]);
            head[min] = ranges.len();
            ranges.push((a, b));
        }
        // Column structures along the elimination tree: a column holds its cliques and
        // its children's columns (below the child), above the diagonal.
        self.parent = vec![Self::NONE; n];
        self.colptr.clear();
        self.row.clear();
        self.colptr.push(0);
        // Children in the elimination tree, as linked lists.
        let (mut child, mut sibling) = (vec![Self::NONE; n], vec![Self::NONE; n]);
        let mut mark = vec![Self::NONE; n];
        let mut col = Vec::new();
        for k in 0..n {
            col.clear();
            mark[k] = k;
            let mut c = head[k];
            while c != Self::NONE {
                let (a, b) = ranges[c];
                for &r in &flat[a..b] {
                    if mark[r] != k {
                        mark[r] = k;
                        col.push(r);
                    }
                }
                c = next[c];
            }
            let mut j = child[k];
            while j != Self::NONE {
                let (a, b) = (self.colptr[j], self.colptr[j + 1]);
                for idx in a + 1..b {
                    let r = self.row[idx];
                    if mark[r] != k {
                        mark[r] = k;
                        col.push(r);
                    }
                }
                j = sibling[j];
            }
            col.sort_unstable();
            self.row.push(k);
            self.row.extend_from_slice(&col);
            self.colptr.push(self.row.len());
            if let Some(&p) = col.first() {
                self.parent[k] = p;
                sibling[k] = child[p];
                child[p] = k;
            }
        }
        // Supernodes: column j joins j − 1's when j is its first entry below the diagonal
        // and it has one row fewer (then the same rows, as j is j − 1's parent).
        let nnz = self.row.len();
        let len = |j: usize| self.colptr[j + 1] - self.colptr[j];
        self.sup.clear();
        for j in 0..n {
            let joins = j > 0 && len(j - 1) == len(j) + 1 && self.row[self.colptr[j - 1] + 1] == j;
            if !joins {
                self.sup.push(j);
            }
        }
        self.sup.push(n);
        self.val = vec![0.0; nnz];
        self.x = vec![0.0; n];
    }

    /// Set the entries of the dense `h` the factorization reads (L's structure, lower
    /// triangle) to those of `m`.
    fn reset(&self, h: &mut [f64], m: &[f64]) {
        let n = self.n;
        for j in 0..n {
            let c = self.dof[j];
            for &i in &self.row[self.colptr[j]..self.colptr[j + 1]] {
                let r = self.dof[i];
                let (r, c) = (r.max(c), r.min(c));
                h[r * n + c] = m[r * n + c];
            }
        }
    }

    /// Factor the dense `h` (only L's structure is read), supernode by supernode (left to
    /// right): a supernode's columns take their own updates as whole column tails, then
    /// it updates the columns of its rows below, a column at a time from a dense sum.
    fn factor(&mut self, h: &[f64]) {
        let n = self.n;
        let Self {
            dof,
            colptr,
            row: lrow,
            val,
            sup,
            inv,
            x,
            ..
        } = self;
        inv.resize(n, 0.0);
        for j in 0..n {
            let dj = dof[j];
            for idx in colptr[j]..colptr[j + 1] {
                let di = dof[lrow[idx]];
                val[idx] = h[di.max(dj) * n + di.min(dj)];
            }
        }
        for w in sup.windows(2) {
            let (f, l) = (w[0], w[1]);
            // The supernode's columns: row j of column k < j is at k's offset j − k, and
            // k's rows from j on are j's rows.
            for j in f..l {
                let (head, tail) = val.split_at_mut(colptr[j]);
                let len = colptr[j + 1] - colptr[j];
                let cj = &mut tail[..len];
                for k in f..j {
                    let ck = &head[colptr[k]..colptr[k + 1]];
                    let ljk = ck[j - k];
                    for (a, b) in cj.iter_mut().zip(&ck[ck.len() - len..]) {
                        *a -= ljk * b;
                    }
                }
                let d = cj[0].max(MINVAL).sqrt();
                let id = 1.0 / d;
                cj[0] = d;
                for v in &mut cj[1..] {
                    *v *= id;
                }
                inv[j] = id;
            }
            // Its rows below (every column's last ones): column below[a] loses
            // Σ_k L[below[a]][k] L[below[a..]][k].
            let below = &lrow[colptr[l - 1] + 1..colptr[l]];
            let m = below.len();
            let (done, rest) = val.split_at_mut(colptr[l]);
            for (a, &ra) in below.iter().enumerate() {
                let t = &mut x[..m - a];
                for k in f..l {
                    let ck = &done[colptr[k + 1] - (m - a)..colptr[k + 1]];
                    let lak = ck[0];
                    for (tt, v) in t.iter_mut().zip(ck) {
                        *tt += lak * v;
                    }
                }
                let (p0, p1) = (colptr[ra] - colptr[l], colptr[ra + 1] - colptr[l]);
                if p1 - p0 == t.len() {
                    // Column ra has exactly these rows.
                    for (v, tt) in rest[p0..p1].iter_mut().zip(t.iter_mut()) {
                        *v -= *tt;
                        *tt = 0.0;
                    }
                } else {
                    let mut p = p0;
                    for (tt, &rb) in t.iter_mut().zip(&below[a..]) {
                        while lrow[p + colptr[l]] != rb {
                            p += 1;
                        }
                        rest[p] -= *tt;
                        *tt = 0.0;
                    }
                }
            }
        }
    }

    /// Update the factor to that of `A + w wᵀ` (`plus`) or `A − w wᵀ`, for `w` = `scale`
    /// × the sparse row (`cols`, `vals` by DOF), along the elimination tree (Davis'
    /// `cs_updown`). `false` if a downdate would lose positive definiteness.
    fn update(&mut self, cols: &[usize], vals: &[f64], scale: f64, plus: bool) -> bool {
        let w = &mut self.x;
        let mut f = Self::NONE;
        for (&c, &v) in cols.iter().zip(vals) {
            let k = self.elim[c];
            w[k] = scale * v;
            f = f.min(k);
        }
        let sigma = if plus { 1.0 } else { -1.0 };
        let mut beta = 1.0f64;
        let mut j = f;
        while j != Self::NONE {
            let p = self.colptr[j];
            let alpha = w[j] / self.val[p];
            let beta2 = beta * beta + sigma * alpha * alpha;
            if beta2 <= MINVAL {
                w.fill(0.0);
                return false;
            }
            let beta2 = beta2.sqrt();
            let delta = if plus { beta / beta2 } else { beta2 / beta };
            let gamma = sigma * alpha / (beta2 * beta);
            self.val[p] = delta * self.val[p] + if plus { gamma * w[j] } else { 0.0 };
            self.inv[j] = 1.0 / self.val[p];
            beta = beta2;
            for idx in p + 1..self.colptr[j + 1] {
                let r = self.row[idx];
                let w1 = w[r];
                let w2 = w1 - alpha * self.val[idx];
                w[r] = w2;
                self.val[idx] = delta * self.val[idx] + gamma * if plus { w1 } else { w2 };
            }
            w[j] = 0.0;
            j = self.parent[j];
        }
        true
    }

    /// Solve `A x = b` in place with the factor.
    fn solve(&mut self, b: &mut [f64]) {
        let n = self.n;
        let y = &mut self.x;
        for (k, &d) in self.dof.iter().enumerate() {
            y[k] = b[d];
        }
        for j in 0..n {
            let p = self.colptr[j];
            y[j] /= self.val[p];
            let yj = y[j];
            for idx in p + 1..self.colptr[j + 1] {
                y[self.row[idx]] -= self.val[idx] * yj;
            }
        }
        for j in (0..n).rev() {
            let p = self.colptr[j];
            let mut s = y[j];
            for idx in p + 1..self.colptr[j + 1] {
                s -= self.val[idx] * y[self.row[idx]];
            }
            y[j] = s / self.val[p];
        }
        for (k, &d) in self.dof.iter().enumerate() {
            b[d] = y[k];
            y[k] = 0.0;
        }
    }
}

/// After `solve`: contact `contact`'s force and torque in its own frame (normal, two
/// tangents, twist, two rolls), as MuJoCo's `mj_contactForce`; zero if it has no rows.
pub fn contact_wrench(rows: &Rows, contact: usize) -> [f64; 6] {
    let mut out = [0.0; 6];
    let con = &rows.contacts[contact];
    let Some(g) = rows.groups.iter().find(|g| g.contact == Some(contact)) else {
        return out;
    };
    let f = &rows.force[g.start..g.start + g.len];
    match g.kind {
        RowKind::Pyramidal => {
            out[0] = f.iter().sum();
            for i in 0..con.dim - 1 {
                out[i + 1] = (f[2 * i] - f[2 * i + 1]) * con.friction[i];
            }
        }
        _ => out[..g.len].copy_from_slice(f),
    }
    out
}

/// After `solve`: the force on each contact's second shape (`pair[1]`, world frame), for `data.contacts`
/// (the viewer's arrows and touch sensors).
pub fn contact_force(rows: &Rows, contact: usize) -> Vec3 {
    let con = &rows.contacts[contact];
    let Some(g) = rows.groups.iter().find(|g| g.contact == Some(contact)) else {
        return [0.0; 3];
    };
    let f = &rows.force[g.start..g.start + g.len];
    let (fnorm, ft) = match g.kind {
        RowKind::Pyramidal => {
            // Pairs (+dir, −dir) for each friction direction; only sliding gives a force.
            let fnorm: f64 = f.iter().sum();
            let t = |k: usize| con.friction[k] * (f[2 * k] - f[2 * k + 1]);
            (fnorm, [t(0), t(1)])
        }
        RowKind::Elliptic if g.len >= 3 => (f[0], [f[1], f[2]]),
        _ => (f[0], [0.0; 2]),
    };
    add(
        add(scale(con.frame[0], fnorm), scale(con.frame[1], ft[0])),
        scale(con.frame[2], ft[1]),
    )
}

#[cfg(test)]
mod tests {
    use super::{ConstraintOptions, Method, make_rows, solve, solve_with};
    use crate::physics::model::{BodyDesc, JointKind, Model, Solver, WORLD};
    use crate::{Data, step};

    fn block(pos: [f64; 3]) -> BodyDesc {
        BodyDesc {
            pos,
            mass: 1.0,
            inertia: [0.01; 3],
            ..Default::default()
        }
    }

    #[test]
    fn a_connect_holds_a_free_block_like_a_pendulum() {
        let mut m = Model::new(0.002);
        m.solver = Solver::Constraint(Default::default());
        let b = m.add_body("block", WORLD, block([0.0; 3]));
        m.add_joint(b, JointKind::Free, [0.0, 0.0, 1.0]);
        m.qpos0[..3].copy_from_slice(&[0.3, 0.0, 1.0]); // free joints start at qpos0
        // Hang its corner (-0.3, 0, 0 in its frame) on the world point (0, 0, 1).
        m.add_connect(b, WORLD, [-0.3, 0.0, 0.0]);
        let mut d = Data::new(&m);
        for _ in 0..500 {
            step(&m, &mut d);
        }
        // It swung down, but the corner stayed put.
        assert!(d.xpos[b][2] < 0.9, "it swings: z = {}", d.xpos[b][2]);
        let r = crate::math::quat_rotate(d.xquat[b], [-0.3, 0.0, 0.0]);
        let corner = crate::math::add(d.xpos[b], r);
        let err = crate::math::sub(corner, [0.0, 0.0, 1.0]);
        assert!(
            crate::math::dot(err, err).sqrt() < 2e-3,
            "corner drifted to {corner:?}"
        );
    }

    #[test]
    fn coupled_joints_turn_together() {
        let mut m = Model::new(0.002);
        m.solver = Solver::Constraint(Default::default());
        let a = m.add_body("a", WORLD, block([0.0, 0.0, 1.0]));
        let ja = m.add_joint(a, JointKind::Hinge, [0.0, 1.0, 0.0]);
        let b = m.add_body("b", WORLD, block([1.0, 0.0, 1.0]));
        let jb = m.add_joint(b, JointKind::Hinge, [0.0, 1.0, 0.0]);
        m.bodies.ipos[a] = [0.2, 0.0, 0.0]; // only `a` is pulled by gravity
        m.add_joint_coupling(jb, Some(ja), [0.0, -2.0, 0.0, 0.0, 0.0]);
        let mut d = Data::new(&m);
        for _ in 0..300 {
            step(&m, &mut d);
        }
        let (qa, qb) = (d.qpos[0], d.qpos[1]);
        assert!(qa.abs() > 0.1, "a swings: {qa}");
        assert!(
            (qb + 2.0 * qa).abs() < 1e-2 * qa.abs(),
            "b = -2 a: {qb} vs {qa}"
        );
    }

    #[test]
    fn cone_factor_reproduces_the_cone_block() {
        // Surface points of cones of every dimension: Vᵀ V must be the dense block.
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        let mut rnd = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed >> 11) as f64 / (1u64 << 53) as f64
        };
        for dim in [3, 4, 6] {
            for _ in 0..200 {
                let (mu, dm) = (0.1 + 2.0 * rnd(), 0.1 + 10.0 * rnd());
                let mut f = [0.0; 5];
                let mut u = [0.0; 5];
                for k in 0..dim - 1 {
                    f[k] = 0.1 + 2.0 * rnd();
                    u[k] = rnd() - 0.5;
                }
                let t = u[..dim - 1].iter().map(|x| x * x).sum::<f64>().sqrt();
                // A normal coordinate between the cone's two surfaces: −t/μ < n < μt.
                let n = -t / mu + (mu * t + t / mu) * rnd();
                let w = n - mu * t;
                let mut gw = [mu; 6];
                for k in 1..dim {
                    gw[k] = -mu * f[k - 1] * u[k - 1] / t;
                }
                let b = super::Block::Cone {
                    dim,
                    dm,
                    w,
                    mu,
                    t,
                    gw,
                    u,
                    f,
                };
                let mut dense = Vec::new();
                b.dense(&mut dense);
                let mut v = [0.0; 30];
                let nrow = b.cone_factor(&mut v);
                assert_eq!(nrow, dim - 1);
                for x in 0..dim {
                    for y in 0..dim {
                        let vtv: f64 = (0..nrow).map(|r| v[r * dim + x] * v[r * dim + y]).sum();
                        let want = dense[x * dim + y];
                        assert!(
                            (vtv - want).abs() <= 1e-10 * (1.0 + want.abs()),
                            "dim {dim} ({x},{y}): {vtv} vs {want}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn sparse_and_dense_newton_agree_on_a_pile() {
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/benches/scenes/pile.xml");
        let mjcf = crate::io::mjcf::load_mjcf_file(path, &Default::default()).unwrap();
        let m = mjcf.model;
        let Solver::Constraint(mut opts) = m.solver else {
            panic!()
        };
        opts.tolerance = 0.0;
        let mut d = Data::new(&m);
        for k in 0..400 {
            step(&m, &mut d);
            if k % 100 != 99 {
                continue;
            }
            // Same state, both factorizations, from the smooth acceleration.
            let mut rows = make_rows(&m, &mut d, &opts);
            let a0 = d.qacc_smooth.clone();
            let mut rows2 = rows.clone();
            let fs = solve_with(&m, &d, &mut rows, &a0, None, &opts, true);
            let fd = solve_with(&m, &d, &mut rows2, &a0, None, &opts, false);
            let scale = fd.iter().fold(1.0f64, |s, x| s.max(x.abs()));
            let err = fs
                .iter()
                .zip(&fd)
                .fold(0.0f64, |e, (a, b)| e.max((a - b).abs()));
            assert!(rows.len() > 100, "{} rows", rows.len());
            assert!(err <= 1e-9 * scale, "step {k}: {err} (of {scale})");
        }
    }

    #[test]
    fn cg_and_newton_find_the_same_forces_on_a_pile() {
        same_forces_on_a_pile(Method::CG, 5000, 1e-5);
    }

    #[test]
    fn pgs_and_newton_find_the_same_forces_on_a_pile() {
        same_forces_on_a_pile(Method::PGS, 20000, 1e-7);
    }

    /// Run to convergence, `method` finds Newton's forces (to `tol`, relative), taking more
    /// iterations.
    fn same_forces_on_a_pile(method: Method, iterations: usize, tol: f64) {
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/benches/scenes/pile.xml");
        let m = crate::io::mjcf::load_mjcf_file(path, &Default::default())
            .unwrap()
            .model;
        let Solver::Constraint(mut opts) = m.solver else {
            panic!()
        };
        opts.tolerance = 1e-14;
        opts.iterations = iterations;
        let other = ConstraintOptions { method, ..opts };
        let mut d = Data::new(&m);
        for k in 0..300 {
            step(&m, &mut d);
            if k % 100 != 99 {
                continue;
            }
            let mut rows = make_rows(&m, &mut d, &opts);
            let a0 = d.qacc_smooth.clone();
            let mut rows2 = rows.clone();
            let fnewton = solve(&m, &d, &mut rows, &a0, None, &opts);
            let fcg = solve(&m, &d, &mut rows2, &a0, None, &other);
            let scale = fnewton.iter().fold(1.0f64, |s, x| s.max(x.abs()));
            let err = fcg
                .iter()
                .zip(&fnewton)
                .fold(0.0f64, |e, (a, b)| e.max((a - b).abs()));
            assert!(
                rows2.iterations > rows.iterations,
                "{method:?}: more, cheaper iterations"
            );
            assert!(
                err <= tol * scale,
                "{method:?}, step {k}: {err} (of {scale})"
            );
        }
    }
}
