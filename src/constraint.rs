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
//! convex, so it has one answer: we find it exactly with Newton steps and an exact line
//! search (MuJoCo's default solver does the same).

// Row/DOF index loops read like the math they implement.
#![allow(clippy::needless_range_loop)]

use crate::data::Data;
use crate::dynamics::{factor_mass_matrix, mass_matrix, solve_mass_matrix};
use crate::kinematics::fwd_position;
use crate::math::*;
use crate::model::{EqualityKind, JointKind, Model, Surface};
use crate::narrowphase::quat_to_mat;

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
    pub cone: Cone,
    /// Friction is this many times harder to violate than the normal direction (elliptic
    /// cones; 1 = equal). Large values stop feet from creeping.
    pub impratio: f64,
    /// Newton iterations at most (usually 2–10 are needed).
    pub iterations: usize,
}

impl Default for ConstraintOptions {
    fn default() -> Self {
        Self {
            cone: Cone::Pyramidal,
            impratio: 1.0,
            iterations: 100,
        }
    }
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
    /// Dense Jacobian, one row of `nv` per constraint.
    pub jac: Vec<f64>,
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
    groups: Vec<Group>,
}

impl Rows {
    pub fn len(&self) -> usize {
        self.kind.len()
    }

    pub fn is_empty(&self) -> bool {
        self.kind.is_empty()
    }

    fn push(&mut self, kind: RowKind, id: usize, jac: Vec<f64>, pos: f64, margin: f64, da: f64) {
        self.kind.push(kind);
        self.id.push(id);
        self.jac.extend(jac);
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

/// Translation and rotation Jacobians (one 3-vector per DOF) of point `p` on `body`.
fn point_jac(model: &Model, data: &Data, body: usize, p: Vec3) -> (Vec<Vec3>, Vec<Vec3>) {
    let nv = model.nv();
    let (mut jp, mut jr) = (vec![[0.0; 3]; nv], vec![[0.0; 3]; nv]);
    let mut dof = model.body_last_dof(body);
    while let Some(k) = dof {
        let c = &data.cdof[k];
        jp[k] = add([c[3], c[4], c[5]], cross([c[0], c[1], c[2]], p));
        jr[k] = [c[0], c[1], c[2]];
        dof = model.dof_parent[k];
    }
    (jp, jr)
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
fn mix(a: &Surface, b: &Surface) -> Surface {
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
fn mujoco_contacts(model: &Model, data: &Data) -> Vec<ConContact> {
    use crate::collision::Collider;
    let surface = |c: Collider| match c {
        Collider::Ground => model.ground.map(|g| g.surface).unwrap_or_default(),
        Collider::Sphere(s) => model.spheres.surface[s],
        Collider::Geom(g) => model.geoms.surface[g],
    };
    data.contacts
        .iter()
        .map(|cf| {
            let c = &cf.contact;
            let m = mix(&surface(c.pair[0]), &surface(c.pair[1]));
            let f = m.friction.map(|x| x.max(MINMU));
            let dist = c.margin - c.depth;
            ConContact {
                body: c.body,
                pos: c.pos,
                frame: make_frame(c.normal, c.tangent),
                dist,
                margin: c.margin,
                friction: [f[0], f[0], f[1], f[2], f[2]],
                dim: m.condim,
                solref: m.solref,
                solimp: m.solimp,
                mu: f[0],
            }
        })
        .collect()
}

/// Build every constraint row for the current state (needs `fwd_position`,
/// `fwd_velocity`, `mass_matrix` and the collision pass): joint friction, limits, contacts.
pub fn make_rows(model: &Model, data: &mut Data, opts: &ConstraintOptions) -> Rows {
    if data.invweight.0.len() != model.nbody() {
        data.invweight = invweight0(model);
    }
    let nv = model.nv();
    let (body_w, dof_w) = &data.invweight;
    let mut rows = Rows::default();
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
                let (jp1, jr1) = point_jac(model, data, b1, p1);
                let (jp2, jr2) = point_jac(model, data, b2, p2);
                let tran = body_w[b1][0] + body_w[b2][0];
                for k in 0..3 {
                    let jac = (0..nv).map(|d| jp1[d][k] - jp2[d][k]).collect();
                    rows.push(RowKind::Equality, e, jac, cpos[k], 0.0, tran);
                }
                if weld {
                    // Orientation error: neg(q2) · q1 · relpose (vector part), and its
                    // Jacobian 0.5 · neg(q2) · (jr1 − jr2) · q1 · relpose.
                    let ts = dat[10];
                    let quat = mul_quat(data.xquat[b1], [dat[6], dat[7], dat[8], dat[9]]);
                    let q = data.xquat[b2];
                    let qn = [q[0], -q[1], -q[2], -q[3]];
                    let err = mul_quat(qn, quat);
                    let mut cols = vec![[0.0; 3]; nv];
                    for d in 0..nv {
                        let axis = sub(jr1[d], jr2[d]);
                        let q3 = mul_quat(mul_quat_axis(qn, axis), quat);
                        cols[d] = [0.5 * q3[1] * ts, 0.5 * q3[2] * ts, 0.5 * q3[3] * ts];
                    }
                    let rot = body_w[b1][1] + body_w[b2][1];
                    for k in 0..3 {
                        let jac = (0..nv).map(|d| cols[d][k]).collect();
                        rows.push(RowKind::Equality, e, jac, err[k + 1] * ts, 0.0, rot);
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
            EqualityKind::Joint | EqualityKind::Tendon => {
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
                rows.push(RowKind::Equality, e, jac, cpos, 0.0, da);
                None
            }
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
            rows.push(RowKind::Friction, d, unit(d), 0.0, 0.0, dof_w[d]);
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
        let jac = data.ten_j[t].clone();
        rows.push(
            RowKind::TendonFriction,
            t,
            jac,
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
                let mut jac = vec![0.0; nv];
                jac[d] = -side;
                rows.push(RowKind::Limit, jnt, jac, dist, margin, dof_w[d]);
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
                let jac = data.ten_j[t].iter().map(|x| x * -side).collect();
                rows.push(
                    RowKind::TendonLimit,
                    t,
                    jac,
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
    let contacts = mujoco_contacts(model, data);
    for (id, con) in contacts.iter().enumerate() {
        // Relative velocity (and spin) of body 2 against body 1 at the contact, in the
        // contact frame. Walk both DOF chains down to their common ancestor, like MuJoCo.
        let mut jt = vec![[0.0; 3]; nv];
        let mut jr = vec![[0.0; 3]; nv];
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
            let w = scale([c[0], c[1], c[2]], sgn);
            let f = &con.frame;
            jt[dof] = [dot(f[0], jp), dot(f[1], jp), dot(f[2], jp)];
            jr[dof] = [dot(f[0], w), dot(f[1], w), dot(f[2], w)];
        }
        // Row k of the contact: 0 normal, 1-2 sliding, 3 twisting, 4-5 rolling.
        let dir = |k: usize, dof: usize| if k < 3 { jt[dof][k] } else { jr[dof][k - 3] };
        let tran = body_w[con.body[0]][0] + body_w[con.body[1]][0];
        let rot = body_w[con.body[0]][1] + body_w[con.body[1]][1];
        let start = rows.len();
        let (dim, f) = (con.dim, con.friction);
        let kind = if dim == 1 {
            let jac = (0..nv).map(|d| dir(0, d)).collect();
            rows.push(RowKind::Frictionless, id, jac, con.dist, con.margin, tran);
            RowKind::Frictionless
        } else if opts.cone == Cone::Pyramidal {
            for k in 1..dim {
                let da = tran + f[k - 1] * f[k - 1] * if k - 1 < 2 { tran } else { rot };
                for sign in [1.0, -1.0] {
                    let mu = sign * f[k - 1];
                    let jac = (0..nv).map(|d| dir(0, d) + dir(k, d) * mu).collect();
                    rows.push(RowKind::Pyramidal, id, jac, con.dist, con.margin, da);
                }
            }
            RowKind::Pyramidal
        } else {
            for k in 0..dim {
                let jac = (0..nv).map(|d| dir(k, d)).collect();
                let (pos, margin) = if k == 0 {
                    (con.dist, con.margin)
                } else {
                    (0.0, 0.0)
                };
                rows.push(
                    RowKind::Elliptic,
                    id,
                    jac,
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
    rows.r = vec![0.0; n];
    rows.d = vec![0.0; n];
    rows.aref = vec![0.0; n];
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
        let mut rk = vec![
            (
                r_base,
                if matches!(g.kind, RowKind::Friction | RowKind::TendonFriction) {
                    0.0
                } else {
                    k_spring
                }
            );
            g.len
        ];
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
            let vel = dot_n(&rows.jac[row * nv..(row + 1) * nv], &data.qvel);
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
            let q1 = data.xquat[b2];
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

/// Hessian blocks of the constraint cost: `(first row, rows, dense rows×rows)`.
type Blocks = Vec<(usize, usize, Vec<f64>)>;

/// Cost of the constraints at residuals `jar = J qacc − aref`: the cost, each row's force
/// (`−∂cost/∂jar`), and the Hessian blocks `(start, len, dense len×len)` (MuJoCo's
/// `mj_constraintUpdate`).
fn evaluate(rows: &Rows, jar: &[f64]) -> (f64, Vec<f64>, Blocks) {
    let mut cost = 0.0;
    let mut force = vec![0.0; jar.len()];
    let mut hess = Vec::new();
    let quad = |i: usize, cost: &mut f64, force: &mut [f64], hess: &mut Blocks| {
        force[i] = -rows.d[i] * jar[i];
        *cost += 0.5 * rows.d[i] * jar[i] * jar[i];
        hess.push((i, 1, vec![rows.d[i]]));
    };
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
                    quad(i, &mut cost, &mut force, &mut hess);
                }
            }
            RowKind::Elliptic if g.len > 1 => {
                let con = &rows.contacts[g.contact.unwrap()];
                let (i, dim, mu, f) = (g.start, g.len, con.mu, con.friction);
                let n = jar[i] * mu;
                let u: Vec<f64> = (1..dim).map(|k| jar[i + k] * f[k - 1]).collect();
                let t = u.iter().map(|x| x * x).sum::<f64>().sqrt();
                if n >= mu * t || (t <= 0.0 && n >= 0.0) {
                    // Inside the cone, moving apart: no force.
                } else if mu * n + t <= 0.0 || (t <= 0.0 && n < 0.0) {
                    for k in i..i + dim {
                        quad(k, &mut cost, &mut force, &mut hess);
                    }
                } else {
                    // On the cone's surface: cost ½ Dm (N − μT)².
                    let dm = rows.d[i] / (mu * mu * (1.0 + mu * mu));
                    let w = n - mu * t;
                    cost += 0.5 * dm * w * w;
                    let fnorm = -dm * w * mu;
                    force[i] = fnorm;
                    // ∂w/∂jar and ∂²w/∂jar² (tangential block).
                    let mut gw = vec![mu; dim];
                    for k in 1..dim {
                        force[i + k] = -fnorm * (u[k - 1] / t) * f[k - 1];
                        gw[k] = -mu * f[k - 1] * u[k - 1] / t;
                    }
                    let mut hb = vec![0.0; dim * dim];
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
                            hb[a * dim + b] = dm * v;
                        }
                    }
                    hess.push((i, dim, hb));
                }
            }
            RowKind::Equality => {
                for k in g.start..g.start + g.len {
                    quad(k, &mut cost, &mut force, &mut hess);
                }
            }
            _ => {
                // One-sided rows: push only while violated.
                for k in g.start..g.start + g.len {
                    if jar[k] < 0.0 {
                        quad(k, &mut cost, &mut force, &mut hess);
                    }
                }
            }
        }
    }
    (cost, force, hess)
}

/// Solve for the constraint forces: fills `rows.force` and returns the joint forces
/// `Jᵀ f`. `a0` is the unconstrained acceleration, `M` is `data.qm`.
pub fn solve(
    model: &Model,
    data: &Data,
    rows: &mut Rows,
    a0: &[f64],
    iterations: usize,
) -> Vec<f64> {
    let nv = model.nv();
    let n = rows.len();
    let m = &data.qm;
    let mul_m = |x: &[f64]| -> Vec<f64> {
        (0..nv)
            .map(|i| (0..nv).map(|k| m[i * nv + k] * x[k]).sum())
            .collect()
    };
    let jmul = |x: &[f64]| -> Vec<f64> {
        (0..n)
            .map(|i| dot_n(&rows.jac[i * nv..(i + 1) * nv], x))
            .collect()
    };
    let mut a = a0.to_vec();
    if n > 0 {
        for _ in 0..iterations.max(1) {
            let ja = jmul(&a);
            let jar: Vec<f64> = (0..n).map(|i| ja[i] - rows.aref[i]).collect();
            let (_, force, blocks) = evaluate(rows, &jar);
            // Gradient M(a − a0) − Jᵀf and Hessian M + Jᵀ H J.
            let diff: Vec<f64> = (0..nv).map(|k| a[k] - a0[k]).collect();
            let mut g = mul_m(&diff);
            for (i, &f) in force.iter().enumerate() {
                if f != 0.0 {
                    for (gk, jk) in g.iter_mut().zip(&rows.jac[i * nv..(i + 1) * nv]) {
                        *gk -= jk * f;
                    }
                }
            }
            let mut hess = m.clone();
            for (s, len, hb) in &blocks {
                for x in 0..*len {
                    let jx = &rows.jac[(s + x) * nv..(s + x + 1) * nv];
                    for y in 0..*len {
                        let hxy = hb[x * len + y];
                        if hxy == 0.0 {
                            continue;
                        }
                        let jy = &rows.jac[(s + y) * nv..(s + y + 1) * nv];
                        for r in 0..nv {
                            if jx[r] == 0.0 {
                                continue;
                            }
                            for c in 0..nv {
                                hess[r * nv + c] += jx[r] * hxy * jy[c];
                            }
                        }
                    }
                }
            }
            // Newton direction, then the best step along it.
            let mut p: Vec<f64> = g.iter().map(|x| -x).collect();
            cholesky_solve(&mut hess, nv, &mut p);
            let pn = p.iter().fold(0.0f64, |s, x| s.max(x.abs()));
            let an = a.iter().fold(1.0f64, |s, x| s.max(x.abs()));
            if pn.is_nan() || pn <= 1e-15 * an {
                break;
            }
            let jp = jmul(&p);
            let mp = mul_m(&p);
            let alpha = line_search(rows, dot_n(&p, &mp), dot_n(&mp, &diff), &jar, &jp);
            for k in 0..nv {
                a[k] += alpha * p[k];
            }
            if alpha * pn <= 1e-16 * an {
                break;
            }
        }
    }
    let ja = jmul(&a);
    let jar: Vec<f64> = (0..n).map(|i| ja[i] - rows.aref[i]).collect();
    rows.force = evaluate(rows, &jar).1;
    let mut qfrc = vec![0.0; nv];
    for (i, &f) in rows.force.iter().enumerate() {
        if f != 0.0 {
            for (q, j) in qfrc.iter_mut().zip(&rows.jac[i * nv..(i + 1) * nv]) {
                *q += j * f;
            }
        }
    }
    qfrc
}

/// The step α ≥ 0 minimizing the cost along `p`: φ'(α) = α·pMp + pMd − f(α)·Jp is
/// increasing; safeguarded Newton on it (exact in a few steps for quadratic pieces).
fn line_search(rows: &Rows, pmp: f64, pmd: f64, jar: &[f64], jp: &[f64]) -> f64 {
    let slope = |alpha: f64| -> (f64, f64) {
        let ja: Vec<f64> = jar.iter().zip(jp).map(|(r, p)| r + alpha * p).collect();
        let (_, force, blocks) = evaluate(rows, &ja);
        let mut d1 = alpha * pmp + pmd;
        for (f, p) in force.iter().zip(jp) {
            d1 -= f * p;
        }
        let mut d2 = pmp;
        for (s, len, hb) in &blocks {
            for x in 0..*len {
                for y in 0..*len {
                    d2 += jp[s + x] * hb[x * len + y] * jp[s + y];
                }
            }
        }
        (d1, d2)
    };
    let (d0, _) = slope(0.0);
    if d0 >= 0.0 {
        return 0.0;
    }
    // Bracket the root.
    let (mut lo, mut hi) = (0.0, 1.0);
    while slope(hi).0 < 0.0 {
        lo = hi;
        hi *= 2.0;
        if hi > 1e12 {
            return hi;
        }
    }
    let mut alpha = hi;
    for _ in 0..100 {
        let (d1, d2) = slope(alpha);
        if d1 == 0.0 || d1.abs() <= 1e-15 * d0.abs() {
            return alpha;
        }
        if d1 < 0.0 {
            lo = alpha;
        } else {
            hi = alpha;
        }
        let newton = alpha - d1 / d2;
        alpha = if newton > lo && newton < hi {
            newton
        } else {
            0.5 * (lo + hi)
        };
        if hi - lo <= 1e-16 * hi {
            break;
        }
    }
    alpha
}

/// Solve `A x = b` for symmetric positive definite `A` (overwritten by its factor).
fn cholesky_solve(a: &mut [f64], n: usize, b: &mut [f64]) {
    for j in 0..n {
        let mut s = a[j * n + j];
        for k in 0..j {
            s -= a[j * n + k] * a[j * n + k];
        }
        let l = s.max(MINVAL).sqrt();
        a[j * n + j] = l;
        for i in j + 1..n {
            let mut s = a[i * n + j];
            for k in 0..j {
                s -= a[i * n + k] * a[j * n + k];
            }
            a[i * n + j] = s / l;
        }
    }
    for i in 0..n {
        let mut s = b[i];
        for k in 0..i {
            s -= a[i * n + k] * b[k];
        }
        b[i] = s / a[i * n + i];
    }
    for i in (0..n).rev() {
        let mut s = b[i];
        for k in i + 1..n {
            s -= a[k * n + i] * b[k];
        }
        b[i] = s / a[i * n + i];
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
    use crate::model::{BodyDesc, JointKind, Model, Solver, WORLD};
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
}
