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
use crate::model::{JointKind, Model, Surface};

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
    /// Dry friction in a joint DOF (`id` = DOF).
    Friction,
    /// A joint at its lower or upper limit (`id` = joint).
    Limit,
    /// A contact without friction (`id` = contact).
    Frictionless,
    /// One edge of a contact's friction pyramid (`id` = contact).
    Pyramidal,
    /// One row (normal, tangents, then twist/roll) of an elliptic contact (`id` = contact).
    Elliptic,
}

/// A contact in MuJoCo's form: body 2 (the sphere's) is pushed along `frame[0]` away from
/// body 1, `dist < 0` when they overlap, `pos` is halfway between the surfaces.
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
    /// Sphere–sphere contacts are ordered as MuJoCo orders geoms (normal from the lower
    /// sphere index to the higher); `true` when that put the collision's sphere first.
    pub flipped: bool,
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

fn dot_n(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// MuJoCo's `mju_makeFrame`: two tangents for a contact normal.
pub fn make_frame(n: Vec3) -> [Vec3; 3] {
    let n = scale(n, 1.0 / dot(n, n).sqrt());
    let mut y = if n[1] < 0.5 && n[1] > -0.5 {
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
    let sp = &model.spheres;
    let ground = model.ground.map(|g| g.surface).unwrap_or_default();
    data.contacts
        .iter()
        .map(|cf| {
            let c = &cf.contact;
            let other = match (c.other_sphere, c.geom) {
                (Some(j), _) => sp.surface[j],
                (None, Some(g)) => model.geoms.surface[g],
                _ => ground,
            };
            let m = mix(&other, &sp.surface[c.sphere]);
            let f = m.friction.map(|x| x.max(MINMU));
            let dist = c.margin - c.depth;
            let flipped = c.other_sphere.is_some_and(|j| c.sphere < j);
            let (body, normal) = if flipped {
                ([sp.body[c.sphere], c.body], scale(c.normal, -1.0))
            } else {
                ([c.body, sp.body[c.sphere]], c.normal)
            };
            ConContact {
                body,
                pos: add(c.pos, scale(c.normal, 0.5 * dist)),
                frame: make_frame(normal),
                dist,
                margin: c.margin,
                friction: [f[0], f[0], f[1], f[2], f[2]],
                dim: m.condim,
                solref: m.solref,
                solimp: m.solimp,
                mu: f[0],
                flipped,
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
        });
    };

    // ---- Dry friction in joints ----
    let j = &model.joints;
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
        let imp = impedance(&si, rows.pos[i] - rows.margin[i]);
        let r_base = ((1.0 - imp) * rows.diag_a[i] / imp).max(MINVAL);
        // Per-row R and spring stiffness (friction directions have no spring).
        let mut rk = vec![
            (
                r_base,
                if g.kind == RowKind::Friction {
                    0.0
                } else {
                    k_spring
                }
            );
            g.len
        ];
        let ratio = opts.impratio;
        match g.kind {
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
    rows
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
            RowKind::Friction => {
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

/// After `solve`: the force on each contact's (collision) sphere (world frame), for `data.contacts`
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
    let f = add(
        add(scale(con.frame[0], fnorm), scale(con.frame[1], ft[0])),
        scale(con.frame[2], ft[1]),
    );
    // The force on body 2; the collision's sphere is body 1 when flipped.
    if con.flipped { scale(f, -1.0) } else { f }
}
