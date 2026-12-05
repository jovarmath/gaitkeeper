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

use crate::data::Data;
use crate::dynamics::{factor_mass_matrix, mass_matrix, solve_mass_matrix};
use crate::kinematics::fwd_position;
use crate::math::*;
use crate::model::{JointKind, Model};

/// Smallest value MuJoCo allows in divisions (`mjMINVAL`).
const MINVAL: f64 = 1e-15;
/// Bounds on the impedance (`mjMINIMP`, `mjMAXIMP`).
const MINIMP: f64 = 0.0001;
const MAXIMP: f64 = 0.9999;
/// Smallest friction coefficient (`mjMINMU`).
const MINMU: f64 = 1e-5;

/// Settings of the constraint solver, with MuJoCo's defaults.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ConstraintOptions {
    /// `[timeconst, dampratio]`: how fast a violated constraint is pulled back (s), and how
    /// damped (1 = critical). Below `2·timestep` the time constant is raised to it.
    pub solref: [f64; 2],
    /// `[dmin, dmax, width, midpoint, power]`: how strongly a constraint is enforced (0..1),
    /// from `dmin` at the surface to `dmax` at `width` deep.
    pub solimp: [f64; 5],
    /// Newton iterations at most (usually 2–5 are needed).
    pub iterations: usize,
}

impl Default for ConstraintOptions {
    fn default() -> Self {
        Self {
            solref: [0.02, 1.0],
            solimp: [0.9, 0.95, 0.001, 0.5, 2.0],
            iterations: 100,
        }
    }
}

/// What a constraint row is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RowKind {
    /// A joint at its lower or upper limit (`id` = joint).
    Limit,
    /// A contact without friction (`id` = contact).
    Frictionless,
    /// One edge of a contact's friction pyramid (`id` = contact).
    Pyramidal,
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
    pub friction: f64,
    /// 1 = frictionless, 3 = sliding friction.
    pub dim: usize,
}

/// The constraint rows of the current step (MuJoCo's `efc_*`), for inspection.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Rows {
    pub kind: Vec<RowKind>,
    pub id: Vec<usize>,
    /// Dense Jacobian, one row of `nv` per constraint.
    pub jac: Vec<f64>,
    pub pos: Vec<f64>,
    pub diag_a: Vec<f64>,
    pub r: Vec<f64>,
    pub d: Vec<f64>,
    pub aref: Vec<f64>,
    pub force: Vec<f64>,
    pub contacts: Vec<ConContact>,
}

impl Rows {
    pub fn len(&self) -> usize {
        self.kind.len()
    }

    pub fn is_empty(&self) -> bool {
        self.kind.is_empty()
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

/// Contacts found by the collision pass (`data.contacts`), in MuJoCo's form.
fn mujoco_contacts(model: &Model, data: &Data) -> Vec<ConContact> {
    let sp = &model.spheres;
    let ground_mu = model.ground.map_or(0.0, |g| g.friction);
    data.contacts
        .iter()
        .map(|cf| {
            let c = &cf.contact;
            // The sphere's own friction, mixed (max) with what it touches.
            let other = match c.other_sphere {
                Some(j) => sp.friction[j],
                None => ground_mu,
            };
            let mu = sp.friction[c.sphere].max(other).max(MINMU);
            ConContact {
                body: [c.body, sp.body[c.sphere]],
                pos: sub(c.pos, scale(c.normal, 0.5 * c.depth)),
                frame: make_frame(c.normal),
                dist: -c.depth,
                friction: mu,
                dim: sp.condim[c.sphere].max(c.other_sphere.map_or(1, |j| sp.condim[j])),
            }
        })
        .collect()
}

/// Build every constraint row for the current state (needs `fwd_position`,
/// `fwd_velocity`, `mass_matrix` and the collision pass).
pub fn make_rows(model: &Model, data: &mut Data, opts: &ConstraintOptions) -> Rows {
    if data.invweight.0.len() != model.nbody() {
        data.invweight = invweight0(model);
    }
    let nv = model.nv();
    let (body_w, dof_w) = &data.invweight;
    let mut rows = Rows::default();
    let push = |rows: &mut Rows, kind, id, jac: Vec<f64>, pos: f64, diag_a: f64| {
        rows.kind.push(kind);
        rows.id.push(id);
        rows.jac.extend(jac);
        rows.pos.push(pos);
        rows.diag_a.push(diag_a);
    };

    // ---- Joint limits ----
    let j = &model.joints;
    for jnt in 0..model.njoints() {
        let Some(range) = j.range[jnt] else { continue };
        if !matches!(j.kind[jnt], JointKind::Hinge | JointKind::Slide) {
            continue;
        }
        let q = data.qpos[j.qpos_adr[jnt]];
        for side in [-1.0f64, 1.0] {
            let dist = side * (range[if side < 0.0 { 0 } else { 1 }] - q);
            if dist < 0.0 {
                let mut jac = vec![0.0; nv];
                jac[j.dof_adr[jnt]] = -side;
                push(
                    &mut rows,
                    RowKind::Limit,
                    jnt,
                    jac,
                    dist,
                    dof_w[j.dof_adr[jnt]],
                );
            }
        }
    }

    // ---- Contacts ----
    let contacts = mujoco_contacts(model, data);
    for (id, con) in contacts.iter().enumerate() {
        // Velocity of the contact point on body 2 relative to body 1, in the contact frame.
        // Walk both bodies' DOF chains down to their common ancestor, like MuJoCo.
        let mut jn = vec![[0.0; 3]; nv];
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
            let jp = add([c[3], c[4], c[5]], cross([c[0], c[1], c[2]], con.pos));
            let jp = if side == 1 { jp } else { scale(jp, -1.0) };
            jn[dof] = [
                dot(con.frame[0], jp),
                dot(con.frame[1], jp),
                dot(con.frame[2], jp),
            ];
        }
        let tran = body_w[con.body[0]][0] + body_w[con.body[1]][0];
        if con.dim == 1 {
            let jac = jn.iter().map(|v| v[0]).collect();
            push(&mut rows, RowKind::Frictionless, id, jac, con.dist, tran);
        } else {
            let mu = con.friction;
            let da = tran + mu * mu * tran;
            for k in 1..3 {
                for sign in [1.0, -1.0] {
                    let jac = jn.iter().map(|v| v[0] + v[k] * (sign * mu)).collect();
                    push(&mut rows, RowKind::Pyramidal, id, jac, con.dist, da);
                }
            }
        }
    }
    rows.contacts = contacts;

    // ---- Softness of each row (MuJoCo's mj_makeImpedance, classic integrators) ----
    let n = rows.len();
    let h = model.timestep;
    let sr = [opts.solref[0].max(2.0 * h), opts.solref[1]];
    let si = [
        opts.solimp[0].clamp(MINIMP, MAXIMP),
        opts.solimp[1].clamp(MINIMP, MAXIMP),
        opts.solimp[2].max(0.0),
        opts.solimp[3].clamp(MINIMP, MAXIMP),
        opts.solimp[4].max(1.0),
    ];
    let k_spring = 1.0 / (si[1] * si[1] * sr[0] * sr[0] * sr[1] * sr[1]).max(MINVAL);
    let b_damp = 2.0 / (si[1] * sr[0]).max(MINVAL);
    rows.r = vec![0.0; n];
    rows.d = vec![0.0; n];
    rows.aref = vec![0.0; n];
    let mut i = 0;
    while i < n {
        let imp = impedance(&si, rows.pos[i]);
        let r0 = ((1.0 - imp) * rows.diag_a[i] / imp).max(MINVAL);
        let (span, r) = match rows.kind[i] {
            RowKind::Pyramidal => {
                // Four rows share one R that matches the elliptic cone's friction.
                let mu = rows.contacts[rows.id[i]].friction;
                (4, 2.0 * mu * mu * r0)
            }
            _ => (1, r0),
        };
        for k in i..i + span {
            rows.r[k] = r;
            rows.d[k] = 1.0 / r;
            rows.diag_a[k] = r * imp / (1.0 - imp);
            // Reference acceleration: a spring-damper back to the surface.
            let vel = dot_n(&rows.jac[k * nv..(k + 1) * nv], &data.qvel);
            rows.aref[k] = -b_damp * vel - k_spring * imp * rows.pos[k];
        }
        i += span;
    }
    rows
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
    let jac = &rows.jac;
    let jrow = |i: usize| &jac[i * nv..(i + 1) * nv];
    let m = &data.qm;
    let mul_m = |x: &[f64]| -> Vec<f64> {
        (0..nv)
            .map(|i| (0..nv).map(|k| m[i * nv + k] * x[k]).sum())
            .collect()
    };
    let mut a = a0.to_vec();
    if n > 0 {
        for _ in 0..iterations.max(1) {
            // Residuals, active rows, gradient and Hessian of the cost.
            let jar: Vec<f64> = (0..n).map(|i| dot_n(jrow(i), &a) - rows.aref[i]).collect();
            let diff: Vec<f64> = (0..nv).map(|k| a[k] - a0[k]).collect();
            let mut g = mul_m(&diff);
            let mut hess = m.clone();
            for i in (0..n).filter(|&i| jar[i] < 0.0) {
                let (ji, di) = (jrow(i), rows.d[i]);
                for r in 0..nv {
                    if ji[r] == 0.0 {
                        continue;
                    }
                    g[r] += di * jar[i] * ji[r];
                    for c in 0..nv {
                        hess[r * nv + c] += di * ji[r] * ji[c];
                    }
                }
            }
            // Newton direction.
            let mut p: Vec<f64> = g.iter().map(|x| -x).collect();
            cholesky_solve(&mut hess, nv, &mut p);
            let pn = p.iter().fold(0.0f64, |s, x| s.max(x.abs()));
            let an = a.iter().fold(1.0f64, |s, x| s.max(x.abs()));
            if pn <= 1e-15 * an {
                break;
            }
            // Exact line search on the piecewise quadratic cost along p.
            let jp: Vec<f64> = (0..n).map(|i| dot_n(jrow(i), &p)).collect();
            let mp = mul_m(&p);
            let alpha = line_search(dot_n(&p, &mp), dot_n(&mp, &diff), &jar, &jp, &rows.d);
            for k in 0..nv {
                a[k] += alpha * p[k];
            }
        }
    }
    // Forces of the active rows, and their joint-space sum.
    rows.force = (0..n)
        .map(|i| {
            let jar = dot_n(jrow(i), &a) - rows.aref[i];
            if jar < 0.0 { -rows.d[i] * jar } else { 0.0 }
        })
        .collect();
    let mut qfrc = vec![0.0; nv];
    for (i, &f) in rows.force.iter().enumerate() {
        if f != 0.0 {
            for (q, j) in qfrc.iter_mut().zip(jrow(i)) {
                *q += j * f;
            }
        }
    }
    qfrc
}

/// Minimize `φ(α) = ½α²·pMp + α·pMd + Σ ½Dᵢ min(0, jarᵢ + α·jpᵢ)²` for α ≥ 0. φ' is
/// piecewise linear and increasing: walk its pieces until it crosses zero.
fn line_search(pmp: f64, pmd: f64, jar: &[f64], jp: &[f64], d: &[f64]) -> f64 {
    let mut breaks: Vec<f64> = (0..jar.len())
        .filter(|&i| jp[i] != 0.0)
        .map(|i| -jar[i] / jp[i])
        .filter(|&t| t > 0.0)
        .collect();
    breaks.sort_by(f64::total_cmp);
    breaks.push(f64::INFINITY);
    let mut lo = 0.0;
    for &hi in &breaks {
        let mid = if hi.is_finite() {
            0.5 * (lo + hi)
        } else {
            lo + 1.0
        };
        // φ'(α) = c1·α + c0 on this piece.
        let (mut c1, mut c0) = (pmp, pmd);
        for i in 0..jar.len() {
            if jar[i] + mid * jp[i] < 0.0 {
                c1 += d[i] * jp[i] * jp[i];
                c0 += d[i] * jar[i] * jp[i];
            }
        }
        let root = -c0 / c1;
        if root <= hi {
            return root.max(lo);
        }
        lo = hi;
    }
    lo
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

/// After `solve`: the force on each contact's sphere (world frame), for `data.contacts`
/// (the viewer's arrows and touch sensors).
pub fn contact_force(rows: &Rows, contact: usize) -> Vec3 {
    let con = &rows.contacts[contact];
    let (mut fnorm, mut ft) = (0.0, [0.0; 2]);
    let first = first_row(rows, contact);
    for i in (0..rows.len()).filter(|&i| rows.id[i] == contact && rows.kind[i] != RowKind::Limit) {
        fnorm += rows.force[i];
        if rows.kind[i] == RowKind::Pyramidal {
            // Rows come as (+t1, −t1, +t2, −t2).
            let sign = if (i - first).is_multiple_of(2) {
                1.0
            } else {
                -1.0
            };
            ft[(i - first) / 2] += sign * con.friction * rows.force[i];
        }
    }
    add(
        add(scale(con.frame[0], fnorm), scale(con.frame[1], ft[0])),
        scale(con.frame[2], ft[1]),
    )
}

fn first_row(rows: &Rows, contact: usize) -> usize {
    (0..rows.len())
        .find(|&i| rows.id[i] == contact && rows.kind[i] != RowKind::Limit)
        .unwrap()
}
