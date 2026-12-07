//! Dynamics: solve `M qacc = applied + passive + contact - bias` and step time forward.

use crate::math::*;
use crate::physics::data::{ContactForce, Data};
use crate::physics::kinematics::{fwd_position, fwd_velocity};
use crate::physics::model::{Integrator, JointKind, Model, WORLD};

/// Composite Rigid Body Algorithm: fill the joint-space mass matrix `data.qm`.
pub fn mass_matrix(model: &Model, data: &mut Data) {
    let nv = model.nv();

    // Composite inertia: each body plus everything hanging below it.
    data.crb.copy_from_slice(&data.cinert);
    for body in (1..model.nbody()).rev() {
        let parent = model.bodies.parent[body].unwrap();
        let child = data.crb[body];
        for r in 0..6 {
            for c in 0..6 {
                data.crb[parent][r][c] += child[r][c];
            }
        }
    }

    // M[i][j] = S_j · (composite inertia below i, moved by S_i).
    // Only DOFs on the path from i up to the root couple with i, so follow `dof_parent`
    // instead of testing every pair. Everything off those paths is never written: zero.
    for i in 0..nv {
        let f = mat6_mul(&data.crb[model.dof_body[i]], &data.cdof[i]);
        let mut j = Some(i);
        while let Some(jj) = j {
            let mij = sp_dot(&data.cdof[jj], &f);
            data.qm[i * nv + jj] = mij;
            data.qm[jj * nv + i] = mij;
            j = model.dof_parent[jj];
        }
        data.qm[i * nv + i] += model.dof_armature[i];
    }
}

/// Recursive Newton-Euler with `qacc = 0`: fill `data.qfrc_bias`
/// (the forces needed just to hold still against gravity and velocity effects).
pub fn bias_forces(model: &Model, data: &mut Data) {
    // Gravity trick: accelerate the world upward at g instead of pulling every body down.
    let g = model.gravity;
    data.cacc[WORLD] = [0.0, 0.0, 0.0, -g[0], -g[1], -g[2]];
    data.cfrc[WORLD] = [0.0; 6];

    // Outward pass: accelerations, then the force each body needs (F = I a + v ×* I v).
    for body in 1..model.nbody() {
        let parent = model.bodies.parent[body].unwrap();
        let mut a = data.cacc[parent];
        for d in model.body_dofs(body) {
            sp_add_scaled(&mut a, &data.cdof_dot[d], data.qvel[d]);
        }
        data.cacc[body] = a;

        let inertia = &data.cinert[body];
        let momentum = mat6_mul(inertia, &data.cvel[body]);
        let mut f = mat6_mul(inertia, &a);
        let gyro = cross_force(&data.cvel[body], &momentum);
        sp_add_scaled(&mut f, &gyro, 1.0);
        data.cfrc[body] = f;
    }

    // Inward pass: a parent must also carry the force of all its children.
    for body in (1..model.nbody()).rev() {
        let parent = model.bodies.parent[body].unwrap();
        let child = data.cfrc[body];
        sp_add_scaled(&mut data.cfrc[parent], &child, 1.0);
    }

    // Project each body's force onto its joint axes.
    for d in 0..model.nv() {
        data.qfrc_bias[d] = sp_dot(&data.cdof[d], &data.cfrc[model.dof_body[d]]);
    }
}

/// Velocity of contact point `c` caused by a unit velocity of DOF `d`: one column of `J`.
fn point_jacobian(cdof: &Spatial, c: Vec3) -> Vec3 {
    add(
        [cdof[3], cdof[4], cdof[5]],
        cross([cdof[0], cdof[1], cdof[2]], c),
    )
}

/// `h[i][j] += s · J[i] · J[j]` for DOF pairs on one path to the root.
fn add_jtbj(model: &Model, h: &mut [f64], jac: &[f64], s: f64) {
    let nv = model.nv();
    for i in 0..nv {
        if jac[i] == 0.0 {
            continue;
        }
        let mut j = Some(i);
        while let Some(jj) = j {
            let v = s * jac[i] * jac[jj];
            h[i * nv + jj] += v;
            if jj != i {
                h[jj * nv + i] += v;
            }
            j = model.dof_parent[jj];
        }
    }
}

/// Fill `data.qld` with `M + dt·C`, where `C` holds the dampers the integrator takes
/// implicitly (`Integrator`), plus, with the penalty solver, joint-limit and contact damping.
///
/// Why: a damper `F = -c·v` integrated explicitly blows up once `c·dt/m > 2`, and contact
/// friction on a light foot easily gets there. Evaluating dampers at the *next* velocity
/// (implicit) turns `M qacc = f` into `(M + dt·C) qacc = f`, which is stable for any `c`.
/// A contact only couples the DOFs on its body's path to the root, which are already
/// non-zero in `M`, so the sparse factorization works unchanged.
pub fn implicit_mass_matrix(model: &Model, data: &mut Data) {
    symmetric_part(model, data);
    if model.integrator == Integrator::Implicit {
        unsymmetric_part(model, data);
    }
}

/// The symmetric part of `M − dt·∂f/∂q̇`, in the lower triangle of `qld`.
fn symmetric_part(model: &Model, data: &mut Data) {
    let nv = model.nv();
    let dt = model.timestep;
    copy_tree(model, &mut data.qld, &data.qm);
    match model.integrator {
        Integrator::RK4 => return, // fully explicit
        Integrator::Euler => {
            if model.euler_damping {
                for d in 0..nv {
                    data.qld[d * nv + d] += dt * model.dof_damping[d];
                }
            }
        }
        Integrator::ImplicitFast | Integrator::Implicit => {
            // M − dt·∂f/∂q̇ for joint damping, tendon damping and actuators (MuJoCo's
            // mjd_smooth_vel; implicit adds the Coriolis part below). Only DOF pairs on
            // one path to the root are kept, as in MuJoCo: the factorization reads nothing
            // else.
            for d in 0..nv {
                data.qld[d * nv + d] += dt * model.dof_damping[d];
            }
            for t in 0..model.tendons.len() {
                let b = model.tendons.damping[t];
                if b != 0.0 {
                    add_jtbj(model, &mut data.qld, &data.ten_j[t], dt * b);
                }
            }
            for i in 0..model.nu() {
                let b = crate::physics::actuator::velocity_derivative(model, data, i);
                if b != 0.0 {
                    let m = crate::physics::actuator::moment(model, data, i);
                    add_jtbj(model, &mut data.qld, &m, -dt * b);
                }
            }
            // Fluid drag and lift; free rigid bodies take theirs in their own 6×6 solve
            // (`free_body_blocks`), unsymmetrized. (Implicit: added unsymmetric, below.)
            let pieces = if model.integrator == Integrator::ImplicitFast {
                fluid_pieces(model, data)
            } else {
                Vec::new()
            };
            for p in pieces {
                if crate::physics::fluid::is_free_body(
                    model,
                    crate::physics::fluid::root(model, p.body),
                ) {
                    continue;
                }
                // `dofs` runs from the body up: entry q is an ancestor of entry k ≤ q.
                for k in 0..p.dofs.len() {
                    for q in k..p.dofs.len() {
                        data.qld[p.dofs[k] * nv + p.dofs[q]] -= dt * p.entry(k, q);
                    }
                }
            }
        }
        #[cfg(feature = "planned")]
        _ => crate::planned::not_yet("the discrete integrator"),
    }
    if !matches!(model.solver, crate::physics::model::Solver::Penalty) {
        return;
    }
    for d in 0..nv {
        data.qld[d * nv + d] += dt * data.limit_damping[d];
    }

    // Contacts: C += Jᵀ D J with D = ct (I − n nᵀ) + cn n nᵀ (damping across / along the
    // normal), for the DOFs moving the sphere's body, and separately for those moving the
    // touched body. (Cross terms between the two are left out: they would couple separate
    // branches of the tree and break the sparse solve. What is kept still damps each side.)
    for k in 0..data.contacts.len() {
        let cf = data.contacts[k];
        let (c, n) = (cf.contact.pos, cf.contact.normal);
        let [ct, cn] = cf.damping;
        if ct == 0.0 && cn == 0.0 {
            continue;
        }
        let bodies = cf.contact.body;
        for body in bodies {
            let mut i = model.body_last_dof(body);
            while let Some(ii) = i {
                let ji = point_jacobian(&data.cdof[ii], c);
                let jin = dot(ji, n);
                let mut j = Some(ii);
                while let Some(jj) = j {
                    let jj_vec = point_jacobian(&data.cdof[jj], c);
                    let cij = ct * dot(ji, jj_vec) + (cn - ct) * jin * dot(jj_vec, n);
                    data.qld[ii * nv + jj] += dt * cij;
                    j = model.dof_parent[jj];
                }
                i = model.dof_parent[ii];
            }
        }
    }
}

/// `implicit`: mirror the lower triangle of `qld` to the upper one (tree pairs), then add
/// what is not symmetric: the fluid forces' derivatives and the Coriolis and centrifugal
/// forces' (`− dt·∂f/∂q̇` with `f = −qfrc_bias`, i.e. `+ dt·∂ bias/∂q̇`).
fn unsymmetric_part(model: &Model, data: &mut Data) {
    let nv = model.nv();
    let dt = model.timestep;
    for i in 0..nv {
        let mut j = model.dof_parent[i];
        while let Some(jj) = j {
            data.qld[jj * nv + i] = data.qld[i * nv + jj];
            j = model.dof_parent[jj];
        }
    }
    if model.fluid.is_on() {
        for p in crate::physics::fluid::derivative_pieces(model, data, |_| false) {
            for k in 0..p.dofs.len() {
                for q in 0..p.dofs.len() {
                    data.qld[p.dofs[k] * nv + p.dofs[q]] -= dt * p.entry(k, q);
                }
            }
        }
    }
    let mut qld = std::mem::take(&mut data.qld);
    bias_derivative_entries(model, data, |i, j, v| qld[i * nv + j] += dt * v);
    data.qld = qld;
}

/// `∂ qfrc_bias / ∂ q̇` (Coriolis, centrifugal, gyroscopic), dense `nv × nv` row-major
/// (only DOF pairs on one path to the root are non-zero). See `bias_derivative_entries`.
pub fn bias_velocity_derivative(model: &Model, data: &Data) -> Vec<f64> {
    let nv = model.nv();
    let mut out = vec![0.0; nv * nv];
    bias_derivative_entries(model, data, |i, j, v| out[i * nv + j] += v);
    out
}

/// The entries `(row, column, value)` of `∂ qfrc_bias / ∂ q̇`: the recursive Newton-Euler
/// pass of `bias_forces`, differentiated step by step (MuJoCo's `mjd_rne_vel`). A body's
/// velocity and acceleration depend only on the DOFs on its path to the root, so each body
/// keeps 6-vectors for those columns alone (its own DOFs, last first, then its parent's).
fn bias_derivative_entries(model: &Model, data: &Data, mut emit: impl FnMut(usize, usize, f64)) {
    let nb = model.nbody();
    // A 6×6 matrix as the images of the unit vectors: `m[k] = f(e_k)` (column k).
    let columns = |f: &dyn Fn(&Spatial) -> Spatial| -> [Spatial; 6] {
        std::array::from_fn(|k| {
            let mut e = [0.0; 6];
            e[k] = 1.0;
            f(&e)
        })
    };
    // out += M · x, with M given by columns.
    let mul_add = |out: &mut Spatial, m: &[Spatial; 6], x: &Spatial| {
        for k in 0..6 {
            if x[k] != 0.0 {
                sp_add_scaled(out, &m[k], x[k]);
            }
        }
    };
    let mut cols: Vec<Vec<usize>> = vec![Vec::new(); nb];
    let mut dv: Vec<Vec<Spatial>> = vec![Vec::new(); nb];
    let mut da: Vec<Vec<Spatial>> = vec![Vec::new(); nb];
    let mut df: Vec<Vec<Spatial>> = vec![Vec::new(); nb];
    for b in 1..nb {
        let parent = model.bodies.parent[b].unwrap();
        let own = model.body_dofs(b);
        let n = own.len();
        let mut c: Vec<usize> = own.clone().rev().collect();
        c.extend_from_slice(&cols[parent]);
        let mut v = vec![[0.0; 6]; n];
        v.extend_from_slice(&dv[parent]);
        let mut a = vec![[0.0; 6]; n];
        a.extend_from_slice(&da[parent]);
        let col_of = |d: usize| own.end - 1 - d;
        for jnt in model.body_joints(b) {
            let j = &model.joints;
            let adr = j.dof_adr[jnt];
            let mut dofs = adr..adr + j.kind[jnt].nv();
            if j.kind[jnt] == JointKind::Free {
                for d in adr..adr + 3 {
                    sp_add_scaled(&mut v[col_of(d)], &data.cdof[d], 1.0);
                }
                dofs = adr + 3..adr + 6;
            }
            // cdof_dot = cvel × cdof, so its derivative is (·× cdof)·∂cvel, times q̇ into
            // the acceleration.
            for d in dofs.clone() {
                let cd = data.cdof[d];
                let m = columns(&|e| cross_motion(e, &cd));
                let q = data.qvel[d];
                if q != 0.0 {
                    for k in 0..c.len() {
                        let mut t = [0.0; 6];
                        mul_add(&mut t, &m, &v[k]);
                        sp_add_scaled(&mut a[k], &t, q);
                    }
                }
            }
            for d in dofs {
                sp_add_scaled(&mut v[col_of(d)], &data.cdof[d], 1.0);
            }
        }
        for d in own.clone() {
            sp_add_scaled(&mut a[col_of(d)], &data.cdof_dot[d], 1.0);
        }
        // cfrc = I·cacc + cvel ×* (I·cvel)
        let inert = &data.cinert[b];
        let im = columns(&|e| mat6_mul(inert, e));
        let vel = data.cvel[b];
        let iv = mat6_mul(inert, &vel);
        let mv: [Spatial; 6] = std::array::from_fn(|k| {
            let mut x = cross_force(&unit(k), &iv);
            sp_add_scaled(&mut x, &cross_force(&vel, &im[k]), 1.0);
            x
        });
        let f: Vec<Spatial> = (0..c.len())
            .map(|k| {
                let mut x = [0.0; 6];
                mul_add(&mut x, &im, &a[k]);
                mul_add(&mut x, &mv, &v[k]);
                x
            })
            .collect();
        cols[b] = c;
        dv[b] = v;
        da[b] = a;
        df[b] = f;
    }
    // Each body's force reaches the DOFs of it and all its ancestors.
    for c in 1..nb {
        let mut b = c;
        while b != WORLD {
            for i in model.body_dofs(b) {
                let cd = data.cdof[i];
                for (k, &col) in cols[c].iter().enumerate() {
                    emit(i, col, sp_dot(&cd, &df[c][k]));
                }
            }
            b = model.bodies.parent[b].unwrap();
        }
    }
}

fn unit(k: usize) -> Spatial {
    let mut e = [0.0; 6];
    e[k] = 1.0;
    e
}

/// Factor `qld` (`M − dt·∂f/∂q̇`, both triangles on tree pairs) in place as an LU,
/// eliminating from the leaves up so nothing fills in: each pivot's multipliers go where
/// its ancestors' rows met its column.
pub(crate) fn factor_lu(model: &Model, h: &mut [f64]) {
    let nv = model.nv();
    let parent = &model.dof_parent;
    for k in (0..nv).rev() {
        let mut piv = h[k * nv + k];
        if piv.abs() < 1e-15 {
            piv = if piv < 0.0 { -1e-15 } else { 1e-15 };
            h[k * nv + k] = piv;
        }
        let mut i = parent[k];
        while let Some(ii) = i {
            let l = h[ii * nv + k] / piv;
            let mut j = parent[k];
            while let Some(jj) = j {
                h[ii * nv + jj] -= l * h[k * nv + jj];
                j = parent[jj];
            }
            h[ii * nv + k] = l;
            i = parent[ii];
        }
    }
}

/// Solve with the factor from `factor_lu`.
pub(crate) fn solve_lu(model: &Model, h: &[f64], x: &mut [f64]) {
    let nv = model.nv();
    let parent = &model.dof_parent;
    for k in (0..nv).rev() {
        let mut i = parent[k];
        while let Some(ii) = i {
            x[ii] -= h[ii * nv + k] * x[k];
            i = parent[ii];
        }
    }
    for k in 0..nv {
        let mut s = x[k];
        let mut j = parent[k];
        while let Some(jj) = j {
            s -= h[k * nv + jj] * x[jj];
            j = parent[jj];
        }
        x[k] = s / h[k * nv + k];
    }
}

/// Solve with the step's matrix (`qld` after `forward`): LU for `implicit`, else `LᵀDL`.
pub fn solve_step_matrix(model: &Model, qld: &[f64], x: &mut [f64]) {
    if model.integrator == Integrator::Implicit {
        solve_lu(model, qld, x);
    } else {
        solve_mass_matrix(model, qld, x);
    }
}

/// Copy the entries of `src` the tree factorization reads (each DOF's row at itself and
/// its ancestors) into `dst`, both `nv × nv` row-major: O(nv · depth), not O(nv²).
pub(crate) fn copy_tree(model: &Model, dst: &mut [f64], src: &[f64]) {
    let nv = model.nv();
    TREE_ROWS.with_borrow_mut(|t| {
        t.make(&model.dof_parent);
        for k in 0..nv {
            for &c in &t.col[t.adr[k]..t.adr[k + 1]] {
                dst[k * nv + c] = src[k * nv + c];
            }
        }
    });
}

/// Factor `data.qld` in place as `Lᵀ D L`, following the tree's sparsity
/// (Featherstone, RBDA §6.5). `L` is unit lower-triangular (stored below the diagonal),
/// `D` is stored on the diagonal. Cost is O(nv · depth²) rather than O(nv³).
/// Only the lower triangle (DOF and its ancestors) is read.
pub fn factor_mass_matrix(model: &Model, data: &mut Data) {
    factor_ld(model, &mut data.qld);
}

/// The tree's rows (MuJoCo's `M_rowadr`/`M_colind`): row `k` holds its ancestors
/// ascending, then itself, at `col[adr[k]..adr[k + 1]]`.
#[derive(Default)]
struct TreeRows {
    /// The `dof_parent` the structure was made for.
    parent: Vec<Option<usize>>,
    adr: Vec<usize>,
    col: Vec<usize>,
}

impl TreeRows {
    /// The structure for the tree `parent`, if not already.
    fn make(&mut self, parent: &[Option<usize>]) {
        if self.parent.as_slice() == parent {
            return;
        }
        self.parent = parent.to_vec();
        self.adr.clear();
        self.col.clear();
        for k in 0..parent.len() {
            let start = self.col.len();
            self.adr.push(start);
            let mut j = parent[k];
            while let Some(jj) = j {
                self.col.push(jj);
                j = parent[jj];
            }
            self.col[start..].reverse();
            self.col.push(k);
        }
        self.adr.push(self.col.len());
    }
}

thread_local! {
    static TREE_ROWS: std::cell::RefCell<TreeRows> = std::cell::RefCell::new(TreeRows::default());
}

/// Factor a matrix with the mass matrix's sparsity (`nv × nv`, row-major) in place.
///
/// As MuJoCo's `mj_factorI`: along each row's list of ancestors (kept per thread), where
/// the ancestor at position `p` of row `k` has exactly row `k`'s first `p + 1` columns, so
/// an elimination needs no walk up the tree; scaled by the pivot's inverse.
pub(crate) fn factor_ld(model: &Model, h: &mut [f64]) {
    let nv = model.nv();
    let parent = &model.dof_parent;
    TREE_ROWS.with_borrow_mut(|t| {
        t.make(parent);
        let TreeRows { adr, col, .. } = t;
        // Eliminate from the leaves upward: each DOF only touches its ancestors. A pivot
        // below 1e-15 (not positive definite: a massless body on a joint, or damping that
        // feeds energy in) is clamped there, as MuJoCo's `mj_factorI` does.
        for k in (0..nv).rev() {
            let cols = &col[adr[k]..adr[k + 1]];
            let diag = cols.len() - 1;
            let d = &mut h[k * nv + k];
            if *d < 1e-15 || d.is_nan() {
                *d = 1e-15;
            }
            let inv = 1.0 / *d;
            let (head, row_k) = h.split_at_mut(k * nv);
            for p in (0..diag).rev() {
                let ii = cols[p];
                let tp = row_k[ii] * inv;
                let row_i = &mut head[ii * nv..ii * nv + ii + 1];
                for &c in &cols[..=p] {
                    row_i[c] -= tp * row_k[c];
                }
                row_k[ii] = tp;
            }
        }
    });
}

/// `out = M x` over the mass matrix's nonzeros (a DOF couples only to its ancestors),
/// along the cached ancestor lists; sums in the order of the walk up the tree.
pub(crate) fn mul_mass_matrix(model: &Model, m: &[f64], x: &[f64], out: &mut [f64]) {
    let nv = model.nv();
    for i in 0..nv {
        out[i] = m[i * nv + i] * x[i];
    }
    TREE_ROWS.with_borrow_mut(|t| {
        t.make(&model.dof_parent);
        for i in 0..nv {
            let (xi, row) = (x[i], &m[i * nv..i * nv + i]);
            let mut oi = out[i];
            for &jj in t.col[t.adr[i]..t.adr[i + 1] - 1].iter().rev() {
                let mij = row[jj];
                oi += mij * x[jj];
                out[jj] += mij * xi;
            }
            out[i] = oi;
        }
    });
}

/// Solve `M x = b` in place using the factor from `factor_mass_matrix`.
pub fn solve_mass_matrix(model: &Model, qld: &[f64], x: &mut [f64]) {
    let nv = model.nv();
    TREE_ROWS.with_borrow_mut(|t| {
        t.make(&model.dof_parent);
        // Each row's ancestors, nearest first (the order of the walk up the tree).
        let anc = |i: usize| t.col[t.adr[i]..t.adr[i + 1] - 1].iter().rev();
        // x ← L⁻ᵀ x
        for i in (0..nv).rev() {
            let xi = x[i];
            for &jj in anc(i) {
                x[jj] -= qld[i * nv + jj] * xi;
            }
        }
        // x ← D⁻¹ x
        for i in 0..nv {
            x[i] /= qld[i * nv + i];
        }
        // x ← L⁻¹ x
        for i in 0..nv {
            let mut xi = x[i];
            for &jj in anc(i) {
                xi -= qld[i * nv + jj] * x[jj];
            }
            x[i] = xi;
        }
    });
}

/// Joint damping (`-damping · qvel`), plus joint limits. Requires `mass_matrix`.
///
/// A joint past its `range` gets a critically damped spring pushing it back. Its stiffness
/// is scaled by the joint's own inertia `M_jj`, so every joint, light or heavy, comes back
/// within about `limit_timeconst` seconds, and the same setting is stable for any robot.
pub fn passive_forces(model: &Model, data: &mut Data) {
    let nv = model.nv();
    for d in 0..nv {
        data.qfrc_passive[d] = -model.dof_damping[d] * data.qvel[d];
        data.limit_damping[d] = 0.0;
    }
    joint_springs(model, data);
    crate::physics::tendon::passive(model, data);
    crate::physics::fluid::forces(model, data);
    gravity_compensation(model, data);
    if matches!(model.solver, crate::physics::model::Solver::Constraint(_)) {
        return; // limits are constraints there
    }
    let w = limit_rate(model);
    let j = &model.joints;
    for jnt in 0..model.njoints() {
        let Some([lo, hi]) = j.range[jnt] else {
            continue;
        };
        if !matches!(j.kind[jnt], JointKind::Hinge | JointKind::Slide) {
            continue;
        }
        let (q, d) = (data.qpos[j.qpos_adr[jnt]], j.dof_adr[jnt]);
        let v = data.qvel[d];
        let m = data.qm[d * nv + d];
        // Signed distance past the limit, and the direction to push back.
        let (past, dir) = if q < lo {
            (lo - q, 1.0)
        } else if q > hi {
            (q - hi, -1.0)
        } else {
            continue;
        };
        let force = (m * w * w * past - m * 2.0 * w * v * dir).max(0.0);
        if force > 0.0 {
            data.qfrc_passive[d] += dir * force;
            data.limit_damping[d] = m * 2.0 * w;
        }
    }
}

/// Joint springs (MuJoCo's `mj_springdamper`): hinges and slides towards `springref`,
/// ball and free joints towards their `qpos0` pose.
fn joint_springs(model: &Model, data: &mut Data) {
    let j = &model.joints;
    for jnt in 0..model.njoints() {
        let k = j.stiffness[jnt];
        if k == 0.0 {
            continue;
        }
        let (mut qa, mut da) = (j.qpos_adr[jnt], j.dof_adr[jnt]);
        match j.kind[jnt] {
            JointKind::Hinge | JointKind::Slide => {
                data.qfrc_passive[da] -= k * (data.qpos[qa] - j.springref[jnt]);
                continue;
            }
            JointKind::Free => {
                for i in 0..3 {
                    data.qfrc_passive[da + i] -= k * (data.qpos[qa + i] - model.qpos0[qa + i]);
                }
                qa += 3;
                da += 3;
            }
            JointKind::Ball => {}
        }
        let dif = sub_quat(quat_at(&data.qpos, qa), quat_at(&model.qpos0, qa));
        for i in 0..3 {
            data.qfrc_passive[da + i] -= k * dif[i];
        }
    }
}

fn quat_at(q: &[f64], a: usize) -> Quat {
    quat_normalize([q[a], q[a + 1], q[a + 2], q[a + 3]])
}

/// The rotation (as a rotation vector) taking `qb` to `qa` (MuJoCo's `mju_subQuat`).
pub(crate) fn sub_quat(qa: Quat, qb: Quat) -> Vec3 {
    let q = quat_mul([qb[0], -qb[1], -qb[2], -qb[3]], qa);
    let mut axis = [q[1], q[2], q[3]];
    let s = dot(axis, axis).sqrt();
    if s < 1e-15 {
        return [0.0; 3];
    }
    axis = scale(axis, 1.0 / s);
    let mut angle = 2.0 * s.atan2(q[0]);
    if angle > std::f64::consts::PI {
        angle -= 2.0 * std::f64::consts::PI;
    }
    scale(axis, angle)
}

/// Joint-limit spring rate ω (1/s): `1 / limit_timeconst`, kept slow enough for the timestep.
pub fn limit_rate(model: &Model) -> f64 {
    (1.0 / model.limit_timeconst).min(0.3 / model.timestep)
}

/// Actuators: `actuator_force`, `act_dot` and `qfrc_actuator` from `ctrl` and `act`
/// (formula in `model::Actuators`; see `actuator`).
/// `qfrc_gravcomp`: each body with `gravcomp` gets `−gravity · mass · gravcomp` at its
/// centre of mass (MuJoCo's `mj_gravcomp`); added to `qfrc_passive` except at joints with
/// `actgravcomp` (`actuation` adds those).
fn gravity_compensation(model: &Model, data: &mut Data) {
    data.qfrc_gravcomp.fill(0.0);
    let g = model.gravity;
    if !model.bodies.gravcomp.iter().any(|&c| c != 0.0) || dot(g, g) == 0.0 {
        return;
    }
    for b in 1..model.nbody() {
        let c = model.bodies.gravcomp[b];
        if c == 0.0 {
            continue;
        }
        let f = scale(g, -model.bodies.mass[b] * c);
        let p = data.xipos[b];
        let mut d = model.body_last_dof(b);
        while let Some(i) = d {
            let cd = data.cdof[i];
            let ang = [cd[0], cd[1], cd[2]];
            let lin = add([cd[3], cd[4], cd[5]], cross(ang, p));
            data.qfrc_gravcomp[i] += dot(lin, f);
            d = model.dof_parent[i];
        }
    }
    let j = &model.joints;
    for jnt in (0..model.njoints()).filter(|&jnt| !j.actgravcomp[jnt]) {
        let a = j.dof_adr[jnt];
        for d in a..a + j.kind[jnt].nv() {
            data.qfrc_passive[d] += data.qfrc_gravcomp[d];
        }
    }
}

pub fn actuator_forces(model: &Model, data: &mut Data) {
    crate::physics::actuator::actuation(model, data);
}

/// Collision detection only: fill `sphere_xpos` and `contacts` (forces zero), clear
/// `qfrc_contact`. Requires `fwd_position`.
pub fn find_contacts(model: &Model, data: &mut Data) {
    data.qfrc_contact.fill(0.0);
    data.contacts.clear();
    let sp = &model.spheres;
    for s in 0..sp.body.len() {
        let body = sp.body[s];
        data.sphere_xpos[s] = add(data.xpos[body], quat_rotate(data.xquat[body], sp.pos[s]));
        data.sphere_force[s] = [0.0; 3];
        data.sphere_damping[s] = [0.0; 2];
        let mut found = std::mem::take(&mut data.contacts);
        crate::collision::sphere_contacts(model, data, s, |c| {
            found.push(ContactForce {
                contact: c,
                force: [0.0; 3],
                damping: [0.0; 2],
            })
        });
        data.contacts = found;
    }
    // Sphere against sphere (balls, robots against each other).
    for (i, j) in crate::collision::sphere_pairs(model) {
        let (ci, cj) = (data.sphere_xpos[i], data.sphere_xpos[j]);
        let margin = sp.surface[i].margin + sp.surface[j].margin;
        if let Some((pos, normal, depth)) =
            crate::collision::sphere_sphere(ci, sp.radius[i] + margin, cj, sp.radius[j])
        {
            use crate::collision::Collider;
            data.contacts.push(ContactForce {
                contact: crate::collision::Contact {
                    pair: [Collider::Sphere(j), Collider::Sphere(i)],
                    body: [sp.body[j], sp.body[i]],
                    pos,
                    normal,
                    depth,
                    margin,
                    tangent: [0.0; 3],
                    explicit: None,
                },
                force: [0.0; 3],
                damping: [0.0; 2],
            });
        }
    }
}

/// Contact: fill `sphere_xpos`, `sphere_force`, `contacts` and `qfrc_contact`.
/// Requires `fwd_position` and `fwd_velocity`.
///
/// Each contact is a spring-damper along the surface normal (it can only push), plus
/// friction across it that opposes sliding, smoothly reaching `μ × normal force`. Speeds are
/// *relative* to the touched body, which gets the equal and opposite force.
pub fn contact_forces(model: &Model, data: &mut Data) {
    find_contacts(model, data);
    let p = model.contact_params();
    for k in 0..data.contacts.len() {
        let c = data.contacts[k].contact;
        let s = c.sphere();
        let (a, b, n) = (c.body[1], c.body[0], c.normal);
        // Velocity of the contact point on the sphere's body, relative to the other body.
        let vel = sub(
            point_velocity(&data.cvel[a], c.pos),
            point_velocity(&data.cvel[b], c.pos),
        );
        let vn = dot(vel, n);
        let normal = (p.stiffness * c.depth - p.damping * vn).max(0.0);
        let vt = sub(vel, scale(n, vn)); // sliding velocity
        let slip = (dot(vt, vt) + p.slip_velocity * p.slip_velocity).sqrt();
        let force = sub(scale(n, normal), scale(vt, p.friction * normal / slip));
        let damping = [
            p.friction * normal / slip,
            if normal > 0.0 { p.damping } else { 0.0 },
        ];
        data.contacts[k].force = force;
        data.contacts[k].damping = damping;
        data.sphere_force[s] = add(data.sphere_force[s], force);
        let sd = &mut data.sphere_damping[s];
        sd[0] += damping[0];
        sd[1] += damping[1];
        if let crate::collision::Collider::Sphere(j) = c.pair[0] {
            data.sphere_force[j] = sub(data.sphere_force[j], force);
            data.sphere_damping[j][0] += damping[0];
            data.sphere_damping[j][1] += damping[1];
        }

        // A force F at point c is the spatial force [c × F; F]. Each DOF moving a body feels
        // its projection on that DOF's axis: + on the sphere's body, − on the other one.
        let m = cross(c.pos, force);
        let f = [m[0], m[1], m[2], force[0], force[1], force[2]];
        for (body, sign) in [(a, 1.0), (b, -1.0)] {
            let mut d = model.body_last_dof(body);
            while let Some(dd) = d {
                data.qfrc_contact[dd] += sign * sp_dot(&data.cdof[dd], &f);
                d = model.dof_parent[dd];
            }
        }
    }
}

/// Velocity of the world point `p` moving with a body whose spatial velocity is `v`.
fn point_velocity(v: &Spatial, p: Vec3) -> Vec3 {
    add([v[3], v[4], v[5]], cross([v[0], v[1], v[2]], p))
}

/// Compute everything for the current state, ending with `qacc` (the acceleration the
/// integrator will apply: with implicit damping it already accounts for it).
pub fn forward(model: &Model, data: &mut Data) {
    forward_inner(model, data);
    crate::physics::sensor::compute_sensors(model, data);
}

/// `forward` without the sensors.
fn forward_inner(model: &Model, data: &mut Data) {
    fwd_position(model, data);
    fwd_velocity(model, data);
    crate::physics::tendon::tendon_kinematics(model, data);
    mass_matrix(model, data);
    bias_forces(model, data);
    passive_forces(model, data);
    // Contacts before the actuators: adhesion pulls along them (as MuJoCo, whose
    // transmissions follow collision detection).
    if matches!(model.solver, crate::physics::model::Solver::Constraint(_)) {
        detect_contacts(model, data);
    }
    actuator_forces(model, data);
    match model.solver {
        crate::physics::model::Solver::Penalty => contact_forces(model, data),
        crate::physics::model::Solver::Constraint(opts) => constraint_forces(model, data, &opts),
    }

    for d in 0..model.nv() {
        data.qfrc_total[d] = data.qfrc_applied[d]
            + data.qfrc_passive[d]
            + data.qfrc_actuator[d]
            + data.qfrc_contact[d]
            - data.qfrc_bias[d];
    }
    // Euler with nothing to take implicitly integrates the constraint solver's own
    // acceleration, as MuJoCo (short of convergence, not quite M⁻¹ of the total force).
    if model.integrator == Integrator::Euler
        && matches!(model.solver, crate::physics::model::Solver::Constraint(_))
        && !(model.euler_damping && model.dof_damping.iter().any(|&b| b > 0.0))
        && data.qacc_solver.len() == model.nv()
    {
        data.qacc.copy_from_slice(&data.qacc_solver);
        return;
    }
    data.qacc.copy_from_slice(&data.qfrc_total);
    implicit_mass_matrix(model, data);
    let free = if model.integrator == Integrator::ImplicitFast {
        free_body_blocks(model, data)
    } else {
        Vec::new()
    };
    if model.integrator == Integrator::Implicit {
        factor_lu(model, &mut data.qld);
    } else {
        factor_mass_matrix(model, data);
    }
    solve_step_matrix(model, &data.qld, &mut data.qacc);
    // A free rigid body also takes its gyroscopic torque implicitly, in a solve of its own.
    for (adr, a) in free {
        let mut x: [f64; 6] = std::array::from_fn(|k| data.qfrc_total[adr + k]);
        if solve6(a, &mut x) {
            data.qacc[adr..adr + 6].copy_from_slice(&x);
        }
    }
    couple_contacts(model, data);
}

/// **Coming soon** (feature `planned`): inverse dynamics of the *discrete* step (MuJoCo's
/// `invdiscrete` flag). `data.qacc` is read as `(qvel_next − qvel) / h` of one `step`
/// with the model's integrator (implicit damping and all), so `qfrc_inverse` is exactly
/// what makes `step` reach `qvel_next`; `inverse` treats `qacc` as continuous time.
/// Plan: undo the integrator's implicit term (`M + h D`) before the continuous inverse,
/// as MuJoCo; checked against `step` and MuJoCo's fixtures.
#[cfg(feature = "planned")]
pub fn inverse_discrete(model: &Model, data: &mut Data) {
    let _ = (model, data);
    crate::planned::not_yet("inverse_discrete")
}

/// Inverse dynamics (MuJoCo's `mj_inverse`): the joint forces that make the robot move with
/// acceleration `data.qacc` at its `qpos` and `qvel`, into `data.qfrc_inverse`.
///
/// `qfrc_inverse = M qacc + bias − passive − constraint`, where the constraint forces are
/// the ones that acceleration implies: with the constraint solver's soft contacts, limits and
/// equalities, each row's force follows from how fast it is being violated (MuJoCo's
/// `mj_invConstraint`; with penalty contacts, from the state alone). So it is what the
/// actuators and applied forces must supply together: after `forward`,
/// `inverse` of `data.qacc_solver` (MuJoCo's `qacc`) gives back
/// `qfrc_applied + qfrc_actuator`. `data.qfrc_contact` gets the constraint forces and
/// `data.efc` the rows. `qacc` is continuous time (MuJoCo without `invdiscrete`).
///
/// Uses: torques a motion needs (feedforward for a controller, motor sizing), the
/// contact forces of a recorded motion, checking a model.
pub fn inverse(model: &Model, data: &mut Data) {
    use crate::physics::model::Solver;
    let nv = model.nv();
    fwd_position(model, data);
    fwd_velocity(model, data);
    crate::physics::tendon::tendon_kinematics(model, data);
    mass_matrix(model, data);
    bias_forces(model, data);
    passive_forces(model, data);
    data.qfrc_contact.fill(0.0);
    match model.solver {
        Solver::Penalty => contact_forces(model, data),
        Solver::Constraint(opts) => {
            detect_contacts(model, data);
            copy_tree(model, &mut data.qld, &data.qm);
            factor_mass_matrix(model, data);
            let mut rows = crate::physics::constraint::make_rows(model, data, &opts);
            let n = rows.len();
            let mut jar = vec![0.0; n];
            rows.mul(&data.qacc, &mut jar);
            for (j, a) in jar.iter_mut().zip(&rows.aref) {
                *j -= a;
            }
            let mut force = vec![0.0; n];
            crate::physics::constraint::evaluate(&rows, &jar, &mut force, |_, _, _| {});
            rows.mul_t_add(&force, &mut data.qfrc_contact);
            rows.force = force;
            data.sphere_force.fill([0.0; 3]);
            for k in 0..data.contacts.len() {
                use crate::collision::Collider;
                let f = crate::physics::constraint::contact_force(&rows, k);
                let c = data.contacts[k].contact;
                data.contacts[k].force = f;
                if let Collider::Sphere(s) = c.pair[1] {
                    data.sphere_force[s] = add(data.sphere_force[s], f);
                }
                if let Collider::Sphere(s) = c.pair[0] {
                    data.sphere_force[s] = sub(data.sphere_force[s], f);
                }
            }
            data.efc = rows;
        }
    }
    for i in 0..nv {
        let m_qacc: f64 = (0..nv).map(|j| data.qm[i * nv + j] * data.qacc[j]).sum();
        data.qfrc_inverse[i] =
            m_qacc + data.qfrc_bias[i] - data.qfrc_passive[i] - data.qfrc_contact[i];
    }
}

/// For each free joint whose body carries nothing else that moves (MuJoCo's free rigid
/// subtree), the 6×6 block `M − h·∂f/∂q̇` of its DOFs including the derivative of the
/// gyroscopic and centrifugal bias (MuJoCo's `mjd_freeMhat`). Needs the unfactored `qld`.
fn free_body_blocks(model: &Model, data: &Data) -> Vec<(usize, [[f64; 6]; 6])> {
    let nv = model.nv();
    let h = model.timestep;
    let mut out = Vec::new();
    let fluid = fluid_pieces(model, data);
    for jnt in 0..model.njoints() {
        let body = model.joints.body[jnt];
        if model.joints.kind[jnt] != JointKind::Free || model.bodies.jnt_num[body] != 1 {
            continue;
        }
        // Nothing below it may move on its own.
        let descendant_moves = (body + 1..model.nbody()).any(|b| {
            model.bodies.dof_num[b] > 0 && {
                let mut p = model.bodies.parent[b];
                loop {
                    match p {
                        Some(x) if x == body => break true,
                        Some(x) => p = model.bodies.parent[x],
                        None => break false,
                    }
                }
            }
        });
        if descendant_moves {
            continue;
        }
        let adr = model.joints.dof_adr[jnt];
        let mut a = [[0.0; 6]; 6];
        for (r, row) in a.iter_mut().enumerate() {
            for (c, x) in row.iter_mut().enumerate() {
                let (i, j) = (adr + r.max(c), adr + r.min(c));
                *x = data.qld[i * nv + j];
            }
        }
        // Composite inertia of the subtree about the origin → mass, centre, inertia about it.
        let crb = &data.crb[body];
        let mass = crb[3][3];
        if mass <= 0.0 {
            continue;
        }
        let com = [crb[2][4] / mass, crb[0][5] / mass, crb[1][3] / mass];
        let mut iw = [0.0; 9];
        for r in 0..3 {
            for c in 0..3 {
                // I_O = I_c + m ([c]x [c]x^T) = I_c + m (|c|² 1 − c cᵀ)
                let cc = if r == c { dot(com, com) } else { 0.0 } - com[r] * com[c];
                iw[3 * r + c] = crb[r][c] - mass * cc;
            }
        }
        let rm = crate::collision::narrowphase::quat_to_mat(data.xquat[body]);
        let s = sub(com, data.xpos[body]);
        let w = [data.qvel[adr + 3], data.qvel[adr + 4], data.qvel[adr + 5]];
        let (lin, rot) = free_bias_vel_blocks(mass, &rm, &iw, s, w);
        for r in 0..3 {
            for c in 0..3 {
                a[r][3 + c] += h * (-mass * lin[3 * r + c]);
                a[3 + r][3 + c] += h * rot[3 * r + c];
            }
        }
        // Fluid forces on the body (and anything fixed to it), as they are: unsymmetric.
        for p in fluid
            .iter()
            .filter(|p| crate::physics::fluid::root(model, p.body) == body)
        {
            let at = |d: usize| p.dofs.iter().position(|&x| x == d);
            for (r, row) in a.iter_mut().enumerate() {
                for (c, x) in row.iter_mut().enumerate() {
                    if let (Some(i), Some(j)) = (at(adr + r), at(adr + c)) {
                        *x -= h * p.entry(i, j);
                    }
                }
            }
        }
        out.push((adr, a));
    }
    out
}

/// The pieces of `∂ qfrc_fluid / ∂ q̇` (see `fluid::derivative_pieces`): symmetrized,
/// except on free rigid bodies.
fn fluid_pieces(model: &Model, data: &Data) -> Vec<crate::physics::fluid::Piece> {
    if !model.fluid.is_on() {
        return Vec::new();
    }
    crate::physics::fluid::derivative_pieces(model, data, |b| {
        !crate::physics::fluid::is_free_body(model, crate::physics::fluid::root(model, b))
    })
}

/// MuJoCo's `freeBias_vel_blocks`: the rotational columns of `∂ bias / ∂ q̇` of a free
/// rigid subtree, `[−mass·lin; rot]` (`r`: orientation, `iw`: world inertia about the
/// centre of mass, `s`: centre of mass from the body origin, `qvel_rot`: local angular
/// velocity).
fn free_bias_vel_blocks(
    mass: f64,
    r: &[f64; 9],
    iw: &[f64; 9],
    s: Vec3,
    qvel_rot: Vec3,
) -> ([f64; 9], [f64; 9]) {
    let mv = |m: &[f64; 9], v: Vec3| {
        [
            m[0] * v[0] + m[1] * v[1] + m[2] * v[2],
            m[3] * v[0] + m[4] * v[1] + m[5] * v[2],
            m[6] * v[0] + m[7] * v[1] + m[8] * v[2],
        ]
    };
    let mm = |a: &[f64; 9], b: &[f64; 9]| {
        let mut o = [0.0; 9];
        for i in 0..3 {
            for j in 0..3 {
                o[3 * i + j] = (0..3).map(|k| a[3 * i + k] * b[3 * k + j]).sum();
            }
        }
        o
    };
    let w = mv(r, qvel_rot);
    let ws = cross(w, s);
    let iww = mv(iw, w);
    let wds = w[0] * s[0] + w[1] * s[1] + w[2] * s[2];
    let k = [
        s[0] * w[0] - wds,
        s[0] * w[1] - ws[2],
        s[0] * w[2] + ws[1],
        s[1] * w[0] + ws[2],
        s[1] * w[1] - wds,
        s[1] * w[2] - ws[0],
        s[2] * w[0] - ws[1],
        s[2] * w[1] + ws[0],
        s[2] * w[2] - wds,
    ];
    let lin = mm(&k, r);
    let mut c = [0.0; 9];
    for col in 0..3 {
        let sk0 = s[1] * k[6 + col] - s[2] * k[3 + col];
        let sk1 = s[2] * k[col] - s[0] * k[6 + col];
        let sk2 = s[0] * k[3 + col] - s[1] * k[col];
        let wi0 = w[1] * iw[6 + col] - w[2] * iw[3 + col];
        let wi1 = w[2] * iw[col] - w[0] * iw[6 + col];
        let wi2 = w[0] * iw[3 + col] - w[1] * iw[col];
        c[col] = -mass * sk0 + wi0 + [0.0, iww[2], -iww[1]][col];
        c[3 + col] = -mass * sk1 + wi1 + [-iww[2], 0.0, iww[0]][col];
        c[6 + col] = -mass * sk2 + wi2 + [iww[1], -iww[0], 0.0][col];
    }
    let rt = [r[0], r[3], r[6], r[1], r[4], r[7], r[2], r[5], r[8]];
    (lin, mm(&mm(&rt, &c), r))
}

/// Solve `a x = b` (6×6, Gaussian elimination with partial pivoting); false if singular.
fn solve6(mut a: [[f64; 6]; 6], x: &mut [f64; 6]) -> bool {
    for col in 0..6 {
        let p = (col..6)
            .max_by(|&i, &j| a[i][col].abs().total_cmp(&a[j][col].abs()))
            .unwrap();
        if a[p][col].abs() < 1e-15 {
            return false;
        }
        a.swap(col, p);
        x.swap(col, p);
        for r in col + 1..6 {
            let f = a[r][col] / a[col][col];
            for c in col..6 {
                a[r][c] -= f * a[col][c];
            }
            x[r] -= f * x[col];
        }
    }
    for r in (0..6).rev() {
        let s: f64 = (r + 1..6).map(|c| a[r][c] * x[c]).sum();
        x[r] = (x[r] - s) / a[r][r];
    }
    true
}

/// The constraint solver's contacts at the current positions, into `data.contacts`.
fn detect_contacts(model: &Model, data: &mut Data) {
    let sp = &model.spheres;
    for s in 0..sp.body.len() {
        let body = sp.body[s];
        data.sphere_xpos[s] = add(data.xpos[body], quat_rotate(data.xquat[body], sp.pos[s]));
        data.sphere_damping[s] = [0.0; 2];
    }
    let mut found = Vec::new();
    crate::collision::shape_contacts(model, data, &mut found);
    data.contacts.clear();
    data.contacts
        .extend(found.into_iter().map(|contact| ContactForce {
            contact,
            force: [0.0; 3],
            damping: [0.0; 2],
        }));
}

/// Contacts and joint limits as MuJoCo-style constraints (see `constraint`): fills
/// `qfrc_contact` (contacts and limits), `efc`, `qacc_smooth`, and each contact's force.
fn constraint_forces(
    model: &Model,
    data: &mut Data,
    opts: &crate::physics::constraint::ConstraintOptions,
) {
    data.qfrc_contact.fill(0.0);
    let nv = model.nv();
    // Acceleration without constraints, with the plain mass matrix (as MuJoCo).
    let mut a0: Vec<f64> = (0..nv)
        .map(|d| {
            data.qfrc_applied[d] + data.qfrc_passive[d] + data.qfrc_actuator[d] - data.qfrc_bias[d]
        })
        .collect();
    copy_tree(model, &mut data.qld, &data.qm);
    factor_mass_matrix(model, data);
    solve_mass_matrix(model, &data.qld, &mut a0);
    let mut rows = crate::physics::constraint::make_rows(model, data, opts);
    data.qfrc_contact = crate::physics::constraint::solve(
        model,
        data,
        &mut rows,
        &a0,
        Some(&data.qacc_warmstart),
        opts,
    );
    if opts.noslip_iterations > 0 {
        data.qfrc_contact = crate::physics::noslip::solve(
            model,
            data,
            &mut rows,
            &a0,
            opts.noslip_iterations,
            opts.noslip_tolerance,
        );
    }
    data.qacc_solver = if rows.qacc.len() == a0.len() && opts.noslip_iterations == 0 {
        std::mem::take(&mut rows.qacc)
    } else {
        // After noslip (as MuJoCo) or with no constraint: from the forces.
        let mut qacc = data.qfrc_contact.clone();
        solve_mass_matrix(model, &data.qld, &mut qacc);
        for (q, a) in qacc.iter_mut().zip(&a0) {
            *q += a;
        }
        qacc
    };
    data.qacc_smooth = a0;
    data.sphere_force.fill([0.0; 3]);
    for k in 0..data.contacts.len() {
        use crate::collision::Collider;
        let f = crate::physics::constraint::contact_force(&rows, k);
        let c = data.contacts[k].contact;
        data.contacts[k].force = f;
        if let Collider::Sphere(s) = c.pair[1] {
            data.sphere_force[s] = add(data.sphere_force[s], f);
        }
        if let Collider::Sphere(s) = c.pair[0] {
            data.sphere_force[s] = sub(data.sphere_force[s], f);
        }
    }
    data.efc = rows;
}

/// Correction passes for contacts between two moving bodies (see `couple_contacts`).
pub const COUPLING_PASSES: usize = 3;

/// Contact damping between two *moving* bodies damps their relative velocity, which couples
/// the two bodies' DOFs: `C = (Ja − Jb)ᵀ D (Ja − Jb)`. `implicit_mass_matrix` keeps only
/// `JaᵀDJa + JbᵀDJb` (the cross terms would break the tree-sparse factorization), which on its
/// own treats each side as if the other stood still, so unequal bodies don't get equal and
/// opposite impulses (two colliding balls of 1 and 3 kg gained 8% momentum).
///
/// Here the dropped cross terms go to the right-hand side and the system is solved again with
/// the same factors (block Jacobi): `(M + dt C_kept) x' = f + dt (JaᵀDJb + JbᵀDJa) x`. This
/// always converges to the exact coupled solution, because `M + dt Σ (Ja+Jb)ᵀD(Ja+Jb)` is
/// positive definite; each pass costs one sparse solve. Contacts with the world need none.
pub fn couple_contacts(model: &Model, data: &mut Data) {
    let moving = |b: usize| model.body_last_dof(b).is_some();
    let two_body = |c: &ContactForce| {
        let k = &c.contact;
        (c.damping[0] != 0.0 || c.damping[1] != 0.0) && moving(k.body[0]) && moving(k.body[1])
    };
    if !data.contacts.iter().any(two_body) {
        return;
    }
    let dt = model.timestep;
    for _ in 0..COUPLING_PASSES {
        let rhs = &mut data.qfrc_coupling;
        rhs.copy_from_slice(&data.qfrc_total);
        for cf in data.contacts.iter().filter(|c| two_body(c)) {
            let (c, n) = (cf.contact.pos, cf.contact.normal);
            let [ct, cn] = cf.damping;
            let (a, b) = (cf.contact.body[1], cf.contact.body[0]);
            // Acceleration of the contact point on each body, from the current solution.
            let point_acc = |body: usize| {
                let mut p = [0.0; 3];
                let mut d = model.body_last_dof(body);
                while let Some(dd) = d {
                    p = add(p, scale(point_jacobian(&data.cdof[dd], c), data.qacc[dd]));
                    d = model.dof_parent[dd];
                }
                p
            };
            let damp = |v: Vec3| {
                let vn = dot(v, n);
                scale(add(scale(sub(v, scale(n, vn)), ct), scale(n, cn * vn)), dt)
            };
            // Each side is pushed by the damping of the *other* side's motion.
            for (body, force) in [(a, damp(point_acc(b))), (b, damp(point_acc(a)))] {
                let mut d = model.body_last_dof(body);
                while let Some(dd) = d {
                    rhs[dd] += dot(point_jacobian(&data.cdof[dd], c), force);
                    d = model.dof_parent[dd];
                }
            }
        }
        data.qacc.copy_from_slice(&data.qfrc_coupling);
        solve_step_matrix(model, &data.qld, &mut data.qacc);
    }
}

/// Advance the simulation by one `model.timestep`, with `model.integrator`.
pub fn step(model: &Model, data: &mut Data) {
    forward(model, data);
    match model.integrator {
        Integrator::Euler | Integrator::ImplicitFast | Integrator::Implicit => {
            let (act_dot, qacc) = (data.act_dot.clone(), data.qacc.clone());
            advance(model, data, &act_dot, &qacc, None);
        }
        Integrator::RK4 => rk4(model, data),
        #[cfg(feature = "planned")]
        _ => crate::planned::not_yet("the discrete integrator"),
    }
}

/// Move the state one step on: activations, then velocity, then position with `qvel` (the
/// new velocity if `None`: semi-implicit, which keeps energy bounded). MuJoCo's `mj_advance`.
fn advance(model: &Model, data: &mut Data, act_dot: &[f64], qacc: &[f64], qvel: Option<&[f64]>) {
    let h = model.timestep;
    for i in 0..model.nu() {
        if let Some(adr) = model.actuators.act_adr(i) {
            data.act[adr] = crate::physics::actuator::next_activation(model, data, i, act_dot[adr]);
        }
    }
    for d in 0..model.nv() {
        data.qvel[d] += h * qacc[d];
    }
    let v = qvel.map_or_else(|| data.qvel.clone(), <[f64]>::to_vec);
    integrate_pos(model, &mut data.qpos, &v, h);
    data.time += h;
    // The next step's constraint solver starts from its own last answer (MuJoCo's
    // `qacc_warmstart`, its `qacc`: without the integrator's implicit correction).
    let warm = match model.solver {
        crate::physics::model::Solver::Constraint(_) => &data.qacc_solver,
        crate::physics::model::Solver::Penalty => &data.qacc,
    };
    data.qacc_warmstart.copy_from_slice(warm);
}

/// `qpos ← qpos ⊕ h·qvel` (quaternions turned by their angular velocity).
pub fn integrate_pos(model: &Model, q: &mut [f64], v: &[f64], dt: f64) {
    let j = &model.joints;
    for jnt in 0..model.njoints() {
        let (qa, da) = (j.qpos_adr[jnt], j.dof_adr[jnt]);
        match j.kind[jnt] {
            JointKind::Hinge | JointKind::Slide => q[qa] += dt * v[da],
            JointKind::Ball => {
                integrate_quat(&mut q[qa..qa + 4], [v[da], v[da + 1], v[da + 2]], dt)
            }
            JointKind::Free => {
                for k in 0..3 {
                    q[qa + k] += dt * v[da + k];
                }
                integrate_quat(
                    &mut q[qa + 3..qa + 7],
                    [v[da + 3], v[da + 4], v[da + 5]],
                    dt,
                );
            }
        }
    }
}

/// Classic Runge-Kutta 4 (MuJoCo's `mj_RungeKutta`, with its Munthe-Kaas correction for
/// orientations). `forward` has been called for the current state.
fn rk4(model: &Model, data: &mut Data) {
    const A: [[f64; 3]; 3] = [[0.5, 0.0, 0.0], [0.0, 0.5, 0.0], [0.0, 0.0, 1.0]];
    const B: [f64; 4] = [1.0 / 6.0, 1.0 / 3.0, 1.0 / 3.0, 1.0 / 6.0];
    let (nv, na, h, time) = (model.nv(), data.act.len(), model.timestep, data.time);
    let (q0, v0, a0) = (data.qpos.clone(), data.qvel.clone(), data.act.clone());
    let mut xv = vec![v0.clone()];
    let mut fv = vec![data.qacc.clone()];
    let mut fa = vec![data.act_dot.clone()];
    let combine = |w: &[f64], xs: &[Vec<f64>], n: usize| -> Vec<f64> {
        let mut out = vec![0.0; n];
        for (wj, x) in w.iter().zip(xs) {
            for (o, xi) in out.iter_mut().zip(x) {
                *o += wj * xi;
            }
        }
        out
    };
    for i in 1..4 {
        let w = &A[i - 1][..i];
        let (dv, dacc, dact) = (
            combine(w, &xv, nv),
            combine(w, &fv, nv),
            combine(w, &fa, na),
        );
        let mut q = q0.clone();
        integrate_pos(model, &mut q, &dv, h);
        data.qpos = q;
        data.qvel = (0..nv).map(|d| v0[d] + h * dacc[d]).collect();
        data.act = (0..na).map(|k| a0[k] + h * dact[k]).collect();
        data.time = time + A[i - 1].iter().sum::<f64>() * h;
        let mut v = data.qvel.clone();
        rk_correct_vel(model, &mut v, &dv, h);
        xv.push(v);
        forward_inner(model, data);
        fv.push(data.qacc.clone());
        fa.push(data.act_dot.clone());
    }
    let (dv, dacc, dact) = (
        combine(&B, &xv, nv),
        combine(&B, &fv, nv),
        combine(&B, &fa, na),
    );
    data.qpos = q0;
    data.qvel = v0;
    data.act = a0;
    data.time = time;
    advance(model, data, &dact, &dacc, Some(&dv));
    data.qacc = dacc;
}

/// RKMK: the rate of a stage's rotation vector `h·dv` is `dexp⁻¹` of its angular velocity
/// (MuJoCo's `rkCorrectVel`, `mju_derivExpmap`).
fn rk_correct_vel(model: &Model, vel: &mut [f64], dv: &[f64], h: f64) {
    use std::f64::consts::PI;
    let j = &model.joints;
    for jnt in 0..model.njoints() {
        let adr = match j.kind[jnt] {
            JointKind::Free => j.dof_adr[jnt] + 3,
            JointKind::Ball => j.dof_adr[jnt],
            _ => continue,
        };
        let mut r = [h * dv[adr], h * dv[adr + 1], h * dv[adr + 2]];
        let mut xx = dot(r, r);
        if xx > PI * PI {
            let x = xx.sqrt();
            let s = (x - 2.0 * PI * (x / (2.0 * PI) + 0.5).floor()) / x;
            r = scale(r, s);
            xx = dot(r, r);
        }
        let c = bortz_coef(xx);
        let v = [vel[adr], vel[adr + 1], vel[adr + 2]];
        let rxv = cross(r, v);
        let rxrxv = cross(r, rxv);
        for k in 0..3 {
            vel[adr + k] = v[k] + 0.5 * rxv[k] + c * rxrxv[k];
        }
    }
}

/// `(1 − (x/2) cot(x/2)) / x²` for `xx = x²` (MuJoCo's `bortzCoef`).
#[allow(clippy::excessive_precision)] // MuJoCo's constants, digit for digit
fn bortz_coef(xx: f64) -> f64 {
    const K: [f64; 9] = [
        0.083333333333333384,
        0.0013888888888859755,
        3.3068783094433201e-05,
        8.2671949071520734e-07,
        2.0876900642039142e-08,
        5.2828494303844588e-10,
        1.3455485951057888e-11,
        3.1615515500778219e-13,
        1.230313397310169e-14,
    ];
    if xx < 1.75 * 1.75 {
        let mut res = K[8];
        for i in (0..8).rev() {
            res = K[i] + xx * res;
        }
        return res;
    }
    let x = xx.sqrt();
    (1.0 - 0.5 * x / (0.5 * x).tan()) / xx
}

/// Rotate quaternion `q` by local angular velocity `w` for `dt` seconds.
fn integrate_quat(q: &mut [f64], w: Vec3, dt: f64) {
    let cur = [q[0], q[1], q[2], q[3]];
    let next = quat_normalize(quat_mul(cur, quat_from_rotvec(scale(w, dt))));
    q.copy_from_slice(&next);
}

/// Kinetic and potential energy `(kinetic, potential)`. Requires kinematics to be up to date
/// (true after `forward`, or after `step` for the state at the *start* of that step).
pub fn energy(model: &Model, data: &Data) -> (f64, f64) {
    let mut kinetic = 0.0;
    let mut potential = 0.0;
    for body in 1..model.nbody() {
        let v = &data.cvel[body];
        kinetic += 0.5 * sp_dot(v, &mat6_mul(&data.cinert[body], v));
        potential -= model.bodies.mass[body] * dot(model.gravity, data.xipos[body]);
    }
    (kinetic, potential)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::physics::model::BodyDesc;

    /// Point-mass pendulum: hinge about y at the origin, mass `m` at distance `l` below.
    fn pendulum(m: f64, l: f64) -> Model {
        let mut model = Model::new(0.0005);
        let bob = model.add_body(
            "bob",
            WORLD,
            BodyDesc {
                mass: m,
                ipos: [0.0, 0.0, -l],
                ..Default::default()
            },
        );
        model.add_joint(bob, JointKind::Hinge, [0.0, 1.0, 0.0]);
        model
    }

    #[test]
    fn pendulum_matches_textbook() {
        // θ'' = -(g / l) sin θ, and M = m l².
        let (m, l, theta) = (2.0, 0.5, 0.3);
        let model = pendulum(m, l);
        let mut data = Data::new(&model);
        data.qpos[0] = theta;
        forward(&model, &mut data);
        assert!((data.qm[0] - m * l * l).abs() < 1e-12);
        assert!((data.qacc[0] + 9.81 / l * theta.sin()).abs() < 1e-9);
    }

    #[test]
    fn sparse_solve_matches_equation_of_motion() {
        // Quadruped in a random-ish state: check M · qacc = applied - bias, entry by entry.
        // No damping, servos or ground here: those change the matrix to M + dt·C (tested separately).
        let mut model = crate::models::quadruped(0.001);
        model.ground = None;
        model.dof_damping.fill(0.0);
        model.actuators = Default::default();
        let mut data = Data::new(&model);
        let nv = model.nv();
        for i in 0..nv {
            data.qvel[i] = (i as f64 * 0.7).sin();
            data.qfrc_applied[i] = (i as f64 * 1.3).cos();
        }
        for (i, q) in data.qpos[7..].iter_mut().enumerate() {
            *q = 0.3 * (i as f64).sin();
        }
        data.qpos[3..7].copy_from_slice(&quat_normalize([0.9, 0.1, -0.2, 0.3]));
        forward(&model, &mut data);
        for i in 0..nv {
            let lhs: f64 = (0..nv).map(|j| data.qm[i * nv + j] * data.qacc[j]).sum();
            let rhs = data.qfrc_applied[i] + data.qfrc_passive[i] + data.qfrc_contact[i]
                - data.qfrc_bias[i];
            assert!((lhs - rhs).abs() < 1e-9, "row {i}: {lhs} != {rhs}");
        }
    }

    /// A solid 1 kg ball of radius 0.1 on a free joint, above a ground plane.
    fn ball(friction: f64) -> Model {
        let mut model = Model::new(1e-4);
        let (m, r) = (1.0, 0.1);
        let i = 0.4 * m * r * r; // solid sphere: 2/5 m r²
        let ball = model.add_body(
            "ball",
            WORLD,
            BodyDesc {
                mass: m,
                inertia: [i; 3],
                ..Default::default()
            },
        );
        model.add_joint(ball, JointKind::Free, [0.0, 0.0, 1.0]);
        model.add_sphere(ball, [0.0; 3], r);
        model.ground = Some(crate::GroundContact {
            friction,
            ..Default::default()
        });
        model
    }

    #[test]
    fn dropped_ball_comes_to_rest_on_the_ground() {
        let model = ball(1.0);
        let mut data = Data::new(&model);
        data.qpos[2] = 0.5;
        for _ in 0..30_000 {
            step(&model, &mut data);
        }
        // Resting where the spring holds the weight: depth = m g / k.
        let k = model.ground.unwrap().stiffness;
        let expected = 0.1 - 9.81 / k;
        assert!(
            (data.qpos[2] - expected).abs() < 1e-5,
            "z = {}, expected {expected}",
            data.qpos[2]
        );
        assert!(
            data.qvel.iter().all(|v| v.abs() < 1e-3),
            "still moving: {:?}",
            data.qvel
        );
    }

    #[test]
    fn sliding_ball_starts_rolling_at_five_sevenths_speed() {
        // Friction turns sliding into rolling; momentum about the contact point is conserved,
        // so a solid sphere ends up rolling at 5/7 of its starting speed.
        let model = ball(0.5);
        let mut data = Data::new(&model);
        data.qpos[2] = 0.1 - 9.81 / model.ground.unwrap().stiffness;
        data.qvel[0] = 2.0;
        for _ in 0..20_000 {
            step(&model, &mut data);
        }
        let expected = 2.0 * 5.0 / 7.0;
        assert!(
            (data.qvel[0] - expected).abs() < 0.02,
            "vx = {}, expected {expected}",
            data.qvel[0]
        );
        // Rolling without slipping: v = ω r (ω about +y for motion along +x, in local frame).
        let spin = data.qvel[3..6].iter().map(|w| w * w).sum::<f64>().sqrt();
        assert!(
            (spin * 0.1 - data.qvel[0]).abs() < 0.02,
            "not rolling: ω r = {}",
            spin * 0.1
        );
    }

    /// A free 1 kg box of half size 0.1 with corner points (it can rest on things) and a
    /// box geom (other spheres can hit it).
    fn add_free_box(model: &mut Model, name: &str, pos: Vec3) -> usize {
        let i = 1.0 / 12.0 * 1.0 * (0.2f64.powi(2) * 2.0);
        let b = model.add_body(
            name,
            WORLD,
            BodyDesc {
                mass: 1.0,
                inertia: [i; 3],
                ..Default::default()
            },
        );
        model.add_joint(b, JointKind::Free, [0.0, 0.0, 1.0]);
        let jnt = model.njoints() - 1;
        let qa = model.joints.qpos_adr[jnt];
        model.qpos0[qa..qa + 3].copy_from_slice(&pos);
        model.add_box_points(b, [0.0; 3], [1.0, 0.0, 0.0, 0.0], [0.1; 3], 0.005);
        model.add_geom_box(b, [0.0; 3], [1.0, 0.0, 0.0, 0.0], [0.1; 3]);
        b
    }

    #[test]
    fn ball_rests_on_a_static_platform() {
        let mut model = ball(1.0);
        model.add_geom_box(
            WORLD,
            [0.0, 0.0, 0.25],
            [1.0, 0.0, 0.0, 0.0],
            [0.5, 0.5, 0.25],
        );
        let mut data = Data::new(&model);
        data.qpos[2] = 0.7;
        for _ in 0..30_000 {
            step(&model, &mut data);
        }
        // On top of the 0.5 m platform, sunk in by its weight / stiffness.
        let expected = 0.5 + 0.1 - 9.81 / model.contact_params().stiffness;
        assert!(
            (data.qpos[2] - expected).abs() < 1e-4,
            "z = {}",
            data.qpos[2]
        );
    }

    /// A box on a ramp tilted by `deg`: (start x, x after 1 s).
    fn box_on_ramp(deg: f64, friction: f64) -> (f64, f64) {
        let mut model = Model::new(2e-4);
        model.ground = None;
        let p = crate::GroundContact {
            friction,
            ..Default::default()
        };
        model.ground = Some(crate::GroundContact { height: -10.0, ..p });
        let tilt = deg.to_radians();
        // Ramp: a long thin box rotated about y; its top surface goes down along +x.
        model.add_geom_box(
            WORLD,
            [0.0; 3],
            quat_from_axis_angle([0.0, 1.0, 0.0], tilt),
            [3.0, 1.0, 0.1],
        );
        add_free_box(&mut model, "crate", [0.0; 3]);
        let mut data = Data::new(&model);
        // Place the box resting on the ramp surface, tilted with it.
        let n = quat_rotate(quat_from_axis_angle([0.0, 1.0, 0.0], tilt), [0.0, 0.0, 1.0]);
        data.qpos[0..3].copy_from_slice(&scale(n, 0.2));
        data.qpos[3..7].copy_from_slice(&quat_from_axis_angle([0.0, 1.0, 0.0], tilt));
        for _ in 0..2500 {
            step(&model, &mut data); // settle for 0.5 s
        }
        let x0 = data.qpos[0];
        for _ in 0..5000 {
            step(&model, &mut data);
        }
        (x0, data.qpos[0])
    }

    #[test]
    fn box_sticks_on_a_gentle_ramp_and_slides_on_a_steep_one() {
        // μ = 0.5: holds if tan(tilt) < 0.5 (26.6°).
        let (x0, x1) = box_on_ramp(15.0, 0.5);
        assert!((x1 - x0).abs() < 0.01, "should stick, moved {}", x1 - x0);
        // At 35°: a = g (sin θ − μ cos θ) = 1.61 m/s² down the slope. It already slides
        // during the 0.5 s settle (v = 0.5 a), so in the next second: 0.5 a + a / 2 = a.
        let (x0, x1) = box_on_ramp(35.0, 0.5);
        let slide = (x1 - x0) / 35f64.to_radians().cos();
        let t = 35f64.to_radians();
        let a = 9.81 * (t.sin() - 0.5 * t.cos());
        assert!(
            (slide - a).abs() < 0.05,
            "slid {slide} m along the ramp, expected {a}"
        );
    }

    #[test]
    fn a_thrown_ball_pushes_a_box() {
        let mut model = ball(0.5);
        let crate_body = add_free_box(&mut model, "crate", [0.5, 0.0, 0.1]);
        let mut data = Data::new(&model);
        let nq_ball = 7;
        data.qpos[2] = 0.1;
        data.qvel[0] = 3.0; // ball rolls/slides towards the box at 3 m/s
        for _ in 0..5000 {
            step(&model, &mut data); // 0.5 s
        }
        let crate_x = data.qpos[nq_ball];
        assert!(crate_x > 0.55, "box should be pushed: x = {crate_x}");
        assert!(
            data.qvel[0] < 2.0,
            "ball should slow down: {}",
            data.qvel[0]
        );
        assert_eq!(model.bodies.name[crate_body], "crate");
        assert!(data.qpos.iter().all(|x| x.is_finite()));
    }

    #[test]
    fn ball_rolls_down_a_hill() {
        // Heightfield sloping down along +x: h = 0.5 − 0.2 x, over 0..2.5 m.
        let mut model = ball(1.0);
        let (nx, ny, cell) = (11, 5, 0.25);
        let heights = (0..ny)
            .flat_map(|_| (0..nx).map(|i| 0.5 - 0.2 * 0.25 * i as f64))
            .collect();
        model.add_heightfield([0.0, -0.5, 0.0], cell, nx, ny, heights);
        let mut data = Data::new(&model);
        data.qpos[0] = 0.5;
        data.qpos[2] = 0.5 - 0.1 + 0.1 * (1.0 + 0.04f64).sqrt() + 0.01;
        for _ in 0..5000 {
            step(&model, &mut data); // 0.5 s
        }
        // Rolling down a slope of angle θ: a = (5/7) g sin θ; v = a t ≈ 0.69 m/s.
        let a = 5.0 / 7.0 * 9.81 * (0.2f64.atan()).sin();
        assert!(
            (data.qvel[0] - a * 0.5).abs() < 0.1,
            "vx = {}, expected ≈ {}",
            data.qvel[0],
            a * 0.5
        );
    }

    #[test]
    fn joint_limits_stop_a_pendulum() {
        // A hanging pendulum, released at 0.8 rad but limited to [0.3, 1.0]: gravity pulls it
        // towards 0, the limit stops it at 0.3 (minus a small sag of the soft stop).
        let mut model = crate::models::pendulum_chain(1, 1e-3);
        model.set_joint_range(0, 0.3, 1.0);
        let mut data = Data::new(&model);
        data.qpos[0] = 0.8;
        let mut lowest = f64::MAX;
        for _ in 0..3000 {
            step(&model, &mut data);
            lowest = lowest.min(data.qpos[0]);
        }
        assert!(
            (data.qpos[0] - 0.3).abs() < 0.01,
            "rests at {}",
            data.qpos[0]
        );
        assert!(lowest > 0.25, "overshoot to {lowest}");
        assert!(data.qvel[0].abs() < 1e-3);
    }

    #[test]
    fn frictionless_ball_keeps_sliding() {
        let model = ball(0.0);
        let mut data = Data::new(&model);
        data.qpos[2] = 0.1 - 9.81 / model.ground.unwrap().stiffness;
        data.qvel[0] = 2.0;
        for _ in 0..20_000 {
            step(&model, &mut data);
        }
        assert!((data.qvel[0] - 2.0).abs() < 1e-6);
    }

    #[test]
    fn quadruped_stands_on_its_servos() {
        // Drop the quadruped; its servos start out holding the standing pose (ctrl = qpos0).
        let model = crate::models::quadruped(2e-4);
        let mut data = Data::new(&model);
        assert_eq!(data.ctrl, crate::models::QUADRUPED_STAND);
        for _ in 0..10_000 {
            step(&model, &mut data);
        }
        // After 2 s: resting on its feet, level, not moving.
        let height = data.qpos[2];
        let tilt = data.qpos[4].hypot(data.qpos[5]); // quaternion x, y parts
        assert!((0.28..0.36).contains(&height), "torso height {height}");
        assert!(tilt < 0.05, "torso tilted: {tilt}");
        assert!(
            data.qvel.iter().all(|v| v.abs() < 0.05),
            "still moving: {:?}",
            data.qvel
        );
        assert!(
            data.sphere_force.iter().all(|f| f[2] > 10.0),
            "a foot is not carrying weight"
        );
        // Standing still, the feet carry exactly the robot's weight.
        let weight: f64 = model.bodies.mass.iter().sum::<f64>() * 9.81;
        let support: f64 = data.sphere_force.iter().map(|f| f[2]).sum();
        assert!(
            (support - weight).abs() < 0.01 * weight,
            "feet carry {support} N, weight {weight} N"
        );
    }

    #[test]
    fn free_body_falls_with_gravity() {
        let mut model = Model::new(0.001);
        let ball = model.add_body(
            "ball",
            WORLD,
            BodyDesc {
                mass: 1.0,
                inertia: [0.1; 3],
                ..Default::default()
            },
        );
        model.add_joint(ball, JointKind::Free, [0.0, 0.0, 1.0]);
        let mut data = Data::new(&model);
        data.qvel[3..6].copy_from_slice(&[1.0, 2.0, 3.0]); // spinning shouldn't change the fall
        forward(&model, &mut data);
        assert!((data.qacc[0]).abs() < 1e-9);
        assert!((data.qacc[1]).abs() < 1e-9);
        assert!((data.qacc[2] + 9.81).abs() < 1e-9);
    }

    #[test]
    fn torque_free_spin_keeps_angular_momentum_constant() {
        // Asymmetric body spinning freely (no gravity): kinetic energy must stay constant.
        let mut model = Model::new(0.0001);
        model.gravity = [0.0; 3];
        let body = model.add_body(
            "box",
            WORLD,
            BodyDesc {
                mass: 1.0,
                inertia: [1.0, 2.0, 3.0],
                ..Default::default()
            },
        );
        model.add_joint(body, JointKind::Free, [0.0, 0.0, 1.0]);
        let mut data = Data::new(&model);
        data.qvel[3..6].copy_from_slice(&[0.1, 2.0, 0.1]);
        forward(&model, &mut data);
        let (e0, _) = energy(&model, &data);
        for _ in 0..10_000 {
            step(&model, &mut data);
        }
        forward(&model, &mut data);
        let (e1, _) = energy(&model, &data);
        assert!(
            ((e1 - e0) / e0).abs() < 1e-2,
            "energy drifted: {e0} -> {e1}"
        );
    }

    #[test]
    fn double_pendulum_conserves_energy() {
        let mut model = Model::new(0.0001);
        let a = model.add_body(
            "a",
            WORLD,
            BodyDesc {
                mass: 1.0,
                ipos: [0.0, 0.0, -0.5],
                inertia: [0.02; 3],
                ..Default::default()
            },
        );
        model.add_joint(a, JointKind::Hinge, [0.0, 1.0, 0.0]);
        let b = model.add_body(
            "b",
            a,
            BodyDesc {
                pos: [0.0, 0.0, -1.0],
                mass: 1.0,
                ipos: [0.0, 0.0, -0.5],
                inertia: [0.02; 3],
                ..Default::default()
            },
        );
        model.add_joint(b, JointKind::Hinge, [0.0, 1.0, 0.0]);

        let mut data = Data::new(&model);
        data.qpos.copy_from_slice(&[1.5, -0.5]);
        forward(&model, &mut data);
        let (k0, p0) = energy(&model, &data);
        for _ in 0..20_000 {
            step(&model, &mut data);
        }
        forward(&model, &mut data);
        let (k1, p1) = energy(&model, &data);
        assert!(
            ((k1 + p1) - (k0 + p0)).abs() < 1e-2,
            "energy drifted: {} -> {}",
            k0 + p0,
            k1 + p1
        );
    }

    #[test]
    fn inverse_undoes_forward_with_penalty_contacts() {
        // The quadruped standing on its feet (penalty contacts), servos holding it.
        let mut model = crate::models::quadruped(1e-3);
        model.dof_damping.fill(0.0);
        let mut data = Data::new(&model);
        for _ in 0..800 {
            step(&model, &mut data);
        }
        data.qfrc_applied[3] = 5.0;
        forward(&model, &mut data);
        assert!(data.contacts.iter().any(|c| c.force[2] > 1.0), "standing");
        // The continuous acceleration (forward's takes contact damping implicitly).
        let mut qacc = data.qfrc_total.clone();
        copy_tree(&model, &mut data.qld, &data.qm);
        factor_mass_matrix(&model, &mut data);
        solve_mass_matrix(&model, &data.qld, &mut qacc);
        data.qacc = qacc;
        inverse(&model, &mut data);
        for d in 0..model.nv() {
            let want = data.qfrc_applied[d] + data.qfrc_actuator[d];
            assert!((data.qfrc_inverse[d] - want).abs() < 1e-9, "dof {d}");
        }
    }
}
