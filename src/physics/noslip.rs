//! MuJoCo's noslip post-pass (`<option noslip_iterations>`).
//!
//! The main solver makes constraints *soft*: a contact resisting sliding gives way a little,
//! in proportion to the force, so objects held by friction creep (a box on a slope, a
//! grasped object slowly slipping out). After the main solve, noslip runs a few Gauss-Seidel
//! sweeps over the *friction* forces alone (dry joint and tendon friction, contact friction)
//! with the softness removed, the normal forces held fixed. Friction then stops sliding as
//! far as the friction cone allows.
//!
//! Each sweep minimizes, one contact at a time, `½ fᵀ A f + fᵀ b` with `A = J M⁻¹ Jᵀ` (no
//! regularizer) over that contact's friction forces, inside its cone:
//!
//! - dry friction: a clamped scalar step;
//! - a pyramid edge pair: their sum (the normal force) is held, their difference moves;
//! - an elliptic cone: a small quadratically constrained problem (the friction ellipse
//!   scaled by the fixed normal force).
//!
//! As in MuJoCo, constraint *islands* (trees linked by constraints) iterate independently,
//! each stopping once a sweep improves its cost by less than `noslip_tolerance`, relative to
//! its mass matrix's trace.
//!
//! ```
//! use gaitkeeper::io::mjcf::{MjcfOptions, load_mjcf};
//! let xml = r#"<mujoco><option noslip_iterations="10"/><worldbody>
//!   <body euler="20 0 0"><geom type="plane" size="1 1 1"/></body>
//!   <body pos="0 0 0.1"><freejoint/><geom type="box" size="0.1 0.1 0.1"/></body>
//! </worldbody></mujoco>"#;
//! let model = load_mjcf(xml, None, &MjcfOptions::default()).unwrap().model;
//! let gaitkeeper::Solver::Constraint(opts) = model.solver else { panic!() };
//! assert_eq!(opts.noslip_iterations, 10);
//! ```

use crate::physics::constraint::{RowKind, Rows};
use crate::physics::data::Data;
use crate::physics::model::Model;

const MINVAL: f64 = 1e-15;

/// One block noslip updates: dry friction (one row), a pair of opposing pyramid edges, or
/// an elliptic cone's friction rows (`start` is its normal row).
#[derive(Clone, Copy)]
enum Block {
    Scalar(usize),
    Pair(usize),
    Ellipse { start: usize, dim: usize },
}

/// Run noslip on `rows` (after the main solve, with `data.qld` holding the factored plain
/// mass matrix and `a0` the unconstrained acceleration). Updates `rows.force` and returns
/// the new `Jᵀ f`.
pub fn solve(
    model: &Model,
    data: &Data,
    rows: &mut Rows,
    a0: &[f64],
    iterations: usize,
    tolerance: f64,
) -> Vec<f64> {
    let nv = model.nv();
    let n = rows.len();
    let jt_force = |rows: &Rows| {
        let mut q = vec![0.0; nv];
        for i in 0..n {
            let (c, v) = rows.jac_row(i);
            for (&c, &v) in c.iter().zip(v) {
                q[c] += v * rows.force[i];
            }
        }
        q
    };
    if n == 0 || iterations == 0 {
        return jt_force(rows);
    }

    // Islands: union the trees (root DOFs) every row touches.
    let mut dof_root = vec![0; nv];
    for d in 0..nv {
        dof_root[d] = model.dof_parent[d].map_or(d, |p| dof_root[p]);
    }
    let root = |d: usize| dof_root[d];
    let mut uf: Vec<usize> = (0..nv).collect();
    fn find(uf: &mut [usize], mut x: usize) -> usize {
        while uf[x] != x {
            uf[x] = uf[uf[x]];
            x = uf[x];
        }
        x
    }
    for i in 0..n {
        let (c, _) = rows.jac_row(i);
        if let Some(&c0) = c.first() {
            let a = find(&mut uf, root(c0));
            for &cc in &c[1..] {
                let b = find(&mut uf, root(cc));
                uf[b] = a;
            }
        }
    }
    let row_island: Vec<Option<usize>> = (0..n)
        .map(|i| rows.jac_row(i).0.first().map(|&c| find(&mut uf, root(c))))
        .collect();

    // The blocks noslip touches, in row order, and which rows need `M⁻¹ Jᵀ`.
    let mut blocks = Vec::new();
    let mut i = 0;
    while i < n {
        match rows.kind[i] {
            RowKind::Friction | RowKind::TendonFriction => {
                blocks.push(Block::Scalar(i));
                i += 1;
            }
            RowKind::Pyramidal => {
                let dim = rows.contacts[rows.id[i]].dim;
                for k in 0..dim - 1 {
                    blocks.push(Block::Pair(i + 2 * k));
                }
                i += 2 * (dim - 1);
            }
            RowKind::Elliptic => {
                let dim = rows.contacts[rows.id[i]].dim;
                blocks.push(Block::Ellipse { start: i, dim });
                i += dim;
            }
            _ => i += 1,
        }
    }
    if blocks.is_empty() {
        return jt_force(rows);
    }
    // Half of M⁻¹: with M = (I+L)ᵀ D (I+L) (`factor_mass_matrix`), M⁻¹ = Bᵀ D⁻¹ B for
    // B = (I+L)⁻ᵀ. So with Z_r = D^-½ B J_rᵀ, A[r][s] = Z_r · Z_s, and for the
    // acceleration a0 + M⁻¹ Jᵀ f the residual of row r is J_r a0 − aref_r + Z_r · u,
    // u = Σ Z_s f_s. B only carries a DOF's value up to its ancestors, so Z_r lives on
    // the row's DOFs and their ancestors: a chain, not a tree.
    let qld = &data.qld;
    let mut z_of: Vec<(usize, usize)> = vec![(0, 0); n];
    let (mut z_dof, mut z_val): (Vec<usize>, Vec<f64>) = (Vec::new(), Vec::new());
    let mut x = vec![0.0; nv];
    let mut mark = vec![false; nv];
    let mut c0 = vec![0.0; n];
    let mut add_z = |r: usize, z_of: &mut Vec<(usize, usize)>| {
        let (cols, vals) = rows.jac_row(r);
        c0[r] = rows.jac_dot(r, a0) - rows.aref[r];
        let start = z_dof.len();
        for &c in cols {
            let mut d = Some(c);
            while let Some(dd) = d {
                if mark[dd] {
                    break;
                }
                mark[dd] = true;
                z_dof.push(dd);
                d = model.dof_parent[dd];
            }
        }
        let dofs = &mut z_dof[start..];
        dofs.sort_unstable();
        for (&c, &v) in cols.iter().zip(vals) {
            x[c] = v;
        }
        for &i in dofs.iter().rev() {
            if x[i] != 0.0 {
                let mut j = model.dof_parent[i];
                while let Some(jj) = j {
                    x[jj] -= qld[i * nv + jj] * x[i];
                    j = model.dof_parent[jj];
                }
            }
        }
        for &d in dofs.iter() {
            z_val.push(x[d] / qld[d * nv + d].sqrt());
            x[d] = 0.0;
            mark[d] = false;
        }
        z_of[r] = (start, z_dof.len());
    };
    for b in &blocks {
        match *b {
            Block::Scalar(r) => add_z(r, &mut z_of),
            Block::Pair(r) => {
                add_z(r, &mut z_of);
                add_z(r + 1, &mut z_of);
            }
            Block::Ellipse { start, dim } => {
                for r in start + 1..start + dim {
                    add_z(r, &mut z_of);
                }
            }
        }
    }
    let zrow = |r: usize| {
        let (a, b) = z_of[r];
        (&z_dof[a..b], &z_val[a..b])
    };
    // Sparse dot of Z_r with a dense vector, and of two Z rows (sorted DOFs).
    let z_dot = |r: usize, u: &[f64]| {
        let (d, v) = zrow(r);
        d.iter().zip(v).map(|(&k, x)| x * u[k]).sum::<f64>()
    };
    let a_entry = |r: usize, s: usize| {
        let ((da, va), (db, vb)) = (zrow(r), zrow(s));
        let (mut i, mut j, mut sum) = (0, 0, 0.0);
        while i < da.len() && j < db.len() {
            match da[i].cmp(&db[j]) {
                std::cmp::Ordering::Less => i += 1,
                std::cmp::Ordering::Greater => j += 1,
                std::cmp::Ordering::Equal => {
                    sum += va[i] * vb[j];
                    i += 1;
                    j += 1;
                }
            }
        }
        sum
    };
    // u = D^-½ B Jᵀ f
    let mut u = jt_force(rows);
    for i in (0..nv).rev() {
        if u[i] != 0.0 {
            let mut j = model.dof_parent[i];
            while let Some(jj) = j {
                u[jj] -= qld[i * nv + jj] * u[i];
                j = model.dof_parent[jj];
            }
        }
    }
    for (i, ui) in u.iter_mut().enumerate() {
        *ui /= qld[i * nv + i].sqrt();
    }
    // The forces leave `rows` during the sweeps (which read its other fields).
    let mut force = std::mem::take(&mut rows.force);

    // Each block's rows, and its part of A (constant through the sweeps): the diagonal
    // clamped to at least 1e-10, or for dry friction the inverse diagonal.
    let span = |b: &Block| match *b {
        Block::Scalar(r) => (r, 1),
        Block::Pair(r) => (r, 2),
        Block::Ellipse { start, dim } => (start + 1, dim - 1),
    };
    let ac_of: Vec<[f64; 25]> = blocks
        .iter()
        .map(|b| {
            let (r0, m) = span(b);
            let mut ac = [0.0; 25];
            for j in 0..m {
                for k in 0..m {
                    ac[j * m + k] = a_entry(r0 + j, r0 + k);
                }
            }
            if let Block::Scalar(_) = b {
                ac[0] = 1.0 / ac[0].max(MINVAL);
            } else {
                for j in 0..m {
                    ac[j * m + j] = ac[j * m + j].max(1e-10);
                }
            }
            ac
        })
        .collect();

    // Group blocks and rows by island (keeping row order), with the inverse trace of each
    // island's mass matrix.
    let mut island_of_root = vec![usize::MAX; nv];
    let mut isl_trace: Vec<f64> = Vec::new();
    let mut isl_rows: Vec<Vec<usize>> = Vec::new();
    let mut isl_blocks: Vec<Vec<usize>> = Vec::new();
    for (r, isl) in row_island.iter().enumerate() {
        let Some(isl) = *isl else { continue };
        if island_of_root[isl] == usize::MAX {
            island_of_root[isl] = isl_rows.len();
            isl_rows.push(Vec::new());
            isl_blocks.push(Vec::new());
            isl_trace.push(0.0);
        }
        isl_rows[island_of_root[isl]].push(r);
    }
    for d in 0..nv {
        let k = island_of_root[find(&mut uf, root(d))];
        if k != usize::MAX {
            isl_trace[k] += data.qm[d * nv + d];
        }
    }
    for (bi, b) in blocks.iter().enumerate() {
        let r = span(b).0;
        isl_blocks[island_of_root[row_island[r].unwrap()]].push(bi);
    }

    for (k, my_blocks) in isl_blocks.iter().enumerate() {
        if my_blocks.is_empty() {
            continue;
        }
        let scale = 1.0 / isl_trace[k].max(MINVAL);
        for iter in 0..iterations {
            let mut improvement = 0.0;
            if iter == 0 {
                for &r in &isl_rows[k] {
                    improvement += 0.5 * force[r] * force[r] * rows.r[r];
                }
            }
            for &bi in my_blocks {
                let b = blocks[bi];
                let ac = &ac_of[bi];
                // The block's rows, residuals and friction force before the update.
                let (r0, m) = span(&b);
                let mut res = [0.0; 5];
                let mut old = [0.0; 5];
                for j in 0..m {
                    res[j] = c0[r0 + j] + z_dot(r0 + j, &u);
                    old[j] = force[r0 + j];
                }
                match b {
                    Block::Scalar(r) => {
                        let inv = ac[0];
                        let fl = rows.floss[r];
                        let f = (force[r] - res[0] * inv).clamp(-fl, fl);
                        force[r] = f;
                        let d = f - old[0];
                        improvement -= 0.5 * d * d / inv + d * res[0];
                    }
                    Block::Pair(j) => {
                        let bc = [
                            res[0] - (ac[0] * old[0] + ac[1] * old[1]),
                            res[1] - (ac[2] * old[0] + ac[3] * old[1]),
                        ];
                        let mid = 0.5 * (old[0] + old[1]);
                        let k1 = ac[0] + ac[3] - ac[1] - ac[2];
                        let k0 = mid * (ac[0] - ac[3]) + bc[0] - bc[1];
                        let f = &mut force[j..j + 2];
                        if k1 < MINVAL {
                            f[0] = mid;
                            f[1] = mid;
                        } else {
                            let yy = -k0 / k1;
                            if yy < -mid {
                                f[0] = 0.0;
                                f[1] = 2.0 * mid;
                            } else if yy > mid {
                                f[0] = 2.0 * mid;
                                f[1] = 0.0;
                            } else {
                                f[0] = mid + yy;
                                f[1] = mid - yy;
                            }
                        }
                        improvement -= cost_change(ac, f, &old, &res);
                    }
                    Block::Ellipse { start, dim } => {
                        let mut bc = [0.0; 5];
                        for j in 0..m {
                            bc[j] = res[j] - (0..m).map(|q| ac[j * m + q] * old[q]).sum::<f64>();
                        }
                        let normal = force[start];
                        let mu = rows.contacts[rows.id[start]].friction;
                        let f = &mut force[r0..r0 + m];
                        if normal < MINVAL {
                            f.fill(0.0);
                        } else {
                            let mut v = [0.0; 5];
                            let active = match dim {
                                3 => qcqp2(&mut v, ac, &bc, &mu, normal),
                                _ => qcqp(&mut v[..m], ac, &bc, &mu, normal),
                            };
                            if active {
                                project_ellipsoid(&mut v[..m], normal, &mu);
                            }
                            f.copy_from_slice(&v[..m]);
                        }
                        improvement -= cost_change(ac, f, &old, &res);
                    }
                }
                // Carry the force change into the acceleration.
                for j in 0..m {
                    let d = force[r0 + j] - old[j];
                    if d != 0.0 {
                        let (zd, zv) = zrow(r0 + j);
                        for (&q, v) in zd.iter().zip(zv) {
                            u[q] += d * v;
                        }
                    }
                }
            }
            if improvement * scale < tolerance {
                break;
            }
        }
    }
    rows.force = force;
    jt_force(rows)
}

/// `½ δᵀ A δ + δ · res` for `δ = f − old`; a rise (beyond 1e-10) is undone and counts 0.
fn cost_change(a: &[f64], f: &mut [f64], old: &[f64], res: &[f64]) -> f64 {
    let m = f.len();
    let mut d = [0.0; 5];
    for j in 0..m {
        d[j] = f[j] - old[j];
    }
    let mut vmv = 0.0;
    for j in 0..m {
        vmv += d[j] * (0..m).map(|k| a[j * m + k] * d[k]).sum::<f64>();
    }
    let change = 0.5 * vmv + (0..m).map(|j| d[j] * res[j]).sum::<f64>();
    if change > 1e-10 {
        f.copy_from_slice(&old[..m]);
        0.0
    } else {
        change
    }
}

/// Scale `v` onto the ellipse `Σ (v_j / μ_j)² = r²`.
fn project_ellipsoid(v: &mut [f64], r: f64, mu: &[f64; 5]) {
    let s: f64 = v.iter().zip(mu).map(|(x, m)| x * x / (m * m)).sum();
    let scl = (r * r / s.max(MINVAL)).sqrt();
    for x in v {
        *x *= scl;
    }
}

/// `min ½ xᵀAx + xᵀb` subject to `Σ (x_j/d_j)² ≤ r²`, in two dimensions (MuJoCo's
/// `mju_QCQP2`): Newton on the multiplier `λ` of `(A + λ) x = −b`. True if the
/// constraint is active.
fn qcqp2(res: &mut [f64], a: &[f64], b: &[f64], d: &[f64; 5], r: f64) -> bool {
    let (b1, b2) = (b[0] * d[0], b[1] * d[1]);
    let a11 = a[0] * d[0] * d[0];
    let a22 = a[3] * d[1] * d[1];
    let a12 = a[1] * d[0] * d[1];
    let (mut la, mut v1, mut v2) = (0.0, 0.0, 0.0);
    for _ in 0..20 {
        let det = (a11 + la) * (a22 + la) - a12 * a12;
        if det < 1e-10 {
            res[0] = 0.0;
            res[1] = 0.0;
            return false;
        }
        let di = 1.0 / det;
        let (p11, p22, p12) = ((a22 + la) * di, (a11 + la) * di, -a12 * di);
        v1 = -p11 * b1 - p12 * b2;
        v2 = -p12 * b1 - p22 * b2;
        let val = v1 * v1 + v2 * v2 - r * r;
        if val < 1e-10 {
            break;
        }
        let deriv = -2.0 * (p11 * v1 * v1 + 2.0 * p12 * v1 * v2 + p22 * v2 * v2);
        let delta = -val / deriv;
        if delta < 1e-10 {
            break;
        }
        la += delta;
    }
    res[0] = v1 * d[0];
    res[1] = v2 * d[1];
    la != 0.0
}

/// As `qcqp2`, in `res.len()` (up to 5) dimensions, with a Cholesky solve (MuJoCo's
/// `mju_QCQP`).
fn qcqp(res: &mut [f64], a: &[f64], b: &[f64], d: &[f64; 5], r: f64) -> bool {
    let n = res.len();
    let bs: Vec<f64> = (0..n).map(|i| b[i] * d[i]).collect();
    let mut asc = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..n {
            asc[i * n + j] = a[i * n + j] * d[i] * d[j];
        }
    }
    let mut la = 0.0;
    let mut l = vec![0.0; n * n];
    for _ in 0..20 {
        l.copy_from_slice(&asc);
        for i in 0..n {
            l[i * n + i] += la;
        }
        if !cholesky(&mut l, n, 1e-10) {
            res.fill(0.0);
            return false;
        }
        res.copy_from_slice(&bs);
        chol_solve(&l, n, res);
        for x in res.iter_mut() {
            *x = -*x;
        }
        let val = res.iter().map(|x| x * x).sum::<f64>() - r * r;
        if val < 1e-10 {
            break;
        }
        let mut tmp = res.to_vec();
        chol_solve(&l, n, &mut tmp);
        let deriv = -2.0 * res.iter().zip(&tmp).map(|(x, t)| x * t).sum::<f64>();
        let delta = -val / deriv;
        if delta < 1e-10 {
            break;
        }
        la += delta;
    }
    for (x, di) in res.iter_mut().zip(d) {
        *x *= di;
    }
    la != 0.0
}

/// In-place Cholesky of an `n × n` row-major matrix (lower triangle); false if a pivot
/// falls below `mindiag` (rank deficient).
fn cholesky(m: &mut [f64], n: usize, mindiag: f64) -> bool {
    for j in 0..n {
        let t = m[j * n + j] - (0..j).map(|k| m[j * n + k] * m[j * n + k]).sum::<f64>();
        if t.is_nan() || t < mindiag {
            return false;
        }
        let p = t.sqrt();
        m[j * n + j] = p;
        for i in j + 1..n {
            let s = m[i * n + j] - (0..j).map(|k| m[i * n + k] * m[j * n + k]).sum::<f64>();
            m[i * n + j] = s / p;
        }
    }
    true
}

/// Solve `L Lᵀ x = x` with the factor from `cholesky`.
fn chol_solve(l: &[f64], n: usize, x: &mut [f64]) {
    for i in 0..n {
        let s = x[i] - (0..i).map(|k| l[i * n + k] * x[k]).sum::<f64>();
        x[i] = s / l[i * n + i];
    }
    for i in (0..n).rev() {
        let s = x[i] - (i + 1..n).map(|k| l[k * n + i] * x[k]).sum::<f64>();
        x[i] = s / l[i * n + i];
    }
}
