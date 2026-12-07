//! MuJoCo's PGS constraint solver (`<option solver="PGS">`): projected Gauss-Seidel on the
//! *dual* problem, over the constraint forces instead of the accelerations.
//!
//! With `A = J M⁻¹ Jᵀ + R` and `b = J a0 − aref`, the forces minimize `½ fᵀ A f + fᵀ b`
//! with each force kept in its set: equality rows free, dry friction within ±its bound,
//! limits and contact rows (pyramid edges) non-negative, elliptic contacts inside their
//! cone. A sweep minimizes over one constraint (a row, or an elliptic contact's rows) at a
//! time, in a shuffled order, with Nesterov momentum between sweeps (restarted whenever the
//! correction opposes the extrapolation). The answer is Newton's and CG's; the iterations
//! are cheap but many, and `A` is dense within each island.
//!
//! As MuJoCo 4.1: the same shuffle (a PCG32 generator, seeded per island), the same
//! momentum, constraint islands (trees linked by constraints) solved one by one, each
//! stopping once a sweep improves its cost by less than `tolerance` (relative to the trace
//! of its mass matrix), and a warm start from the last step's forces unless they cost more
//! than none.

use crate::physics::constraint::{ConstraintOptions, RowKind, Rows, evaluate};
use crate::physics::data::Data;
use crate::physics::model::Model;
use crate::physics::noslip::{HalfInverse, project_ellipsoid, qcqp, qcqp2, qcqp3};

const MINVAL: f64 = 1e-15;

/// Solve for `rows.force` by PGS; returns `Jᵀ f`. `a0` is the unconstrained acceleration,
/// `warm` the last step's acceleration, `data.qld` the factored mass matrix.
pub fn solve(
    model: &Model,
    data: &Data,
    rows: &mut Rows,
    a0: &[f64],
    warm: Option<&[f64]>,
    opts: &ConstraintOptions,
) -> Vec<f64> {
    let nv = model.nv();
    let n = rows.len();
    rows.iterations = 0;
    rows.qacc.clear(); // the acceleration follows from the forces
    let mut out = vec![0.0; nv];
    if n == 0 {
        rows.force.clear();
        return out;
    }
    let b: Vec<f64> = (0..n).map(|i| rows.jac_dot(i, a0) - rows.aref[i]).collect();
    let z = HalfInverse::new(model, data, rows, 0..n);
    // The rows each DOF's half-inverse touches: two rows couple (A[r][s] ≠ 0) only if they
    // share one.
    let mut touch: Vec<Vec<usize>> = vec![Vec::new(); nv];
    for i in 0..n {
        for &k in z.row(i).0 {
            touch[k].push(i);
        }
    }
    let mut local = vec![usize::MAX; n];

    // Warm start: the forces the cost gives at the last acceleration (as the primal
    // solvers' start), unless their dual cost ½ fᵀAf + fᵀb is above zero's.
    let mut force = vec![0.0; n];
    if let Some(warm) = warm.filter(|w| w.len() == nv) {
        let jar: Vec<f64> = (0..n)
            .map(|i| rows.jac_dot(i, warm) - rows.aref[i])
            .collect();
        evaluate(rows, &jar, &mut force, |_, _, _| {});
        let mut u = vec![0.0; nv];
        let mut cost = 0.0;
        for i in 0..n {
            cost += force[i] * b[i] + 0.5 * rows.r[i] * force[i] * force[i];
            let (d, v) = z.row(i);
            for (&k, x) in d.iter().zip(v) {
                u[k] += x * force[i];
            }
        }
        cost += 0.5 * u.iter().map(|x| x * x).sum::<f64>();
        if cost > 0.0 {
            force.fill(0.0);
        }
    }

    // Islands: rows grouped by the trees they touch (row order kept), each with the trace
    // of its mass matrix.
    let mut dof_root = vec![0; nv];
    for d in 0..nv {
        dof_root[d] = model.dof_parent[d].map_or(d, |p| dof_root[p]);
    }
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
            let a = find(&mut uf, dof_root[c0]);
            for &cc in &c[1..] {
                let r = find(&mut uf, dof_root[cc]);
                uf[r] = a;
            }
        }
    }
    let mut island_of = vec![usize::MAX; nv + 1]; // the last: rows without DOFs
    let mut islands: Vec<(Vec<usize>, f64)> = Vec::new();
    for i in 0..n {
        let key = rows
            .jac_row(i)
            .0
            .first()
            .map_or(nv, |&c| find(&mut uf, dof_root[c]));
        if island_of[key] == usize::MAX {
            island_of[key] = islands.len();
            islands.push((Vec::new(), 0.0));
        }
        islands[island_of[key]].0.push(i);
    }
    let total: f64 = (0..nv).map(|d| data.qm[d * nv + d]).sum();
    for d in 0..nv {
        let k = island_of[find(&mut uf, dof_root[d])];
        if k != usize::MAX {
            islands[k].1 += data.qm[d * nv + d];
        }
    }
    if island_of[nv] != usize::MAX {
        islands[island_of[nv]].1 = total;
    }

    for (list, trace) in &islands {
        for (c, &i) in list.iter().enumerate() {
            local[i] = c;
        }
        let a = SparseA::new(rows, &z, &touch, &local, list);
        let iters = solve_island(
            rows,
            &a,
            &b,
            list,
            1.0 / trace.max(MINVAL),
            &mut force,
            opts,
        );
        rows.iterations = rows.iterations.max(iters);
    }
    rows.mul_t_add(&force, &mut out);
    rows.force = force;
    out
}

/// MuJoCo's PCG32 generator, as its PGS seeds it.
struct Pcg32 {
    state: u64,
    inc: u64,
}

impl Pcg32 {
    fn new() -> Self {
        let mut r = Self { state: 0, inc: 1 };
        r.next();
        r
    }

    fn next(&mut self) -> u32 {
        let old = self.state;
        self.state = old
            .wrapping_mul(6364136223846793005)
            .wrapping_add(self.inc | 1);
        let xorshifted = (((old >> 18) ^ old) >> 27) as u32;
        xorshifted.rotate_right((old >> 59) as u32)
    }

    /// Fisher-Yates.
    fn shuffle(&mut self, v: &mut [usize]) {
        for i in (1..v.len()).rev() {
            let j = (self.next() % (i as u32 + 1)) as usize;
            v.swap(i, j);
        }
    }
}

/// An island's `A = J M⁻¹ Jᵀ + R`, its nonzeros row by row (local indices, columns
/// ascending: sums over them round as MuJoCo's dense ones, whose other terms are zeros).
struct SparseA {
    adr: Vec<usize>,
    col: Vec<usize>,
    val: Vec<f64>,
}

impl SparseA {
    fn new(
        rows: &Rows,
        z: &HalfInverse,
        touch: &[Vec<usize>],
        local: &[usize],
        list: &[usize],
    ) -> Self {
        let m = list.len();
        let mut a = Self {
            adr: Vec::with_capacity(m + 1),
            col: Vec::new(),
            val: Vec::new(),
        };
        let mut seen = vec![false; m];
        a.adr.push(0);
        for (c, &r) in list.iter().enumerate() {
            let start = a.col.len();
            for &k in z.row(r).0 {
                for &s in &touch[k] {
                    let sc = local[s];
                    if !seen[sc] {
                        seen[sc] = true;
                        a.col.push(sc);
                    }
                }
            }
            a.col[start..].sort_unstable();
            for q in start..a.col.len() {
                let sc = a.col[q];
                seen[sc] = false;
                let diag = if sc == c { rows.r[r] } else { 0.0 };
                a.val.push(z.entry(r, list[sc]) + diag);
            }
            a.adr.push(a.col.len());
        }
        a
    }

    fn row(&self, c: usize) -> (&[usize], &[f64]) {
        let (s, e) = (self.adr[c], self.adr[c + 1]);
        (&self.col[s..e], &self.val[s..e])
    }

    /// `A[c] · f`.
    fn dot(&self, c: usize, f: &[f64]) -> f64 {
        let (col, val) = self.row(c);
        col.iter().zip(val).fold(0.0, |s, (&k, x)| s + x * f[k])
    }

    /// `A[c][c..c + len]` (the columns of a contact's rows are all present, in a run).
    fn block(&self, c: usize, start: usize, len: usize) -> &[f64] {
        let (col, val) = self.row(c);
        let p = col.binary_search(&start).expect("a contact's rows couple");
        &val[p..p + len]
    }
}

/// PGS over one island's rows `list` (global indices, ascending). Returns the sweeps run.
fn solve_island(
    rows: &Rows,
    a: &SparseA,
    b_all: &[f64],
    list: &[usize],
    scale: f64,
    force_all: &mut [f64],
    opts: &ConstraintOptions,
) -> usize {
    let m = list.len();
    let b: Vec<f64> = list.iter().map(|&i| b_all[i]).collect();
    let mut f: Vec<f64> = list.iter().map(|&i| force_all[i]).collect();
    let kind = |c: usize| rows.kind[list[c]];
    let ne = (0..m).filter(|&c| kind(c) == RowKind::Equality).count();
    let nf = (0..m)
        .filter(|&c| matches!(kind(c), RowKind::Friction | RowKind::TendonFriction))
        .count();
    let nenf = ne + nf;
    let floss = |c: usize| rows.floss[list[c]];
    let contact = |c: usize| &rows.contacts[rows.id[list[c]]];
    // Blocks: one row, or an elliptic contact's rows.
    let mut blocks = Vec::new();
    let mut c = 0;
    while c < m {
        blocks.push(c);
        if kind(c) == RowKind::Elliptic {
            c += contact(c).dim;
        } else {
            c += 1;
        }
    }
    // 1/diag(A), and its inverse again (as MuJoCo, for the same rounding).
    let inv: Vec<f64> = (0..m).map(|c| 1.0 / a.block(c, c, 1)[0]).collect();
    let diag: Vec<f64> = inv.iter().map(|x| 1.0 / x).collect();

    let mut rng = Pcg32::new();
    let mut prev = f.clone();
    let mut momentum = f.clone();
    let (mut iter, mut k) = (0, 0usize);
    while iter < opts.iterations {
        // Nesterov: extrapolate along the last change, projected back into the sets.
        let beta = if iter > 0 {
            (k as f64 - 1.0) / (k as f64 + 2.0)
        } else {
            0.0
        };
        if beta > 0.0 {
            for c in 0..m {
                let fs = f[c];
                f[c] = fs + beta * (fs - prev[c]);
                prev[c] = fs;
            }
            for (c, x) in f.iter_mut().enumerate().take(nenf).skip(ne) {
                *x = x.clamp(-floss(c), floss(c));
            }
            let mut c = nenf;
            while c < m {
                if kind(c) == RowKind::Elliptic {
                    let con = contact(c);
                    let blk = &mut f[c..c + con.dim];
                    if blk[0] < 0.0 {
                        blk.fill(0.0);
                    } else {
                        let s: f64 = (1..con.dim)
                            .map(|j| blk[j] * blk[j] / (con.friction[j - 1] * con.friction[j - 1]))
                            .sum();
                        if s > blk[0] * blk[0] {
                            let n0 = blk[0];
                            project_ellipsoid(&mut blk[1..], n0, &con.friction);
                        }
                    }
                    c += con.dim;
                } else {
                    f[c] = f[c].max(0.0);
                    c += 1;
                }
            }
            momentum.copy_from_slice(&f);
        } else {
            prev.copy_from_slice(&f);
            momentum.copy_from_slice(&f);
        }

        rng.shuffle(&mut blocks);
        let mut improvement = 0.0;
        for &c in &blocks {
            if kind(c) != RowKind::Elliptic {
                // A scalar: its unconstrained minimum, clamped.
                let res = b[c] + a.dot(c, &f);
                let old = f[c];
                let mut new = old - res * inv[c];
                if c >= nenf {
                    new = new.max(0.0);
                } else if c >= ne {
                    new = new.clamp(-floss(c), floss(c));
                }
                let d = new - old;
                let change = 0.5 * d * d * diag[c] + d * res;
                if change > 1e-10 {
                    new = old;
                } else {
                    improvement -= change;
                }
                f[c] = new;
            } else {
                improvement += elliptic(a, &b, &mut f, c, contact(c), inv[c]);
            }
        }
        improvement *= scale;

        // Restart the momentum when the sweep's correction opposes the extrapolation.
        let restart = iter > 0
            && (0..m)
                .map(|c| (f[c] - momentum[c]) * (momentum[c] - prev[c]))
                .sum::<f64>()
                < 0.0;
        k = if restart { 0 } else { k + 1 };
        iter += 1;
        if improvement < opts.tolerance {
            break;
        }
    }
    for (c, &i) in list.iter().enumerate() {
        force_all[i] = f[c];
    }
    iter
}

/// One elliptic contact's update (rows `c..c + dim`): along the current force (or the
/// normal alone when there is none), then the friction with the normal held, inside the
/// cone. Returns the improvement (a rise is undone).
fn elliptic(
    a: &SparseA,
    b: &[f64],
    f: &mut [f64],
    c: usize,
    con: &crate::physics::constraint::ConContact,
    arinv: f64,
) -> f64 {
    let dim = con.dim;
    let mu = &con.friction;
    let mut res = [0.0; 6];
    let mut old = [0.0; 6];
    let mut ath = [0.0; 36];
    for j in 0..dim {
        res[j] = b[c + j] + a.dot(c + j, f);
        old[j] = f[c + j];
        ath[j * dim..(j + 1) * dim].copy_from_slice(a.block(c + j, c, dim));
    }
    let blk = &mut f[c..c + dim];

    if blk[0] < MINVAL {
        blk[0] = (blk[0] - res[0] * arinv).max(0.0);
        blk[1..].fill(0.0);
    } else {
        // Along the ray v = f: x = −vᵀres / vᵀAv.
        let mut v = [0.0; 6];
        v[..dim].copy_from_slice(blk);
        let denom: f64 = (0..dim)
            .map(|j| v[j] * (0..dim).fold(0.0, |s, q| s + ath[j * dim + q] * v[q]))
            .sum();
        if denom >= MINVAL {
            let mut x = -(0..dim).fold(0.0, |s, j| s + v[j] * res[j]) / denom;
            if blk[0] + x * v[0] < 0.0 {
                x = -1.0;
            }
            for j in 0..dim {
                blk[j] += x * v[j];
            }
        }
    }

    // Friction with the normal held: min over the friction rows of the block's quadratic.
    let fm = dim - 1;
    let mut ac = [0.0; 25];
    let mut bc = [0.0; 5];
    for j in 0..fm {
        ac[j * fm..(j + 1) * fm].copy_from_slice(&ath[(j + 1) * dim + 1..(j + 2) * dim]);
        let rest = (0..fm).fold(0.0, |s, q| s + ac[j * fm + q] * old[q + 1]);
        bc[j] = (res[j + 1] - rest) + ath[(j + 1) * dim] * (blk[0] - old[0]);
    }
    if blk[0] < MINVAL {
        blk[1..].fill(0.0);
    } else {
        let mut v = [0.0; 5];
        let active = match dim {
            3 => qcqp2(&mut v, &ac, &bc, mu, blk[0]),
            4 => qcqp3(&mut v, &ac, &bc, mu, blk[0]),
            _ => qcqp(&mut v[..fm], &ac, &bc, mu, blk[0]),
        };
        if active {
            project_ellipsoid(&mut v[..fm], blk[0], mu);
        }
        blk[1..].copy_from_slice(&v[..fm]);
    }

    // The cost change ½ δᵀAδ + δ·res; a rise is undone.
    let mut d = [0.0; 6];
    for j in 0..dim {
        d[j] = blk[j] - old[j];
    }
    let mut vmv = 0.0;
    for j in 0..dim {
        vmv += d[j] * (0..dim).fold(0.0, |s, q| s + ath[j * dim + q] * d[q]);
    }
    let change = 0.5 * vmv + (0..dim).fold(0.0, |s, j| s + d[j] * res[j]);
    if change > 1e-10 {
        blk.copy_from_slice(&old[..dim]);
        0.0
    } else {
        -change
    }
}
