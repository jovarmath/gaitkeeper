//! Trajectories and how far apart two are: what SLAM and odometry are scored by. The
//! absolute trajectory error (ATE) and relative pose error (RPE), as the `evo` tool and the
//! TUM RGB-D benchmark compute them, and the TUM and KITTI file formats, so estimates from
//! any SLAM system can be scored here and ground truth from here scored anywhere.
//!
//! ```
//! use gaitkeeper::nav::Pose;
//! use gaitkeeper::nav::trajectory::{Align, Trajectory, ate};
//! let mut truth = Trajectory::default();
//! let mut est = Trajectory::default();
//! for i in 0..50 {
//!     let t = i as f64 * 0.1;
//!     truth.push(t, Pose { pos: [t, (t * 2.0).sin(), 0.0], ..Default::default() });
//!     // The same path, but the estimate's map frame is shifted by (1, 2).
//!     est.push(t, Pose { pos: [t + 1.0, (t * 2.0).sin() + 2.0, 0.0], ..Default::default() });
//! }
//! assert!((ate(&est, &truth, Align::None, 0.01).rmse - 5f64.sqrt()).abs() < 1e-9);
//! assert!(ate(&est, &truth, Align::Rigid, 0.01).rmse < 1e-9);
//! ```

use crate::math::{Quat, Vec3, add, dot, quat_mul, quat_rotate, scale, sub};
use crate::nav::Pose;

/// Poses with their times, in time order.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Trajectory {
    pub stamps: Vec<f64>,
    pub poses: Vec<Pose>,
}

impl Trajectory {
    pub fn push(&mut self, time: f64, pose: Pose) {
        self.stamps.push(time);
        self.poses.push(pose);
    }

    pub fn len(&self) -> usize {
        self.stamps.len()
    }

    pub fn is_empty(&self) -> bool {
        self.stamps.is_empty()
    }

    /// The TUM format (`evo_ape tum ...`): `time x y z qx qy qz qw` per line.
    pub fn to_tum(&self) -> String {
        let mut s = String::new();
        for (t, p) in self.stamps.iter().zip(&self.poses) {
            let [w, x, y, z] = p.quat;
            s += &format!(
                "{t:.6} {} {} {} {x} {y} {z} {w}\n",
                p.pos[0], p.pos[1], p.pos[2]
            );
        }
        s
    }

    pub fn write_tum(&self, path: impl AsRef<std::path::Path>) -> std::io::Result<()> {
        std::fs::write(path, self.to_tum())
    }

    /// Parse the TUM format; `#` comments and blank lines are skipped.
    pub fn from_tum(text: &str) -> Result<Self, String> {
        let mut out = Self::default();
        for (n, line) in text.lines().enumerate() {
            let line = line.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            let v: Vec<f64> = line
                .split_whitespace()
                .map(|x| x.parse::<f64>())
                .collect::<Result<_, _>>()
                .map_err(|_| format!("tum line {}: not numbers", n + 1))?;
            if v.len() != 8 {
                return Err(format!("tum line {}: needs 8 numbers", n + 1));
            }
            out.push(
                v[0],
                Pose {
                    pos: [v[1], v[2], v[3]],
                    quat: [v[7], v[4], v[5], v[6]],
                },
            );
        }
        Ok(out)
    }

    pub fn read_tum(path: impl AsRef<std::path::Path>) -> Result<Self, String> {
        let p = path.as_ref();
        Self::from_tum(&std::fs::read_to_string(p).map_err(|e| format!("{}: {e}", p.display()))?)
    }

    /// The KITTI odometry format: the 3 × 4 matrix `[R | t]` per line, row by row (no
    /// times: one line per pose).
    pub fn to_kitti(&self) -> String {
        let mut s = String::new();
        for p in &self.poses {
            let r = rot(p.quat);
            let t = p.pos;
            s += &format!(
                "{} {} {} {} {} {} {} {} {} {} {} {}\n",
                r[0][0],
                r[0][1],
                r[0][2],
                t[0],
                r[1][0],
                r[1][1],
                r[1][2],
                t[1],
                r[2][0],
                r[2][1],
                r[2][2],
                t[2]
            );
        }
        s
    }

    pub fn write_kitti(&self, path: impl AsRef<std::path::Path>) -> std::io::Result<()> {
        std::fs::write(path, self.to_kitti())
    }
}

/// How to line an estimate up with the truth before measuring (SLAM's map frame is its
/// own): as `evo`'s `--align` and `--correct_scale`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Align {
    /// As they are.
    None,
    /// The rotation and translation that fit best (Horn's method).
    Rigid,
    /// Also a scale (monocular SLAM, whose scale is arbitrary).
    Similarity,
}

/// Summary of a set of errors.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct ErrorStats {
    pub rmse: f64,
    pub mean: f64,
    pub median: f64,
    pub std: f64,
    pub min: f64,
    pub max: f64,
    /// How many pose pairs were compared.
    pub count: usize,
}

impl ErrorStats {
    pub fn of(errors: &[f64]) -> Self {
        let n = errors.len();
        if n == 0 {
            return Self::default();
        }
        let mean = errors.iter().sum::<f64>() / n as f64;
        let ms = errors.iter().map(|e| e * e).sum::<f64>() / n as f64;
        let mut s = errors.to_vec();
        s.sort_by(f64::total_cmp);
        let median = if n % 2 == 1 {
            s[n / 2]
        } else {
            0.5 * (s[n / 2 - 1] + s[n / 2])
        };
        Self {
            rmse: ms.sqrt(),
            mean,
            median,
            std: (ms - mean * mean).max(0.0).sqrt(),
            min: s[0],
            max: s[n - 1],
            count: n,
        }
    }
}

/// Pairs `(i, j)` of `est` and `truth` poses at the same time (within `max_dt` s), each
/// estimate with the nearest true time.
pub fn associate(est: &Trajectory, truth: &Trajectory, max_dt: f64) -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    let mut j = 0;
    for (i, &t) in est.stamps.iter().enumerate() {
        while j + 1 < truth.len() && (truth.stamps[j + 1] - t).abs() <= (truth.stamps[j] - t).abs()
        {
            j += 1;
        }
        if !truth.is_empty() && (truth.stamps[j] - t).abs() <= max_dt {
            out.push((i, j));
        }
    }
    out
}

/// The similarity `(scale, rotation, translation)` taking points `a` closest to `b`:
/// `b ≈ s R a + t`. With `with_scale` false, `s` = 1.
pub fn fit(a: &[Vec3], b: &[Vec3], with_scale: bool) -> (f64, Quat, Vec3) {
    let n = a.len().max(1) as f64;
    let centroid = |p: &[Vec3]| scale(p.iter().fold([0.0; 3], |c, x| add(c, *x)), 1.0 / n);
    let (ca, cb) = (centroid(a), centroid(b));
    // Cross-covariance S = Σ a' b'ᵀ, and Horn's symmetric 4 × 4 matrix of it.
    let mut s = [[0.0; 3]; 3];
    for (x, y) in a.iter().zip(b) {
        let (x, y) = (sub(*x, ca), sub(*y, cb));
        for i in 0..3 {
            for j in 0..3 {
                s[i][j] += x[i] * y[j];
            }
        }
    }
    let [[sxx, sxy, sxz], [syx, syy, syz], [szx, szy, szz]] = s;
    let nmat = [
        [sxx + syy + szz, syz - szy, szx - sxz, sxy - syx],
        [syz - szy, sxx - syy - szz, sxy + syx, szx + sxz],
        [szx - sxz, sxy + syx, -sxx + syy - szz, syz + szy],
        [sxy - syx, szx + sxz, syz + szy, -sxx - syy + szz],
    ];
    let q = top_eigenvector(nmat);
    let r = crate::math::quat_normalize(q);
    let s = if with_scale {
        let num: f64 = a
            .iter()
            .zip(b)
            .map(|(x, y)| dot(quat_rotate(r, sub(*x, ca)), sub(*y, cb)))
            .sum();
        let den: f64 = a.iter().map(|x| dot(sub(*x, ca), sub(*x, ca))).sum();
        if den > 0.0 { num / den } else { 1.0 }
    } else {
        1.0
    };
    let t = sub(cb, scale(quat_rotate(r, ca), s));
    (s, r, t)
}

/// The eigenvector of the largest eigenvalue of a symmetric 4 × 4 matrix (Jacobi).
fn top_eigenvector(mut a: [[f64; 4]; 4]) -> [f64; 4] {
    let mut v = [[0.0; 4]; 4];
    for (i, row) in v.iter_mut().enumerate() {
        row[i] = 1.0;
    }
    for _ in 0..100 {
        let off: f64 = (0..4)
            .flat_map(|i| (0..4).filter(move |&j| j != i).map(move |j| (i, j)))
            .map(|(i, j)| a[i][j] * a[i][j])
            .sum();
        if off < 1e-30 {
            break;
        }
        for p in 0..4 {
            for q in p + 1..4 {
                if a[p][q].abs() < 1e-300 {
                    continue;
                }
                let theta = (a[q][q] - a[p][p]) / (2.0 * a[p][q]);
                let t = theta.signum() / (theta.abs() + (theta * theta + 1.0).sqrt());
                let t = if theta == 0.0 { 1.0 } else { t };
                let (c, s) = (1.0 / (t * t + 1.0).sqrt(), t / (t * t + 1.0).sqrt());
                for row in a.iter_mut() {
                    let (akp, akq) = (row[p], row[q]);
                    row[p] = c * akp - s * akq;
                    row[q] = s * akp + c * akq;
                }
                for k in 0..4 {
                    let (apk, aqk) = (a[p][k], a[q][k]);
                    a[p][k] = c * apk - s * aqk;
                    a[q][k] = s * apk + c * aqk;
                }
                for row in v.iter_mut() {
                    let (vp, vq) = (row[p], row[q]);
                    row[p] = c * vp - s * vq;
                    row[q] = s * vp + c * vq;
                }
            }
        }
    }
    let k = (0..4).max_by(|&i, &j| a[i][i].total_cmp(&a[j][j])).unwrap();
    [v[0][k], v[1][k], v[2][k], v[3][k]]
}

/// The absolute trajectory error: after aligning (`align`), the distance between each
/// estimated position and the true one at the same time (within `max_dt` s).
pub fn ate(est: &Trajectory, truth: &Trajectory, align: Align, max_dt: f64) -> ErrorStats {
    let pairs = associate(est, truth, max_dt);
    let a: Vec<Vec3> = pairs.iter().map(|&(i, _)| est.poses[i].pos).collect();
    let b: Vec<Vec3> = pairs.iter().map(|&(_, j)| truth.poses[j].pos).collect();
    let (s, r, t) = match align {
        Align::None => (1.0, [1.0, 0.0, 0.0, 0.0], [0.0; 3]),
        Align::Rigid => fit(&a, &b, false),
        Align::Similarity => fit(&a, &b, true),
    };
    let errors: Vec<f64> = a
        .iter()
        .zip(&b)
        .map(|(x, y)| {
            let d = sub(add(scale(quat_rotate(r, *x), s), t), *y);
            dot(d, d).sqrt()
        })
        .collect();
    ErrorStats::of(&errors)
}

/// The relative pose error over `delta` seconds: for each estimated pose, compare its
/// motion to the pose `delta` later with the true motion over the same time. Drift per
/// `delta`, independent of alignment: `(translation (m), rotation (rad))`.
pub fn rpe(
    est: &Trajectory,
    truth: &Trajectory,
    delta: f64,
    max_dt: f64,
) -> (ErrorStats, ErrorStats) {
    let pairs = associate(est, truth, max_dt);
    let (mut et, mut er) = (Vec::new(), Vec::new());
    let mut k2 = 0;
    for k1 in 0..pairs.len() {
        let t1 = est.stamps[pairs[k1].0];
        k2 = k2.max(k1);
        while k2 < pairs.len() && est.stamps[pairs[k2].0] < t1 + delta - 1e-9 {
            k2 += 1;
        }
        if k2 >= pairs.len() {
            break;
        }
        let ((i1, j1), (i2, j2)) = (pairs[k1], pairs[k2]);
        let de = relative(&est.poses[i1], &est.poses[i2]);
        let dt = relative(&truth.poses[j1], &truth.poses[j2]);
        let e = relative(&dt, &de);
        et.push(dot(e.pos, e.pos).sqrt());
        er.push(angle(e.quat));
    }
    (ErrorStats::of(&et), ErrorStats::of(&er))
}

/// `a⁻¹ b`: pose `b` seen from pose `a`.
pub fn relative(a: &Pose, b: &Pose) -> Pose {
    let qi = conj(a.quat);
    Pose {
        pos: quat_rotate(qi, sub(b.pos, a.pos)),
        quat: quat_mul(qi, b.quat),
    }
}

/// `a b`: pose `b` (given in `a`'s frame) in `a`'s parent frame.
pub fn compose(a: &Pose, b: &Pose) -> Pose {
    Pose {
        pos: add(a.pos, quat_rotate(a.quat, b.pos)),
        quat: quat_mul(a.quat, b.quat),
    }
}

fn conj(q: Quat) -> Quat {
    [q[0], -q[1], -q[2], -q[3]]
}

/// The rotation angle of a unit quaternion (rad, 0..π).
fn angle(q: Quat) -> f64 {
    let v = (q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt();
    2.0 * v.atan2(q[0].abs())
}

fn rot(q: Quat) -> [[f64; 3]; 3] {
    let c = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]].map(|e| quat_rotate(q, e));
    [0, 1, 2].map(|i| [c[0][i], c[1][i], c[2][i]])
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::quat_from_axis_angle;

    fn circle(n: usize, dt: f64) -> Trajectory {
        let mut t = Trajectory::default();
        for i in 0..n {
            let a = i as f64 * dt;
            t.push(
                a,
                Pose {
                    pos: [a.cos(), a.sin(), 0.1 * a],
                    quat: quat_from_axis_angle([0.0, 0.0, 1.0], a + 1.5),
                },
            );
        }
        t
    }

    fn moved(t: &Trajectory, s: f64, q: Quat, off: Vec3) -> Trajectory {
        let mut o = t.clone();
        for p in &mut o.poses {
            p.pos = add(scale(quat_rotate(q, p.pos), s), off);
            p.quat = quat_mul(q, p.quat);
        }
        o
    }

    #[test]
    fn alignment_undoes_a_rigid_motion_and_a_scale() {
        let truth = circle(100, 0.05);
        let n = (0.3f64 * 0.3 + 0.5 * 0.5 + 0.8 * 0.8).sqrt();
        let q = quat_from_axis_angle([0.3 / n, -0.5 / n, 0.8 / n], 0.9);
        let est = moved(&truth, 1.0, q, [3.0, -1.0, 2.0]);
        assert!(ate(&est, &truth, Align::None, 0.01).rmse > 1.0);
        assert!(ate(&est, &truth, Align::Rigid, 0.01).rmse < 1e-9);
        let est = moved(&truth, 0.4, q, [3.0, -1.0, 2.0]);
        assert!(ate(&est, &truth, Align::Rigid, 0.01).rmse > 0.05);
        assert!(ate(&est, &truth, Align::Similarity, 0.01).rmse < 1e-9);
        // RPE needs no alignment for a rigid motion.
        let est = moved(&truth, 1.0, q, [3.0, -1.0, 2.0]);
        let (t, r) = rpe(&est, &truth, 0.5, 0.01);
        assert!(t.max < 1e-9 && r.max < 1e-9 && t.count > 80);
    }

    #[test]
    fn rpe_measures_drift_per_interval() {
        // An estimate that turns 1% too little: drift grows, step by step the same.
        let truth = circle(200, 0.05);
        let mut est = Trajectory::default();
        let mut p = truth.poses[0];
        est.push(0.0, p);
        for k in 1..200 {
            let step = relative(&truth.poses[k - 1], &truth.poses[k]);
            let yaw = 2.0 * step.quat[3].atan2(step.quat[0]);
            let short = Pose {
                pos: step.pos,
                quat: quat_from_axis_angle([0.0, 0.0, 1.0], 0.99 * yaw),
            };
            p = compose(&p, &short);
            est.push(truth.stamps[k], p);
        }
        let (_, r) = rpe(&est, &truth, 0.05, 0.01);
        assert!((r.mean - 0.01 * 0.05).abs() < 1e-9, "{r:?}");
        assert!(ate(&est, &truth, Align::None, 0.01).max > 0.01);
    }

    #[test]
    fn association_takes_the_nearest_time_within_reach() {
        let mut a = Trajectory::default();
        let mut b = Trajectory::default();
        for t in [0.0, 1.0, 2.0, 5.0] {
            a.push(t, Pose::default());
        }
        for t in [0.02, 0.9, 1.04, 2.5] {
            b.push(t, Pose::default());
        }
        assert_eq!(associate(&a, &b, 0.05), vec![(0, 0), (1, 2)]);
    }

    #[test]
    fn tum_and_kitti_files() {
        let t = circle(5, 0.3);
        let back = Trajectory::from_tum(&t.to_tum()).unwrap();
        assert_eq!(back.len(), 5);
        for (a, b) in t.poses.iter().zip(&back.poses) {
            assert!((0..3).all(|k| (a.pos[k] - b.pos[k]).abs() < 1e-12));
            assert!((0..4).all(|k| (a.quat[k] - b.quat[k]).abs() < 1e-12));
        }
        let k = t.to_kitti();
        let first: Vec<f64> = k
            .lines()
            .next()
            .unwrap()
            .split(' ')
            .map(|x| x.parse().unwrap())
            .collect();
        assert_eq!(first.len(), 12);
        assert!((first[3] - 1.0).abs() < 1e-12, "x of the first pose");
        assert!(Trajectory::from_tum("0 1 2 3").is_err());
    }
}
