//! Small math helpers: 3-vectors, quaternions and 6D spatial vectors.
//!
//! Conventions
//! - Quaternions are `[w, x, y, z]` (same as `BodyDesc::quat`).
//! - Spatial vectors are 6 numbers `[angular(3); linear(3)]`, expressed in the
//!   world frame about the world origin (Featherstone-style, like MuJoCo's `c*` arrays).
//!   - A *motion* vector `[ω; v]`: angular velocity ω and the velocity `v` of the
//!     (imaginary) body point currently at the world origin.
//!   - A *force* vector `[n; f]`: torque n about the world origin and force f.

pub type Vec3 = [f64; 3];
pub type Quat = [f64; 4];
pub type Spatial = [f64; 6];
pub type Mat6 = [[f64; 6]; 6];

pub fn add(a: Vec3, b: Vec3) -> Vec3 {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

pub fn sub(a: Vec3, b: Vec3) -> Vec3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

pub fn scale(a: Vec3, s: f64) -> Vec3 {
    [a[0] * s, a[1] * s, a[2] * s]
}

pub fn dot(a: Vec3, b: Vec3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

pub fn cross(a: Vec3, b: Vec3) -> Vec3 {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

/// Hamilton product `a ⊗ b`: rotate by `b` first (in a's local frame), then by `a`.
pub fn quat_mul(a: Quat, b: Quat) -> Quat {
    let [aw, ax, ay, az] = a;
    let [bw, bx, by, bz] = b;
    [
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    ]
}

/// Rotate vector `v` by unit quaternion `q`.
pub fn quat_rotate(q: Quat, v: Vec3) -> Vec3 {
    // v' = v + 2w (u × v) + 2 u × (u × v), with u = vector part of q.
    let u = [q[1], q[2], q[3]];
    let t = scale(cross(u, v), 2.0);
    add(add(v, scale(t, q[0])), cross(u, t))
}

/// Quaternion for a rotation of `angle` radians about the unit vector `axis`.
pub fn quat_from_axis_angle(axis: Vec3, angle: f64) -> Quat {
    let (s, c) = (angle * 0.5).sin_cos();
    [c, axis[0] * s, axis[1] * s, axis[2] * s]
}

/// Quaternion for rotating by the rotation vector `r` (axis * angle).
pub fn quat_from_rotvec(r: Vec3) -> Quat {
    let angle = dot(r, r).sqrt();
    if angle < 1e-12 {
        return [1.0, 0.0, 0.0, 0.0];
    }
    quat_from_axis_angle(scale(r, 1.0 / angle), angle)
}

/// Unit quaternion (as MuJoCo's `mju_normalize4`, to the last bit: left alone when already
/// unit length to 1e-15; a zero quaternion becomes the identity).
pub fn quat_normalize(q: Quat) -> Quat {
    let n = ((q[0] * q[0] + q[1] * q[1]) + (q[2] * q[2] + q[3] * q[3])).sqrt();
    if n < 1e-15 {
        [1.0, 0.0, 0.0, 0.0]
    } else if (n - 1.0).abs() > 1e-15 {
        let inv = 1.0 / n;
        q.map(|x| x * inv)
    } else {
        q
    }
}

/// Spatial motion vector from angular velocity `w` about an axis through point `p`.
/// The linear part is the velocity of the point at the origin: `w × (0 - p) = p × w`.
pub fn motion_about_point(w: Vec3, p: Vec3) -> Spatial {
    let v = cross(p, w);
    [w[0], w[1], w[2], v[0], v[1], v[2]]
}

pub fn sp_dot(a: &Spatial, b: &Spatial) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

pub fn sp_add_scaled(a: &mut Spatial, b: &Spatial, s: f64) {
    for i in 0..6 {
        a[i] += b[i] * s;
    }
}

fn split(a: &Spatial) -> (Vec3, Vec3) {
    ([a[0], a[1], a[2]], [a[3], a[4], a[5]])
}

fn join(a: Vec3, b: Vec3) -> Spatial {
    [a[0], a[1], a[2], b[0], b[1], b[2]]
}

/// Motion cross motion: `m × n` (how a moving axis `n` changes when carried by velocity `m`).
pub fn cross_motion(m: &Spatial, n: &Spatial) -> Spatial {
    let (w, v) = split(m);
    let (nw, nv) = split(n);
    join(cross(w, nw), add(cross(w, nv), cross(v, nw)))
}

/// Motion cross force: `m ×* f` (how momentum `f` changes when carried by velocity `m`).
pub fn cross_force(m: &Spatial, f: &Spatial) -> Spatial {
    let (w, v) = split(m);
    let (n, fl) = split(f);
    join(add(cross(w, n), cross(v, fl)), cross(w, fl))
}

pub fn mat6_mul(m: &Mat6, v: &Spatial) -> Spatial {
    let mut out = [0.0; 6];
    for (i, row) in m.iter().enumerate() {
        out[i] = sp_dot(row, v);
    }
    out
}

/// Spatial inertia (world frame, about the world origin) of a body with mass `m`,
/// centre of mass `c` and diagonal inertia `diag` about the COM in the frame `q`.
///
/// ```text
///         | I_c + m [c]x [c]x^T    m [c]x |
/// I_O  =  |                               |
///         |      m [c]x^T          m 1    |
/// ```
pub fn spatial_inertia(m: f64, c: Vec3, q: Quat, diag: Vec3) -> Mat6 {
    // Rotational inertia about the COM, rotated into world: R diag(I) R^T.
    let cols = [
        quat_rotate(q, [1.0, 0.0, 0.0]),
        quat_rotate(q, [0.0, 1.0, 0.0]),
        quat_rotate(q, [0.0, 0.0, 1.0]),
    ];
    let mut ic = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            ic[i][j] = (0..3).map(|k| cols[k][i] * diag[k] * cols[k][j]).sum();
        }
    }
    let cx = [[0.0, -c[2], c[1]], [c[2], 0.0, -c[0]], [-c[1], c[0], 0.0]];

    let mut out = [[0.0; 6]; 6];
    for i in 0..3 {
        for j in 0..3 {
            // [c]x [c]x^T = -[c]x [c]x
            let cc: f64 = -(0..3).map(|k| cx[i][k] * cx[k][j]).sum::<f64>();
            out[i][j] = ic[i][j] + m * cc;
            out[i][j + 3] = m * cx[i][j];
            out[i + 3][j] = m * cx[j][i];
        }
        out[i + 3][i + 3] = m;
    }
    out
}

/// Roll-pitch-yaw (URDF convention: rotate about fixed x, then y, then z) to a quaternion.
pub fn quat_from_rpy(rpy: Vec3) -> Quat {
    let qx = quat_from_axis_angle([1.0, 0.0, 0.0], rpy[0]);
    let qy = quat_from_axis_angle([0.0, 1.0, 0.0], rpy[1]);
    let qz = quat_from_axis_angle([0.0, 0.0, 1.0], rpy[2]);
    quat_mul(qz, quat_mul(qy, qx))
}

/// Rotation matrix (rows) to a unit quaternion (Shepperd's method: numerically safe).
pub fn quat_from_matrix(r: [[f64; 3]; 3]) -> Quat {
    let tr = r[0][0] + r[1][1] + r[2][2];
    let q = if tr > 0.0 {
        let s = 2.0 * (tr + 1.0).sqrt();
        [
            0.25 * s,
            (r[2][1] - r[1][2]) / s,
            (r[0][2] - r[2][0]) / s,
            (r[1][0] - r[0][1]) / s,
        ]
    } else if r[0][0] > r[1][1] && r[0][0] > r[2][2] {
        let s = 2.0 * (1.0 + r[0][0] - r[1][1] - r[2][2]).sqrt();
        [
            (r[2][1] - r[1][2]) / s,
            0.25 * s,
            (r[0][1] + r[1][0]) / s,
            (r[0][2] + r[2][0]) / s,
        ]
    } else if r[1][1] > r[2][2] {
        let s = 2.0 * (1.0 + r[1][1] - r[0][0] - r[2][2]).sqrt();
        [
            (r[0][2] - r[2][0]) / s,
            (r[0][1] + r[1][0]) / s,
            0.25 * s,
            (r[1][2] + r[2][1]) / s,
        ]
    } else {
        let s = 2.0 * (1.0 + r[2][2] - r[0][0] - r[1][1]).sqrt();
        [
            (r[1][0] - r[0][1]) / s,
            (r[0][2] + r[2][0]) / s,
            (r[1][2] + r[2][1]) / s,
            0.25 * s,
        ]
    };
    quat_normalize(q)
}

/// Eigen-decomposition of a symmetric 3×3 matrix (cyclic Jacobi rotations).
/// Returns `(values, vectors)` with `a = V · diag(values) · Vᵀ`; eigenvector `k` is column `k`
/// of `vectors`, and `vectors` is a proper rotation (det = +1).
/// Used to turn a full inertia tensor into principal moments + axes.
#[allow(clippy::needless_range_loop)] // index form mirrors the textbook Jacobi update
pub fn sym_eigen(mut a: [[f64; 3]; 3]) -> (Vec3, [[f64; 3]; 3]) {
    let mut v = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    for _ in 0..50 {
        let off = a[0][1].abs() + a[0][2].abs() + a[1][2].abs();
        if off < 1e-15 * (a[0][0].abs() + a[1][1].abs() + a[2][2].abs() + 1e-300) {
            break;
        }
        for (p, q) in [(0, 1), (0, 2), (1, 2)] {
            if a[p][q].abs() < 1e-300 {
                continue;
            }
            // Rotation in the p-q plane that zeroes a[p][q].
            let theta = 0.5 * (2.0 * a[p][q]).atan2(a[q][q] - a[p][p]);
            let (s, c) = theta.sin_cos();
            for k in 0..3 {
                let (akp, akq) = (a[k][p], a[k][q]);
                a[k][p] = c * akp - s * akq;
                a[k][q] = s * akp + c * akq;
            }
            for k in 0..3 {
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
    let det = v[0][0] * (v[1][1] * v[2][2] - v[1][2] * v[2][1])
        - v[0][1] * (v[1][0] * v[2][2] - v[1][2] * v[2][0])
        + v[0][2] * (v[1][0] * v[2][1] - v[1][1] * v[2][0]);
    if det < 0.0 {
        for row in v.iter_mut() {
            row[2] = -row[2];
        }
    }
    ([a[0][0], a[1][1], a[2][2]], v)
}

/// **Coming soon** (feature `planned`): minimize `½ xᵀ H x + xᵀ g` subject to
/// `lower ≤ x ≤ upper` (MuJoCo's `mju_boxQP`, a projected Newton method), the core of
/// box-constrained iLQR and MPC. `H` is `n × n` row-major. Returns `x` and the rank of the
/// free subspace, or `None` if `H` is not positive definite there.
#[cfg(feature = "planned")]
pub fn box_qp(
    h: &[f64],
    g: &[f64],
    lower: Option<&[f64]>,
    upper: Option<&[f64]>,
) -> Option<(Vec<f64>, usize)> {
    let _ = (h, g, lower, upper);
    crate::planned::not_yet("box_qp")
}

/// **Coming soon** (feature `planned`): MuJoCo's low-discrepancy and noise helpers
/// (`mju_Halton`, `mju_standardNormal`), for reproducible randomization.
#[cfg(feature = "planned")]
pub fn halton(index: usize, base: usize) -> f64 {
    let _ = (index, base);
    crate::planned::not_yet("halton")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(a: &[f64], b: &[f64]) -> bool {
        a.iter().zip(b).all(|(x, y)| (x - y).abs() < 1e-12)
    }

    #[test]
    fn rotate_x_axis_90_deg_about_z() {
        let q = quat_from_axis_angle([0.0, 0.0, 1.0], std::f64::consts::FRAC_PI_2);
        assert!(close(&quat_rotate(q, [1.0, 0.0, 0.0]), &[0.0, 1.0, 0.0]));
    }

    #[test]
    fn quat_mul_composes_rotations() {
        let z45 = quat_from_axis_angle([0.0, 0.0, 1.0], std::f64::consts::FRAC_PI_4);
        let z90 = quat_mul(z45, z45);
        assert!(close(
            &z90,
            &quat_from_axis_angle([0.0, 0.0, 1.0], std::f64::consts::FRAC_PI_2)
        ));
    }

    #[test]
    fn point_mass_inertia_gives_momentum() {
        // Point mass 2 kg at (1,0,0), spinning about z at 1 rad/s → velocity (0,1,0).
        let i = spatial_inertia(2.0, [1.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0], [0.0; 3]);
        let f = mat6_mul(&i, &[0.0, 0.0, 1.0, 0.0, 0.0, 0.0]);
        // Linear momentum m*v = (0,2,0); angular momentum c × p = (0,0,2).
        assert!(close(&f, &[0.0, 0.0, 2.0, 0.0, 2.0, 0.0]));
    }

    #[test]
    fn rpy_matches_successive_rotations() {
        // Pure yaw of 90° maps x to y; pure roll of 90° maps y to z.
        let yaw = quat_from_rpy([0.0, 0.0, std::f64::consts::FRAC_PI_2]);
        assert!(close(&quat_rotate(yaw, [1.0, 0.0, 0.0]), &[0.0, 1.0, 0.0]));
        let roll = quat_from_rpy([std::f64::consts::FRAC_PI_2, 0.0, 0.0]);
        let v = quat_rotate(roll, [0.0, 1.0, 0.0]);
        assert!(
            v.iter()
                .zip([0.0, 0.0, 1.0])
                .all(|(a, b)| (a - b).abs() < 1e-12)
        );
    }

    #[test]
    fn eigen_recovers_a_rotated_inertia() {
        // Build R·diag(1,2,3)·Rᵀ for an arbitrary rotation, then decompose it again.
        let q = quat_normalize([0.9, 0.2, -0.3, 0.25]);
        let cols: Vec<Vec3> = (0..3)
            .map(|k| {
                quat_rotate(
                    q,
                    [
                        (k == 0) as i32 as f64,
                        (k == 1) as i32 as f64,
                        (k == 2) as i32 as f64,
                    ],
                )
            })
            .collect();
        let d = [1.0, 2.0, 3.0];
        let mut a = [[0.0; 3]; 3];
        for i in 0..3 {
            for j in 0..3 {
                a[i][j] = (0..3).map(|k| cols[k][i] * d[k] * cols[k][j]).sum();
            }
        }
        let (vals, vecs) = sym_eigen(a);
        // Reconstruct: V·diag·Vᵀ must equal a.
        for i in 0..3 {
            for j in 0..3 {
                let x: f64 = (0..3).map(|k| vecs[i][k] * vals[k] * vecs[j][k]).sum();
                assert!((x - a[i][j]).abs() < 1e-10);
            }
        }
        let mut sorted = vals;
        sorted.sort_by(f64::total_cmp);
        assert!(close(&sorted.map(|x| (x * 1e9).round() / 1e9), &d));
        // And the quaternion of V rotates the axes the same way.
        let qv = quat_from_matrix(vecs);
        let col0 = [vecs[0][0], vecs[1][0], vecs[2][0]];
        let r = quat_rotate(qv, [1.0, 0.0, 0.0]);
        assert!(r.iter().zip(col0).all(|(a, b)| (a - b).abs() < 1e-10));
    }
}
