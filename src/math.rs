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

pub fn quat_normalize(q: Quat) -> Quat {
    let n = q.iter().map(|x| x * x).sum::<f64>().sqrt();
    q.map(|x| x / n)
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
}
