//! Tendons, as in MuJoCo's `<tendon>`: a length computed from the pose, with a spring,
//! damping, dry friction and limits along it, which actuators can pull on and equality
//! constraints can couple.
//!
//! - A **fixed** tendon is a weighted sum of joint positions, `L = Σ cᵢ qᵢ`: a differential,
//!   or two joints that should share a load.
//! - A **spatial** tendon is a string through sites (points on bodies), its length the path
//!   length. Between two sites it can wrap around a sphere or cylinder (the shorter way, or
//!   the side a *side site* is on), and a pulley splits it into branches that each count
//!   `1/divisor`. A cable driving a finger, a muscle over a joint.
//!
//! The force `f` along a tendon acts on the joints as `Jᵀ f`, with `J = ∂L/∂q`
//! (`Data::ten_j`). Lengths, Jacobians and wrapping follow MuJoCo's `mj_tendon` and
//! `mju_wrap` (chains of several wrapping geoms in a row and spools are not supported).

use crate::Data;
use crate::collision::narrowphase::quat_to_mat;
use crate::math::{Quat, Vec3, add, cross, dot, scale, sub};
use crate::physics::constraint::{mat_t_vec, mat_vec, mul_quat};
use crate::physics::dynamics::{factor_mass_matrix, mass_matrix, solve_mass_matrix};
use crate::physics::kinematics::fwd_position;
use crate::physics::model::{ActuatorDesc, EqualityKind, JointKind, Model, Transmission};

const MINVAL: f64 = 1e-15;

/// The shape a spatial tendon wraps around.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WrapShape {
    Sphere,
    /// Infinitely long, around its local z axis.
    Cylinder,
}

/// One element of a tendon's path.
#[derive(Debug, Clone, PartialEq)]
pub enum PathElem {
    /// Fixed tendons: `coef · q` of a hinge or slide joint.
    Joint { joint: usize, coef: f64 },
    /// Spatial tendons: the string passes through this site.
    Site(usize),
    /// Spatial tendons: between the sites before and after, the string wraps around this
    /// sphere or cylinder (pose in `body`'s frame) if it would otherwise cut through it.
    /// With a `side` site it goes around the side that site is on, and a side site inside
    /// the shape makes the string wrap the inside way (MuJoCo's `sidesite`).
    Geom {
        body: usize,
        pos: Vec3,
        quat: Quat,
        radius: f64,
        shape: WrapShape,
        side: Option<usize>,
    },
    /// Spatial tendons: the branches after this count `1/divisor` of their length.
    Pulley { divisor: f64 },
}

/// The model's tendons, one entry per tendon (set the public fields after adding one).
#[derive(Debug, Default, Clone, PartialEq)]
pub struct Tendons {
    pub name: Vec<String>,
    pub path: Vec<Vec<PathElem>>,
    /// Spring force `−stiffness · x`, `x` how far the length is outside `spring_length`.
    pub stiffness: Vec<f64>,
    /// The spring's rest length, or a dead band `[lo, hi]`; `None`: the length at `qpos0`.
    pub spring_length: Vec<Option<[f64; 2]>>,
    /// Damping force `−damping · L̇`.
    pub damping: Vec<f64>,
    /// Dry friction (constraint solver only), and its softness.
    pub frictionloss: Vec<f64>,
    pub friction_solref: Vec<[f64; 2]>,
    pub friction_solimp: Vec<[f64; 5]>,
    /// Length limits (constraint solver only), their softness and margin.
    pub range: Vec<Option<[f64; 2]>>,
    pub limit_solref: Vec<[f64; 2]>,
    pub limit_solimp: Vec<[f64; 5]>,
    pub margin: Vec<f64>,
}

impl Tendons {
    pub fn len(&self) -> usize {
        self.name.len()
    }

    pub fn is_empty(&self) -> bool {
        self.name.is_empty()
    }

    /// A fixed tendon (made of joints) rather than a spatial one.
    pub fn is_fixed(&self, t: usize) -> bool {
        matches!(self.path[t].first(), Some(PathElem::Joint { .. }))
    }
}

impl Model {
    fn push_tendon(&mut self, name: &str, path: Vec<PathElem>) -> usize {
        let t = &mut self.tendons;
        t.name.push(name.to_string());
        t.path.push(path);
        t.stiffness.push(0.0);
        t.spring_length.push(None);
        t.damping.push(0.0);
        t.frictionloss.push(0.0);
        t.friction_solref.push([0.02, 1.0]);
        t.friction_solimp.push([0.9, 0.95, 0.001, 0.5, 2.0]);
        t.range.push(None);
        t.limit_solref.push([0.02, 1.0]);
        t.limit_solimp.push([0.9, 0.95, 0.001, 0.5, 2.0]);
        t.margin.push(0.0);
        t.name.len() - 1
    }

    /// Add a fixed tendon `L = Σ coef · q` over hinge or slide joints. Returns its index.
    pub fn add_fixed_tendon(&mut self, name: &str, joints: &[(usize, f64)]) -> usize {
        assert!(!joints.is_empty(), "tendon '{name}': no joints");
        for &(j, _) in joints {
            assert!(
                matches!(self.joints.kind[j], JointKind::Hinge | JointKind::Slide),
                "tendon '{name}': fixed tendons take hinge or slide joints"
            );
        }
        let path = joints
            .iter()
            .map(|&(joint, coef)| PathElem::Joint { joint, coef })
            .collect();
        self.push_tendon(name, path)
    }

    /// Add a spatial tendon along `path`: sites, with wrapping geoms and pulleys between
    /// them. It starts and ends at a site, a geom sits between two sites, and a pulley
    /// starts a new branch at the site after it. Returns its index.
    pub fn add_spatial_tendon(&mut self, name: &str, path: Vec<PathElem>) -> usize {
        let site = |k: usize| matches!(path.get(k), Some(PathElem::Site(_)));
        assert!(
            path.len() >= 2 && site(0) && site(path.len() - 1),
            "tendon '{name}': a spatial tendon starts and ends at a site"
        );
        for (k, e) in path.iter().enumerate() {
            match e {
                PathElem::Site(s) => assert!(*s < self.sites.name.len(), "no site {s}"),
                PathElem::Geom { radius, .. } => {
                    assert!(
                        site(k - 1) && site(k + 1),
                        "tendon '{name}': a wrapping geom needs a site on both sides"
                    );
                    assert!(
                        *radius > 0.0,
                        "tendon '{name}': wrap radius must be positive"
                    );
                }
                PathElem::Pulley { divisor } => {
                    assert!(
                        site(k - 1) && site(k + 1),
                        "tendon '{name}': pulley between sites"
                    );
                    assert!(*divisor > 0.0, "tendon '{name}': divisor must be positive");
                }
                PathElem::Joint { .. } => panic!("tendon '{name}': joints in a spatial tendon"),
            }
        }
        self.push_tendon(name, path)
    }

    /// Index of the tendon called `name`.
    pub fn tendon_id(&self, name: &str) -> Option<usize> {
        self.tendons.name.iter().position(|n| n == name)
    }

    /// Couple tendon lengths like `add_joint_coupling` couples joints:
    /// `L1 − L1₀ = c0 + c1·d + … + c4·d⁴`, `d = L2 − L2₀` (`₀`: at `qpos0`).
    pub fn add_tendon_coupling(
        &mut self,
        tendon1: usize,
        tendon2: Option<usize>,
        polycoef: [f64; 5],
    ) -> usize {
        assert!(tendon1 < self.tendons.len() && tendon2.is_none_or(|t| t < self.tendons.len()));
        let mut data = [0.0; 11];
        data[..5].copy_from_slice(&polycoef);
        self.push_equality(EqualityKind::Tendon, tendon1, tendon2, data)
    }

    /// A motor pulling on tendon `t`: tension `gain · ctrl` (clamped). Returns its index in
    /// `Data::ctrl`.
    pub fn add_tendon_motor(&mut self, t: usize, gain: f64, force_limit: f64) -> usize {
        assert!(force_limit > 0.0, "force limit must be positive");
        let desc = ActuatorDesc {
            gain: [gain, 0.0, 0.0],
            forcerange: Some([-force_limit, force_limit]),
            ..Default::default()
        };
        self.add_actuator(Transmission::Tendon(t), desc)
    }

    /// A servo on tendon `t`'s length: `ctrl` is the target length.
    pub fn add_tendon_position_actuator(
        &mut self,
        t: usize,
        kp: f64,
        kd: f64,
        force_limit: f64,
    ) -> usize {
        assert!(kp > 0.0 && kd >= 0.0, "a servo needs kp > 0 and kd >= 0");
        assert!(force_limit > 0.0, "force limit must be positive");
        self.add_actuator(
            Transmission::Tendon(t),
            crate::physics::model::servo(kp, kd, force_limit),
        )
    }
}

/// World position of site `s` (MuJoCo's `site_xpos`) and its body.
fn site_xpos(model: &Model, data: &Data, s: usize) -> (Vec3, usize) {
    let b = model.sites.body[s];
    let r = quat_to_mat(data.xquat[b]);
    (add(mat_vec(&r, model.sites.pos[s]), data.xpos[b]), b)
}

/// Lengths, Jacobians and velocities of all tendons (`Data::ten_*`). Needs `fwd_position`
/// and `fwd_velocity`. Also fills the starting-pose values on first use.
pub fn tendon_kinematics(model: &Model, data: &mut Data) {
    let nt = model.tendons.len();
    if nt == 0 {
        return;
    }
    if data.ten_length0.len() != nt {
        (data.ten_length0, data.ten_invweight0) = tendon0(model);
    }
    lengths(model, data);
    for t in 0..nt {
        data.ten_velocity[t] = data.ten_j[t]
            .iter()
            .zip(&data.qvel)
            .map(|(j, v)| j * v)
            .sum();
    }
}

/// Length and `J M⁻¹ Jᵀ` (how easily the tendon moves: MuJoCo's `tendon_length0`,
/// `tendon_invweight0`) of each tendon at `qpos0`.
pub fn tendon0(model: &Model) -> (Vec<f64>, Vec<f64>) {
    let mut d = Data::new(model);
    d.qpos.copy_from_slice(&model.qpos0);
    fwd_position(model, &mut d);
    lengths(model, &mut d);
    mass_matrix(model, &mut d);
    d.qld.copy_from_slice(&d.qm);
    factor_mass_matrix(model, &mut d);
    let w = d
        .ten_j
        .iter()
        .map(|j| {
            let mut x = j.clone();
            solve_mass_matrix(model, &d.qld, &mut x);
            x.iter().zip(j).map(|(a, b)| a * b).sum()
        })
        .collect();
    (d.ten_length.clone(), w)
}

/// MuJoCo's `mj_tendon`: lengths, Jacobians and drawn paths.
pub(crate) fn lengths(model: &Model, data: &mut Data) {
    let nv = model.nv();
    let tn = &model.tendons;
    for t in 0..tn.len() {
        let mut len = 0.0;
        let mut jac = vec![0.0; nv];
        let mut strands: Vec<Vec<Vec3>> = Vec::new();
        let mut segments: Vec<([usize; 2], [Vec3; 2], f64)> = Vec::new();
        let path = &tn.path[t];
        if tn.is_fixed(t) {
            for e in path {
                if let PathElem::Joint { joint, coef } = *e {
                    len += coef * data.qpos[model.joints.qpos_adr[joint]];
                    jac[model.joints.dof_adr[joint]] += coef;
                }
            }
        } else {
            let mut divisor = 1.0;
            let mut strand: Vec<Vec3> = Vec::new();
            let mut j = 0;
            while j + 1 < path.len() {
                let s0 = match (&path[j], &path[j + 1]) {
                    (PathElem::Pulley { divisor: d }, _) => {
                        divisor = *d;
                        strands.push(std::mem::take(&mut strand));
                        j += 1;
                        continue;
                    }
                    (_, PathElem::Pulley { .. }) => {
                        j += 1;
                        continue;
                    }
                    (PathElem::Site(s), _) => *s,
                    _ => unreachable!("checked by add_spatial_tendon"),
                };
                let (p0, b0) = site_xpos(model, data, s0);
                if strand.is_empty() {
                    strand.push(p0);
                }
                // Site to site, maybe around a geom on the way.
                let (wrap, s1) = match &path[j + 1] {
                    PathElem::Site(s1) => (None, *s1),
                    PathElem::Geom {
                        body,
                        pos,
                        quat,
                        radius,
                        shape,
                        side,
                    } => {
                        let PathElem::Site(s1) = path[j + 2] else {
                            unreachable!("checked by add_spatial_tendon")
                        };
                        let r = quat_to_mat(data.xquat[*body]);
                        let gpos = add(mat_vec(&r, *pos), data.xpos[*body]);
                        let gmat = quat_to_mat(mul_quat(data.xquat[*body], *quat));
                        let x1 = site_xpos(model, data, s1).0;
                        let side = side.map(|s| site_xpos(model, data, s).0);
                        let w = wrap(p0, x1, gpos, &gmat, *radius, *shape, side);
                        (w.map(|w| (w, *body)), s1)
                    }
                    _ => unreachable!("checked by add_spatial_tendon"),
                };
                let (p1, b1) = site_xpos(model, data, s1);
                let (pts, bodies): (Vec<Vec3>, Vec<usize>) = match wrap {
                    None => {
                        len += dist(p0, p1) / divisor;
                        (vec![p0, p1], vec![b0, b1])
                    }
                    Some(((w0, w1, wlen), gb)) => {
                        len += (dist(p0, w0) + wlen + dist(w1, p1)) / divisor;
                        (vec![p0, w0, w1, p1], vec![b0, gb, gb, b1])
                    }
                };
                for k in 0..pts.len() - 1 {
                    if bodies[k] != bodies[k + 1] {
                        segments.push(([bodies[k], bodies[k + 1]], [pts[k], pts[k + 1]], divisor));
                        let dir = normalize3(sub(pts[k + 1], pts[k]));
                        segment(
                            model,
                            data,
                            [bodies[k], bodies[k + 1]],
                            [pts[k], pts[k + 1]],
                            dir,
                            divisor,
                            &mut jac,
                        );
                    }
                }
                strand.extend_from_slice(&pts[1..]);
                j += if matches!(path[j + 1], PathElem::Geom { .. }) {
                    2
                } else {
                    1
                };
            }
            strands.push(strand);
        }
        data.ten_length[t] = len;
        data.ten_j[t] = jac;
        data.ten_path[t] = strands;
        data.ten_segments[t] = segments;
    }
}

/// Add to `jac` how a straight piece from `p[0]` (on body `b[0]`) to `p[1]` (on `b[1]`)
/// lengthens along `dir` (MuJoCo's `tendonSegment`; DOFs moving both ends cancel and are
/// skipped).
fn segment(
    model: &Model,
    data: &Data,
    b: [usize; 2],
    p: [Vec3; 2],
    dir: Vec3,
    divisor: f64,
    jac: &mut [f64],
) {
    let inv = 1.0 / divisor;
    let mut da = [model.body_last_dof(b[0]), model.body_last_dof(b[1])];
    while da[0] != da[1] {
        let (side, dof) = if da[1] > da[0] {
            (1, da[1].unwrap())
        } else {
            (0, da[0].unwrap())
        };
        da[side] = model.dof_parent[dof];
        let c = &data.cdof[dof];
        let jp = add([c[3], c[4], c[5]], cross([c[0], c[1], c[2]], p[side]));
        let sgn = if side == 1 { 1.0 } else { -1.0 };
        jac[dof] += sgn * dot(jp, dir) * inv;
    }
}

fn dist(a: Vec3, b: Vec3) -> f64 {
    let d = sub(a, b);
    dot(d, d).sqrt()
}

/// MuJoCo's `mju_normalize3`.
fn normalize3(v: Vec3) -> Vec3 {
    let n = dot(v, v).sqrt();
    if n < MINVAL {
        [1.0, 0.0, 0.0]
    } else {
        scale(v, 1.0 / n)
    }
}

/// MuJoCo's `mju_normalize` for 2-vectors.
fn normalize2(v: [f64; 2]) -> [f64; 2] {
    let n = (v[0] * v[0] + v[1] * v[1]).sqrt();
    if n < MINVAL {
        [1.0, 0.0]
    } else {
        let inv = 1.0 / n;
        [v[0] * inv, v[1] * inv]
    }
}

/// MuJoCo's `mju_wrap`: the string from `x0` to `x1` around a sphere or cylinder at `xpos`
/// (orientation `xmat`): the two points where it touches, and the length along the surface;
/// `None` if it does not touch.
pub fn wrap(
    x0: Vec3,
    x1: Vec3,
    xpos: Vec3,
    xmat: &[f64; 9],
    radius: f64,
    shape: WrapShape,
    side: Option<Vec3>,
) -> Option<(Vec3, Vec3, f64)> {
    // The two sites in the shape's frame.
    let p = [
        mat_t_vec(xmat, sub(x0, xpos)),
        mat_t_vec(xmat, sub(x1, xpos)),
    ];
    if dot(p[0], p[0]).sqrt() < MINVAL || dot(p[1], p[1]).sqrt() < MINVAL {
        return None;
    }

    // The plane to solve in: through the sphere's centre and both sites, or across the
    // cylinder's axis.
    let axis = match shape {
        WrapShape::Sphere => {
            let a0 = normalize3(p[0]);
            let mut normal = cross(p[0], p[1]);
            let nrm = dot(normal, normal).sqrt();
            normal = normalize3(normal);
            if nrm < MINVAL {
                // Sites in line with the centre: any plane through them will do.
                let mut i = 0;
                if a0[1].abs() > a0[0].abs() && a0[1].abs() > a0[2].abs() {
                    i = 1;
                }
                if a0[2].abs() > a0[0].abs() && a0[2].abs() > a0[1].abs() {
                    i = 2;
                }
                let mut a1 = [1.0; 3];
                a1[i] = 0.0;
                normal = normalize3(cross(a0, a1));
            }
            [a0, normalize3(cross(normal, a0))]
        }
        WrapShape::Cylinder => [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
    };
    let d = [
        dot(p[0], axis[0]),
        dot(p[0], axis[1]),
        dot(p[1], axis[0]),
        dot(p[1], axis[1]),
    ];

    let mut s = [0.0; 3];
    let sd = side.map(|side| {
        s = mat_t_vec(xmat, sub(side, xpos));
        let v = normalize2([dot(s, axis[0]), dot(s, axis[1])]);
        [v[0] * radius, v[1] * radius]
    });
    let (wlen, pnt) = if sd.is_some() && dot(s, s).sqrt() < radius {
        wrap_inside(&d, radius)?
    } else {
        wrap_circle(&d, sd, radius)?
    };

    // Back to 3D, in the shape's frame.
    let mut res = [[0.0; 3]; 2];
    for (i, r) in res.iter_mut().enumerate() {
        *r = add(scale(axis[0], pnt[2 * i]), scale(axis[1], pnt[2 * i + 1]));
    }
    let mut wlen = wlen;
    if shape == WrapShape::Cylinder {
        // Rise along the axis in proportion to the distance travelled (a helix).
        let l0 = ((p[0][0] - res[0][0]).powi(2) + (p[0][1] - res[0][1]).powi(2)).sqrt();
        let l1 = ((p[1][0] - res[1][0]).powi(2) + (p[1][1] - res[1][1]).powi(2)).sqrt();
        let (pp0, pp1) = (p[0], p[1]);
        res[0][2] = pp0[2] + (pp1[2] - pp0[2]) * l0 / (l0 + wlen + l1);
        res[1][2] = pp0[2] + (pp1[2] - pp0[2]) * (l0 + wlen) / (l0 + wlen + l1);
        let height = (res[1][2] - res[0][2]).abs();
        wlen = (wlen * wlen + height * height).sqrt();
    }
    Some((
        add(mat_vec(xmat, res[0]), xpos),
        add(mat_vec(xmat, res[1]), xpos),
        wlen,
    ))
}

/// Do the 2D segments `p1→p2` and `p3→p4` cross? (MuJoCo's `is_intersect`.)
fn is_intersect(p1: [f64; 2], p2: [f64; 2], p3: [f64; 2], p4: [f64; 2]) -> bool {
    let u = [p2[0] - p1[0], p2[1] - p1[1]];
    let v = [p4[0] - p3[0], p4[1] - p3[1]];
    let det = v[1] * u[0] - v[0] * u[1];
    if det.abs() < MINVAL {
        return false;
    }
    let s = if det > 0.0 { 1.0 } else { -1.0 };
    let w = [p1[0] - p3[0], p1[1] - p3[1]];
    let d = [p2[0] - p4[0], p2[1] - p4[1]];
    let a0 = (v[0] * w[1] - v[1] * w[0]) * s;
    let a1 = (v[0] * d[1] - v[1] * d[0]) * s;
    let b0 = (u[0] * w[1] - u[1] * w[0]) * s;
    let b1 = (u[0] * d[1] - u[1] * d[0]) * s;
    a0 >= 0.0 && a1 < 0.0 && b0 >= 0.0 && b1 < 0.0
}

/// Arc length from `p0` to `p1` on the circle, the short way unless `ind` says otherwise.
fn length_circle(p0: [f64; 2], p1: [f64; 2], ind: bool, radius: f64) -> f64 {
    let cr = p0[1] * p1[0] - p0[0] * p1[1];
    let mut angle = cr.abs().atan2(p0[0] * p1[0] + p0[1] * p1[1]);
    if angle > 1e-6 && ((cr > 0.0 && ind) || (cr < 0.0 && !ind)) {
        angle = 2.0 * std::f64::consts::PI - angle;
    }
    radius * angle
}

/// Signed angle from `p` to `q` around the origin.
fn winding_angle(p: [f64; 2], q: [f64; 2]) -> f64 {
    (p[0] * q[1] - p[1] * q[0]).atan2(p[0] * q[0] + p[1] * q[1])
}

/// MuJoCo's `wrap_circle`: the string between the 2D points `end` around a circle at the
/// origin. Returns the arc length and the two tangent points.
fn wrap_circle(end: &[f64; 4], side: Option<[f64; 2]>, radius: f64) -> Option<(f64, [f64; 4])> {
    let e0 = [end[0], end[1]];
    let e1 = [end[2], end[3]];
    let sqlen0 = end[0] * end[0] + end[1] * end[1];
    let sqlen1 = end[2] * end[2] + end[3] * end[3];
    let sqrad = radius * radius;
    if sqlen0 < sqrad || sqlen1 < sqrad || radius < MINVAL {
        return None;
    }
    let dif = [end[2] - end[0], end[3] - end[1]];
    let dd = dif[0] * dif[0] + dif[1] * dif[1];
    if dd < MINVAL {
        return None;
    }
    let a = (-(dif[0] * end[0] + dif[1] * end[1]) / dd).clamp(0.0, 1.0);
    let tmp = [a * dif[0] + end[0], a * dif[1] + end[1]];
    let clear = tmp[0] * tmp[0] + tmp[1] * tmp[1] > sqrad;

    let (mut ccw, mut wside) = (false, 0.0);
    if let Some(sd) = side {
        wside = winding_angle(e0, sd) + winding_angle(sd, e1);
        if clear && (wside - winding_angle(e0, e1)).abs() < std::f64::consts::PI {
            return None;
        }
        ccw = wside > 0.0;
    } else if clear {
        return None;
    }

    let sqrt0 = (sqlen0 - sqrad).sqrt();
    let sqrt1 = (sqlen1 - sqrad).sqrt();
    let mut sol = [[[0.0; 2]; 2]; 2];
    let mut good = [0.0; 2];
    for i in 0..2 {
        let sgn = if i == 0 { 1.0 } else { -1.0 };
        sol[i][0][0] = (end[0] * sqrad + sgn * radius * end[1] * sqrt0) / sqlen0;
        sol[i][0][1] = (end[1] * sqrad - sgn * radius * end[0] * sqrt0) / sqlen0;
        sol[i][1][0] = (end[2] * sqrad - sgn * radius * end[3] * sqrt1) / sqlen1;
        sol[i][1][1] = (end[3] * sqrad + sgn * radius * end[2] * sqrt1) / sqlen1;
        let t = [sol[i][0][0] - sol[i][1][0], sol[i][0][1] - sol[i][1][1]];
        good[i] = -(t[0] * t[0] + t[1] * t[1]);
        if is_intersect(e0, sol[i][0], e1, sol[i][1]) {
            good[i] = -10000.0;
        }
    }
    let i = if side.is_some() {
        ccw as usize
    } else if good[0] > good[1] {
        0
    } else {
        1
    };
    let pnt = [sol[i][0][0], sol[i][0][1], sol[i][1][0], sol[i][1][1]];
    if is_intersect(e0, sol[i][0], e1, sol[i][1]) {
        return None;
    }
    let len = if side.is_some() {
        let arc = wside - winding_angle(e0, sol[i][0]) - winding_angle(sol[i][1], e1);
        radius * arc.abs()
    } else {
        length_circle(sol[i][0], sol[i][1], i == 1, radius)
    };
    Some((len, pnt))
}

/// MuJoCo's `wrap_inside`: the string touching the circle from the inside (side site in
/// the shape), at the one point where both pieces leave at equal angles. Length 0.
fn wrap_inside(end: &[f64; 4], radius: f64) -> Option<(f64, [f64; 4])> {
    const MAXITER: usize = 20;
    const TOL: f64 = 1e-6;
    let len0 = (end[0] * end[0] + end[1] * end[1]).sqrt();
    let len1 = (end[2] * end[2] + end[3] * end[3]).sqrt();
    let dif = [end[2] - end[0], end[3] - end[1]];
    let dd = dif[0] * dif[0] + dif[1] * dif[1];
    if len0 <= radius || len1 <= radius || radius < MINVAL || len0 < MINVAL || len1 < MINVAL {
        return None;
    }
    if dd > MINVAL {
        let a = -(dif[0] * end[0] + dif[1] * end[1]) / dd;
        if a > 0.0 && a < 1.0 {
            let t = [end[0] + a * dif[0], end[1] + a * dif[1]];
            if (t[0] * t[0] + t[1] * t[1]).sqrt() <= radius {
                return None;
            }
        }
    }
    // Fallback: the middle direction.
    let m = normalize2([0.5 * (end[0] + end[2]), 0.5 * (end[1] + end[3])]);
    let fallback = [m[0] * radius, m[1] * radius, m[0] * radius, m[1] * radius];

    let a = radius / len0;
    let b = radius / len1;
    let cos_g = (len0 * len0 + len1 * len1 - dd) / (2.0 * len0 * len1);
    if cos_g < -1.0 + MINVAL {
        return None;
    } else if cos_g > 1.0 - MINVAL {
        return Some((0.0, fallback));
    }
    let g = cos_g.acos();
    let mut phi = std::f64::consts::FRAC_PI_2;
    let mut z = phi.sin();
    let mut f = (a * z).asin() + (b * z).asin() - 2.0 * phi + g;
    if f > 0.0 {
        return Some((0.0, fallback));
    }
    let mut iter = 0;
    while iter < MAXITER && f.abs() > TOL {
        let df = phi.cos()
            * (a / (1.0 - z * z * a * a).sqrt().max(MINVAL)
                + b / (1.0 - z * z * b * b).sqrt().max(MINVAL))
            - 2.0;
        if df > -MINVAL {
            return Some((0.0, fallback));
        }
        let phi1 = phi - f / df;
        if phi1 > phi {
            return Some((0.0, fallback));
        }
        phi = phi1;
        z = phi.sin();
        f = (a * z).asin() + (b * z).asin() - 2.0 * phi + g;
        if f > TOL {
            return Some((0.0, fallback));
        }
        iter += 1;
    }
    if iter >= MAXITER {
        return Some((0.0, fallback));
    }
    let (vec, ang) = if end[0] * end[3] - end[1] * end[2] > 0.0 {
        ([end[0], end[1]], phi - (a * z).asin())
    } else {
        ([end[2], end[3]], phi - (b * z).asin())
    };
    let v = normalize2(vec);
    let x = radius * (ang.cos() * v[0] - ang.sin() * v[1]);
    let y = radius * (ang.sin() * v[0] + ang.cos() * v[1]);
    Some((0.0, [x, y, x, y]))
}

/// Tendon springs and dampers into `qfrc_passive` (MuJoCo's `mj_passive`, tendon part).
/// How far tendon `t` is stretched past its spring's relaxed lengths (signed; 0 within).
pub(crate) fn spring_stretch(model: &Model, data: &Data, t: usize) -> f64 {
    let len = data.ten_length[t];
    let [lo, hi] = model.tendons.spring_length[t].unwrap_or([data.ten_length0[t]; 2]);
    if len > hi {
        len - hi
    } else if len < lo {
        len - lo
    } else {
        0.0
    }
}

pub(crate) fn passive(model: &Model, data: &mut Data) {
    let tn = &model.tendons;
    for t in 0..tn.len() {
        let spring = -spring_stretch(model, data, t) * tn.stiffness[t];
        let damper = -data.ten_velocity[t] * tn.damping[t];
        if spring != 0.0 || damper != 0.0 {
            for (d, j) in data.ten_j[t].iter().enumerate() {
                data.qfrc_passive[d] += j * spring + j * damper;
            }
        }
    }
}

#[cfg(feature = "planned")]
impl Model {
    /// **Coming soon** (feature `planned`): inertia felt along tendon `t` (kg for a length,
    /// MuJoCo's tendon `armature`): a motor's rotor driving the tendon through a spool.
    /// Plan: added to the mass matrix as `armature · Jᵀ J` with the tendon's Jacobian `J`,
    /// as MuJoCo, so a stiff tendon drive stays stable.
    pub fn set_tendon_armature(&mut self, t: usize, armature: f64) {
        let _ = (t, armature);
        crate::planned::not_yet("Model::set_tendon_armature")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::physics::model::{BodyDesc, Solver, WORLD};
    use crate::physics::sensor::SiteShape;
    use crate::{forward, step};

    fn link(m: &mut Model, parent: usize, pos: Vec3) -> usize {
        let b = m.add_body(
            "link",
            parent,
            BodyDesc {
                pos,
                mass: 1.0,
                ipos: [0.0, 0.0, -0.25],
                inertia: [0.02; 3],
                ..Default::default()
            },
        );
        m.add_joint(b, JointKind::Hinge, [0.0, 1.0, 0.0]);
        b
    }

    fn site(m: &mut Model, body: usize, pos: Vec3) -> usize {
        m.add_site(
            "s",
            body,
            pos,
            [1.0, 0.0, 0.0, 0.0],
            SiteShape::Sphere,
            [0.01; 3],
        )
    }

    #[test]
    fn fixed_tendon_spring_pulls_joints_together() {
        let mut m = Model::new(0.002);
        m.gravity = [0.0; 3];
        link(&mut m, WORLD, [0.0; 3]);
        link(&mut m, WORLD, [1.0, 0.0, 0.0]);
        let t = m.add_fixed_tendon("diff", &[(0, 1.0), (1, -1.0)]);
        m.tendons.stiffness[t] = 10.0;
        m.tendons.damping[t] = 1.0;
        let mut d = Data::new(&m);
        d.qpos[0] = 0.5;
        forward(&m, &mut d);
        // L = q0 − q1 = 0.5 away from its rest length 0: torques −5 and +5.
        assert!((d.ten_length[t] - 0.5).abs() < 1e-12);
        assert!((d.qfrc_passive[0] + 5.0).abs() < 1e-12);
        assert!((d.qfrc_passive[1] - 5.0).abs() < 1e-12);
        for _ in 0..3000 {
            step(&m, &mut d);
        }
        assert!((d.qpos[0] - d.qpos[1]).abs() < 1e-3, "{:?}", d.qpos);
    }

    #[test]
    fn spatial_length_pulley_and_jacobian() {
        let mut m = Model::new(0.002);
        let b = link(&mut m, WORLD, [0.0, 0.0, 1.0]);
        let w0 = site(&mut m, WORLD, [0.0, 0.0, 2.0]);
        let s1 = site(&mut m, b, [0.0, 0.0, -0.5]);
        let w1 = site(&mut m, WORLD, [1.0, 0.0, 0.5]);
        let t = m.add_spatial_tendon(
            "rope",
            vec![
                PathElem::Site(w0),
                PathElem::Site(s1),
                PathElem::Pulley { divisor: 2.0 },
                PathElem::Site(w1),
                PathElem::Site(s1),
            ],
        );
        let mut d = Data::new(&m);
        d.qpos[0] = 0.3;
        d.qvel[0] = 0.7;
        forward(&m, &mut d);
        let len = |d: &Data| d.ten_length[t];
        let l0 = len(&d);
        // Branch 1 counts fully, branch 2 half (two strands).
        assert_eq!(d.ten_path[t].len(), 2);
        // The Jacobian is the length's slope, and the velocity J·q̇.
        let h = 1e-6;
        let mut d2 = d.clone();
        d2.qpos[0] += h;
        forward(&m, &mut d2);
        let slope = (len(&d2) - l0) / h;
        assert!(
            (slope - d.ten_j[t][0]).abs() < 1e-5,
            "{slope} vs {}",
            d.ten_j[t][0]
        );
        assert!((d.ten_velocity[t] - 0.7 * d.ten_j[t][0]).abs() < 1e-12);
    }

    #[test]
    fn wrapping_around_a_sphere_is_longer_than_straight() {
        let mut m = Model::new(0.002);
        let a = site(&mut m, WORLD, [-1.0, 0.0, 0.0]);
        let b = site(&mut m, WORLD, [1.0, 0.0, 0.0]);
        let sphere = |side| PathElem::Geom {
            body: WORLD,
            pos: [0.0; 3],
            quat: [1.0, 0.0, 0.0, 0.0],
            radius: 0.5,
            shape: WrapShape::Sphere,
            side,
        };
        let up = site(&mut m, WORLD, [0.0, 0.0, 1.0]);
        let t = m.add_spatial_tendon(
            "over",
            vec![PathElem::Site(a), sphere(Some(up)), PathElem::Site(b)],
        );
        let mut d = Data::new(&m);
        forward(&m, &mut d);
        // Two tangents of length √(1² − 0.5²), and the arc between the tangent points,
        // which sit acos(0.5) from each site's direction: 2·√0.75 + 0.5·(π − 2·acos 0.5).
        let exact = 2.0 * 0.75f64.sqrt() + 0.5 * (std::f64::consts::PI - 2.0 * 0.5f64.acos());
        assert!(
            (d.ten_length[t] - exact).abs() < 1e-12,
            "{}",
            d.ten_length[t]
        );
        // It goes over the top, where the side site is.
        assert!(d.ten_path[t][0].iter().all(|p| p[2] >= -1e-12));
    }

    #[test]
    fn tendon_motor_and_limit() {
        let mut m = Model::new(0.002);
        m.solver = Solver::Constraint(Default::default());
        m.gravity = [0.0; 3];
        link(&mut m, WORLD, [0.0; 3]);
        let t = m.add_fixed_tendon("t", &[(0, 2.0)]);
        m.tendons.range[t] = Some([-0.2, 0.2]);
        let u = m.add_tendon_motor(t, 1.0, 10.0);
        let mut d = Data::new(&m);
        d.ctrl[u] = 0.5;
        forward(&m, &mut d);
        // Tension 0.5 through J = 2: torque 1 on the joint.
        assert!((d.qfrc_actuator[0] - 1.0).abs() < 1e-12);
        for _ in 0..2000 {
            step(&m, &mut d);
        }
        // Stopped by the limit at L = 2q = 0.2.
        assert!((d.ten_length[t] - 0.2).abs() < 0.01, "{}", d.ten_length[t]);
    }
}

