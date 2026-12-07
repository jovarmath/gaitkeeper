//! Fluid forces: drag, lift and added mass for bodies moving through air or water, as in
//! MuJoCo (`engine_passive.c`, MuJoCo 4.1). Turned on by a fluid `density` and/or
//! `viscosity` (`Model::fluid`); the medium may move (`wind`).
//!
//! Two models, chosen per body:
//! - **Inertia box** (default): the body is replaced by the box with the same mass and
//!   inertia, which gets linear (Stokes) viscous drag and quadratic drag on each face.
//! - **Ellipsoid**: when any of its geoms has `fluidshape="ellipsoid"`, each such geom is
//!   an ellipsoid (semi-axes from its size) with blunt and slender drag, angular drag,
//!   Kutta lift (wings), Magnus lift (spinning balls) and added mass (the fluid carried
//!   along), each scaled by the geom's coefficients.
//!
//! Forces go into `qfrc_passive` (and `Data::qfrc_fluid`). With the implicitfast
//! integrator their velocity derivatives are taken implicitly too, as MuJoCo does, so
//! strong drag (water) stays stable at ordinary time steps.
//!
//! `tests/mujoco_match.rs` checks both models, wind and all three integrators against
//! MuJoCo 4.1 (`tests/fixtures/fluid*.xml`): forces to rounding error, trajectories to 1e-13.
//! In MJCF: `<option density=".." viscosity=".." wind=".."/>` and, per geom,
//! `fluidshape="ellipsoid"` with optional `fluidcoef`. In code:
//!
//! ```
//! use gaitkeeper::physics::fluid::{FluidEllipsoid, FLUIDCOEF};
//! use gaitkeeper::{BodyDesc, JointKind, Model, WORLD};
//!
//! let mut model = Model::new(0.002);
//! model.fluid.density = 1000.0; // water
//! model.fluid.viscosity = 0.0009;
//! let fish = model.add_body("fish", WORLD, BodyDesc { mass: 1.0, inertia: [1e-3, 4e-3, 4e-3], ..Default::default() });
//! model.add_joint(fish, JointKind::Free, [0.0, 0.0, 1.0]);
//! // A 30 × 8 × 5 cm ellipsoid body: drag, lift and added mass from its shape.
//! let one = [1.0, 0.0, 0.0, 0.0];
//! model.fluid.ellipsoids.push(FluidEllipsoid::new(fish, [0.0; 3], one, [0.15, 0.04, 0.025], FLUIDCOEF));
//! ```

use crate::math::{Vec3, add, cross, dot, quat_mul, quat_rotate, scale, sub};
use crate::physics::model::GeomShape;
use crate::{Data, Model};
use std::f64::consts::PI;

const MINVAL: f64 = 1e-15;
const BOUND_EPS: f64 = 1e-14;

/// The fluid the world is immersed in. All zero (the default): no fluid forces.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Fluid {
    /// kg/m³ (air ≈ 1.2, water ≈ 1000): quadratic drag, lift, added mass.
    pub density: f64,
    /// Pa·s (air ≈ 1.8e-5, water ≈ 0.0009): linear drag.
    pub viscosity: f64,
    /// Velocity of the medium, m/s (world frame).
    pub wind: Vec3,
    /// Geoms using the ellipsoid model (MuJoCo's `fluidshape="ellipsoid"`).
    pub ellipsoids: Vec<FluidEllipsoid>,
}

impl Fluid {
    pub fn is_on(&self) -> bool {
        self.density != 0.0 || self.viscosity != 0.0
    }
}

/// A geom in the ellipsoid model, with MuJoCo's `fluidcoef` and the added mass and
/// inertia of its ellipsoid (MuJoCo's `geom_fluid`).
#[derive(Clone, Debug, PartialEq)]
pub struct FluidEllipsoid {
    /// The body it moves with, and its frame there (the ellipsoid's axes are its x, y, z).
    pub body: usize,
    pub pos: Vec3,
    pub quat: [f64; 4],
    /// Scales all its forces (1; 0 turns the geom off).
    pub interaction: f64,
    pub blunt_drag: f64,
    pub slender_drag: f64,
    pub angular_drag: f64,
    pub kutta_lift: f64,
    pub magnus_lift: f64,
    pub virtual_mass: Vec3,
    pub virtual_inertia: Vec3,
    pub semiaxes: Vec3,
}

/// MuJoCo's default `fluidcoef`: blunt drag, slender drag, angular drag, Kutta lift,
/// Magnus lift.
pub const FLUIDCOEF: [f64; 5] = [0.5, 0.25, 1.5, 1.0, 1.0];

/// Semi-axes of the ellipsoid standing in for a geom (MuJoCo's `mju_geomSemiAxes`).
pub fn semiaxes(shape: &GeomShape) -> Vec3 {
    match shape {
        GeomShape::Sphere { radius } => [*radius; 3],
        GeomShape::Capsule {
            radius,
            half_length,
        } => [*radius, *radius, half_length + radius],
        GeomShape::Cylinder {
            radius,
            half_length,
        } => [*radius, *radius, *half_length],
        GeomShape::Ellipsoid { radii } => *radii,
        GeomShape::Box { half } => *half,
        GeomShape::Mesh(m) => m.box_half,
        GeomShape::Heightfield { .. } | GeomShape::HField(_) | GeomShape::Plane { .. } => [0.0; 3],
        #[cfg(feature = "planned")]
        _ => crate::planned::not_yet("SDF geoms"),
    }
}

impl FluidEllipsoid {
    /// The ellipsoid model for a geom with these semi-axes (see `semiaxes`) at `pos`,
    /// `quat` on `body`, with coefficients `coef` (`FLUIDCOEF` by default): added mass and
    /// inertia as MuJoCo's `setFluid`.
    pub fn new(body: usize, pos: Vec3, quat: [f64; 4], s: Vec3, coef: [f64; 5]) -> Self {
        let [dx, dy, dz] = s;
        let volume = 4.0 / 3.0 * PI * dx * dy * dz;
        let kx = added_mass_kappa(dx, dy, dz);
        let ky = added_mass_kappa(dy, dz, dx);
        let kz = added_mass_kappa(dz, dx, dy);
        let yz = dy * dy - dz * dz;
        let zx = dz * dz - dx * dx;
        let xy = dx * dx - dy * dy;
        let ixf = yz * yz * (kz - ky).abs()
            / BOUND_EPS.max((2.0 * yz + (dy * dy + dz * dz) * (ky - kz)).abs());
        let iyf = zx * zx * (kx - kz).abs()
            / BOUND_EPS.max((2.0 * zx + (dz * dz + dx * dx) * (kz - kx)).abs());
        let izf = xy * xy * (ky - kx).abs()
            / BOUND_EPS.max((2.0 * xy + (dx * dx + dy * dy) * (kx - ky)).abs());
        Self {
            body,
            pos,
            quat,
            interaction: 1.0,
            blunt_drag: coef[0],
            slender_drag: coef[1],
            angular_drag: coef[2],
            kutta_lift: coef[3],
            magnus_lift: coef[4],
            virtual_mass: [
                volume * kx / BOUND_EPS.max(2.0 - kx),
                volume * ky / BOUND_EPS.max(2.0 - ky),
                volume * kz / BOUND_EPS.max(2.0 - kz),
            ],
            virtual_inertia: [volume * ixf / 5.0, volume * iyf / 5.0, volume * izf / 5.0],
            semiaxes: s,
        }
    }
}

/// Added-mass coefficient of an ellipsoid with semi-axes (dx, dy, dz) along x: MuJoCo's
/// 15-point Gauss-Kronrod quadrature of ∫₀^∞ dx·dy·dz / √((dx²+l)³ (dy²+l)(dz²+l)) dl.
fn added_mass_kappa(dx: f64, dy: f64, dz: f64) -> f64 {
    const W: [f64; 15] = [
        0.01146766, 0.03154605, 0.05239501, 0.07032663, 0.08450236, 0.09517529, 0.10221647,
        0.10474107, 0.10221647, 0.09517529, 0.08450236, 0.07032663, 0.05239501, 0.03154605,
        0.01146766,
    ];
    const L: [f64; 15] = [
        7.865151709349917e-08,
        1.7347976913907274e-05,
        0.0003548008144506193,
        0.002846636252924549,
        0.014094260903596077,
        0.053063261727396636,
        0.17041978741317773,
        0.5,
        1.4036301548686991,
        3.9353484827022642,
        11.644841677041734,
        39.53187807410903,
        177.5711362220801,
        1429.4772912937397,
        54087.416549217705,
    ];
    const D: [f64; 15] = [
        5.538677720489877e-05,
        0.002080868285293228,
        0.016514126520723166,
        0.07261900344370877,
        0.23985243401862602,
        0.6868318249020725,
        1.8551129519182894,
        5.0,
        14.060031152313941,
        43.28941239611009,
        156.58546376397112,
        747.9826085305024,
        5827.4042950027115,
        116754.0197944512,
        25482945.327264845,
    ];
    let (ix, iy, iz) = (1.0 / (dx * dx), 1.0 / (dy * dy), 1.0 / (dz * dz));
    let scale = (dx * dx * dx * dy * dz).powf(0.4);
    let mut kappa = 0.0;
    for i in 0..15 {
        let l = scale * L[i];
        let denom = (1.0 + l * ix) * ((1.0 + l * ix) * (1.0 + l * iy) * (1.0 + l * iz)).sqrt();
        kappa += scale * D[i] / denom * W[i];
    }
    kappa * ix
}

/// 3×3 rotation of a quaternion, row-major (`r[3i+j]`).
fn mat(q: [f64; 4]) -> [f64; 9] {
    crate::collision::narrowphase::quat_to_mat(q)
}

/// `Rᵀ v`.
fn mul_t(r: &[f64; 9], v: Vec3) -> Vec3 {
    [
        r[0] * v[0] + r[3] * v[1] + r[6] * v[2],
        r[1] * v[0] + r[4] * v[1] + r[7] * v[2],
        r[2] * v[0] + r[5] * v[1] + r[8] * v[2],
    ]
}

/// `R v`.
fn mul(r: &[f64; 9], v: Vec3) -> Vec3 {
    [
        r[0] * v[0] + r[1] * v[1] + r[2] * v[2],
        r[3] * v[0] + r[4] * v[1] + r[5] * v[2],
        r[6] * v[0] + r[7] * v[1] + r[8] * v[2],
    ]
}

fn norm(v: Vec3) -> f64 {
    dot(v, v).sqrt()
}

/// A frame on a body where fluid forces act: the body's inertia frame, or a geom's.
pub(crate) struct Site {
    body: usize,
    pos: Vec3,
    rot: [f64; 9],
}

impl Site {
    fn inertial(model: &Model, data: &Data, b: usize) -> Self {
        Self {
            body: b,
            pos: data.xipos[b],
            rot: mat(quat_mul(data.xquat[b], model.bodies.iquat[b])),
        }
    }

    fn ellipsoid(data: &Data, e: &FluidEllipsoid) -> Self {
        let b = e.body;
        Self {
            body: b,
            pos: add(data.xpos[b], quat_rotate(data.xquat[b], e.pos)),
            rot: mat(quat_mul(data.xquat[b], e.quat)),
        }
    }

    /// DOFs moving the site, and for each the 6 local-frame Jacobian entries
    /// (rotation, then translation of the site's point).
    fn jacobian(&self, model: &Model, data: &Data) -> (Vec<usize>, Vec<[f64; 6]>) {
        let mut dofs = Vec::new();
        let mut cols = Vec::new();
        let mut d = model.body_last_dof(self.body);
        while let Some(i) = d {
            let c = &data.cdof[i];
            let ang = [c[0], c[1], c[2]];
            let lin = add([c[3], c[4], c[5]], cross(ang, self.pos));
            let (a, l) = (mul_t(&self.rot, ang), mul_t(&self.rot, lin));
            dofs.push(i);
            cols.push([a[0], a[1], a[2], l[0], l[1], l[2]]);
            d = model.dof_parent[i];
        }
        (dofs, cols)
    }

    /// Velocity relative to the medium in the local frame: [angular, linear].
    fn velocity(&self, model: &Model, cols: &[[f64; 6]], dofs: &[usize], qvel: &[f64]) -> [f64; 6] {
        let mut v = [0.0; 6];
        for (c, &d) in cols.iter().zip(dofs) {
            for k in 0..6 {
                v[k] += c[k] * qvel[d];
            }
        }
        let w = mul_t(&self.rot, model.fluid.wind);
        [v[0], v[1], v[2], v[3] - w[0], v[4] - w[1], v[5] - w[2]]
    }

    /// Velocity relative to the medium in the local frame, [angular, linear], from the
    /// body's `cvel` (as MuJoCo's `mj_objectVelocity`).
    fn local_velocity(&self, model: &Model, data: &Data) -> [f64; 6] {
        let c = &data.cvel[self.body];
        let ang = [c[0], c[1], c[2]];
        let lin = sub(
            add([c[3], c[4], c[5]], cross(ang, self.pos)),
            model.fluid.wind,
        );
        let (a, l) = (mul_t(&self.rot, ang), mul_t(&self.rot, lin));
        [a[0], a[1], a[2], l[0], l[1], l[2]]
    }

    /// Add a local-frame wrench at the site to `w`, a world wrench about the origin.
    fn add_to(&self, w: &mut [f64; 6], local: [f64; 6]) {
        let t = mul(&self.rot, [local[0], local[1], local[2]]);
        let f = mul(&self.rot, [local[3], local[4], local[5]]);
        let t = add(t, cross(self.pos, f));
        for k in 0..3 {
            w[k] += t[k];
            w[3 + k] += f[k];
        }
    }
}

/// Which model a body uses: `None` (no fluid force: massless), inertia box, or the listed
/// ellipsoid geoms.
fn body_model(model: &Model, b: usize) -> Option<Vec<&FluidEllipsoid>> {
    if model.bodies.mass[b] < MINVAL {
        return None;
    }
    Some(
        model
            .fluid
            .ellipsoids
            .iter()
            .filter(|e| e.body == b && e.interaction != 0.0)
            .collect(),
    )
}

/// Side lengths of the box with the body's mass and inertia (MuJoCo's inertia box).
fn inertia_box(model: &Model, b: usize) -> Vec3 {
    let i = model.bodies.inertia[b];
    let m = model.bodies.mass[b];
    [
        (MINVAL.max(i[1] + i[2] - i[0]) / m * 6.0).sqrt(),
        (MINVAL.max(i[0] + i[2] - i[1]) / m * 6.0).sqrt(),
        (MINVAL.max(i[0] + i[1] - i[2]) / m * 6.0).sqrt(),
    ]
}

/// Compute `data.qfrc_fluid` and add it to `qfrc_passive`. Needs positions and `cdof`.
pub fn forces(model: &Model, data: &mut Data) {
    data.qfrc_fluid.fill(0.0);
    let fl = &model.fluid;
    if !fl.is_on() {
        return;
    }
    let nb = model.nbody();
    // Each body's wrench from the fluid, world frame, about the world origin: [torque;
    // force]. Bodies with ellipsoids use those, the others their inertia box.
    let mut wrench = vec![[0.0; 6]; nb];
    let mut has_ell = vec![false; nb];
    for e in fl.ellipsoids.iter().filter(|e| e.interaction != 0.0) {
        has_ell[e.body] = true;
    }
    let massive = |b: usize| model.bodies.mass[b] >= MINVAL;
    for b in (1..nb).filter(|&b| massive(b) && !has_ell[b]) {
        let bx = inertia_box(model, b);
        let site = Site::inertial(model, data, b);
        let v = site.local_velocity(model, data);
        let mut f = [0.0; 6];
        if fl.viscosity > 0.0 {
            let diam = (bx[0] + bx[1] + bx[2]) / 3.0;
            for k in 0..3 {
                f[k] = -PI * diam * diam * diam * fl.viscosity * v[k];
                f[3 + k] = -3.0 * PI * diam * fl.viscosity * v[3 + k];
            }
        }
        if fl.density > 0.0 {
            let rho = fl.density;
            f[3] -= 0.5 * rho * bx[1] * bx[2] * v[3].abs() * v[3];
            f[4] -= 0.5 * rho * bx[0] * bx[2] * v[4].abs() * v[4];
            f[5] -= 0.5 * rho * bx[0] * bx[1] * v[5].abs() * v[5];
            let p4 = |x: f64| (x * x) * (x * x);
            f[0] -= rho * bx[0] * (p4(bx[1]) + p4(bx[2])) * v[0].abs() * v[0] / 64.0;
            f[1] -= rho * bx[1] * (p4(bx[0]) + p4(bx[2])) * v[1].abs() * v[1] / 64.0;
            f[2] -= rho * bx[2] * (p4(bx[0]) + p4(bx[1])) * v[2].abs() * v[2] / 64.0;
        }
        site.add_to(&mut wrench[b], f);
    }
    for e in fl
        .ellipsoids
        .iter()
        .filter(|e| e.interaction != 0.0 && massive(e.body))
    {
        let site = Site::ellipsoid(data, e);
        let v = site.local_velocity(model, data);
        let mut f = [0.0; 6];
        added_mass_forces(&v, fl.density, e, &mut f);
        viscous_forces(&v, fl.density, fl.viscosity, e, &mut f);
        for x in &mut f {
            *x *= e.interaction;
        }
        site.add_to(&mut wrench[e.body], f);
    }
    // Subtree sums (parents come before their children), then each DOF's share.
    for b in (1..nb).rev() {
        if let Some(p) = model.bodies.parent[b] {
            let w = wrench[b];
            for (x, y) in wrench[p].iter_mut().zip(w) {
                *x += y;
            }
        }
    }
    for i in 0..model.nv() {
        let (c, w) = (&data.cdof[i], &wrench[model.dof_body[i]]);
        data.qfrc_fluid[i] = (0..6).map(|k| c[k] * w[k]).sum();
    }
    for (p, f) in data.qfrc_passive.iter_mut().zip(&data.qfrc_fluid) {
        *p += f;
    }
}

/// MuJoCo's `mj_addedMassForces` (without the acceleration term, which MuJoCo leaves out).
fn added_mass_forces(v: &[f64; 6], rho: f64, e: &FluidEllipsoid, f: &mut [f64; 6]) {
    let ang = [v[0], v[1], v[2]];
    let lin = [v[3], v[4], v[5]];
    let vm = e.virtual_mass;
    let vi = e.virtual_inertia;
    let p = [
        rho * vm[0] * lin[0],
        rho * vm[1] * lin[1],
        rho * vm[2] * lin[2],
    ];
    let l = [
        rho * vi[0] * ang[0],
        rho * vi[1] * ang[1],
        rho * vi[2] * ang[2],
    ];
    let force = cross(p, ang);
    let t1 = cross(p, lin);
    let t2 = cross(l, ang);
    for k in 0..3 {
        f[k] += t1[k] + t2[k];
        f[3 + k] += force[k];
    }
}

/// Shape quantities shared by the forces and their derivatives.
struct Shape {
    d_max: f64,
    d_mid: f64,
    volume: f64,
    a_max: f64,
    /// Semi-axes over `d_max`.
    s: Vec3,
}

fn shape(size: Vec3) -> Shape {
    let d_max = size[0].max(size[1]).max(size[2]);
    let d_min = size[0].min(size[1]).min(size[2]);
    let d_mid = size[0] + size[1] + size[2] - d_max - d_min;
    let inv = if d_max > MINVAL { 1.0 / d_max } else { 0.0 };
    Shape {
        d_max,
        d_mid,
        volume: 4.0 / 3.0 * PI * size[0] * size[1] * size[2],
        a_max: PI * d_max * d_mid,
        s: scale(size, inv),
    }
}

/// `8/15 π d_dir max(d_other)⁴`.
fn max_moment(size: Vec3, dir: usize) -> f64 {
    let (d0, d1, d2) = (size[dir], size[(dir + 1) % 3], size[(dir + 2) % 3]);
    let m = d1.max(d2);
    8.0 / 15.0 * PI * d0 * (m * m) * (m * m)
}

/// Angular drag coefficients per axis.
fn mom_coef(size: Vec3, sh: &Shape, e: &FluidEllipsoid) -> Vec3 {
    let i_max = 8.0 / 15.0 * PI * sh.d_mid * sh.d_max.powi(4);
    std::array::from_fn(|k| {
        let ii = max_moment(size, k);
        e.angular_drag * ii + e.slender_drag * (i_max - ii)
    })
}

/// MuJoCo's `mj_viscousForces`: Magnus and Kutta lift, linear and quadratic drag.
fn viscous_forces(v: &[f64; 6], rho: f64, mu: f64, e: &FluidEllipsoid, f: &mut [f64; 6]) {
    let size = e.semiaxes;
    let ang = [v[0], v[1], v[2]];
    let lin = [v[3], v[4], v[5]];
    let sh = shape(size);
    let magnus = scale(cross(ang, lin), e.magnus_lift * rho * sh.volume);

    let speed = norm(lin);
    let inv_speed = if speed > MINVAL { 1.0 / speed } else { 0.0 };
    let u = scale(lin, inv_speed);
    let s = sh.s;
    let a_raw = (s[1] * s[2]).powi(2);
    let b_raw = (s[2] * s[0]).powi(2);
    let c_raw = (s[0] * s[1]).powi(2);
    let proj_num = a_raw * u[0] * u[0] + b_raw * u[1] * u[1] + c_raw * u[2] * u[2];
    let inv_pn = if proj_num > MINVAL {
        1.0 / proj_num
    } else {
        0.0
    };
    let (a, b, c) = (a_raw * inv_pn, b_raw * inv_pn, c_raw * inv_pn);
    let proj_denom = a * a * u[0] * u[0] + b * b * u[1] * u[1] + c * c * u[2] * u[2];
    let a_proj = PI * sh.d_max * sh.d_max * (proj_num * proj_denom).sqrt();
    let nrm = [a * u[0], b * u[1], c * u[2]];
    let cos_alpha = if proj_denom > MINVAL {
        1.0 / proj_denom
    } else {
        0.0
    };
    let circ = scale(cross(nrm, lin), e.kutta_lift * rho * cos_alpha * a_proj);
    let kutta = cross(circ, lin);

    let eq_d = 2.0 / 3.0 * (size[0] + size[1] + size[2]);
    let lin_force = 3.0 * PI * eq_d;
    let lin_torque = PI * eq_d * eq_d * eq_d;
    let mc = mom_coef(size, &sh, e);
    let mom_visc = [ang[0] * mc[0], ang[1] * mc[1], ang[2] * mc[2]];
    let drag_lin = mu * lin_force
        + rho * speed * (a_proj * e.blunt_drag + e.slender_drag * (sh.a_max - a_proj));
    let drag_ang = mu * lin_torque + rho * norm(mom_visc);
    for k in 0..3 {
        f[k] -= drag_ang * ang[k];
        f[3 + k] += magnus[k] + kutta[k] - drag_lin * lin[k];
    }
}

// ---------------------------------------------------------------------------------------
// Velocity derivatives (MuJoCo's `mjd_inertiaBoxFluid` / `mjd_ellipsoidFluid`), for the
// implicitfast integrator. Each piece is `∂(Jᵀf)/∂q̇ = Jᵀ B J` with `B = ∂f/∂v` in the
// site's frame, `f` and `v` ordered [angular, linear], `B` row-major.

/// One body's (or geom's) contribution: the DOFs moving it, their local Jacobian columns,
/// and `B`.
pub(crate) struct Piece {
    pub body: usize,
    pub dofs: Vec<usize>,
    pub cols: Vec<[f64; 6]>,
    pub b: [[f64; 6]; 6],
}

impl Piece {
    /// `(Jᵀ B J)[i][j]` for the DOFs at positions `i`, `j` of `dofs`.
    pub fn entry(&self, i: usize, j: usize) -> f64 {
        let (ci, cj) = (&self.cols[i], &self.cols[j]);
        let mut s = 0.0;
        for r in 0..6 {
            if ci[r] == 0.0 {
                continue;
            }
            let mut t = 0.0;
            for c in 0..6 {
                t += self.b[r][c] * cj[c];
            }
            s += ci[r] * t;
        }
        s
    }
}

/// Every piece of `∂ qfrc_fluid / ∂ q̇`. `symmetrize(root_body)` says whether to keep only
/// the symmetric part of an ellipsoid's `B` (MuJoCo does under implicitfast, except for
/// free rigid bodies, which are solved on their own).
pub(crate) fn derivative_pieces(
    model: &Model,
    data: &Data,
    symmetrize: impl Fn(usize) -> bool,
) -> Vec<Piece> {
    let fl = &model.fluid;
    let mut out = Vec::new();
    if !fl.is_on() {
        return out;
    }
    for body in 1..model.nbody() {
        let Some(ells) = body_model(model, body) else {
            continue;
        };
        if ells.is_empty() {
            let bx = inertia_box(model, body);
            let site = Site::inertial(model, data, body);
            let (dofs, cols) = site.jacobian(model, data);
            let v = site.velocity(model, &cols, &dofs, &data.qvel);
            let mut diag = [0.0; 6];
            if fl.viscosity > 0.0 {
                let diam = (bx[0] + bx[1] + bx[2]) / 3.0;
                for k in 0..3 {
                    diag[k] += -PI * diam * diam * diam * fl.viscosity;
                    diag[3 + k] += -3.0 * PI * diam * fl.viscosity;
                }
            }
            if fl.density > 0.0 {
                let rho = fl.density;
                let p4 = |x: f64| (x * x) * (x * x);
                diag[0] += -rho * bx[0] * (p4(bx[1]) + p4(bx[2])) * 2.0 * v[0].abs() / 64.0;
                diag[1] += -rho * bx[1] * (p4(bx[0]) + p4(bx[2])) * 2.0 * v[1].abs() / 64.0;
                diag[2] += -rho * bx[2] * (p4(bx[0]) + p4(bx[1])) * 2.0 * v[2].abs() / 64.0;
                diag[3] += -0.5 * rho * bx[1] * bx[2] * 2.0 * v[3].abs();
                diag[4] += -0.5 * rho * bx[0] * bx[2] * 2.0 * v[4].abs();
                diag[5] += -0.5 * rho * bx[0] * bx[1] * 2.0 * v[5].abs();
            }
            let mut b = [[0.0; 6]; 6];
            for k in 0..6 {
                b[k][k] = diag[k];
            }
            out.push(Piece {
                body,
                dofs,
                cols,
                b,
            });
        } else {
            let sym = symmetrize(body);
            for e in ells {
                let site = Site::ellipsoid(data, e);
                let (dofs, cols) = site.jacobian(model, data);
                let v = site.velocity(model, &cols, &dofs, &data.qvel);
                let mut b = [[0.0; 6]; 6];
                magnus_derivative(&mut b, &v, fl.density, e);
                quadrant(&mut b, &kutta_derivative(&v, fl.density, e), 1, 1);
                quadrant(
                    &mut b,
                    &drag_derivative(&v, fl.density, fl.viscosity, e),
                    1,
                    1,
                );
                quadrant(
                    &mut b,
                    &torque_derivative(&v, fl.density, fl.viscosity, e),
                    0,
                    0,
                );
                added_mass_derivative(&mut b, &v, fl.density, e);
                if sym {
                    for r in 0..6 {
                        for c in 0..r {
                            let m = 0.5 * (b[r][c] + b[c][r]);
                            b[r][c] = m;
                            b[c][r] = m;
                        }
                    }
                }
                out.push(Piece {
                    body,
                    dofs,
                    cols,
                    b,
                });
            }
        }
    }
    out
}

/// Add the 3×3 `d` (row-major) to block (`row`, `col`) of `b`.
fn quadrant(b: &mut [[f64; 6]; 6], d: &[f64; 9], row: usize, col: usize) {
    for i in 0..3 {
        for j in 0..3 {
            b[3 * row + i][3 * col + j] += d[3 * i + j];
        }
    }
}

/// `∂(a×b)/∂a` and `∂(a×b)/∂b`, row-major.
fn d_cross(a: Vec3, b: Vec3) -> ([f64; 9], [f64; 9]) {
    (
        [0.0, b[2], -b[1], -b[2], 0.0, b[0], b[1], -b[0], 0.0],
        [0.0, -a[2], a[1], a[2], 0.0, -a[0], -a[1], a[0], 0.0],
    )
}

fn added_mass_derivative(b: &mut [[f64; 6]; 6], v: &[f64; 6], rho: f64, e: &FluidEllipsoid) {
    let ang = [v[0], v[1], v[2]];
    let lin = [v[3], v[4], v[5]];
    let (vm, vi) = (e.virtual_mass, e.virtual_inertia);
    let p = [
        rho * vm[0] * lin[0],
        rho * vm[1] * lin[1],
        rho * vm[2] * lin[2],
    ];
    let l = [
        rho * vi[0] * ang[0],
        rho * vi[1] * ang[1],
        rho * vi[2] * ang[2],
    ];
    let scale_cols = |d: &mut [f64; 9], s: Vec3| {
        for (i, x) in d.iter_mut().enumerate() {
            *x *= rho * s[i % 3];
        }
    };
    // torque += l × ω
    let (mut da, db) = d_cross(l, ang);
    quadrant(b, &db, 0, 0);
    scale_cols(&mut da, vi);
    quadrant(b, &da, 0, 0);
    // torque += p × v
    let (mut da, db) = d_cross(p, lin);
    quadrant(b, &db, 0, 1);
    scale_cols(&mut da, vm);
    quadrant(b, &da, 0, 1);
    // force += p × ω
    let (mut da, db) = d_cross(p, ang);
    quadrant(b, &db, 1, 0);
    scale_cols(&mut da, vm);
    quadrant(b, &da, 1, 1);
}

fn magnus_derivative(b: &mut [[f64; 6]; 6], v: &[f64; 6], rho: f64, e: &FluidEllipsoid) {
    let sh = shape(e.semiaxes);
    let k = e.magnus_lift * rho * sh.volume;
    let lin = [k * v[3], k * v[4], k * v[5]];
    let ang = [k * v[0], k * v[1], k * v[2]];
    let (d_ang, d_lin) = d_cross(ang, lin);
    quadrant(b, &d_ang, 1, 0);
    quadrant(b, &d_lin, 1, 1);
}

/// Unit velocity and the projection quantities `(x, y, z, a, b, c, proj_num, proj_denom)`.
fn projection(v: &[f64; 6], s: Vec3) -> (f64, [f64; 3], [f64; 3], f64, f64) {
    let n = norm([v[3], v[4], v[5]]);
    let inv = if n > MINVAL { 1.0 / n } else { 0.0 };
    let u = [v[3] * inv, v[4] * inv, v[5] * inv];
    let a_raw = (s[1] * s[2]).powi(2);
    let b_raw = (s[2] * s[0]).powi(2);
    let c_raw = (s[0] * s[1]).powi(2);
    let pn = a_raw * u[0] * u[0] + b_raw * u[1] * u[1] + c_raw * u[2] * u[2];
    let ipn = if pn > MINVAL { 1.0 / pn } else { 0.0 };
    let abc = [a_raw * ipn, b_raw * ipn, c_raw * ipn];
    let pd = abc[0] * abc[0] * u[0] * u[0]
        + abc[1] * abc[1] * u[1] * u[1]
        + abc[2] * abc[2] * u[2] * u[2];
    (n, u, abc, pn, pd)
}

fn torque_derivative(v: &[f64; 6], rho: f64, mu: f64, e: &FluidEllipsoid) -> [f64; 9] {
    let size = e.semiaxes;
    let sh = shape(size);
    let eq_d = 2.0 / 3.0 * (size[0] + size[1] + size[2]);
    let lin_coef = mu * PI * eq_d * eq_d * eq_d;
    let mc = mom_coef(size, &sh, e);
    let (x, y, z) = (v[0], v[1], v[2]);
    let mom = [x * mc[0], y * mc[1], z * mc[2]];
    let dens = rho / MINVAL.max(norm(mom));
    let sq = [
        -dens * x * mc[0] * mc[0],
        -dens * y * mc[1] * mc[1],
        -dens * z * mc[2] * mc[2],
    ];
    let diag = x * sq[0] + y * sq[1] + z * sq[2] - lin_coef;
    let w = [x, y, z];
    let mut d = [0.0; 9];
    for i in 0..3 {
        for j in 0..3 {
            d[3 * i + j] = sq[j] * w[i] + if i == j { diag } else { 0.0 };
        }
    }
    d
}

fn drag_derivative(v: &[f64; 6], rho: f64, mu: f64, e: &FluidEllipsoid) -> [f64; 9] {
    let size = e.semiaxes;
    let sh = shape(size);
    let eq_d = 2.0 / 3.0 * (size[0] + size[1] + size[2]);
    let (n, u, [a, b, c], pn, pd) = projection(v, sh.s);
    let [x, y, z] = u;
    let (xx, yy, zz) = (x * x, y * y, z * z);
    let area_scale = sh.d_max * sh.d_max * pn.sqrt();
    let da_coef = if pd > MINVAL {
        PI * area_scale / pd.sqrt()
    } else {
        0.0
    };
    let a_proj = PI * area_scale * pd.sqrt();
    let lin_coef = mu * 3.0 * PI * eq_d;
    let quad_coef = rho * (a_proj * e.blunt_drag + e.slender_drag * (sh.a_max - a_proj));
    let ap_coef = rho * n * (e.blunt_drag - e.slender_drag);
    let dap = [
        ap_coef * da_coef * a * x * (b * yy * (a - b) + c * zz * (a - c)),
        ap_coef * da_coef * b * y * (a * xx * (b - a) + c * zz * (b - c)),
        ap_coef * da_coef * c * z * (a * xx * (c - a) + b * yy * (c - b)),
    ];
    let inner = xx + yy + zz;
    let mut d = [0.0; 9];
    for i in 0..3 {
        for j in 0..3 {
            let outer = u[i] * u[j] + if i == j { inner } else { 0.0 };
            d[3 * i + j] = -quad_coef * n * outer - u[i] * dap[j];
        }
        d[4 * i] -= lin_coef;
    }
    d
}

fn kutta_derivative(v: &[f64; 6], rho: f64, e: &FluidEllipsoid) -> [f64; 9] {
    let sh = shape(e.semiaxes);
    let (n, u, abc, pn, pd) = projection(v, sh.s);
    let [x, y, z] = u;
    let [a, b, c] = abc;
    let (xx, yy, zz) = (x * x, y * y, z * z);
    let area_scale = sh.d_max * sh.d_max * pn.sqrt();
    let df_denom = if pd > MINVAL {
        PI * e.kutta_lift * rho * area_scale * n / pd.sqrt()
    } else {
        0.0
    };
    let dfc = [
        yy * (a - b) + zz * (a - c),
        xx * (b - a) + zz * (b - c),
        xx * (c - a) + yy * (c - b),
    ];
    let proj_term = if pd > MINVAL { 1.0 / pd } else { 0.0 };
    let inner = [
        a * a * proj_term - a + 1.0,
        b * b * proj_term - b + 1.0,
        c * c * proj_term - c + 1.0,
    ];
    let mut d = [0.0; 9];
    for i in 0..3 {
        for j in 0..3 {
            d[3 * i + j] = 2.0 * (abc[j] - abc[i]) + dfc[i] * inner[j];
            d[3 * i + j] *= u[i] * u[j];
        }
        d[4 * i] -= dfc[i];
    }
    for x in &mut d {
        *x *= df_denom;
    }
    d
}

/// True if `body` is a free rigid body: one free joint, nothing below it moving on its own
/// (MuJoCo's `mj_isFreeBody`).
pub(crate) fn is_free_body(model: &Model, body: usize) -> bool {
    let bd = &model.bodies;
    if bd.jnt_num[body] != 1 || model.joints.kind[bd.jnt_adr[body]] != crate::JointKind::Free {
        return false;
    }
    !(body + 1..model.nbody()).any(|b| {
        bd.dof_num[b] > 0 && {
            let mut p = bd.parent[b];
            loop {
                match p {
                    Some(x) if x == body => break true,
                    Some(x) => p = bd.parent[x],
                    None => break false,
                }
            }
        }
    })
}

/// The top ancestor of `body` below the world (MuJoCo's `body_rootid`).
pub(crate) fn root(model: &Model, mut body: usize) -> usize {
    while let Some(p) = model.bodies.parent[body]
        && p != 0
    {
        body = p;
    }
    body
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sphere_added_mass_is_half_the_displaced_volume() {
        // A sphere carries half its volume of fluid along (classical result).
        let s = semiaxes(&GeomShape::Sphere { radius: 0.1 });
        let e = FluidEllipsoid::new(1, [0.0; 3], [1.0, 0.0, 0.0, 0.0], s, FLUIDCOEF);
        let vol = 4.0 / 3.0 * PI * 1e-3;
        for m in e.virtual_mass {
            assert!((m / vol - 0.5).abs() < 1e-6, "{m} vs {}", 0.5 * vol);
        }
        // A sphere turning moves no fluid.
        assert!(e.virtual_inertia.iter().all(|&i| i.abs() < 1e-12));
    }

    /// The derivatives match finite differences of the forces (B before symmetrizing).
    #[test]
    fn ellipsoid_derivatives_match_finite_differences() {
        let e = FluidEllipsoid::new(
            1,
            [0.0; 3],
            [1.0, 0.0, 0.0, 0.0],
            [0.3, 0.1, 0.05],
            FLUIDCOEF,
        );
        let (rho, mu) = (1000.0, 0.01);
        let force = |v: &[f64; 6]| {
            let mut f = [0.0; 6];
            added_mass_forces(v, rho, &e, &mut f);
            viscous_forces(v, rho, mu, &e, &mut f);
            f
        };
        let v = [0.7, -0.4, 1.1, 0.9, -0.5, 0.3];
        let mut b = [[0.0; 6]; 6];
        magnus_derivative(&mut b, &v, rho, &e);
        quadrant(&mut b, &kutta_derivative(&v, rho, &e), 1, 1);
        quadrant(&mut b, &drag_derivative(&v, rho, mu, &e), 1, 1);
        quadrant(&mut b, &torque_derivative(&v, rho, mu, &e), 0, 0);
        added_mass_derivative(&mut b, &v, rho, &e);
        let h = 1e-6;
        for j in 0..6 {
            let (mut vp, mut vm) = (v, v);
            vp[j] += h;
            vm[j] -= h;
            let (fp, fm) = (force(&vp), force(&vm));
            for i in 0..6 {
                let fd = (fp[i] - fm[i]) / (2.0 * h);
                assert!(
                    (fd - b[i][j]).abs() < 1e-4 * (1.0 + fd.abs()),
                    "B[{i}][{j}] = {} but finite difference {fd}",
                    b[i][j]
                );
            }
        }
    }
}
