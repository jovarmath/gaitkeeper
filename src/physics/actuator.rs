//! Actuator forces in MuJoCo's general form (see `model::Actuators`): lengths and
//! velocities through the transmission, activation dynamics, gain and bias (affine or
//! muscle), clamping, and the force on the joints. Follows MuJoCo's `mj_fwdActuation`,
//! `mj_nextActivation` and the muscle model (`mju_muscleGain`, `mju_muscleBias`,
//! `mju_muscleDynamics`).

use crate::Data;
use crate::math::{Vec3, add, cross, dot, quat_rotate};
use crate::physics::dynamics::{factor_mass_matrix, mass_matrix, solve_mass_matrix};
use crate::physics::kinematics::fwd_position;
use crate::physics::model::{ActuatorDyn, Model, Muscle, SiteTrn, Transmission};

const MINVAL: f64 = 1e-15;

/// Actuator lengths, velocities, activation rates (`act_dot`), forces and
/// `qfrc_actuator`. Needs positions, velocities and tendons.
pub fn actuation(model: &Model, data: &mut Data) {
    let a = &model.actuators;
    let nu = model.nu();
    data.qfrc_actuator.fill(0.0);
    if nu == 0 {
        return;
    }
    if a.muscle.iter().any(Option::is_some) && data.actuator_acc0.len() != nu {
        data.actuator_acc0 = actuator_acc0(model);
    }
    // Moments of site transmissions (they change with the pose).
    let mut site_moment: Vec<Option<Vec<f64>>> = vec![None; nu];
    for i in 0..nu {
        let (q, v) = match a.transmission(i) {
            Transmission::Joint(j) => (
                data.qpos[model.joints.qpos_adr[j]],
                data.qvel[model.joints.dof_adr[j]],
            ),
            Transmission::Tendon(t) => (data.ten_length[t], data.ten_velocity[t]),
            Transmission::Site(s) => {
                let (len, m) = site_transmission(model, data, &s);
                let vel = m.iter().zip(&data.qvel).map(|(a, b)| a * b).sum();
                site_moment[i] = Some(m);
                (len, vel)
            }
            Transmission::Body(b) => {
                let m = adhesion_moment(model, data, b);
                let vel = m.iter().zip(&data.qvel).map(|(a, b)| a * b).sum();
                site_moment[i] = Some(m);
                (0.0, vel)
            }
            #[cfg(feature = "planned")]
            _ => crate::planned::not_yet("this transmission"),
        };
        // With backlash the actuator sits on the motor side of the gap (see below).
        let play = data.actuator_play.get(i).copied().unwrap_or(0.0);
        data.actuator_length[i] = a.gear[i] * (q + play);
        data.actuator_velocity[i] = a.gear[i] * v;
    }
    let ctrl = clamped_ctrl(model, data);

    // Activation rates.
    for i in 0..nu {
        let Some(adr) = a.act_adr(i) else { continue };
        let act = data.act[adr];
        data.act_dot[adr] = match a.dynamics[i] {
            ActuatorDyn::None => unreachable!(),
            ActuatorDyn::Integrator => ctrl[i],
            ActuatorDyn::Filter(tau) | ActuatorDyn::FilterExact(tau) => {
                (ctrl[i] - act) / tau.max(MINVAL)
            }
            ActuatorDyn::Muscle(prm) => muscle_dynamics(ctrl[i], act, prm),
            #[cfg(feature = "planned")]
            _ => crate::planned::not_yet("this actuator dynamics type"),
        };
    }

    // Forces.
    for i in 0..nu {
        let input = input(model, data, ctrl[i], i);
        if servo_with_backlash(model, i) && data.actuator_play.len() == nu {
            // The motor (light) sits where its own force vanishes, if that is inside the
            // gap: then nothing reaches the joint. Else it presses on the nearer side.
            let (g, b, gear) = (a.gain[i][0], a.bias[i], a.gear[i]);
            let joint_side = data.actuator_length[i] - gear * data.actuator_play[i];
            let reach = gear.abs() * 0.5 * a.backlash[i];
            let free = -(g * input + b[0]) / b[1];
            let len = free.clamp(joint_side - reach, joint_side + reach);
            if len == free {
                data.actuator_velocity[i] = 0.0;
            }
            data.actuator_length[i] = len;
            data.actuator_play[i] = (len - joint_side) / gear;
        }
        let (len, vel) = (data.actuator_length[i], data.actuator_velocity[i]);
        let mut force = match &a.muscle[i] {
            Some(m) => {
                let acc0 = data.actuator_acc0[i];
                muscle_gain(len, vel, acc0, m) * input + muscle_bias(len, acc0, m)
            }
            None => {
                let (g, b) = (a.gain[i], a.bias[i]);
                (g[0] + g[1] * len + g[2] * vel) * input + (b[0] + b[1] * len + b[2] * vel)
            }
        };
        if let Some([lo, hi]) = a.forcerange[i] {
            force = force.clamp(lo, hi);
        }
        if let Some(ts) = a.torque_speed[i] {
            let cap = ts.cap(force, vel);
            force = force.clamp(-cap, cap);
        }
        data.actuator_force[i] = force;
        let gear = a.gear[i];
        // Backlash of a force-driven motor: it moves to the side of the gap its force
        // pushes towards (only its encoder, the next step's length, shows it).
        let half = 0.5 * a.backlash[i];
        if half > 0.0
            && !servo_with_backlash(model, i)
            && force * gear != 0.0
            && data.actuator_play.len() == nu
        {
            data.actuator_play[i] = half.copysign(force * gear);
        }
        match a.transmission(i) {
            Transmission::Joint(j) => data.qfrc_actuator[model.joints.dof_adr[j]] += gear * force,
            Transmission::Tendon(t) => {
                for (d, jt) in data.ten_j[t].iter().enumerate() {
                    data.qfrc_actuator[d] += gear * jt * force;
                }
            }
            Transmission::Site(_) | Transmission::Body(_) => {
                for (q, m) in data
                    .qfrc_actuator
                    .iter_mut()
                    .zip(site_moment[i].as_ref().unwrap())
                {
                    *q += m * force;
                }
            }
            #[cfg(feature = "planned")]
            _ => crate::planned::not_yet("this transmission"),
        }
    }
    // Gravity compensation through the actuators, then the joints' total force limits.
    let j = &model.joints;
    for jnt in 0..model.njoints() {
        let d = j.dof_adr[jnt];
        if j.actgravcomp[jnt] {
            for k in d..d + j.kind[jnt].nv() {
                data.qfrc_actuator[k] += data.qfrc_gravcomp[k];
            }
        }
        if let Some([lo, hi]) = j.actfrcrange[jnt] {
            data.qfrc_actuator[d] = data.qfrc_actuator[d].clamp(lo, hi);
        }
    }
}

/// `ctrl` clamped to each `ctrlrange`; all zero if any is NaN or infinite (as MuJoCo).
fn clamped_ctrl(model: &Model, data: &Data) -> Vec<f64> {
    let a = &model.actuators;
    let mut ctrl: Vec<f64> = (0..model.nu())
        .map(|i| match a.ctrlrange[i] {
            Some([lo, hi]) => data.ctrl[i].clamp(lo, hi),
            None => data.ctrl[i],
        })
        .collect();
    if ctrl.iter().any(|c| !c.is_finite()) {
        ctrl.fill(0.0);
    }
    ctrl
}

/// What actuator `i`'s gain multiplies: its control, or its activation.
fn input(model: &Model, data: &Data, ctrl: f64, i: usize) -> f64 {
    match model.actuators.act_adr(i) {
        None => ctrl,
        Some(adr) if model.actuators.actearly[i] => {
            next_activation(model, data, i, data.act_dot[adr])
        }
        Some(adr) => data.act[adr],
    }
}

/// Actuator `i`'s activation after one step at rate `act_dot` (exact for `FilterExact`),
/// clamped to its `actrange`.
pub fn next_activation(model: &Model, data: &Data, i: usize, act_dot: f64) -> f64 {
    let a = &model.actuators;
    let act = data.act[a.act_adr(i).expect("actuator has an activation")];
    let h = model.timestep;
    let next = match a.dynamics[i] {
        ActuatorDyn::FilterExact(tau) => {
            let tau = tau.max(MINVAL);
            act + act_dot * tau * (1.0 - (-h / tau).exp())
        }
        _ => act + act_dot * h,
    };
    match a.actrange[i] {
        Some([lo, hi]) => next.clamp(lo, hi),
        None => next,
    }
}

/// Is actuator `i` a servo (its force falls as its length grows: affine, constant gain)
/// with backlash? Its force then reaches the joint only across the gap (`actuation`).
fn servo_with_backlash(model: &Model, i: usize) -> bool {
    let a = &model.actuators;
    a.backlash[i] > 0.0
        && a.muscle[i].is_none()
        && a.gain[i][1] == 0.0
        && a.gain[i][2] == 0.0
        && a.bias[i][1] < 0.0
        && a.body[i].is_none()
}

/// `∂force/∂velocity` of actuator `i` (in actuator units), or 0 while its force is clamped
/// (MuJoCo's `mjd_actuatorVelDeriv`), for the implicit integrator.
pub(crate) fn velocity_derivative(model: &Model, data: &Data, i: usize) -> f64 {
    let a = &model.actuators;
    // A servo floating inside its backlash gap pushes nothing.
    if servo_with_backlash(model, i)
        && let Some(&p) = data.actuator_play.get(i)
        && p.abs() < 0.5 * a.backlash[i] * (1.0 - 1e-9)
    {
        return 0.0;
    }
    if let Some([lo, hi]) = a.forcerange[i] {
        let f = data.actuator_force[i];
        if f <= lo || f >= hi {
            return 0.0;
        }
    }
    if let Some(ts) = a.torque_speed[i] {
        // On the back-EMF line the force falls with speed: that slope (a damping).
        let (f, v) = (data.actuator_force[i], data.actuator_velocity[i]);
        let cap = ts.cap(f, v);
        if f.abs() >= cap {
            return if f * v > 0.0 && cap > 0.0 {
                -ts.peak / ts.speed
            } else {
                0.0
            };
        }
    }
    let (bias_vel, gain_vel) = match &a.muscle[i] {
        Some(m) => (
            0.0,
            muscle_gain_vel(
                data.actuator_length[i],
                data.actuator_velocity[i],
                data.actuator_acc0[i],
                m,
            ),
        ),
        None => (a.bias[i][2], a.gain[i][2]),
    };
    if gain_vel == 0.0 {
        return bias_vel;
    }
    let ctrl = match a.ctrlrange[i] {
        Some([lo, hi]) => data.ctrl[i].clamp(lo, hi),
        None => data.ctrl[i],
    };
    bias_vel + gain_vel * input(model, data, ctrl, i)
}

/// How actuator `i`'s force reaches the joints: `gear · ∂l/∂q` (MuJoCo's moment), `nv`
/// numbers.
pub fn moment(model: &Model, data: &Data, i: usize) -> Vec<f64> {
    let a = &model.actuators;
    let mut m = vec![0.0; model.nv()];
    match a.transmission(i) {
        Transmission::Joint(j) => m[model.joints.dof_adr[j]] = a.gear[i],
        Transmission::Tendon(t) => {
            for (x, jt) in m.iter_mut().zip(&data.ten_j[t]) {
                *x = a.gear[i] * jt;
            }
        }
        Transmission::Site(s) => m = site_transmission(model, data, &s).1,
        Transmission::Body(b) => m = adhesion_moment(model, data, b),
        #[cfg(feature = "planned")]
        _ => crate::planned::not_yet("this transmission"),
    }
    m
}

/// Moment of an adhesion actuator on `body` (MuJoCo's `mjTRN_BODY`): minus the average,
/// over the body's contacts (also those found within the gap), of the contact normal's
/// Jacobian. Needs contacts (`data.contacts`) and positions.
pub fn adhesion_moment(model: &Model, data: &Data, body: usize) -> Vec<f64> {
    let nv = model.nv();
    let mut m = vec![0.0; nv];
    let mut count = 0;
    for c in &data.contacts {
        let c = &c.contact;
        if c.body[0] != body && c.body[1] != body {
            continue;
        }
        count += 1;
        // n · (J(body 1) − J(body 0)) at the contact point.
        for (side, sign) in [(1, 1.0), (0, -1.0)] {
            let mut dof = model.body_last_dof(c.body[side]);
            while let Some(k) = dof {
                let d = &data.cdof[k];
                let v = add([d[3], d[4], d[5]], cross([d[0], d[1], d[2]], c.pos));
                m[k] += sign * dot(c.normal, v);
                dof = model.dof_parent[k];
            }
        }
    }
    if count > 0 {
        let s = -1.0 / count as f64;
        m.iter_mut().for_each(|x| *x *= s);
    }
    m
}

/// Length and moment (`nv`) of a site transmission (MuJoCo's `mj_transmission`, site
/// case). Needs positions (`fwd_position`).
pub fn site_transmission(model: &Model, data: &Data, t: &SiteTrn) -> (f64, Vec<f64>) {
    use crate::physics::sensor::{Frame, frame_pose};
    let nv = model.nv();
    let g = t.gear;
    let (gt, gr) = ([g[0], g[1], g[2]], [g[3], g[4], g[5]]);
    let rot = |q, v: Vec3| quat_rotate(q, v);
    // Translation and rotation Jacobian columns of a site, by DOF.
    let jac = |s: usize| -> (Vec<Vec3>, Vec<Vec3>, Vec<bool>, Vec3, crate::math::Quat) {
        let (b, p, q) = frame_pose(model, data, Frame::Site(s));
        let (mut jp, mut jr, mut on) = (vec![[0.0; 3]; nv], vec![[0.0; 3]; nv], vec![false; nv]);
        let mut dof = model.body_last_dof(b);
        while let Some(k) = dof {
            let c = &data.cdof[k];
            jp[k] = add([c[3], c[4], c[5]], cross([c[0], c[1], c[2]], p));
            jr[k] = [c[0], c[1], c[2]];
            on[k] = true;
            dof = model.dof_parent[k];
        }
        (jp, jr, on, p, q)
    };
    let (mut jp, mut jr, on, p, q) = jac(t.site);
    let mut moment = vec![0.0; nv];
    let Some(rs) = t.refsite else {
        // Force and torque in the site's frame.
        let (wt, wr) = (rot(q, gt), rot(q, gr));
        for k in 0..nv {
            moment[k] = dot(jp[k], wt) + dot(jr[k], wr);
        }
        return (0.0, moment);
    };
    // Relative to the reference site: the two Jacobians' difference, without the DOFs
    // both hang from (which move them together).
    let (rjp, rjr, ron, rp, rq) = jac(rs);
    for k in 0..nv {
        if on[k] && ron[k] {
            jp[k] = [0.0; 3];
            jr[k] = [0.0; 3];
        } else {
            jp[k] = [0, 1, 2].map(|x| jp[k][x] - rjp[k][x]);
            jr[k] = [0, 1, 2].map(|x| jr[k][x] - rjr[k][x]);
        }
    }
    let mut length = 0.0;
    if gt != [0.0; 3] {
        let d = [p[0] - rp[0], p[1] - rp[1], p[2] - rp[2]];
        let local = quat_rotate([rq[0], -rq[1], -rq[2], -rq[3]], d);
        length += dot(local, gt);
        let w = rot(rq, gt);
        for k in 0..nv {
            moment[k] += dot(jp[k], w);
        }
    }
    if gr != [0.0; 3] {
        length += dot(crate::physics::dynamics::sub_quat(q, rq), gr);
        let w = rot(rq, gr);
        for k in 0..nv {
            moment[k] += dot(jr[k], w);
        }
    }
    (length, moment)
}

/// `M⁻¹` and each actuator's moment at `qpos0`.
fn at_qpos0(model: &Model) -> Vec<(Vec<f64>, Vec<f64>)> {
    let mut d = Data::new(model);
    d.qpos.copy_from_slice(&model.qpos0);
    fwd_position(model, &mut d);
    crate::physics::tendon::lengths(model, &mut d);
    mass_matrix(model, &mut d);
    d.qld.copy_from_slice(&d.qm);
    factor_mass_matrix(model, &mut d);
    (0..model.nu())
        .map(|i| {
            let m = moment(model, &d, i);
            let mut x = m.clone();
            solve_mass_matrix(model, &d.qld, &mut x);
            (m, x)
        })
        .collect()
}

/// How strongly a unit force of each actuator accelerates the model at `qpos0`:
/// `|M⁻¹ moment|` (MuJoCo's `actuator_acc0`, which scales muscle forces).
pub fn actuator_acc0(model: &Model) -> Vec<f64> {
    at_qpos0(model)
        .iter()
        .map(|(_, x)| x.iter().map(|v| v * v).sum::<f64>().sqrt())
        .collect()
}

/// `momentᵀ M⁻¹ moment` of each actuator at `qpos0`: one over the inertia it moves.
pub fn actuator_inv_weight(model: &Model) -> Vec<f64> {
    at_qpos0(model)
        .iter()
        .map(|(m, x)| m.iter().zip(x).map(|(a, b)| a * b).sum())
        .collect()
}

/// Peak force, optimal length `L0`, and the normalized length.
fn muscle_scales(len: f64, acc0: f64, m: &Muscle) -> (f64, f64, f64) {
    let force = if m.force < 0.0 {
        m.scale / acc0.max(MINVAL)
    } else {
        m.force
    };
    let lr = m.lengthrange;
    let l0 = (lr[1] - lr[0]) / (m.range[1] - m.range[0]).max(MINVAL);
    let l = m.range[0] + (len - lr[0]) / l0.max(MINVAL);
    (force, l0, l)
}

/// Normalized force-length curve: 0 outside `[lmin, lmax]`, 1 at length 1.
pub fn muscle_gain_length(length: f64, lmin: f64, lmax: f64) -> f64 {
    if !(lmin <= length && length <= lmax) {
        return 0.0;
    }
    let a = 0.5 * (lmin + 1.0);
    let b = 0.5 * (1.0 + lmax);
    if length <= a {
        let x = (length - lmin) / (a - lmin).max(MINVAL);
        0.5 * x * x
    } else if length <= 1.0 {
        let x = (1.0 - length) / (1.0 - a).max(MINVAL);
        1.0 - 0.5 * x * x
    } else if length <= b {
        let x = (length - 1.0) / (b - 1.0).max(MINVAL);
        1.0 - 0.5 * x * x
    } else {
        let x = (lmax - length) / (lmax - b).max(MINVAL);
        0.5 * x * x
    }
}

/// Active muscle force per unit activation (negative: muscles pull).
pub fn muscle_gain(len: f64, vel: f64, acc0: f64, m: &Muscle) -> f64 {
    let (force, l0, l) = muscle_scales(len, acc0, m);
    let v = vel / (l0 * m.vmax).max(MINVAL);
    let fl = muscle_gain_length(l, m.lmin, m.lmax);
    let y = m.fvmax - 1.0;
    let fv = if v <= -1.0 {
        0.0
    } else if v <= 0.0 {
        (v + 1.0) * (v + 1.0)
    } else if v <= y {
        m.fvmax - (y - v) * (y - v) / y.max(MINVAL)
    } else {
        m.fvmax
    };
    -force * fl * fv
}

/// `∂ muscle_gain / ∂ velocity`.
fn muscle_gain_vel(len: f64, vel: f64, acc0: f64, m: &Muscle) -> f64 {
    let (force, l0, l) = muscle_scales(len, acc0, m);
    let v = vel / (l0 * m.vmax).max(MINVAL);
    let fl = muscle_gain_length(l, m.lmin, m.lmax);
    let y = m.fvmax - 1.0;
    let dfv = if v <= -1.0 {
        0.0
    } else if v <= 0.0 {
        2.0 * v + 2.0
    } else if v <= y {
        (-2.0 * v + 2.0 * y) / y.max(MINVAL)
    } else {
        0.0
    };
    -force * fl * dfv / (l0 * m.vmax).max(MINVAL)
}

/// Passive muscle force (stretched past its optimal length).
pub fn muscle_bias(len: f64, acc0: f64, m: &Muscle) -> f64 {
    let (force, _, l) = muscle_scales(len, acc0, m);
    let b = 0.5 * (1.0 + m.lmax);
    if l <= 1.0 {
        0.0
    } else if l <= b {
        let x = (l - 1.0) / (b - 1.0).max(MINVAL);
        -force * m.fpmax * 0.5 * x * x
    } else {
        let x = (l - b) / (b - 1.0).max(MINVAL);
        -force * m.fpmax * (0.5 + x)
    }
}

/// Muscle activation rate: faster to activate than to relax (Millard et al. 2013).
pub fn muscle_dynamics(ctrl: f64, act: f64, prm: [f64; 3]) -> f64 {
    let ctrlclamp = ctrl.clamp(0.0, 1.0);
    let actclamp = act.clamp(0.0, 1.0);
    let tau_act = prm[0] * (0.5 + 1.5 * actclamp);
    let tau_deact = prm[1] / (0.5 + 1.5 * actclamp);
    let dctrl = ctrlclamp - act;
    let tau = if prm[2] < MINVAL {
        if dctrl > 0.0 { tau_act } else { tau_deact }
    } else {
        tau_deact + (tau_act - tau_deact) * sigmoid(dctrl / prm[2] + 0.5)
    };
    dctrl / tau.max(MINVAL)
}

/// Smooth step from 0 (x ≤ 0) to 1 (x ≥ 1) (MuJoCo's `mju_sigmoid`).
fn sigmoid(x: f64) -> f64 {
    if x <= 0.0 {
        0.0
    } else if x >= 1.0 {
        1.0
    } else {
        x * x * x * (3.0 * x * (2.0 * x - 5.0) + 10.0)
    }
}

#[cfg(test)]
mod tests {
    use crate::physics::model::{
        ActuatorDesc, ActuatorDyn, ActuatorKind, BodyDesc, Integrator, JointKind, Model,
        Transmission, WORLD,
    };
    use crate::{Data, forward, step};

    /// A flywheel on a hinge (no gravity) with a motor: `I dv/dt = force`.
    fn flywheel(peak: f64, speed: f64, integrator: Integrator) -> (Model, f64) {
        let inertia = 0.02;
        let mut m = Model::new(1e-3);
        m.gravity = [0.0; 3];
        let b = m.add_body(
            "wheel",
            WORLD,
            BodyDesc {
                mass: 1.0,
                inertia: [inertia; 3],
                ..Default::default()
            },
        );
        let j = m.add_joint(b, JointKind::Hinge, [0.0, 0.0, 1.0]);
        let a = m.add_motor(j, 1.0, 1e9);
        m.set_torque_speed(a, peak, speed);
        m.integrator = integrator;
        (m, inertia)
    }

    #[test]
    fn a_motor_fades_along_its_torque_speed_line() {
        let (peak, speed) = (2.0, 30.0);
        for integ in [Integrator::Euler, Integrator::ImplicitFast] {
            let (m, inertia) = flywheel(peak, speed, integ);
            let mut d = Data::new(&m);
            d.ctrl[0] = 100.0; // far more than it can give: on the line all the way
            let t = 0.5;
            for _ in 0..(t / m.timestep).round() as usize {
                step(&m, &mut d);
            }
            // I dv/dt = peak (1 − v/speed)  ⇒  v = speed (1 − exp(−t peak / (I speed)))
            let exact = speed * (1.0 - (-t * peak / (inertia * speed)).exp());
            let v = d.qvel[0];
            assert!(
                (v - exact).abs() < 0.01 * exact,
                "{integ:?}: {v} vs {exact}"
            );
            // Never faster than the no-load speed.
            for _ in 0..3000 {
                step(&m, &mut d);
            }
            assert!(
                d.qvel[0] < speed && d.qvel[0] > 0.99 * speed,
                "{}",
                d.qvel[0]
            );
        }
    }

    #[test]
    fn braking_gets_the_full_peak() {
        let (m, _) = flywheel(2.0, 30.0, Integrator::Euler);
        let mut d = Data::new(&m);
        d.qvel[0] = 25.0;
        d.ctrl[0] = -100.0;
        forward(&m, &mut d);
        assert_eq!(d.actuator_force[0], -2.0);
        // Pushing along the motion at 25 of 30 rad/s: a sixth of the peak.
        d.ctrl[0] = 100.0;
        forward(&m, &mut d);
        assert!((d.actuator_force[0] - 2.0 / 6.0).abs() < 1e-12);
    }

    /// A point-mass pendulum (1 kg, 1 m) on a hinge about y.
    fn pendulum(integrator: Integrator) -> Model {
        let mut m = Model::new(0.01);
        let b = m.add_body(
            "bob",
            WORLD,
            BodyDesc {
                mass: 1.0,
                ipos: [0.0, 0.0, -1.0],
                ..Default::default()
            },
        );
        m.add_joint(b, JointKind::Hinge, [0.0, 1.0, 0.0]);
        m.integrator = integrator;
        m
    }

    #[test]
    fn backlash_lets_a_held_arm_sag_by_half_the_play() {
        // A 1 m arm held level (q = π/2) by a stiff servo: gravity pulls q down, the servo
        // pushes up, so the motor rests on the upper side of the gap and the arm hangs
        // half the play lower than without backlash.
        let settle = |play: f64| {
            let mut m = pendulum(Integrator::ImplicitFast);
            m.timestep = 0.001;
            let a = m.add_position_actuator(0, 2000.0, 60.0, 1e9);
            m.set_backlash(a, play);
            let mut d = Data::new(&m);
            d.qpos[0] = std::f64::consts::FRAC_PI_2;
            d.ctrl[a] = std::f64::consts::FRAC_PI_2;
            for _ in 0..3000 {
                crate::step(&m, &mut d);
            }
            (d.qpos[0], d.actuator_play[a])
        };
        let (q0, p0) = settle(0.0);
        let (q1, p1) = settle(0.02);
        assert_eq!(p0, 0.0);
        assert!((p1 - 0.01).abs() < 1e-12, "motor side: {p1}");
        assert!((q0 - q1 - 0.01).abs() < 1e-4, "sag {} rad", q0 - q1);
    }

    #[test]
    fn backlash_makes_a_servo_swing_across_the_gap_when_the_load_reverses() {
        // A level arm, then a push the other way: with play the arm moves about the play
        // before the servo catches it; without, barely at all.
        let swing = |play: f64| {
            let mut m = pendulum(Integrator::ImplicitFast);
            m.timestep = 0.001;
            let a = m.add_position_actuator(0, 2000.0, 60.0, 1e9);
            m.set_backlash(a, play);
            let mut d = Data::new(&m);
            d.qpos[0] = std::f64::consts::FRAC_PI_2;
            d.ctrl[a] = std::f64::consts::FRAC_PI_2;
            for _ in 0..2000 {
                crate::step(&m, &mut d);
            }
            let before = d.qpos[0];
            // Lift with twice gravity's torque (9.81 N·m) for half a second: the load on
            // the servo reverses.
            for _ in 0..500 {
                d.qfrc_applied[0] = 2.0 * 9.81;
                crate::step(&m, &mut d);
            }
            d.qpos[0] - before
        };
        let (stiff, slop) = (swing(0.0), swing(0.02));
        assert!(stiff.abs() < 0.012, "no play: moved {stiff}");
        assert!(
            (slop - stiff - 0.02).abs() < 2e-3,
            "with 0.02 rad of play it moved {slop} (vs {stiff})"
        );
    }

    #[test]
    fn rk4_keeps_energy_far_better_than_euler() {
        let drift = |integ| {
            let m = pendulum(integ);
            let mut d = Data::new(&m);
            d.qpos[0] = 1.0;
            forward(&m, &mut d);
            let e0 = crate::energy(&m, &d);
            for _ in 0..1000 {
                step(&m, &mut d);
            }
            forward(&m, &mut d);
            let e = crate::energy(&m, &d);
            ((e.0 + e.1) - (e0.0 + e0.1)).abs()
        };
        let (euler, rk4) = (drift(Integrator::Euler), drift(Integrator::RK4));
        assert!(
            rk4 < 1e-4 && rk4 < euler / 100.0,
            "rk4 {rk4}, euler {euler}"
        );
    }

    #[test]
    fn velocity_servo_reaches_its_target_speed() {
        let mut m = pendulum(Integrator::ImplicitFast);
        m.gravity = [0.0; 3];
        let u = m.add_velocity_actuator(0, 50.0, 100.0);
        let mut d = Data::new(&m);
        d.ctrl[u] = 2.0;
        for _ in 0..200 {
            step(&m, &mut d);
        }
        assert!((d.qvel[0] - 2.0).abs() < 1e-6, "{}", d.qvel[0]);
    }

    #[test]
    fn filtered_actuator_lags_its_control() {
        let mut m = pendulum(Integrator::Euler);
        m.gravity = [0.0; 3];
        let u = m.add_actuator(
            Transmission::Joint(0),
            ActuatorDesc {
                kind: ActuatorKind::Cylinder,
                dynamics: ActuatorDyn::FilterExact(0.1),
                ..Default::default()
            },
        );
        let mut d = Data::new(&m);
        d.ctrl[u] = 1.0;
        // After one time constant, 1 − e⁻¹ of the way (exact filter).
        for _ in 0..10 {
            step(&m, &mut d);
        }
        assert!(
            (d.act[0] - (1.0 - (-1.0f64).exp())).abs() < 1e-12,
            "{}",
            d.act[0]
        );
    }

    #[test]
    fn muscle_pulls_and_only_pulls() {
        use crate::physics::model::Muscle;
        let mut m = pendulum(Integrator::Euler);
        m.gravity = [0.0; 3];
        let u = m.add_actuator(
            Transmission::Joint(0),
            ActuatorDesc {
                kind: ActuatorKind::Muscle,
                dynamics: ActuatorDyn::Muscle([0.01, 0.04, 0.0]),
                ctrlrange: Some([0.0, 1.0]),
                muscle: Some(Muscle {
                    lengthrange: [-1.0, 1.0],
                    ..Default::default()
                }),
                ..Default::default()
            },
        );
        let mut d = Data::new(&m);
        d.ctrl[u] = 1.0;
        for _ in 0..20 {
            step(&m, &mut d);
        }
        assert!(d.act[0] > 0.5 && d.actuator_force[u] < 0.0);
        assert!(d.qvel[0] < 0.0, "shortens: {}", d.qvel[0]);
    }
}
