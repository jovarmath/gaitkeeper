//! Domain randomization: every training episode runs on a slightly different robot and
//! world, so a policy can't rely on details the real robot won't match (its exact masses,
//! the floor's friction, how strong each motor is) and transfers to hardware.
//!
//! ```
//! use gaitkeeper::train::randomize::Randomization;
//! use gaitkeeper::train::envs::Rng;
//! let base = gaitkeeper::models::quadruped(2e-3);
//! let r = Randomization::locomotion();
//! let variant = r.sample(&base, &mut Rng::new(1));
//! assert_eq!(variant.nv(), base.nv()); // same robot, other numbers
//! ```
//!
//! With `VecEnv::randomize`, each env gets a new variant at every episode start, and
//! `push` kicks the robot now and then during the episode.

use crate::train::envs::Rng;
use crate::{ActuatorKind, JointKind, Model};

/// What to vary, and how much. Ranges are scale factors `[lo, hi]` (1 = as modelled),
/// drawn uniformly; `None` leaves that part alone.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Randomization {
    /// Each body's mass and inertia (one factor per body).
    pub mass: Option<[f64; 2]>,
    /// Each body's centre of mass moves up to this far (m) along each axis.
    pub com_shift: Option<f64>,
    /// Extra mass on the base (the first body), kg: a payload, a battery.
    pub payload: Option<[f64; 2]>,
    /// Sliding friction of every surface (one factor for the whole world).
    pub friction: Option<[f64; 2]>,
    /// Each actuator's strength: its whole force law (gain and bias) is scaled.
    pub strength: Option<[f64; 2]>,
    /// Each joint's damping.
    pub damping: Option<[f64; 2]>,
    /// Each joint's dry friction (`frictionloss`).
    pub joint_friction: Option<[f64; 2]>,
    /// Each joint's armature (rotor inertia).
    pub armature: Option<[f64; 2]>,
    /// Gearbox play of each joint-driving actuator, drawn in this range (rad or m; see
    /// `Model::set_backlash`). Replaces the modelled play.
    pub backlash: Option<[f64; 2]>,
    /// Shift of each joint's zero (rad or m): encoders calibrated slightly off. Moves the
    /// pose servos hold and springs pull towards.
    pub joint_offset: Option<f64>,
    /// Random shoves during episodes.
    pub push: Option<Push>,
}

/// A random change of the base's velocity, every `interval` seconds (drawn from the range).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Push {
    pub interval: [f64; 2],
    /// Largest change of horizontal speed, m/s.
    pub speed: f64,
    /// Largest change of turning speed, rad/s.
    pub spin: f64,
}

/// A factor from the range, if there is one.
fn draw(r: Option<[f64; 2]>, rng: &mut Rng) -> Option<f64> {
    r.map(|[lo, hi]| rng.range(lo, hi))
}

impl Randomization {
    /// Ranges common for legged robots (as in published sim-to-real work).
    pub fn locomotion() -> Self {
        Self {
            mass: Some([0.85, 1.15]),
            com_shift: Some(0.02),
            payload: Some([-1.0, 2.0]),
            friction: Some([0.4, 1.25]),
            strength: Some([0.85, 1.15]),
            damping: Some([0.8, 1.25]),
            joint_friction: Some([0.5, 2.0]),
            armature: Some([0.9, 1.2]),
            backlash: None,
            joint_offset: Some(0.02),
            push: Some(Push {
                interval: [5.0, 10.0],
                speed: 0.6,
                spin: 0.5,
            }),
        }
    }

    /// Whether `sample` changes anything (pushes aside).
    pub fn changes_model(&self) -> bool {
        Self {
            push: None,
            ..self.clone()
        } != Self::default()
    }

    /// A variant of `base` with every listed quantity drawn anew.
    pub fn sample(&self, base: &Model, rng: &mut Rng) -> Model {
        let mut m = base.clone();
        let nb = m.nbody();
        let b = &mut m.bodies;
        // ---- Inertia ----
        for k in 1..nb {
            if let Some(s) = draw(self.mass, rng) {
                b.mass[k] *= s;
                b.inertia[k] = b.inertia[k].map(|x| x * s);
            }
        }
        if let Some(d) = self.com_shift {
            for p in b.ipos.iter_mut().skip(1) {
                for x in p {
                    *x += rng.range(-d, d);
                }
            }
        }
        if let Some(add) = draw(self.payload, rng)
            && nb > 1
        {
            // A point mass at the base's centre of mass: its inertia about it is unchanged.
            b.mass[1] = (b.mass[1] + add).max(0.1 * b.mass[1]);
        }
        // ---- Surfaces ----
        if let Some(s) = draw(self.friction, rng) {
            let f = |x: &mut [f64; 3]| x[0] *= s;
            m.spheres
                .surface
                .iter_mut()
                .for_each(|su| f(&mut su.friction));
            m.geoms
                .surface
                .iter_mut()
                .for_each(|su| f(&mut su.friction));
            if let Some(g) = &mut m.ground {
                g.friction *= s;
                f(&mut g.surface.friction);
            }
        }
        // ---- Actuators ----
        let a = &mut m.actuators;
        for i in 0..a.kind.len() {
            if a.kind[i] == ActuatorKind::Muscle {
                continue;
            }
            if let Some(s) = draw(self.strength, rng) {
                a.gain[i] = a.gain[i].map(|x| x * s);
                a.bias[i] = a.bias[i].map(|x| x * s);
                if let Some(ts) = &mut a.torque_speed[i] {
                    ts.peak *= s;
                }
            }
            if let Some(s) = draw(self.backlash, rng)
                && a.tendon[i].is_none()
                && a.site[i].is_none()
                && a.body[i].is_none()
            {
                a.backlash[i] = s;
            }
        }
        // ---- Joints ----
        for d in 0..m.dof_damping.len() {
            if let Some(s) = draw(self.damping, rng) {
                m.dof_damping[d] *= s;
            }
            if let Some(s) = draw(self.armature, rng) {
                m.dof_armature[d] *= s;
            }
        }
        let j = &mut m.joints;
        for k in 0..j.frictionloss.len() {
            if let Some(s) = draw(self.joint_friction, rng) {
                j.frictionloss[k] *= s;
            }
        }
        if let Some(off) = self.joint_offset {
            for k in 0..j.kind.len() {
                if matches!(j.kind[k], JointKind::Hinge | JointKind::Slide) {
                    let o = rng.range(-off, off);
                    j.springref[k] += o;
                    // Position servos on this joint aim `o` further: the encoder reads q − o.
                    for i in 0..m.actuators.kind.len() {
                        if m.actuators.joint[i] == k
                            && m.actuators.kind[i] == ActuatorKind::Position
                        {
                            let bias = &mut m.actuators.bias[i];
                            bias[0] -= bias[1] * o;
                        }
                    }
                }
            }
        }
        m
    }

    /// The velocity change of a push (`nv` long; zero but for the base's free joint).
    pub fn push_velocity(model: &Model, push: &Push, rng: &mut Rng) -> Vec<f64> {
        let mut dv = vec![0.0; model.nv()];
        let free = (0..model.njoints()).find(|&k| model.joints.kind[k] == JointKind::Free);
        if let Some(k) = free {
            let d = model.joints.dof_adr[k];
            let (a, s) = (
                rng.range(0.0, std::f64::consts::TAU),
                rng.range(0.0, push.speed),
            );
            dv[d] = s * a.cos();
            dv[d + 1] = s * a.sin();
            dv[d + 5] = rng.range(-push.spin, push.spin);
        }
        dv
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nothing_listed_changes_nothing() {
        let base = crate::models::quadruped(2e-3);
        let m = Randomization::default().sample(&base, &mut Rng::new(3));
        assert_eq!(m, base);
        assert!(!Randomization::default().changes_model());
    }

    #[test]
    fn variants_differ_and_stay_in_range() {
        let base = crate::models::quadruped(2e-3);
        let r = Randomization {
            mass: Some([0.8, 1.2]),
            friction: Some([0.5, 1.5]),
            strength: Some([0.9, 1.1]),
            ..Default::default()
        };
        let mut rng = Rng::new(7);
        let (a, b) = (r.sample(&base, &mut rng), r.sample(&base, &mut rng));
        assert_ne!(a.bodies.mass, b.bodies.mass);
        for k in 1..base.nbody() {
            let s = a.bodies.mass[k] / base.bodies.mass[k];
            assert!((0.8..=1.2).contains(&s), "{s}");
            // Inertia scaled with the mass.
            assert!((a.bodies.inertia[k][0] / base.bodies.inertia[k][0] - s).abs() < 1e-12);
        }
        let g = |m: &Model| m.ground.unwrap().friction;
        let s = g(&a) / g(&base);
        assert!((0.5..=1.5).contains(&s));
        for i in 0..base.nu() {
            let s = a.actuators.gain[i][0] / base.actuators.gain[i][0];
            assert!((0.9..=1.1).contains(&s));
        }
    }

    #[test]
    fn a_shifted_zero_moves_the_held_pose() {
        // A position servo with an encoder offset holds the joint `offset` away.
        let mut m = crate::models::pendulum_chain(1, 2e-3);
        m.gravity = [0.0; 3];
        let j = 0;
        m.add_position_actuator(j, 20.0, 2.0, 100.0);
        let r = Randomization {
            joint_offset: Some(0.05),
            ..Default::default()
        };
        let v = r.sample(&m, &mut Rng::new(11));
        let off = v.joints.springref[j] - m.joints.springref[j];
        assert!(off.abs() > 1e-4);
        let mut d = crate::Data::new(&v);
        for _ in 0..5000 {
            crate::step(&v, &mut d);
        }
        assert!(
            (d.qpos[0] - off).abs() < 1e-3,
            "held at {} not {off}",
            d.qpos[0]
        );
    }
}
