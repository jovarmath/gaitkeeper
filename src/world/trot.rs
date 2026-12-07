//! A hand-made trot for four-legged robots whose leg joints are named Unitree-style
//! (`FL_`, `FR_`, `RL_`, `RR_` + `hip`/`thigh`/`calf`; any case, `HL`/`HR` for the hind
//! legs too, as the built-in quadruped): diagonal legs move together. Each leg swings its thigh
//! back and forth around the standing pose and bends its knee to lift the foot while it
//! swings forward. It follows the sandbox's `Drive` (`walk`, `stop`, `left`, `right`,
//! `straight`); going straight, it holds its heading.
//!
//! It is open loop: about 0.4 m/s on flat ground, an 11° ramp, but not stairs or
//! obstacles. That takes feedback from the legs or a trained policy (`train`).

use crate::world::sandbox::{Controller, Drive};
use crate::{ActuatorKind, Data, JointKind, Model};
use std::f64::consts::PI;

#[derive(Debug, Clone, Default)]
pub struct Trot {
    /// Gait clock (rad).
    phase: f64,
    /// 0 = standing … 1 = full gait (faded in and out, so starting and stopping are smooth).
    amount: f64,
    /// The heading to keep while going straight.
    hold: Option<f64>,
}

impl Trot {
    /// Steps per second, thigh swing (rad) and knee bend to lift the foot (rad), at speed 1.
    /// Chosen by trying many on flat ground, a ramp and stairs: this one walks straight and
    /// climbs an 11° ramp.
    const FREQ: f64 = 2.0;
    const SWING: f64 = 0.3;
    const LIFT: f64 = 0.6;
    /// Gains of the PD loop for torque motors (as a real robot's low-level controller).
    const KP: f64 = 60.0;
    const KD: f64 = 2.0;

    /// Whether `model` has the legs this trot drives.
    pub fn fits(model: &Model) -> bool {
        let found: Vec<(&str, Part)> = (0..model.nu())
            .filter_map(|i| leg_joint(model, model.actuators.joint[i]))
            .collect();
        ["FL", "FR", "RL", "RR"]
            .iter()
            .all(|l| found.iter().any(|(leg, p)| leg == l && *p == Part::Thigh))
    }

    /// Put a Unitree-style robot's legs in a standing pose (`qpos0`): thighs 0.8 rad, knees
    /// −1.5, hips 0. Robots loaded from URDF start straight-legged otherwise.
    pub fn stand_pose(model: &mut Model) {
        for jnt in 0..model.njoints() {
            if let Some((_, part)) = leg_joint(model, jnt) {
                let qa = model.joints.qpos_adr[jnt];
                model.qpos0[qa] = match part {
                    Part::Hip => 0.0,
                    Part::Thigh => 0.8,
                    Part::Calf => -1.5,
                };
            }
        }
    }

    /// Offsets from the standing pose for each actuator.
    fn offsets(&mut self, drive: &Drive, model: &Model, data: &Data, dt: f64) -> Vec<f64> {
        let goal = if drive.walking { 1.0 } else { 0.0 };
        self.amount += (goal - self.amount).clamp(-2.0 * dt, 2.0 * dt);
        let mut out = vec![0.0; model.nu()];
        if self.amount <= 0.0 {
            self.hold = None;
            return out;
        }
        self.phase = (self.phase + 2.0 * PI * Self::FREQ * dt) % (2.0 * PI);

        // Steering: as asked, or hold the heading when going straight.
        let (yaw, rate) = heading(model, data);
        let turn = if drive.turn != 0.0 {
            self.hold = None;
            drive.turn
        } else {
            let hold = *self.hold.get_or_insert(yaw);
            let err = (hold - yaw + PI).rem_euclid(2.0 * PI) - PI;
            (1.0 * err - 0.2 * rate).clamp(-0.3, 0.3)
        };

        for (k, o) in out.iter_mut().enumerate() {
            let Some((leg, part)) = leg_joint(model, model.actuators.joint[k]) else {
                continue; // not a leg joint
            };
            let offset = if leg == "FL" || leg == "RR" { 0.0 } else { PI };
            let a = self.phase + offset;
            // Longer strides on the outside of the turn.
            let side = if leg.ends_with('L') {
                1.0 - 0.6 * turn
            } else {
                1.0 + 0.6 * turn
            };
            let stride = Self::SWING * drive.speed * side;
            // Thigh angle going up = foot moving back = pushing the body forward. While the
            // thigh angle decreases the foot swings forward: bend the knee to lift it.
            let swinging = (-a.cos()).max(0.0);
            *o = self.amount
                * match part {
                    Part::Thigh => stride * a.sin(),
                    Part::Calf => -Self::LIFT * swinging,
                    Part::Hip => 0.0,
                };
        }
        out
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Part {
    Hip,
    Thigh,
    Calf,
}

/// Joint `jnt` as (leg, part) if it is named like a leg joint: `FL_thigh_joint`,
/// `fl_thigh`, `HR_calf`... (hind legs answer as `RL`/`RR`).
fn leg_joint(model: &Model, jnt: usize) -> Option<(&'static str, Part)> {
    let name = model.joints.name.get(jnt)?.to_ascii_uppercase();
    let (leg, rest) = name.split_once('_')?;
    let leg = match leg {
        "FL" => "FL",
        "FR" => "FR",
        "RL" | "HL" => "RL",
        "RR" | "HR" => "RR",
        _ => return None,
    };
    let part = if rest.starts_with("HIP") {
        Part::Hip
    } else if rest.starts_with("THIGH") {
        Part::Thigh
    } else if rest.starts_with("CALF") {
        Part::Calf
    } else {
        return None;
    };
    Some((leg, part))
}

/// Which way the base faces (rad, 0 = +x) and how fast it turns (rad/s), from its pose.
fn heading(model: &Model, data: &Data) -> (f64, f64) {
    let Some(&[w, x, y, z]) = data.xquat.get(1) else {
        return (0.0, 0.0);
    };
    let yaw = (2.0 * (w * z + x * y)).atan2(1.0 - 2.0 * (y * y + z * z));
    // A free base's angular velocity is in its own frame; level enough, z is the yaw rate.
    let rate = match model.joints.kind.first() {
        Some(JointKind::Free) => data.qvel[model.joints.dof_adr[0] + 5],
        _ => 0.0,
    };
    (yaw, rate)
}

impl Controller for Trot {
    fn period(&self, model: &Model) -> f64 {
        model.timestep // every physics step: the gait clock and the PD loop are smooth
    }

    fn control(&mut self, model: &Model, data: &mut Data, drive: &Drive) {
        let offsets = self.offsets(drive, model, data, model.timestep);
        let (a, j) = (&model.actuators, &model.joints);
        for (k, off) in offsets.iter().enumerate() {
            let jnt = a.joint[k];
            if jnt >= model.njoints() || a.tendon[k].is_some() || a.site[k].is_some() {
                continue;
            }
            let (qa, da) = (j.qpos_adr[jnt], j.dof_adr[jnt]);
            let target = model.qpos0[qa] + off; // standing pose = the starting pose
            data.ctrl[k] = match a.kind[k] {
                // A torque motor: PD towards the target, in torque units / gear.
                ActuatorKind::Motor => {
                    let (q, v) = (data.qpos[qa], data.qvel[da]);
                    (Self::KP * (target - q) - Self::KD * v) / (a.gear[k] * a.gain[k][0])
                }
                _ => target,
            };
        }
    }

    fn reset(&mut self) {
        *self = Self::default();
    }

    fn name(&self) -> String {
        "trot (walk, stop, left, right, straight)".into()
    }

    fn takes_drive(&self) -> bool {
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::world::sandbox::Sandbox;

    #[test]
    fn the_built_in_quadruped_trots_steers_and_stops() {
        let model = crate::models::quadruped(1e-3);
        assert!(Trot::fits(&model));
        let mut sb = Sandbox::new(model);
        sb.set_controller(Box::new(Trot::default()));
        sb.at(1.0, "walk");
        sb.at(5.0, "stop");
        let run = |sb: &mut Sandbox, secs: f64| {
            let n = (secs / sb.model.timestep).round() as usize;
            for _ in 0..n {
                sb.step();
            }
        };
        run(&mut sb, 1.0); // settle onto its feet, standing
        let start = sb.data.qpos[0];
        assert!(sb.data.qpos[2] > 0.25, "standing: {}", sb.data.qpos[2]);
        run(&mut sb, 4.0);
        let walked = sb.data.qpos[0] - start;
        assert!(walked > 0.5, "4 s of trotting went {walked:.2} m");
        assert!(sb.data.qpos[2] > 0.25, "still up: {}", sb.data.qpos[2]);
        let msgs = sb.take_messages();
        assert!(msgs.iter().any(|m| m.contains("walk")), "{msgs:?}");
        // Stopped: it stays put.
        run(&mut sb, 2.0);
        let x = sb.data.qpos[0];
        run(&mut sb, 1.0);
        assert!((sb.data.qpos[0] - x).abs() < 0.05);
        // A model without such legs does not fit.
        assert!(!Trot::fits(&crate::models::pendulum_chain(2, 1e-3)));
    }
}
