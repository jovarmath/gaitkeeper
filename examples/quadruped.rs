//! A quadruped drops onto the ground, stands, then trots with an open-loop gait, in the
//! gaitkeeper app. Also the template for your own controller: implement `Controller` (how
//! often to decide, and what to command), give it to the sandbox, open the app.
//!
//!   cargo run --release --example quadruped --features studio

use gaitkeeper::models::{QUADRUPED_STAND, quadruped};
use gaitkeeper::ui::studio::{self, Start};
use gaitkeeper::world::sandbox::{Controller, Drive, Sandbox};
use gaitkeeper::{Data, Model};
use std::f64::consts::PI;

/// Trot: steps per second, hip swing amplitude (rad), extra knee bend while swinging (rad).
const FREQ: f64 = 2.0;
const SWING: f64 = 0.25;
const LIFT: f64 = 0.6;
/// Stand still for this long before trotting.
const STAND_TIME: f64 = 1.5;

/// Target angles for the 12 leg joints at time `t`.
fn gait_targets(t: f64) -> [f64; 12] {
    let mut target = QUADRUPED_STAND;
    if t < STAND_TIME {
        return target;
    }
    // Fade the gait in over half a second so it does not start with a jerk.
    let ramp = ((t - STAND_TIME) / 0.5).min(1.0);
    // Legs in order fl, fr, hl, hr. Diagonal pairs (fl+hr, fr+hl) move together.
    for (leg, phase) in [0.0, PI, PI, 0.0].into_iter().enumerate() {
        let a = 2.0 * PI * FREQ * t + phase;
        // Hip angle increasing = foot moving backward = stance (pushing the body forward).
        target[leg * 3 + 1] += ramp * SWING * a.sin();
        // While the hip angle decreases (cos < 0) the foot swings forward: lift it.
        target[leg * 3 + 2] -= ramp * LIFT * (-a.cos()).max(0.0);
    }
    target
}

/// The gait as a controller: every physics step, the leg servos get the gait's targets.
struct TimedTrot;

impl Controller for TimedTrot {
    fn period(&self, model: &Model) -> f64 {
        model.timestep
    }
    fn control(&mut self, _: &Model, data: &mut Data, _: &Drive) {
        // The leg servos track these targets (see `models::quadruped`).
        data.ctrl.copy_from_slice(&gait_targets(data.time));
    }
    fn name(&self) -> String {
        "timed trot".into()
    }
}

fn main() -> Result<(), String> {
    let mut sandbox = Sandbox::new(quadruped(2e-4));
    sandbox.set_controller(Box::new(TimedTrot));
    studio::run(Start {
        sandbox,
        title: "quadruped".into(),
        ctrl0: None,
    })
}
