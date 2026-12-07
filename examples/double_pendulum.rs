//! A chaotic double pendulum, in the gaitkeeper app.
//!
//!   cargo run --release --example double_pendulum --features studio
//!
//! Tick "plots" to watch its energy stay constant while its motion goes chaotic; drag the
//! rewind slider to see the same swing again.

use gaitkeeper::ui::studio::{self, Start};
use gaitkeeper::world::sandbox::Sandbox;
use gaitkeeper::{BodyDesc, JointKind, Model, WORLD};

fn main() -> Result<(), String> {
    // ---- Build the model: two 1 m links hanging from hinges about the y axis ----
    let mut model = Model::new(0.0005);
    let link = |pos| BodyDesc {
        pos,
        mass: 1.0,
        ipos: [0.0, 0.0, -0.5],         // centre of mass halfway down the link
        inertia: [0.084, 0.084, 0.002], // thin 1 m rod: m l² / 12
        ..Default::default()
    };
    let upper = model.add_body("upper", WORLD, link([0.0, 0.0, 2.0]));
    model.add_joint(upper, JointKind::Hinge, [0.0, 1.0, 0.0]);
    let lower = model.add_body("lower", upper, link([0.0, 0.0, -1.0]));
    model.add_joint(lower, JointKind::Hinge, [0.0, 1.0, 0.0]);

    // ---- Start almost upside down, so it goes chaotic (Reset comes back here) ----
    model.qpos0.copy_from_slice(&[2.5, 0.5]);

    studio::run(Start {
        sandbox: Sandbox::new(model),
        title: "double pendulum".into(),
        ctrl0: None,
    })
}
