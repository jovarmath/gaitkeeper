//! Ready-made test models, shared by tests, benchmarks and examples.

use crate::physics::model::GroundContact;
use crate::{BodyDesc, JointKind, Model, WORLD};

/// A chain of `n` 1 m links hanging from hinges about y (n = 2 is a double pendulum).
pub fn pendulum_chain(n: usize, timestep: f64) -> Model {
    let mut model = Model::new(timestep);
    let mut parent = WORLD;
    for i in 0..n {
        let body = model.add_body(
            &format!("link{i}"),
            parent,
            BodyDesc {
                pos: if i == 0 {
                    [0.0, 0.0, n as f64]
                } else {
                    [0.0, 0.0, -1.0]
                },
                mass: 1.0,
                ipos: [0.0, 0.0, -0.5],
                inertia: [0.084, 0.084, 0.002], // thin 1 m rod: m l² / 12
                ..Default::default()
            },
        );
        model.add_joint(body, JointKind::Hinge, [0.0, 1.0, 0.0]);
        parent = body;
    }
    model
}

/// A quadruped: free-floating torso plus 4 legs × (hip roll, hip pitch, knee), nv = 18,
/// with sphere feet, a ground plane, a position servo on each leg joint (`ctrl` = 12 target
/// angles), and `qpos0` set to a standing pose slightly in the air.
pub fn quadruped(timestep: f64) -> Model {
    let mut model = Model::new(timestep);
    let torso = model.add_body(
        "torso",
        WORLD,
        BodyDesc {
            mass: 10.0,
            inertia: [0.1, 0.3, 0.35],
            ..Default::default()
        },
    );
    model.add_joint(torso, JointKind::Free, [0.0, 0.0, 1.0]);

    for (name, x, y) in [
        ("fl", 0.3, 0.15),
        ("fr", 0.3, -0.15),
        ("hl", -0.3, 0.15),
        ("hr", -0.3, -0.15),
    ] {
        let hip = model.add_body(
            &format!("{name}_hip"),
            torso,
            BodyDesc {
                pos: [x, y, 0.0],
                mass: 0.5,
                inertia: [1e-3; 3],
                ..Default::default()
            },
        );
        model.add_joint(hip, JointKind::Hinge, [1.0, 0.0, 0.0]);
        let thigh = model.add_body(
            &format!("{name}_thigh"),
            hip,
            BodyDesc {
                mass: 1.0,
                ipos: [0.0, 0.0, -0.1],
                inertia: [5e-3, 5e-3, 1e-3],
                ..Default::default()
            },
        );
        model.add_joint(thigh, JointKind::Hinge, [0.0, 1.0, 0.0]);
        let calf = model.add_body(
            &format!("{name}_calf"),
            thigh,
            BodyDesc {
                pos: [0.0, 0.0, -0.2],
                mass: 0.3,
                ipos: [0.0, 0.0, -0.1],
                inertia: [2e-3, 2e-3, 1e-4],
                ..Default::default()
            },
        );
        model.add_joint(calf, JointKind::Hinge, [0.0, 1.0, 0.0]);
        model.add_sphere(calf, [0.0, 0.0, -0.2], 0.02); // foot
    }

    // Ground, a little joint damping, and a crouched standing start pose.
    model.ground = Some(GroundContact::default());
    for jnt in 1..model.njoints() {
        model.set_joint_damping(jnt, 0.1);
        // A servo on every leg joint; ctrl = target angle.
        model.add_position_actuator(jnt, QUADRUPED_KP, QUADRUPED_KD, QUADRUPED_TORQUE_LIMIT);
    }
    model.qpos0[2] = QUADRUPED_START_HEIGHT;
    model.qpos0[7..].copy_from_slice(&QUADRUPED_STAND);
    model
}

/// Servo gains and torque limit (N·m) of the quadruped's leg motors.
pub const QUADRUPED_KP: f64 = 100.0;
pub const QUADRUPED_KD: f64 = 2.0;
pub const QUADRUPED_TORQUE_LIMIT: f64 = 40.0;

/// Leg joint angles for standing: per leg (hip roll, hip pitch, knee).
/// Pitch θ with knee -2θ keeps each foot under its hip at height 0.4·cos θ.
pub const QUADRUPED_STAND: [f64; 12] = [
    0.0, 0.6, -1.2, 0.0, 0.6, -1.2, 0.0, 0.6, -1.2, 0.0, 0.6, -1.2,
];

/// Torso start height: a few cm above where the feet touch, so it drops onto the ground.
pub const QUADRUPED_START_HEIGHT: f64 = 0.4;
