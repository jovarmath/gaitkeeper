//! The simulator: what a robot is (`model`), its state (`data`), and one step of physics.
//!
//! A step (`dynamics::step`) runs, in order: `kinematics` (where every body is),
//! `actuator` and `tendon` forces, `fluid` drag, the mass matrix and bias forces
//! (`dynamics`), contacts from `crate::collision`, the `constraint` solver (contacts,
//! limits, equality and friction), the optional `noslip` pass, and integration.
//! `sensor` and `ray` read the result; `derivative` linearizes a step.

pub mod actuator;
#[cfg(feature = "planned")]
pub mod appearance;
pub mod camera;
pub mod constraint;
#[cfg(feature = "planned")]
pub mod custom;
pub mod data;
pub mod derivative;
#[cfg(feature = "planned")]
pub mod diagnostics;
pub mod dynamics;
#[cfg(feature = "planned")]
pub mod flex;
pub mod fluid;
#[cfg(feature = "planned")]
pub mod history;
pub mod jacobian;
pub mod kinematics;
#[cfg(feature = "planned")]
pub mod light;
pub mod model;
pub mod noslip;
#[cfg(feature = "planned")]
pub mod options;
#[cfg(feature = "planned")]
pub mod perturb;
pub mod pgs;
#[cfg(feature = "planned")]
pub mod plugin;
pub mod ray;
pub mod sensor;
#[cfg(feature = "planned")]
pub mod sleep;
#[cfg(feature = "planned")]
pub mod state;
#[cfg(feature = "planned")]
pub mod support;
pub mod tendon;
