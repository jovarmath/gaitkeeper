//! The simulator: what a robot is (`model`), its state (`data`), and one step of physics.
//!
//! A step (`dynamics::step`) runs, in order: `kinematics` (where every body is),
//! `actuator` and `tendon` forces, `fluid` drag, the mass matrix and bias forces
//! (`dynamics`), contacts from `crate::collision`, the `constraint` solver (contacts,
//! limits, equality and friction), the optional `noslip` pass, and integration.
//! `sensor` and `ray` read the result; `derivative` linearizes a step.

pub mod actuator;
pub mod camera;
pub mod constraint;
pub mod data;
pub mod derivative;
pub mod dynamics;
pub mod fluid;
#[cfg(feature = "planned")]
pub mod flex;
pub mod kinematics;
pub mod model;
pub mod noslip;
pub mod pgs;
#[cfg(feature = "planned")]
pub mod plugin;
pub mod ray;
pub mod sensor;
pub mod tendon;
#[cfg(feature = "planned")]
pub mod appearance;
#[cfg(feature = "planned")]
pub mod custom;
#[cfg(feature = "planned")]
pub mod diagnostics;
#[cfg(feature = "planned")]
pub mod history;
#[cfg(feature = "planned")]
pub mod jacobian;
#[cfg(feature = "planned")]
pub mod light;
#[cfg(feature = "planned")]
pub mod options;
#[cfg(feature = "planned")]
pub mod perturb;
#[cfg(feature = "planned")]
pub mod sleep;
#[cfg(feature = "planned")]
pub mod state;
#[cfg(feature = "planned")]
pub mod support;
