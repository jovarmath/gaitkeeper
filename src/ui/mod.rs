//! Seeing and steering a simulation (behind the `studio` feature).
//!
//! - `studio`: the `gaitkeeper` app: a 3D view, plots and rewind, and panels to change the
//!   world and drive the robot.
//! - `forms`: its egui forms for adding scene items.

#[cfg(feature = "studio")]
pub mod forms;
#[cfg(feature = "studio")]
pub mod studio;
