//! Seeing and steering a simulation (behind the `studio` feature).
//!
//! - `studio`: the `gaitkeeper` app: a 3D view, plots and rewind, and panels to change the
//!   world and drive the robot.
//! - `forms`: its egui forms for adding scene items.
//! - `camera`: colour pictures from the model's cameras, off screen.

#[cfg(feature = "studio")]
pub mod camera;
#[cfg(feature = "studio")]
pub mod forms;
#[cfg(feature = "planned")]
pub mod scene;
#[cfg(feature = "studio")]
pub mod studio;
