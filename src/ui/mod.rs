//! Seeing and steering a simulation (all behind features).
//!
//! - `studio` (feature `studio`): the `gaitkeeper` app, with its own 3D view.
//! - `viz` (feature `viz`): stream to the Rerun viewer; `panel` (feature `gui`) adds a
//!   control window beside it.
//! - `forms`: the egui forms both windows share.

#[cfg(any(feature = "gui", feature = "studio"))]
pub mod forms;
#[cfg(feature = "gui")]
pub mod panel;
#[cfg(feature = "studio")]
pub mod studio;
#[cfg(feature = "viz")]
pub mod viz;
