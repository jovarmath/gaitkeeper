//! Robots from files: MuJoCo's MJCF (`mjcf`) and ROS's URDF (`urdf`), into a `Model`.

#[cfg(feature = "planned")]
pub mod assets;
pub mod mjcf;
#[cfg(feature = "planned")]
pub mod save;
#[cfg(feature = "planned")]
pub mod spec;
pub mod urdf;
