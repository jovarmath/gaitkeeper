//! Lidar, SLAM and navigation testing: the parts of Gazebo that work is built on.
//!
//! - `noise`: Gazebo's sensor noise (white noise, bias, wandering bias, quantization).
//! - `lidar`: 2D and 3D lidars, rolling scans with motion distortion, point clouds.
pub mod lidar;
pub mod noise;
