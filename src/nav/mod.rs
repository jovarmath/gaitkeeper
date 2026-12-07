//! Lidar, SLAM and navigation testing: the parts of Gazebo that work is built on.
//!
//! - `noise`: Gazebo's sensor noise (white noise, bias, wandering bias, quantization).
//! - `lidar`: 2D and 3D lidars, rolling scans with motion distortion, point clouds.
//! - `camera`: RGB, depth, segmentation and normal images through real lenses, with noise.
//! - `gnss`: GNSS (Gazebo's NavSat) on a geodetic origin, with a sky that buildings block.
//! - `drive`: a differential-drive robot, Gazebo's `DiffDrive` controller, wheel
//!   odometry, an IMU.
//! - `actors`: people walking routes, with legs a lidar sees step.
//! - `legged`: four-legged robots walking to velocity commands, with leg odometry.
//! - `map`: occupancy grids (ROS's), worlds from maps and mazes, ground-truth maps, map
//!   scores, A* paths.
//! - `scenario`: navigation scores (success, SPL, collisions, clearance, people).
//! - `mapping`: occupancy mapping from scans (log odds), true or estimated poses.
//! - `office`: offices of rooms, doors, furniture and clutter, for indoor navigation.
//! - `trajectory`: ATE and RPE (as `evo`), TUM and KITTI trajectory files.
//! - `rays`: where sensors cast rays: all CPU cores, or the GPU (`gpu`, feature `gpu`).
//! - `export`: point clouds as PCD, KITTI `.bin` and PLY.
//!
//! Every sensor here reads the robot where it is at `data.time`: call them after `step`.

pub mod actors;
pub mod camera;
pub mod drive;
pub mod export;
pub mod gnss;
#[cfg(feature = "gpu")]
pub mod gpu;
pub mod legged;
pub mod lidar;
pub mod map;
pub mod mapping;
pub mod noise;
pub mod office;
pub mod rays;
pub mod scenario;
pub mod trajectory;

use crate::math::{Quat, Vec3};
use crate::physics::data::Data;
use crate::physics::model::Model;

/// A pose in the world: position, and orientation (w, x, y, z).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Pose {
    pub pos: Vec3,
    pub quat: Quat,
}

impl Default for Pose {
    fn default() -> Self {
        Self {
            pos: [0.0; 3],
            quat: [1.0, 0.0, 0.0, 0.0],
        }
    }
}

impl Pose {
    /// Heading: rotation about the world's z axis (rad).
    pub fn yaw(&self) -> f64 {
        let [w, x, y, z] = self.quat;
        (2.0 * (w * z + x * y)).atan2(1.0 - 2.0 * (y * y + z * z))
    }

    /// Its planar part: x, y and heading.
    pub fn to_2d(&self) -> drive::Pose2 {
        drive::Pose2 {
            x: self.pos[0],
            y: self.pos[1],
            yaw: self.yaw(),
        }
    }

    /// A pose on the ground plane.
    pub fn from_2d(p: drive::Pose2) -> Self {
        Self {
            pos: [p.x, p.y, 0.0],
            quat: crate::math::quat_from_axis_angle([0.0, 0.0, 1.0], p.yaw),
        }
    }
}

/// A body's true pose at `data.time` (Gazebo's pose publisher): what to score SLAM and
/// odometry against.
pub fn ground_truth(model: &Model, data: &mut Data, body: usize) -> Pose {
    lidar::sync(model, data);
    Pose {
        pos: data.xpos[body],
        quat: data.xquat[body],
    }
}
