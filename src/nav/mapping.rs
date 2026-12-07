//! Occupancy mapping from lidar scans: the mapping half of a 2D SLAM system (as
//! GMapping's and Cartographer's grids, with log odds), a baseline to compare SLAM against
//! and a way to see what pose errors do to a map.
//!
//! Given true poses (`insert_scan`, which uses the sensor's true pose at every column) it
//! builds the map a perfect SLAM would. Given the poses an estimator believes
//! (`insert_scan_at`), it builds the map that estimator would, drift and all. Score either
//! against the world's ground truth with `map::score`.
//!
//! ```
//! use gaitkeeper::nav::map::{OccupancyGrid, score};
//! use gaitkeeper::nav::mapping::OccupancyMapper;
//! # use gaitkeeper::nav::lidar::Scan;
//! # fn f(scans: &[Scan], truth: &OccupancyGrid) {
//! let mut mapper = OccupancyMapper::new([-5.0, -5.0], [10.0, 10.0], 0.05);
//! for scan in scans {
//!     mapper.insert_scan(scan);
//! }
//! let s = score(&mapper.to_grid(), truth, 1);
//! println!("IoU {:.2}, explored {:.0}%", s.iou, 100.0 * s.coverage);
//! # }
//! ```

use crate::math::{Quat, Vec3, add, quat_rotate};
use crate::nav::lidar::Scan;
use crate::nav::map::{FREE, OCCUPIED, OccupancyGrid, UNKNOWN};

/// A grid of occupancy log odds built from rays.
#[derive(Debug, Clone, PartialEq)]
pub struct OccupancyMapper {
    pub resolution: f64,
    pub origin: [f64; 2],
    pub width: usize,
    pub height: usize,
    /// Log odds of being occupied, per cell (0: unknown).
    pub log_odds: Vec<f32>,
    /// Added where a ray ends, and where it passes (negative).
    pub hit: f32,
    pub miss: f32,
    /// Log odds stay within ±this (so a map can change its mind).
    pub clamp: f32,
    /// Only returns between these heights (world z, m) mark obstacles; others (the floor,
    /// the ceiling) only clear the cells the ray crossed.
    pub z_band: [f64; 2],
    /// Beams with no return clear cells out to the sensor's maximum range.
    pub clear_no_return: bool,
}

impl OccupancyMapper {
    /// An empty map of `size` metres whose lower-left corner is at `origin`. Hits add 0.85,
    /// passes −0.4 (as GMapping's and Cartographer's defaults, in log odds), within ±5.
    pub fn new(origin: [f64; 2], size: [f64; 2], resolution: f64) -> Self {
        let width = (size[0] / resolution).ceil() as usize;
        let height = (size[1] / resolution).ceil() as usize;
        Self {
            resolution,
            origin,
            width,
            height,
            log_odds: vec![0.0; width * height],
            hit: 0.85,
            miss: -0.4,
            clamp: 5.0,
            z_band: [0.05, 2.0],
            clear_no_return: false,
        }
    }

    fn cell(&self, x: f64, y: f64) -> Option<(i64, i64)> {
        let i = ((x - self.origin[0]) / self.resolution).floor() as i64;
        let j = ((y - self.origin[1]) / self.resolution).floor() as i64;
        (i >= 0 && j >= 0 && (i as usize) < self.width && (j as usize) < self.height)
            .then_some((i, j))
    }

    fn add(&mut self, i: i64, j: i64, v: f32) {
        if i >= 0 && j >= 0 && (i as usize) < self.width && (j as usize) < self.height {
            let c = &mut self.log_odds[j as usize * self.width + i as usize];
            *c = (*c + v).clamp(-self.clamp, self.clamp);
        }
    }

    /// One ray from `from` to `to` (world, m): the cells it crosses are freer, and the one
    /// it ends in is more occupied if `hit`.
    pub fn insert_ray(&mut self, from: [f64; 2], to: [f64; 2], hit: bool) {
        let r = self.resolution;
        let f = |p: [f64; 2]| {
            (
                ((p[0] - self.origin[0]) / r).floor() as i64,
                ((p[1] - self.origin[1]) / r).floor() as i64,
            )
        };
        let (mut a, b) = (f(from), f(to));
        // Bresenham from the sensor's cell to the end's, not including the end.
        let (dx, dy) = ((b.0 - a.0).abs(), -(b.1 - a.1).abs());
        let (sx, sy) = ((b.0 - a.0).signum(), (b.1 - a.1).signum());
        let mut err = dx + dy;
        while a != b {
            self.add(a.0, a.1, self.miss);
            let e2 = 2 * err;
            if e2 >= dy {
                err += dy;
                a.0 += sx;
            }
            if e2 <= dx {
                err += dx;
                a.1 += sy;
            }
        }
        if hit {
            self.add(b.0, b.1, self.hit);
        } else {
            self.add(b.0, b.1, self.miss);
        }
    }

    /// A scan, placed by the sensor's true pose at each column (what a perfect SLAM knows).
    pub fn insert_scan(&mut self, scan: &Scan) {
        let poses = scan.column_pose.clone();
        self.insert(scan, |c| poses[c]);
    }

    /// A scan, placed by one sensor pose for all of it (world frame): where an estimator
    /// believes the sensor was. Rolling scans are then not deskewed.
    pub fn insert_scan_at(&mut self, scan: &Scan, pos: Vec3, quat: Quat) {
        self.insert(scan, |_| (pos, quat));
    }

    fn insert(&mut self, scan: &Scan, pose: impl Fn(usize) -> (Vec3, Quat)) {
        let [_, max] = scan.range_limits;
        for r in 0..scan.rows() {
            let el = scan.elevations[r];
            for c in 0..scan.columns() {
                let range = scan.range(r, c) as f64;
                if range == f64::NEG_INFINITY {
                    continue;
                }
                let az = scan.azimuths[c];
                let dir = [el.cos() * az.cos(), el.cos() * az.sin(), el.sin()];
                let (pos, quat) = pose(c);
                let from = [pos[0], pos[1]];
                if range.is_finite() {
                    let p = add(pos, quat_rotate(quat, dir.map(|v| v * range)));
                    let in_band = p[2] >= self.z_band[0] && p[2] <= self.z_band[1];
                    self.insert_ray(from, [p[0], p[1]], in_band);
                } else if self.clear_no_return && el.abs() < 0.05 {
                    let p = add(pos, quat_rotate(quat, dir.map(|v| v * max)));
                    self.insert_ray(from, [p[0], p[1]], false);
                }
            }
        }
    }

    /// The probability a cell at `(x, y)` is occupied (0.5 unknown).
    pub fn probability(&self, x: f64, y: f64) -> f64 {
        self.cell(x, y).map_or(0.5, |(i, j)| {
            let l = self.log_odds[j as usize * self.width + i as usize] as f64;
            1.0 / (1.0 + (-l).exp())
        })
    }

    /// As an occupancy grid with ROS's map_server thresholds: occupied above 0.65,
    /// free below 0.196, unknown between.
    pub fn to_grid(&self) -> OccupancyGrid {
        let mut g = OccupancyGrid::new(
            self.width,
            self.height,
            self.resolution,
            self.origin,
            UNKNOWN,
        );
        let (occ, free) = (logit(0.65), logit(0.196));
        for (c, &l) in g.cells.iter_mut().zip(&self.log_odds) {
            *c = if l > occ {
                OCCUPIED
            } else if l < free {
                FREE
            } else {
                UNKNOWN
            };
        }
        g
    }
}

fn logit(p: f32) -> f32 {
    (p / (1.0 - p)).ln()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nav::lidar::{Lidar, LidarSensor};
    use crate::nav::map::score;
    use crate::physics::model::BodyDesc;
    use crate::physics::sensor::SiteShape;
    use crate::{Data, JointKind, Model, WORLD};

    /// A room from ASCII, a lidar on a cart that slides along x.
    fn room() -> (Model, OccupancyGrid, usize) {
        let truth = OccupancyGrid::from_ascii(
            "############\n\
             #..........#\n\
             #..##......#\n\
             #..##...#..#\n\
             #.......#..#\n\
             #..........#\n\
             ############",
            0.25,
            [0.0, 0.0],
        );
        let mut m = Model::new(0.002);
        m.ground = Some(Default::default());
        truth.build_walls(&mut m, 0.5);
        let cart = m.add_body(
            "cart",
            WORLD,
            BodyDesc {
                pos: [0.6, 0.4, 0.2],
                mass: 1.0,
                inertia: [0.1; 3],
                ..Default::default()
            },
        );
        m.add_joint(cart, JointKind::Slide, [1.0, 0.0, 0.0]);
        let site = m.add_site(
            "lidar",
            cart,
            [0.0; 3],
            [1.0, 0.0, 0.0, 0.0],
            SiteShape::Sphere,
            [0.01; 3],
        );
        (m, truth, site)
    }

    fn map(drift: f64) -> crate::nav::map::MapScore {
        let (m, truth, site) = room();
        let mut d = Data::new(&m);
        let mut lidar = LidarSensor::new(Lidar::planar(site, 720, 8.0), 1);
        let mut mapper = OccupancyMapper::new([0.0, 0.0], [3.0, 1.75], 0.05);
        // Slide along x through the room, scanning; the "estimate" drifts in x.
        for k in 0..60 {
            d.qpos[0] = 1.8 * k as f64 / 59.0;
            let scan = lidar.scan_now(&m, &mut d);
            if drift == 0.0 {
                mapper.insert_scan(&scan);
            } else {
                let (p, q) = scan.column_pose[0];
                mapper.insert_scan_at(&scan, [p[0] * (1.0 + drift), p[1], p[2]], q);
            }
        }
        let grid = mapper.to_grid();
        // Score at the truth's resolution: resample by looking up our grid.
        let mut fine = OccupancyGrid::new(60, 35, 0.05, [0.0, 0.0], UNKNOWN);
        let truth_fine = {
            for j in 0..35 {
                for i in 0..60 {
                    let c = fine.center(i, j);
                    fine.set(i, j, truth.at(c[0], c[1]));
                }
            }
            fine.clone()
        };
        score(&grid, &truth_fine, 1)
    }

    #[test]
    fn true_poses_map_the_room_and_drift_smears_it() {
        let good = map(0.0);
        let bad = map(0.1);
        // (Measured: true poses precision 1.0, coverage 0.96; recall only 0.39, as a lidar
        // sees a wall's face, not the cells inside it. 10% scale drift: precision 0.66.)
        assert!(good.precision > 0.95 && good.coverage > 0.9, "{good:?}");
        assert!(bad.precision < good.precision - 0.2, "{good:?} {bad:?}");
    }

    #[test]
    fn rays_clear_what_they_cross_and_mark_where_they_end() {
        let mut m = OccupancyMapper::new([0.0, 0.0], [2.0, 2.0], 0.1);
        for _ in 0..4 {
            m.insert_ray([0.05, 0.05], [1.55, 0.85], true);
        }
        assert!(m.probability(1.55, 0.85) > 0.9);
        assert!(m.probability(0.75, 0.45) < 0.3);
        assert_eq!(m.probability(0.05, 1.95), 0.5);
        let g = m.to_grid();
        assert_eq!(g.at(1.55, 0.85), OCCUPIED);
        assert_eq!(g.at(0.75, 0.45), FREE);
        assert_eq!(g.at(1.95, 1.95), UNKNOWN);
    }
}
