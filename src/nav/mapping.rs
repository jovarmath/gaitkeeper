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

/// A grid of occupancy log odds built from rays, in height slices (as Nav2's voxel layer
/// and OctoMap's 2D projection): a 3D lidar's beam passing over a low box clears the
/// slices above it, not the box. The 2D map is occupied where any slice is.
#[derive(Debug, Clone, PartialEq)]
pub struct OccupancyMapper {
    pub resolution: f64,
    pub origin: [f64; 2],
    pub width: usize,
    pub height: usize,
    /// Log odds of being occupied (0: unknown), per cell and slice: at
    /// `(slice * height + j) * width + i`.
    pub log_odds: Vec<f32>,
    /// Added where a ray ends, and where it passes (negative).
    pub hit: f32,
    pub miss: f32,
    /// Log odds stay within ±this (so a map can change its mind).
    pub clamp: f32,
    /// Beams with no return clear cells out to the sensor's maximum range.
    pub clear_no_return: bool,
    band: [f64; 2],
    slice: f64,
    slices: usize,
}

impl OccupancyMapper {
    /// An empty map of `size` metres whose lower-left corner is at `origin`. Hits add 0.85,
    /// passes −0.4 (as GMapping's and Cartographer's defaults, in log odds), within ±5.
    /// Obstacles are what is between 5 cm and 2 m up, in slices of 10 cm.
    pub fn new(origin: [f64; 2], size: [f64; 2], resolution: f64) -> Self {
        let width = (size[0] / resolution).ceil() as usize;
        let height = (size[1] / resolution).ceil() as usize;
        Self {
            resolution,
            origin,
            width,
            height,
            log_odds: Vec::new(),
            hit: 0.85,
            miss: -0.4,
            clamp: 5.0,
            clear_no_return: false,
            band: [0.0; 2],
            slice: 0.0,
            slices: 0,
        }
        .with_band(0.05, 2.0, 0.1)
    }

    /// Map obstacles between heights `low` and `high` (world z, m: what a robot could
    /// walk into), in slices `slice` m thick; returns below the band (the floor) only
    /// clear, those above it say nothing about the band. Empties the map.
    pub fn with_band(mut self, low: f64, high: f64, slice: f64) -> Self {
        self.band = [low, high];
        self.slices = (((high - low) / slice).ceil() as usize).max(1);
        self.slice = (high - low) / self.slices as f64;
        self.log_odds = vec![0.0; self.width * self.height * self.slices];
        self
    }

    /// The heights mapped.
    pub fn band(&self) -> [f64; 2] {
        self.band
    }

    fn cell(&self, x: f64, y: f64) -> Option<(i64, i64)> {
        let i = ((x - self.origin[0]) / self.resolution).floor() as i64;
        let j = ((y - self.origin[1]) / self.resolution).floor() as i64;
        (i >= 0 && j >= 0 && (i as usize) < self.width && (j as usize) < self.height)
            .then_some((i, j))
    }

    fn slice_of(&self, z: f64) -> Option<usize> {
        (z >= self.band[0] && z <= self.band[1])
            .then(|| (((z - self.band[0]) / self.slice) as usize).min(self.slices - 1))
    }

    fn add(&mut self, i: i64, j: i64, k: usize, v: f32) {
        if i >= 0 && j >= 0 && (i as usize) < self.width && (j as usize) < self.height {
            let c = &mut self.log_odds[(k * self.height + j as usize) * self.width + i as usize];
            *c = (*c + v).clamp(-self.clamp, self.clamp);
        }
    }

    /// The cells from `from` to `to` (Bresenham, not including the end's) with the
    /// fraction of the way at each.
    fn cells(&self, from: [f64; 2], to: [f64; 2], mut f: impl FnMut(i64, i64, f64)) -> (i64, i64) {
        let r = self.resolution;
        let g = |p: [f64; 2]| {
            (
                ((p[0] - self.origin[0]) / r).floor() as i64,
                ((p[1] - self.origin[1]) / r).floor() as i64,
            )
        };
        let (mut a, b) = (g(from), g(to));
        let d = [to[0] - from[0], to[1] - from[1]];
        let dd = d[0] * d[0] + d[1] * d[1];
        let inv = if dd > 0.0 { 1.0 / dd } else { 0.0 };
        let (dx, dy) = ((b.0 - a.0).abs(), -(b.1 - a.1).abs());
        let (sx, sy) = ((b.0 - a.0).signum(), (b.1 - a.1).signum());
        let mut err = dx + dy;
        while a != b {
            let c = [
                self.origin[0] + (a.0 as f64 + 0.5) * r - from[0],
                self.origin[1] + (a.1 as f64 + 0.5) * r - from[1],
            ];
            let t = ((c[0] * d[0] + c[1] * d[1]) * inv).clamp(0.0, 1.0);
            f(a.0, a.1, t);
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
        b
    }

    /// One ray from `from` to `to` (world, m) at every height: the cells it crosses are
    /// freer, and the one it ends in is more occupied if `hit`.
    pub fn insert_ray(&mut self, from: [f64; 2], to: [f64; 2], hit: bool) {
        let mut crossed = Vec::new();
        let b = self.cells(from, to, |i, j, _| crossed.push((i, j)));
        let end = if hit { self.hit } else { self.miss };
        for k in 0..self.slices {
            for &(i, j) in &crossed {
                self.add(i, j, k, self.miss);
            }
            self.add(b.0, b.1, k, end);
        }
    }

    /// A ray in 3D: each cell it crosses is freer in the slice the ray is at there; the
    /// end is occupied if it is in the band, free (its lowest slice) if below it.
    fn insert_ray_3d(&mut self, from: Vec3, to: Vec3, ends: bool) {
        // Only the part of the ray within the band clears anything.
        let dz = to[2] - from[2];
        let (mut t0, mut t1) = (0.0f64, 1.0f64);
        if dz.abs() > 1e-12 {
            let (ta, tb) = ((self.band[0] - from[2]) / dz, (self.band[1] - from[2]) / dz);
            t0 = t0.max(ta.min(tb));
            t1 = t1.min(ta.max(tb));
        } else if from[2] < self.band[0] || from[2] > self.band[1] {
            t1 = -1.0;
        }
        let at = |t: f64| {
            [
                from[0] + t * (to[0] - from[0]),
                from[1] + t * (to[1] - from[1]),
                from[2] + t * dz,
            ]
        };
        let mut odds = std::mem::take(&mut self.log_odds);
        if t1 > t0 {
            let (a, e) = (at(t0), at(t1));
            let (w, h, miss, clamp) = (self.width as i64, self.height, self.miss, self.clamp);
            let (lo, hi, per, n) = (self.band[0], self.band[1], 1.0 / self.slice, self.slices);
            self.cells([a[0], a[1]], [e[0], e[1]], |i, j, t| {
                let z = a[2] + t * (e[2] - a[2]);
                if z >= lo && z <= hi && i >= 0 && j >= 0 && i < w && (j as usize) < h {
                    let k = (((z - lo) * per) as usize).min(n - 1);
                    let c = &mut odds[(k * h + j as usize) * w as usize + i as usize];
                    *c = (*c + miss).clamp(-clamp, clamp);
                }
            });
        }
        self.log_odds = odds;
        let b = self.cell(to[0], to[1]).unwrap_or((-1, -1));
        if ends {
            if let Some(k) = self.slice_of(to[2]) {
                self.add(b.0, b.1, k, self.hit);
            } else if to[2] < self.band[0] {
                self.add(b.0, b.1, 0, self.miss);
            }
        } else if let Some(k) = self.slice_of(to[2]) {
            self.add(b.0, b.1, k, self.miss);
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
                if range.is_finite() {
                    let p = add(pos, quat_rotate(quat, dir.map(|v| v * range)));
                    self.insert_ray_3d(pos, p, true);
                } else if self.clear_no_return && el.abs() < 0.05 {
                    let p = add(pos, quat_rotate(quat, dir.map(|v| v * max)));
                    self.insert_ray_3d(pos, p, false);
                }
            }
        }
    }

    /// A column's log odds: its most occupied slice if any slice leans occupied, else its
    /// freest.
    fn column(&self, i: usize, j: usize) -> f32 {
        let (mut hi, mut lo) = (f32::NEG_INFINITY, f32::INFINITY);
        for k in 0..self.slices {
            let l = self.log_odds[(k * self.height + j) * self.width + i];
            hi = hi.max(l);
            lo = lo.min(l);
        }
        if hi > 0.0 { hi } else { lo }
    }

    /// The probability the column at `(x, y)` holds an obstacle (0.5 unknown).
    pub fn probability(&self, x: f64, y: f64) -> f64 {
        self.cell(x, y).map_or(0.5, |(i, j)| {
            let l = self.column(i as usize, j as usize) as f64;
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
        for j in 0..self.height {
            for i in 0..self.width {
                let l = self.column(i, j);
                g.cells[j * self.width + i] = if l > occ {
                    OCCUPIED
                } else if l < free {
                    FREE
                } else {
                    UNKNOWN
                };
            }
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
    fn beams_passing_over_a_low_box_leave_it_on_the_map() {
        // A 3D lidar at 0.45 m; a box 0.5 m tall at 1.5 m, a tall wall at 3 m. Upward
        // beams pass over the box to the wall; they must not clear it.
        let mut m = Model::new(0.002);
        m.ground = Some(Default::default());
        let id = [1.0, 0.0, 0.0, 0.0];
        m.add_geom_box(WORLD, [1.6, 0.0, 0.25], id, [0.1, 0.5, 0.25]);
        m.add_geom_box(WORLD, [3.1, 0.0, 1.0], id, [0.1, 3.0, 1.0]);
        let site = m.add_site(
            "lidar",
            WORLD,
            [0.0, 0.0, 0.45],
            id,
            SiteShape::Sphere,
            [0.01; 3],
        );
        let mut d = Data::new(&m);
        let mut lidar = LidarSensor::new(Lidar::vlp16(site), 1);
        let mut mapper =
            OccupancyMapper::new([-1.0, -2.0], [5.0, 4.0], 0.05).with_band(0.03, 0.6, 0.1);
        for _ in 0..5 {
            mapper.insert_scan(&lidar.scan_now(&m, &mut d));
        }
        let g = mapper.to_grid();
        assert_eq!(g.at(1.52, 0.0), OCCUPIED, "the box's face");
        assert_eq!(g.at(3.02, 1.0), OCCUPIED, "the wall beside it");
        assert_eq!(g.at(1.0, 0.0), FREE, "in front of the box");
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
