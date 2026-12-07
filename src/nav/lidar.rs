//! Lidar, as Gazebo's `gpu_lidar` (`<ray>`): beams fanned over azimuth (columns) and
//! elevation (rows) from a site, each reporting the distance to the first thing it hits,
//! with Gazebo's noise. A planar scanner (Hokuyo, RPLidar) has one row; a 3D one (Velodyne,
//! Ouster) has several.
//!
//! The site's frame is the sensor's: x forward, azimuth about its z axis (counter-clockwise
//! seen from above), elevation up from its xy plane. Ranges follow ROS (REP 117): `+∞`
//! where nothing is hit within the maximum range, `−∞` where something is closer than the
//! minimum.
//!
//! **Rolling scans.** A spinning lidar takes a whole revolution to measure one scan; on a
//! moving robot the points of one scan are measured from different poses, which a SLAM
//! system must undo (deskewing). With `rolling`, each column is measured at its own time as
//! the simulation steps (Gazebo measures the whole scan at once): each point carries its
//! time, and the scan the pose at each column.
//!
//! ```
//! use gaitkeeper::prelude::*;
//! use gaitkeeper::nav::lidar::{Lidar, LidarSensor};
//! use gaitkeeper::physics::sensor::SiteShape;
//!
//! // A 2 m-wide box room, the scanner in its middle 0.3 m up.
//! let mut model = Model::new(0.002);
//! model.ground = Some(Default::default());
//! for (x, y, hx, hy) in [(1.05, 0.0, 0.05, 1.1), (-1.05, 0.0, 0.05, 1.1),
//!                        (0.0, 1.05, 1.1, 0.05), (0.0, -1.05, 1.1, 0.05)] {
//!     model.add_geom_box(WORLD, [x, y, 0.5], [1.0, 0.0, 0.0, 0.0], [hx, hy, 0.5]);
//! }
//! let site = model.add_site("lidar", WORLD, [0.0, 0.0, 0.3], [1.0, 0.0, 0.0, 0.0],
//!                           SiteShape::Sphere, [0.01; 3]);
//! let mut data = Data::new(&model);
//! let mut lidar = LidarSensor::new(Lidar::planar(site, 360, 10.0), 0);
//! let scan = lidar.scan_now(&model, &mut data);
//! // Straight ahead, the wall's inner face is 1 m away (give or take 1 cm of noise).
//! assert!((scan.range(0, 0) - 1.0).abs() < 0.05);
//! ```

use crate::math::{Quat, Vec3, add, quat_rotate};
use crate::nav::noise::{Noise, NoiseChannel};
use crate::physics::data::Data;
use crate::physics::model::Model;
use crate::physics::ray::Scene;
use crate::physics::sensor::{Frame, frame_pose};

/// Evenly spaced beam angles (rad), as Gazebo's `<horizontal>` and `<vertical>`: `samples`
/// from `min` to `max`, both included (one sample: at `min`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Beams {
    pub samples: usize,
    pub min: f64,
    pub max: f64,
}

impl Beams {
    /// One beam at angle 0.
    pub const FLAT: Beams = Beams {
        samples: 1,
        min: 0.0,
        max: 0.0,
    };

    /// The angle of beam `i`.
    pub fn angle(&self, i: usize) -> f64 {
        if self.samples <= 1 {
            self.min
        } else {
            self.min + (self.max - self.min) * i as f64 / (self.samples - 1) as f64
        }
    }

    /// Every angle.
    pub fn angles(&self) -> Vec<f64> {
        (0..self.samples).map(|i| self.angle(i)).collect()
    }
}

/// What a lidar is: where, its beams, ranges, noise and rate.
#[derive(Debug, Clone, PartialEq)]
pub struct Lidar {
    /// The site it sits at (x forward, z up).
    pub site: usize,
    /// Azimuths: the columns.
    pub horizontal: Beams,
    /// Elevations: the rows (`Beams::FLAT` for a planar scanner).
    pub vertical: Beams,
    /// Minimum and maximum range (m).
    pub range: [f64; 2],
    /// Noise on every range (Gazebo's: per beam, one bias for the sensor). Its `precision`
    /// is the range resolution.
    pub noise: Noise,
    /// Scans per second.
    pub rate: f64,
    /// Measure each column at its own time while the simulation steps (see the module
    /// docs); otherwise each scan is measured at one instant, as Gazebo.
    pub rolling: bool,
    /// The body whose shapes the beams pass through: by default the site's own body.
    pub exclude: Option<usize>,
}

impl Lidar {
    /// A planar scanner all around (2D, like an RPLidar): `samples` beams over 360°,
    /// 0.1 m to `max_range`, 1 cm noise, 10 scans a second.
    pub fn planar(site: usize, samples: usize, max_range: f64) -> Self {
        let step = std::f64::consts::TAU / samples as f64;
        Self {
            site,
            horizontal: Beams {
                samples,
                min: 0.0,
                max: std::f64::consts::TAU - step,
            },
            vertical: Beams::FLAT,
            range: [0.1, max_range],
            noise: Noise::gaussian(0.01),
            rate: 10.0,
            rolling: false,
            exclude: None,
        }
    }

    /// A 16-beam spinning lidar like a Velodyne VLP-16: 16 rows from −15° to +15°, 1800
    /// columns (0.2°), 0.5 to 100 m, 3 cm noise, 10 scans a second, rolling.
    pub fn vlp16(site: usize) -> Self {
        let step = std::f64::consts::TAU / 1800.0;
        Self {
            site,
            horizontal: Beams {
                samples: 1800,
                min: 0.0,
                max: std::f64::consts::TAU - step,
            },
            vertical: Beams {
                samples: 16,
                min: (-15.0f64).to_radians(),
                max: 15.0f64.to_radians(),
            },
            range: [0.5, 100.0],
            noise: Noise::gaussian(0.03),
            rate: 10.0,
            rolling: true,
            exclude: None,
        }
    }

    /// The direction of row `r`, column `c`, in the sensor's frame.
    pub fn direction(&self, r: usize, c: usize) -> Vec3 {
        let (az, el) = (self.horizontal.angle(c), self.vertical.angle(r));
        [el.cos() * az.cos(), el.cos() * az.sin(), el.sin()]
    }
}

/// One point of a scan.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Point {
    /// In the sensor's frame at the moment it was measured (as a lidar driver reports it).
    pub xyz: Vec3,
    /// Its row (a Velodyne's `ring`).
    pub ring: u16,
    /// When it was measured, after the scan's start (s).
    pub time: f32,
    /// The body it hit (`WORLD` for the ground and static world).
    pub body: u32,
}

/// One full scan.
#[derive(Debug, Clone, PartialEq)]
pub struct Scan {
    /// When the scan started (simulation time, s).
    pub time: f64,
    /// Azimuth of every column and elevation of every row (rad).
    pub azimuths: Vec<f64>,
    pub elevations: Vec<f64>,
    /// Range of every beam (m), row-major: `ranges[row * columns + column]`; `+∞` no
    /// return, `−∞` closer than the minimum range.
    pub ranges: Vec<f32>,
    /// The body each beam hit; `u32::MAX` with no return.
    pub bodies: Vec<u32>,
    /// When each column was measured, after `time` (all 0 unless rolling).
    pub column_time: Vec<f64>,
    /// The sensor's true world pose when each column was measured.
    pub column_pose: Vec<(Vec3, Quat)>,
    pub range_limits: [f64; 2],
}

impl Scan {
    pub fn rows(&self) -> usize {
        self.elevations.len()
    }

    pub fn columns(&self) -> usize {
        self.azimuths.len()
    }

    /// The range of row `r`, column `c`.
    pub fn range(&self, r: usize, c: usize) -> f32 {
        self.ranges[r * self.columns() + c]
    }

    /// The direction of row `r`, column `c` in the sensor's frame.
    fn dir(&self, r: usize, c: usize) -> Vec3 {
        let (az, el) = (self.azimuths[c], self.elevations[r]);
        [el.cos() * az.cos(), el.cos() * az.sin(), el.sin()]
    }

    /// Every return as a point in the sensor's frame at its own time (what a lidar driver
    /// publishes, ready for deskewing), row by row.
    pub fn points(&self) -> Vec<Point> {
        let mut out = Vec::new();
        for r in 0..self.rows() {
            for c in 0..self.columns() {
                let d = self.range(r, c);
                if d.is_finite() {
                    let u = self.dir(r, c);
                    out.push(Point {
                        xyz: u.map(|x| x * d as f64),
                        ring: r as u16,
                        time: self.column_time[c] as f32,
                        body: self.bodies[r * self.columns() + c],
                    });
                }
            }
        }
        out
    }

    /// Every return in the world frame, each placed with the sensor's true pose when it was
    /// measured: the perfectly deskewed cloud (ground truth for mapping).
    pub fn points_world(&self) -> Vec<Vec3> {
        let mut out = Vec::new();
        for r in 0..self.rows() {
            for c in 0..self.columns() {
                let d = self.range(r, c);
                if d.is_finite() {
                    let (p, q) = self.column_pose[c];
                    out.push(add(p, quat_rotate(q, self.dir(r, c).map(|x| x * d as f64))));
                }
            }
        }
        out
    }

    /// Row `r` as a ROS `sensor_msgs/LaserScan`: `(angle_min, angle_increment, ranges)`.
    pub fn laser_scan(&self, r: usize) -> (f64, f64, Vec<f32>) {
        let n = self.columns();
        let inc = if n > 1 {
            self.azimuths[1] - self.azimuths[0]
        } else {
            0.0
        };
        (
            self.azimuths[0],
            inc,
            self.ranges[r * n..(r + 1) * n].to_vec(),
        )
    }
}

/// A working lidar: its settings, noise, and the scan in progress. Call `update` after
/// every step; it returns each scan when it is complete.
#[derive(Debug, Clone)]
pub struct LidarSensor {
    pub lidar: Lidar,
    noise: NoiseChannel,
    /// When the next scan starts.
    next: Option<f64>,
    partial: Option<Scan>,
    /// Columns of the scan in progress already measured.
    done: usize,
}

impl LidarSensor {
    /// A lidar; the same `seed` gives the same noise.
    pub fn new(lidar: Lidar, seed: u64) -> Self {
        let noise = NoiseChannel::new(lidar.noise, seed);
        Self {
            lidar,
            noise,
            next: None,
            partial: None,
            done: 0,
        }
    }

    fn empty_scan(&self, time: f64) -> Scan {
        let l = &self.lidar;
        let (rows, cols) = (l.vertical.samples, l.horizontal.samples);
        let period = 1.0 / l.rate;
        Scan {
            time,
            azimuths: l.horizontal.angles(),
            elevations: l.vertical.angles(),
            ranges: vec![f32::INFINITY; rows * cols],
            bodies: vec![u32::MAX; rows * cols],
            column_time: (0..cols)
                .map(|c| {
                    if l.rolling {
                        period * c as f64 / cols as f64
                    } else {
                        0.0
                    }
                })
                .collect(),
            column_pose: vec![([0.0; 3], [1.0, 0.0, 0.0, 0.0]); cols],
            range_limits: l.range,
        }
    }

    /// Measure columns `cols` of `scan` from the current poses.
    fn measure(
        &mut self,
        model: &Model,
        data: &Data,
        scan: &mut Scan,
        cols: std::ops::Range<usize>,
    ) {
        use rayon::prelude::*;
        if cols.is_empty() {
            return;
        }
        let l = &self.lidar;
        let (body, pos, quat) = frame_pose(model, data, Frame::Site(l.site));
        let exclude = l.exclude.or((body != crate::WORLD).then_some(body));
        let world = Scene::new(model, data, exclude);
        let ncol = l.horizontal.samples;
        // Exact distances in parallel; noise after, in a fixed order (reproducible).
        let beams: Vec<(usize, usize)> = (0..l.vertical.samples)
            .flat_map(|r| cols.clone().map(move |c| (r, c)))
            .collect();
        let hits: Vec<Option<(f64, usize)>> = beams
            .par_iter()
            .map(|&(r, c)| {
                let dir = quat_rotate(quat, l.direction(r, c));
                world
                    .cast(model, pos, dir)
                    .filter(|h| h.dist <= l.range[1] * 1.5)
                    .map(|h| (h.dist, h.body))
            })
            .collect();
        let dt = 1.0 / l.rate;
        let [lo, hi] = l.range;
        for (&(r, c), hit) in beams.iter().zip(hits) {
            let i = r * ncol + c;
            if let Some((d, b)) = hit {
                let d = self.noise.apply(d, dt);
                if d > hi {
                    continue;
                }
                scan.ranges[i] = if d < lo { f32::NEG_INFINITY } else { d as f32 };
                scan.bodies[i] = b as u32;
            }
        }
        for c in cols {
            scan.column_pose[c] = (pos, quat);
        }
    }

    /// A whole scan now, at one instant, whatever the rate (`rolling` ignored).
    pub fn scan_now(&mut self, model: &Model, data: &mut Data) -> Scan {
        sync(model, data);
        let mut scan = self.empty_scan(data.time);
        scan.column_time.fill(0.0);
        let n = self.lidar.horizontal.samples;
        self.measure(model, data, &mut scan, 0..n);
        scan
    }

    /// Call after every step: returns a scan each time one is complete (`rate` a second).
    /// Rolling, it measures the columns whose time has come since the last call.
    pub fn update(&mut self, model: &Model, data: &mut Data) -> Option<Scan> {
        let t = data.time;
        let next = *self.next.get_or_insert(t);
        let period = 1.0 / self.lidar.rate;
        if self.partial.is_none() {
            // A little tolerance: times are sums of time steps.
            if t + 1e-9 < next {
                return None;
            }
            self.partial = Some(self.empty_scan(next));
            self.done = 0;
        }
        sync(model, data);
        let mut scan = self.partial.take().unwrap();
        let n = self.lidar.horizontal.samples;
        let upto = if self.lidar.rolling {
            let elapsed = t - scan.time;
            scan.column_time
                .iter()
                .take_while(|&&ct| ct <= elapsed + 1e-9)
                .count()
        } else {
            n
        };
        self.measure(model, data, &mut scan, self.done..upto);
        self.done = upto;
        if upto < n {
            self.partial = Some(scan);
            return None;
        }
        self.next = Some(scan.time + period);
        Some(scan)
    }
}

/// Bring positions and velocities to `data.time` (after `step`, they are those of the
/// step's start): cheap, and what every `nav` sensor reads.
pub(crate) fn sync(model: &Model, data: &mut Data) {
    crate::physics::kinematics::fwd_position(model, data);
    crate::physics::kinematics::fwd_velocity(model, data);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::physics::sensor::SiteShape;
    use crate::{BodyDesc, JointKind, WORLD};

    /// A 4 × 4 m room (inner faces at ±2 m), a lidar site on a body sliding along x.
    fn room() -> (Model, usize, usize) {
        let mut m = Model::new(0.001);
        for (x, y, hx, hy) in [
            (2.1, 0.0, 0.1, 2.2),
            (-2.1, 0.0, 0.1, 2.2),
            (0.0, 2.1, 2.2, 0.1),
            (0.0, -2.1, 2.2, 0.1),
        ] {
            m.add_geom_box(WORLD, [x, y, 1.0], [1.0, 0.0, 0.0, 0.0], [hx, hy, 1.0]);
        }
        let cart = m.add_body(
            "cart",
            WORLD,
            BodyDesc {
                pos: [0.0, 0.0, 0.5],
                mass: 1.0,
                inertia: [0.1; 3],
                ..Default::default()
            },
        );
        let j = m.add_joint(cart, JointKind::Slide, [1.0, 0.0, 0.0]);
        let site = m.add_site(
            "lidar",
            cart,
            [0.0; 3],
            [1.0, 0.0, 0.0, 0.0],
            SiteShape::Sphere,
            [0.01; 3],
        );
        (m, site, j)
    }

    fn exact(mut l: Lidar) -> Lidar {
        l.noise = Noise::NONE;
        l
    }

    #[test]
    fn a_planar_scan_of_a_square_room() {
        let (m, site, _) = room();
        let mut d = Data::new(&m);
        let mut s = LidarSensor::new(exact(Lidar::planar(site, 8, 10.0)), 0);
        let scan = s.scan_now(&m, &mut d);
        // Every 45°: walls at 2 m straight on, 2√2 m on the diagonals.
        for c in 0..8 {
            let want = if c % 2 == 0 { 2.0 } else { 2.0 * 2f64.sqrt() };
            assert!((scan.range(0, c) as f64 - want).abs() < 1e-5, "{c}");
        }
        let pts = scan.points();
        assert_eq!(pts.len(), 8);
        assert!((pts[2].xyz[1] - 2.0).abs() < 1e-5 && pts[2].xyz[0].abs() < 1e-5);
        let (a0, inc, r) = scan.laser_scan(0);
        assert_eq!((a0, r.len()), (0.0, 8));
        assert!((inc - std::f64::consts::FRAC_PI_4).abs() < 1e-12);
    }

    #[test]
    fn ranges_out_of_limits_follow_ros() {
        let (m, site, _) = room();
        let mut d = Data::new(&m);
        let mut l = exact(Lidar::planar(site, 4, 1.5));
        let mut s = LidarSensor::new(l.clone(), 0);
        assert!(
            s.scan_now(&m, &mut d)
                .ranges
                .iter()
                .all(|r| *r == f32::INFINITY)
        );
        l.range = [2.5, 10.0];
        let mut s = LidarSensor::new(l, 0);
        assert!(
            s.scan_now(&m, &mut d)
                .ranges
                .iter()
                .all(|r| *r == f32::NEG_INFINITY)
        );
    }

    #[test]
    fn rows_reach_the_floor_and_ceiling_where_geometry_says() {
        let (mut m, site, _) = room();
        m.ground = Some(Default::default());
        let mut d = Data::new(&m);
        let mut l = exact(Lidar::vlp16(site));
        l.horizontal = Beams {
            samples: 1,
            min: 0.0,
            max: 0.0,
        };
        l.vertical = Beams {
            samples: 2,
            min: -0.5,
            max: 0.2,
        };
        let scan = LidarSensor::new(l, 0).scan_now(&m, &mut d);
        // Down 0.5 rad from 0.5 m: the floor at 0.5 / sin 0.5; up 0.2 rad: the wall.
        assert!((scan.range(0, 0) as f64 - 0.5 / 0.5f64.sin()).abs() < 1e-5);
        assert!((scan.range(1, 0) as f64 - 2.0 / 0.2f64.cos()).abs() < 1e-5);
        assert_eq!(scan.bodies[0], WORLD as u32);
    }

    #[test]
    fn noise_has_gazebo_spread() {
        let (m, site, _) = room();
        let mut d = Data::new(&m);
        let mut l = Lidar::planar(site, 2000, 10.0);
        l.horizontal.max = 0.0; // every beam straight ahead: 2 m
        l.noise = Noise::gaussian(0.02);
        let scan = LidarSensor::new(l, 5).scan_now(&m, &mut d);
        let r: Vec<f64> = scan.ranges.iter().map(|&x| x as f64 - 2.0).collect();
        let mean = r.iter().sum::<f64>() / r.len() as f64;
        let sd = (r.iter().map(|x| (x - mean) * (x - mean)).sum::<f64>() / r.len() as f64).sqrt();
        assert!(
            mean.abs() < 0.003 && (sd - 0.02).abs() < 0.002,
            "{mean} {sd}"
        );
    }

    #[test]
    fn scans_come_at_the_rate_and_rolling_scans_are_skewed_by_motion() {
        let (m, site, j) = room();
        let mut d = Data::new(&m);
        let mut l = exact(Lidar::planar(site, 4, 10.0));
        l.rolling = true;
        l.rate = 10.0;
        let mut s = LidarSensor::new(l, 0);
        let mut scans = Vec::new();
        // Gliding along +x at 1 m/s, nothing pushing.
        d.qvel[m.joints.dof_adr[j]] = 1.0;
        for _ in 0..250 {
            crate::step(&m, &mut d);
            if let Some(sc) = s.update(&m, &mut d) {
                scans.push(sc);
            }
        }
        assert_eq!(scans.len(), 2, "two full scans in 0.25 s at 10 Hz");
        let sc = &scans[0];
        assert!((sc.time - 0.001).abs() < 1e-9);
        // Column c (azimuth c·90°) is measured c/4 of a period later, so the cart has moved.
        assert!((sc.column_time[2] - 0.05).abs() < 1e-9);
        let x = |c: usize| sc.column_pose[c].0[0];
        // Facing +x at the start: 2 m − x0; facing −x half a scan later: 2 m + x2.
        assert!((sc.range(0, 0) as f64 - (2.0 - x(0))).abs() < 1e-5);
        assert!((sc.range(0, 2) as f64 - (2.0 + x(2))).abs() < 1e-5);
        assert!((x(2) - x(0) - 0.05).abs() < 2e-3, "moved 5 cm in between");
        // The deskewed world points lie on the walls exactly.
        let w = sc.points_world();
        assert!((w[0][0] - 2.0).abs() < 1e-5 && (w[2][0] + 2.0).abs() < 1e-5);
    }
}
