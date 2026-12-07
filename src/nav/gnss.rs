//! GNSS (GPS): Gazebo's NavSat sensor, plus the sky. The world is placed on the Earth by a
//! geodetic origin (Gazebo's `<spherical_coordinates>`), and the receiver reports WGS-84
//! latitude, longitude and altitude and an east-north-up velocity, with noise in metres.
//!
//! Unlike Gazebo, the receiver sees the sky. A constellation of satellites is cast against
//! the world: buildings, trees and roofs hide some, and the fix degrades as a real one does.
//! The dilution of precision (DOP) of the satellites still in view scales the errors, and
//! with fewer than four in view there is no fix.
//!
//! ```
//! use gaitkeeper::nav::gnss::Geodetic;
//! // A world whose origin is in Zurich, x pointing east.
//! let origin = Geodetic::new(47.3769, 8.5417, 408.0, 0.0);
//! let (lat, lon, alt) = origin.to_geodetic([0.0, 1000.0, 0.0]); // 1 km north
//! assert!((lat - 47.3859).abs() < 1e-3 && (lon - 8.5417).abs() < 1e-9);
//! let back = origin.to_local(lat, lon, alt);
//! assert!((back[1] - 1000.0).abs() < 1e-6);
//! ```

use crate::math::{Vec3, dot};
use crate::nav::noise::{Noise, NoiseChannel};
use crate::physics::data::Data;
use crate::physics::model::Model;
use crate::physics::ray::Scene;
use crate::physics::sensor::{Frame, frame_pose};

/// WGS-84's semi-major axis (m) and flattening.
pub const WGS84_A: f64 = 6_378_137.0;
pub const WGS84_F: f64 = 1.0 / 298.257_223_563;
const E2: f64 = WGS84_F * (2.0 - WGS84_F);

/// Where the world's origin is on the Earth (Gazebo's `<spherical_coordinates>`, ENU).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Geodetic {
    /// Of the world's origin: degrees, and metres above the WGS-84 ellipsoid.
    pub latitude: f64,
    pub longitude: f64,
    pub elevation: f64,
    /// How far the world is turned from east-north-up, degrees, clockwise seen from above
    /// (Gazebo's `heading_deg`): at 0 the world's x is east and y north.
    pub heading: f64,
    ecef: Vec3,
}

impl Geodetic {
    pub fn new(latitude: f64, longitude: f64, elevation: f64, heading: f64) -> Self {
        Self {
            latitude,
            longitude,
            elevation,
            heading,
            ecef: ecef(latitude.to_radians(), longitude.to_radians(), elevation),
        }
    }

    /// World axes to east-north-up.
    pub fn world_to_enu(&self, v: Vec3) -> Vec3 {
        let (s, c) = self.heading.to_radians().sin_cos();
        [c * v[0] + s * v[1], -s * v[0] + c * v[1], v[2]]
    }

    /// East-north-up to world axes.
    pub fn enu_to_world(&self, v: Vec3) -> Vec3 {
        let (s, c) = self.heading.to_radians().sin_cos();
        [c * v[0] - s * v[1], s * v[0] + c * v[1], v[2]]
    }

    /// A world point's latitude and longitude (degrees) and altitude (m, ellipsoidal).
    pub fn to_geodetic(&self, p: Vec3) -> (f64, f64, f64) {
        let [e, n, u] = self.world_to_enu(p);
        let [r0, r1, r2] = self.enu_rows();
        let x = [0, 1, 2].map(|k| self.ecef[k] + r0[k] * e + r1[k] * n + r2[k] * u);
        let (lat, lon, alt) = geodetic(x);
        (lat.to_degrees(), lon.to_degrees(), alt)
    }

    /// The world point at this latitude, longitude (degrees) and altitude.
    pub fn to_local(&self, latitude: f64, longitude: f64, altitude: f64) -> Vec3 {
        let x = ecef(latitude.to_radians(), longitude.to_radians(), altitude);
        let d = [0, 1, 2].map(|k| x[k] - self.ecef[k]);
        let [r0, r1, r2] = self.enu_rows();
        self.enu_to_world([dot(r0, d), dot(r1, d), dot(r2, d)])
    }

    /// East, north and up at the origin, in Earth-centred axes.
    fn enu_rows(&self) -> [Vec3; 3] {
        let (sp, cp) = self.latitude.to_radians().sin_cos();
        let (sl, cl) = self.longitude.to_radians().sin_cos();
        [
            [-sl, cl, 0.0],
            [-sp * cl, -sp * sl, cp],
            [cp * cl, cp * sl, sp],
        ]
    }
}

impl Default for Geodetic {
    /// Gazebo's default: latitude, longitude and elevation 0, no heading.
    fn default() -> Self {
        Self::new(0.0, 0.0, 0.0, 0.0)
    }
}

/// Earth-centred, Earth-fixed coordinates of a geodetic point (radians, m).
fn ecef(lat: f64, lon: f64, h: f64) -> Vec3 {
    let (sp, cp) = lat.sin_cos();
    let n = WGS84_A / (1.0 - E2 * sp * sp).sqrt();
    [
        (n + h) * cp * lon.cos(),
        (n + h) * cp * lon.sin(),
        (n * (1.0 - E2) + h) * sp,
    ]
}

/// The geodetic point (radians, m) of Earth-centred coordinates.
fn geodetic(x: Vec3) -> (f64, f64, f64) {
    let p = x[0].hypot(x[1]);
    let lon = x[1].atan2(x[0]);
    let mut lat = x[2].atan2(p * (1.0 - E2));
    for _ in 0..10 {
        let s = lat.sin();
        let n = WGS84_A / (1.0 - E2 * s * s).sqrt();
        lat = (x[2] + E2 * n * s).atan2(p);
    }
    let (s, c) = lat.sin_cos();
    let h = p * c + x[2] * s - WGS84_A * (1.0 - E2 * s * s).sqrt();
    (lat, lon, h)
}

/// A GNSS receiver.
#[derive(Debug, Clone, PartialEq)]
pub struct NavSat {
    /// Where the antenna is.
    pub site: usize,
    /// Where the world is on the Earth.
    pub origin: Geodetic,
    /// Noise in metres on east and north, on up, and in m/s on the velocities, with all
    /// satellites in view (Gazebo's four NavSat noises).
    pub horizontal: Noise,
    pub vertical: Noise,
    pub horizontal_velocity: Noise,
    pub vertical_velocity: Noise,
    /// Fixes per second.
    pub rate: f64,
    /// The satellites' directions (unit, east-north-up). Empty: the sky is not checked,
    /// every fix is good (Gazebo's behaviour).
    pub satellites: Vec<Vec3>,
    /// Bodies the sky check sees through: by default the antenna's own.
    pub exclude: Option<usize>,
}

impl NavSat {
    /// A consumer receiver: 1.5 m horizontal and 3 m vertical errors that wander (most of
    /// a GNSS error is slow), 5 cm/s velocity noise, 10 Hz, and twelve satellites above
    /// 10° (seeded).
    pub fn consumer(site: usize, origin: Geodetic, seed: u64) -> Self {
        let wander = |sd: f64| Noise {
            stddev: 0.3 * sd,
            dynamic_bias_stddev: sd,
            dynamic_bias_correlation_time: 60.0,
            ..Noise::NONE
        };
        Self {
            site,
            origin,
            horizontal: wander(1.5),
            vertical: wander(3.0),
            horizontal_velocity: Noise::gaussian(0.05),
            vertical_velocity: Noise::gaussian(0.1),
            rate: 10.0,
            satellites: sky(12, 10.0, seed),
            exclude: None,
        }
    }

    /// An RTK receiver: 1 cm horizontal, 2 cm vertical, 1 cm/s, 10 Hz, the same sky.
    pub fn rtk(site: usize, origin: Geodetic, seed: u64) -> Self {
        Self {
            horizontal: Noise::gaussian(0.01),
            vertical: Noise::gaussian(0.02),
            horizontal_velocity: Noise::gaussian(0.01),
            vertical_velocity: Noise::gaussian(0.01),
            ..Self::consumer(site, origin, seed)
        }
    }
}

/// `n` satellite directions spread over the sky above `mask` degrees (east-north-up),
/// seeded: equal areas of sky, so more of them low than overhead, as seen from the ground.
pub fn sky(n: usize, mask: f64, seed: u64) -> Vec<Vec3> {
    let mut rng = crate::train::envs::Rng::new(seed ^ 0x5a7e_111e);
    let lo = mask.to_radians().sin();
    (0..n)
        .map(|i| {
            // Stratified in azimuth so they do not bunch.
            let az = std::f64::consts::TAU * (i as f64 + rng.uniform()) / n as f64;
            let el = rng.range(lo, 1.0).asin();
            [el.cos() * az.cos(), el.cos() * az.sin(), el.sin()]
        })
        .collect()
}

/// What the receiver knows about its fix.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Fix {
    /// Fewer than four satellites in view: no position.
    None,
    Fix,
}

/// A GNSS reading (as ROS's `NavSatFix` with a velocity).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NavSatReading {
    pub time: f64,
    pub fix: Fix,
    /// Degrees, and metres above the ellipsoid; NaN without a fix.
    pub latitude: f64,
    pub longitude: f64,
    pub altitude: f64,
    /// East, north, up (m/s); NaN without a fix.
    pub velocity: Vec3,
    /// Satellites in view, and the dilution of precision of their geometry (∞ without a
    /// fix): horizontal and vertical.
    pub satellites: usize,
    pub hdop: f64,
    pub vdop: f64,
    /// The variances of east, north and up (m²) the receiver reports.
    pub covariance: Vec3,
}

/// A working receiver.
#[derive(Debug, Clone)]
pub struct NavSatSensor {
    pub navsat: NavSat,
    pos: [NoiseChannel; 3],
    vel: [NoiseChannel; 3],
    /// The DOP with every satellite in view: errors are scaled by DOP over this.
    open_dop: (f64, f64),
    next: Option<f64>,
}

impl NavSatSensor {
    /// The same `seed` gives the same noise.
    pub fn new(navsat: NavSat, seed: u64) -> Self {
        let ch = |n: Noise, k: u64| NoiseChannel::new(n, seed.wrapping_mul(6).wrapping_add(k));
        let n = &navsat;
        let open = dop(&n.satellites).unwrap_or((1.0, 1.0));
        Self {
            pos: [ch(n.horizontal, 0), ch(n.horizontal, 1), ch(n.vertical, 2)],
            vel: [
                ch(n.horizontal_velocity, 3),
                ch(n.horizontal_velocity, 4),
                ch(n.vertical_velocity, 5),
            ],
            open_dop: open,
            navsat,
            next: None,
        }
    }

    /// The satellites the antenna sees now.
    pub fn visible(&self, model: &Model, data: &Data) -> Vec<Vec3> {
        let n = &self.navsat;
        if n.satellites.is_empty() {
            return Vec::new();
        }
        let (body, pos, _) = frame_pose(model, data, Frame::Site(n.site));
        let exclude = n.exclude.or((body != crate::WORLD).then_some(body));
        let world = Scene::new(model, data, exclude);
        n.satellites
            .iter()
            .filter(|s| {
                let dir = n.origin.enu_to_world(**s);
                world.cast(model, pos, dir).is_none()
            })
            .copied()
            .collect()
    }

    /// A reading now.
    pub fn read_now(&mut self, model: &Model, data: &mut Data) -> NavSatReading {
        use crate::physics::support::object_velocity;
        crate::nav::lidar::sync(model, data);
        let n = &self.navsat;
        let dt = 1.0 / n.rate;
        // The geometry of the satellites in view sets how large the errors are.
        let (scale_h, scale_v, satellites, hdop, vdop) = if n.satellites.is_empty() {
            (1.0, 1.0, 0, 1.0, 1.0)
        } else {
            let seen = self.visible(model, data);
            match dop(&seen) {
                Some((h, v)) => (h / self.open_dop.0, v / self.open_dop.1, seen.len(), h, v),
                None => {
                    // Keep the error processes going (their state is in time).
                    for c in self.pos.iter_mut().chain(&mut self.vel) {
                        c.apply(0.0, dt);
                    }
                    return NavSatReading {
                        time: data.time,
                        fix: Fix::None,
                        latitude: f64::NAN,
                        longitude: f64::NAN,
                        altitude: f64::NAN,
                        velocity: [f64::NAN; 3],
                        satellites: seen.len(),
                        hdop: f64::INFINITY,
                        vdop: f64::INFINITY,
                        covariance: [f64::INFINITY; 3],
                    };
                }
            }
        };
        let f = Frame::Site(n.site);
        let (_, pos, _) = frame_pose(model, data, f);
        let v = object_velocity(model, data, f, false);
        let enu_v = n.origin.world_to_enu([v[3], v[4], v[5]]);
        let sc = [scale_h, scale_h, scale_v];
        let err = [0, 1, 2].map(|k| self.pos[k].apply(0.0, dt) * sc[k]);
        let p = n.origin.world_to_enu(pos);
        let p = n
            .origin
            .enu_to_world([p[0] + err[0], p[1] + err[1], p[2] + err[2]]);
        let (latitude, longitude, altitude) = n.origin.to_geodetic(p);
        let velocity = [0, 1, 2].map(|k| self.vel[k].apply(enu_v[k], dt));
        let var = |noise: &Noise, s: f64| {
            let sd = (noise.stddev * noise.stddev
                + noise.bias_stddev * noise.bias_stddev
                + noise.dynamic_bias_stddev * noise.dynamic_bias_stddev)
                .sqrt();
            (sd * s).powi(2)
        };
        let ch = var(&n.horizontal, scale_h);
        NavSatReading {
            time: data.time,
            fix: Fix::Fix,
            latitude,
            longitude,
            altitude,
            velocity,
            satellites,
            hdop,
            vdop,
            covariance: [ch, ch, var(&n.vertical, scale_v)],
        }
    }

    /// Call after every step: a reading `rate` times a second.
    pub fn update(&mut self, model: &Model, data: &mut Data) -> Option<NavSatReading> {
        let next = *self.next.get_or_insert(data.time);
        if data.time + 1e-9 < next {
            return None;
        }
        self.next = Some(next + 1.0 / self.navsat.rate);
        Some(self.read_now(model, data))
    }
}

/// The horizontal and vertical dilution of precision of satellites in these directions
/// (east-north-up), or `None` with fewer than four or a degenerate geometry.
pub fn dop(satellites: &[Vec3]) -> Option<(f64, f64)> {
    if satellites.len() < 4 {
        return None;
    }
    // Q = (GᵀG)⁻¹, with a row [−e, 1] per satellite (position and clock).
    let mut a = [[0.0; 8]; 4];
    for s in satellites {
        let g = [-s[0], -s[1], -s[2], 1.0];
        for i in 0..4 {
            for j in 0..4 {
                a[i][j] += g[i] * g[j];
            }
        }
    }
    for (i, row) in a.iter_mut().enumerate() {
        row[4 + i] = 1.0;
    }
    // Gauss-Jordan with partial pivoting.
    for c in 0..4 {
        let p = (c..4).max_by(|&i, &j| a[i][c].abs().total_cmp(&a[j][c].abs()))?;
        if a[p][c].abs() < 1e-9 {
            return None;
        }
        a.swap(c, p);
        let d = a[c][c];
        for x in a[c].iter_mut() {
            *x /= d;
        }
        for r in 0..4 {
            if r != c {
                let f = a[r][c];
                let pivot = a[c];
                for (x, y) in a[r].iter_mut().zip(pivot) {
                    *x -= f * y;
                }
            }
        }
    }
    Some(((a[0][4] + a[1][5]).sqrt(), a[2][6].sqrt()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::physics::model::BodyDesc;
    use crate::physics::sensor::SiteShape;
    use crate::{JointKind, WORLD};

    #[test]
    fn geodetic_conversions_match_the_ellipsoid() {
        // On the equator, 1 km north is 1 km over the meridian's radius of curvature.
        let o = Geodetic::default();
        let (lat, lon, alt) = o.to_geodetic([0.0, 1000.0, 0.0]);
        let m = WGS84_A * (1.0 - E2);
        assert!((lat.to_radians() - 1000.0 / m).abs() < 1e-11, "{lat}");
        assert_eq!(lon, 0.0);
        // The tangent plane rises above the Earth: d²/2R.
        assert!((alt - 1000.0f64.powi(2) / (2.0 * m)).abs() < 1e-3, "{alt}");
        // At 60° north, 1 km east is 1 km over the parallel's radius.
        let o = Geodetic::new(60.0, 10.0, 0.0, 0.0);
        let (_, lon, _) = o.to_geodetic([1000.0, 0.0, 0.0]);
        let s = 60f64.to_radians().sin();
        let n = WGS84_A / (1.0 - E2 * s * s).sqrt();
        let want = 10.0 + (1000.0 / (n * 60f64.to_radians().cos())).to_degrees();
        assert!((lon - want).abs() < 1e-9, "{lon} {want}");
        // Round trips, far away and with a heading.
        let o = Geodetic::new(-33.9, 151.2, 50.0, 30.0);
        for p in [
            [0.0, 0.0, 0.0],
            [12_345.0, -6_789.0, 321.0],
            [-50e3, 80e3, -100.0],
        ] {
            let (a, b, c) = o.to_geodetic(p);
            let q = o.to_local(a, b, c);
            assert!((0..3).all(|k| (p[k] - q[k]).abs() < 1e-6), "{p:?} {q:?}");
        }
        let (a, b, c) = o.to_geodetic([0.0; 3]);
        assert!((a + 33.9).abs() < 1e-12 && (b - 151.2).abs() < 1e-12 && (c - 50.0).abs() < 1e-6);
        // Heading 90: the world's x points south.
        let o = Geodetic::new(0.0, 0.0, 0.0, 90.0);
        assert!(o.to_geodetic([100.0, 0.0, 0.0]).0 < 0.0);
    }

    #[test]
    fn dop_is_good_for_a_spread_sky_and_bad_for_a_bunched_one() {
        let spread = sky(12, 10.0, 1);
        let (h, v) = dop(&spread).unwrap();
        assert!(h < 1.5 && v < 3.0, "{h} {v}");
        // All low in one direction: poor geometry.
        let bunched: Vec<Vec3> = (0..5)
            .map(|i| {
                let (az, el) = (0.1 * i as f64, 0.3 + 0.05 * i as f64);
                [el.cos() * az.cos(), el.cos() * az.sin(), el.sin()]
            })
            .collect();
        let (hb, _) = dop(&bunched).unwrap();
        assert!(hb > 5.0 * h, "{hb}");
        assert!(dop(&spread[..3]).is_none());
    }

    /// An antenna on a cart that slides along x at 2 m/s, and (optionally) a roof or wall.
    fn world(cover: Option<([f64; 3], [f64; 3])>) -> (Model, Data, usize) {
        let mut m = Model::new(0.002);
        let cart = m.add_body(
            "cart",
            WORLD,
            BodyDesc {
                pos: [0.0, 0.0, 1.0],
                mass: 1.0,
                inertia: [0.1; 3],
                ..Default::default()
            },
        );
        m.add_joint(cart, JointKind::Slide, [1.0, 0.0, 0.0]);
        let site = m.add_site(
            "gps",
            cart,
            [0.0; 3],
            [1.0, 0.0, 0.0, 0.0],
            SiteShape::Sphere,
            [0.01; 3],
        );
        if let Some((pos, half)) = cover {
            m.add_geom_box(WORLD, pos, [1.0, 0.0, 0.0, 0.0], half);
        }
        let mut d = Data::new(&m);
        d.qvel[0] = 2.0;
        (m, d, site)
    }

    #[test]
    fn readings_are_where_and_how_fast_the_antenna_is_with_the_noise_asked() {
        let (m, mut d, site) = world(None);
        let origin = Geodetic::new(47.0, 8.0, 400.0, 0.0);
        let mut g = NavSat::rtk(site, origin, 3);
        g.vertical = Noise::NONE;
        g.horizontal_velocity = Noise::NONE;
        let mut s = NavSatSensor::new(g, 3);
        let mut east = Vec::new();
        for _ in 0..2000 {
            let r = s.read_now(&m, &mut d);
            assert_eq!((r.fix, r.satellites), (Fix::Fix, 12));
            let p = origin.to_local(r.latitude, r.longitude, r.altitude);
            assert!((p[2] - 1.0).abs() < 1e-6); // up: no noise
            assert!((r.velocity[0] - 2.0).abs() < 1e-9 && r.velocity[1].abs() < 1e-9);
            east.push(p[0]);
        }
        let mean = east.iter().sum::<f64>() / east.len() as f64;
        let sd = (east.iter().map(|e| (e - mean).powi(2)).sum::<f64>() / east.len() as f64).sqrt();
        assert!(
            mean.abs() < 2e-3 && (sd - 0.01).abs() < 1.5e-3,
            "{mean} {sd}"
        );
    }

    #[test]
    fn a_roof_takes_the_fix_and_a_wall_degrades_it() {
        let origin = Geodetic::default();
        let read = |cover| {
            let (m, mut d, site) = world(cover);
            let mut s = NavSatSensor::new(NavSat::consumer(site, origin, 5), 5);
            s.read_now(&m, &mut d)
        };
        let open = read(None);
        assert_eq!(open.satellites, 12);
        // A roof 2 m over the antenna.
        let roof = read(Some(([0.0, 0.0, 3.0], [20.0, 20.0, 0.1])));
        assert_eq!((roof.fix, roof.satellites), (Fix::None, 0));
        assert!(roof.latitude.is_nan());
        // A 30 m wall 2 m to the north: the northern sky is gone.
        let wall = read(Some(([0.0, 2.5, 15.0], [200.0, 0.5, 15.0])));
        // (This sky: 6 of 12 left, HDOP 0.83 to 2.8, as in a street of tall buildings.)
        assert!((4..12).contains(&wall.satellites), "{}", wall.satellites);
        assert_eq!(wall.fix, Fix::Fix);
        assert!(wall.hdop > 2.0 * open.hdop && wall.covariance[0] > 4.0 * open.covariance[0]);
    }
}
