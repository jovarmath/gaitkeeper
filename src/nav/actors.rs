//! People walking through the world (Gazebo's actors), for navigation among people and
//! for testing SLAM against things that move. A person is a torso and head with two legs
//! that swing as they walk, so a lidar at shin height sees two legs stepping, as a real one
//! does (and leg detectors expect). They follow waypoints at walking speed, round a loop or
//! back and forth. Their motion is a function of time alone: every run is the same.
//!
//! People are mocap bodies. They are seen by every sensor and push the robot if it runs
//! into them, but nothing pushes them back.
//!
//! ```
//! use gaitkeeper::prelude::*;
//! use gaitkeeper::nav::actors::{Person, PersonDesc};
//!
//! let mut model = Model::new(0.002);
//! model.ground = Some(Default::default());
//! let walker = Person::add(&mut model, "walker", PersonDesc::new(vec![[0.0, 0.0], [4.0, 0.0]]));
//! let mut data = Data::new(&model);
//! for _ in 0..1000 {
//!     walker.apply(&mut data); // before each step
//!     step(&model, &mut data);
//! }
//! let ([x, _], _) = walker.at(data.time);
//! assert!((x - 2.4).abs() < 0.01); // 2 s at 1.2 m/s
//! ```

use crate::math::{Quat, quat_from_axis_angle, quat_mul};
use crate::physics::data::Data;
use crate::physics::model::{BodyDesc, GeomShape, Model, UsedBy};

/// How a person looks and walks.
#[derive(Debug, Clone, PartialEq)]
pub struct PersonDesc {
    /// Where they walk (m, on the ground). One point: they stand there.
    pub waypoints: Vec<[f64; 2]>,
    /// Walking speed (m/s).
    pub speed: f64,
    /// Back to the first waypoint at the end (a loop); otherwise back and forth.
    pub looped: bool,
    /// How far along the route they start (m).
    pub start: f64,
    /// Torso radius (m); legs and head are in proportion to a 1.7 m adult.
    pub radius: f64,
    pub rgba: [f32; 4],
}

impl PersonDesc {
    /// An adult walking back and forth along `waypoints` at 1.2 m/s.
    pub fn new(waypoints: Vec<[f64; 2]>) -> Self {
        Self {
            waypoints,
            speed: 1.2,
            looped: false,
            start: 0.0,
            radius: 0.17,
            rgba: [0.85, 0.55, 0.4, 1.0],
        }
    }
}

const HIP: f64 = 0.9;
/// Hip to sole, 2 cm short of the floor when upright.
const LEG: f64 = 0.88;
const LEG_RADIUS: f64 = 0.07;
/// Metres walked per full stride (two steps), and how far legs swing (rad).
const STRIDE: f64 = 1.4;
const SWING: f64 = 0.35;

/// A person in the world.
#[derive(Debug, Clone, PartialEq)]
pub struct Person {
    pub desc: PersonDesc,
    /// The torso (with the head) and the left and right legs: mocap bodies.
    pub torso: usize,
    pub legs: [usize; 2],
    mocap: [usize; 3],
    /// The route's segment lengths, and its length one way (or round the loop).
    seg: Vec<f64>,
    length: f64,
}

impl Person {
    /// Add a person to the world.
    pub fn add(model: &mut Model, name: &str, desc: PersonDesc) -> Self {
        assert!(!desc.waypoints.is_empty(), "a person needs a waypoint");
        assert!(desc.speed >= 0.0);
        let mut pts = desc.waypoints.clone();
        if desc.looped && pts.len() > 1 {
            pts.push(pts[0]);
        }
        let seg: Vec<f64> = pts
            .windows(2)
            .map(|w| (w[1][0] - w[0][0]).hypot(w[1][1] - w[0][1]))
            .collect();
        let length = seg.iter().sum();
        let r = desc.radius;
        let body = |model: &mut Model, part: &str| {
            let b = model.add_body(
                &format!("{name}:{part}"),
                crate::WORLD,
                BodyDesc {
                    mass: 1.0,
                    inertia: [0.1; 3],
                    ..Default::default()
                },
            );
            model.set_mocap(b);
            b
        };
        let torso = body(model, "torso");
        let id = [1.0, 0.0, 0.0, 0.0];
        let t = model.add_geom(
            torso,
            [0.0, 0.0, HIP + 0.32],
            id,
            GeomShape::Capsule {
                radius: r,
                half_length: 0.2,
            },
            UsedBy::Constraint,
        );
        let h = model.add_geom(
            torso,
            [0.0, 0.0, HIP + 0.72],
            id,
            GeomShape::Sphere { radius: 0.65 * r },
            UsedBy::Constraint,
        );
        let mut legs = [0; 2];
        let mut geoms = vec![t, h];
        for (k, side) in ["left", "right"].into_iter().enumerate() {
            legs[k] = body(model, side);
            geoms.push(model.add_geom(
                legs[k],
                [0.0, 0.0, -0.5 * LEG],
                id,
                GeomShape::Capsule {
                    radius: LEG_RADIUS,
                    half_length: 0.5 * LEG - LEG_RADIUS,
                },
                UsedBy::Constraint,
            ));
        }
        for g in geoms {
            model.geoms.rgba[g] = desc.rgba;
        }
        let mocap = [torso, legs[0], legs[1]].map(|b| model.bodies.mocap[b].unwrap());
        Self {
            desc,
            torso,
            legs,
            mocap,
            seg,
            length,
        }
    }

    /// Where the person is at time `t`: ground position and heading.
    pub fn at(&self, t: f64) -> ([f64; 2], f64) {
        let (p, yaw, _) = self.walk(t);
        (p, yaw)
    }

    /// Position, heading, and distance walked.
    fn walk(&self, t: f64) -> ([f64; 2], f64, f64) {
        let d = &self.desc;
        let walked = d.start + d.speed * t;
        if self.length <= 0.0 {
            return (d.waypoints[0], 0.0, 0.0);
        }
        // Along the route: round the loop, or there and back.
        let (mut s, back) = if d.looped {
            (walked.rem_euclid(self.length), false)
        } else {
            let s = walked.rem_euclid(2.0 * self.length);
            if s > self.length {
                (2.0 * self.length - s, true)
            } else {
                (s, false)
            }
        };
        let mut pts = d.waypoints.clone();
        if d.looped {
            pts.push(pts[0]);
        }
        for (i, &l) in self.seg.iter().enumerate() {
            if s <= l || i + 1 == self.seg.len() {
                let (a, b) = (pts[i], pts[i + 1]);
                let f = if l > 0.0 { (s / l).min(1.0) } else { 0.0 };
                let mut yaw = (b[1] - a[1]).atan2(b[0] - a[0]);
                if back {
                    yaw = crate::nav::drive::wrap(yaw + std::f64::consts::PI);
                }
                return (
                    [a[0] + f * (b[0] - a[0]), a[1] + f * (b[1] - a[1])],
                    yaw,
                    walked,
                );
            }
            s -= l;
        }
        unreachable!()
    }

    /// Put the person where they are at `data.time`: call before every step.
    pub fn apply(&self, data: &mut Data) {
        self.apply_at(data, data.time);
    }

    /// Put the person where they are at time `t` on their own clock (see `Yielding`).
    pub fn apply_at(&self, data: &mut Data, t: f64) {
        let ([x, y], yaw, walked) = self.walk(t);
        let turn = quat_from_axis_angle([0.0, 0.0, 1.0], yaw);
        data.mocap_pos[self.mocap[0]] = [x, y, 0.0];
        data.mocap_quat[self.mocap[0]] = turn;
        let phase = std::f64::consts::TAU * walked / STRIDE;
        let swing = if self.desc.speed > 0.0 && self.length > 0.0 {
            SWING * phase.sin()
        } else {
            0.0
        };
        let (s, c) = yaw.sin_cos();
        for (k, side) in [1.0, -1.0].into_iter().enumerate() {
            let off = 0.55 * self.desc.radius * side;
            // Legs swing about the hip's sideways axis, in opposition.
            let leg: Quat = quat_mul(turn, quat_from_axis_angle([0.0, 1.0, 0.0], -swing * side));
            data.mocap_pos[self.mocap[1 + k]] = [x - s * off, y + c * off, HIP];
            data.mocap_quat[self.mocap[1 + k]] = leg;
        }
    }
}

/// Put every person where they are now: call before every step.
pub fn apply_all(people: &[Person], data: &mut Data) {
    for p in people {
        p.apply(data);
    }
}

/// People who stop for what is in their way (as people do for a robot), instead of
/// walking through it: each keeps their own clock, which stands still while something is
/// ahead of them, closer than `look` and within `width` of their line. Routes stay the same;
/// they are only late. Runs are still repeatable.
///
/// ```
/// # use gaitkeeper::prelude::*;
/// use gaitkeeper::nav::actors::{Person, PersonDesc, Yielding};
/// # let mut model = Model::new(0.002);
/// let people = vec![Person::add(&mut model, "p", PersonDesc::new(vec![[0.0, 0.0], [4.0, 0.0]]))];
/// let mut data = Data::new(&model);
/// let mut crowd = Yielding::new(&people);
/// for _ in 0..1000 {
///     crowd.apply(&people, &mut data, &[[1.5, 0.1]]); // a robot standing in the way
///     step(&model, &mut data);
/// }
/// let ([x, _], _) = people[0].at(crowd.clocks[0]);
/// assert!(x < 1.5 - crowd.look + 0.01 && crowd.waiting[0]);
/// ```
#[derive(Debug, Clone, PartialEq)]
pub struct Yielding {
    /// Each person's own time, and whether they are waiting now.
    pub clocks: Vec<f64>,
    pub waiting: Vec<bool>,
    /// How far ahead they look (m, from their centre) and how wide their path is (m,
    /// either side of their line).
    pub look: f64,
    pub width: f64,
    last: Option<f64>,
}

impl Yielding {
    /// Looking 1 m ahead along a path 0.45 m either side.
    pub fn new(people: &[Person]) -> Self {
        Self {
            clocks: vec![0.0; people.len()],
            waiting: vec![false; people.len()],
            look: 1.0,
            width: 0.45,
            last: None,
        }
    }

    /// Move everyone on, unless one of `obstacles` (points on the ground: robots' centres)
    /// is in their way. Call before every step.
    pub fn apply(&mut self, people: &[Person], data: &mut Data, obstacles: &[[f64; 2]]) {
        let dt = match self.last {
            Some(t) if data.time > t => data.time - t,
            Some(_) => 0.0,
            None => data.time,
        };
        self.last = Some(data.time);
        for (k, p) in people.iter().enumerate() {
            // Where they would be a moment from now: what is ahead of that.
            let ([x, y], yaw, _) = p.walk(self.clocks[k] + dt);
            let (s, c) = yaw.sin_cos();
            let blocked = p.desc.speed > 0.0
                && obstacles.iter().any(|o| {
                    let (dx, dy) = (o[0] - x, o[1] - y);
                    let along = c * dx + s * dy;
                    along > 0.0 && along < self.look && (c * dy - s * dx).abs() < self.width
                });
            self.waiting[k] = blocked;
            if !blocked {
                self.clocks[k] += dt;
            }
            p.apply_at(data, self.clocks[k]);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nav::lidar::{Beams, Lidar, LidarSensor};
    use crate::physics::sensor::SiteShape;
    use crate::{WORLD, step};

    #[test]
    fn people_follow_their_routes() {
        let mut m = Model::new(0.002);
        let mut d = PersonDesc::new(vec![[0.0, 0.0], [3.0, 0.0], [3.0, 4.0]]);
        let back = Person::add(&mut m, "a", d.clone());
        d.looped = true;
        let looped = Person::add(&mut m, "b", d.clone());
        d.waypoints = vec![[1.0, 1.0]];
        let still = Person::add(&mut m, "c", d);
        let t = |s: f64| s / 1.2;
        // 5 m: 2 m up the second leg, facing +y.
        let (p, yaw) = back.at(t(5.0));
        assert!((p[0] - 3.0).abs() < 1e-12 && (p[1] - 2.0).abs() < 1e-12);
        assert!((yaw - std::f64::consts::FRAC_PI_2).abs() < 1e-12);
        // 9 m: back down 2 m, facing −y.
        let (p, yaw) = back.at(t(9.0));
        assert!((p[1] - 2.0).abs() < 1e-12 && (yaw + std::f64::consts::FRAC_PI_2).abs() < 1e-9);
        // Round the loop (12 m): 9 m is on the closing side, from (3, 4) to (0, 0).
        let (p, _) = looped.at(t(9.0));
        assert!(
            (p[0] - 1.8).abs() < 1e-9 && (p[1] - 2.4).abs() < 1e-9,
            "{p:?}"
        );
        assert_eq!(looped.at(t(12.0 + 5.0)).0, looped.at(t(5.0)).0);
        assert_eq!(still.at(100.0).0, [1.0, 1.0]);
    }

    #[test]
    fn a_shin_height_lidar_sees_two_legs_that_step() {
        let mut m = Model::new(0.002);
        let walker = Person::add(&mut m, "p", PersonDesc::new(vec![[2.0, -3.0], [2.0, 3.0]]));
        let site = m.add_site(
            "lidar",
            WORLD,
            [0.0, 0.0, 0.25],
            [1.0, 0.0, 0.0, 0.0],
            SiteShape::Sphere,
            [0.01; 3],
        );
        let mut d = Data::new(&m);
        let mut l = Lidar::planar(site, 720, 10.0);
        l.noise = crate::nav::noise::Noise::NONE;
        l.horizontal = Beams {
            samples: 721,
            min: -0.6,
            max: 0.6,
        };
        let mut lidar = LidarSensor::new(l, 0);
        // Count runs of hits: two legs apart mid-stride, one blob where they pass.
        let mut most = 0;
        let mut fewest = usize::MAX;
        for _ in 0..1200 {
            walker.apply(&mut d);
            step(&m, &mut d);
            if d.time > 2.0 && d.time < 3.0 {
                let scan = lidar.scan_now(&m, &mut d);
                let hits: Vec<bool> = scan.ranges.iter().map(|r| r.is_finite()).collect();
                let runs = hits.windows(2).filter(|w| w[1] && !w[0]).count() + hits[0] as usize;
                most = most.max(runs);
                fewest = fewest.min(runs);
                // Every hit is a leg: about 2 m away.
                assert!(
                    scan.ranges
                        .iter()
                        .filter(|r| r.is_finite())
                        .all(|r| (*r - 2.0).abs() < 0.3)
                );
            }
        }
        assert_eq!((fewest, most), (1, 2));
    }
}
