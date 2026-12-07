//! Scoring a navigation run: did the robot get there, how well, and how safely. The
//! measures are those navigation benchmarks report (Nav2's, BARN's, social navigation's
//! SocNavBench and Arena-Rosnav's):
//!
//! - success, time, and path length;
//! - SPL (success weighted by path length: the shortest path over the one driven);
//! - collisions (contacts with anything but the floor; contact again within half a second
//!   is the same collision) and the time spent in contact;
//! - clearance (the nearest obstacle, measured as a ring of rays);
//! - the closest the robot came to a person, and the time it spent in their personal
//!   space;
//! - smoothness (mean absolute angular acceleration).
//!
//! ```
//! use gaitkeeper::prelude::*;
//! use gaitkeeper::nav::drive::{DiffDrive, DiffDriveDesc, add_diff_drive};
//! use gaitkeeper::nav::scenario::NavMonitor;
//!
//! let mut model = Model::new(0.002);
//! model.ground = Some(Default::default());
//! let desc = DiffDriveDesc::default();
//! let robot = add_diff_drive(&mut model, "bot", [0.0, 0.0], 0.0, &desc);
//! let mut data = Data::new(&model);
//! let mut drive = DiffDrive::new(&robot, &desc);
//! let mut watch = NavMonitor::new(&model, robot.base, [1.0, 0.0], 0.1, 0.12);
//! drive.set_command(0.3, 0.0);
//! while !watch.update(&model, &mut data) && data.time < 10.0 {
//!     drive.apply(&model, &mut data);
//!     step(&model, &mut data);
//! }
//! let r = watch.result();
//! assert!(r.reached && r.collisions == 0 && r.spl > 0.95);
//! ```

use crate::collision::Collider;
use crate::physics::data::Data;
use crate::physics::model::Model;
use crate::physics::ray::Scene;

/// The scores of a run.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NavResult {
    pub reached: bool,
    /// When it reached the goal, or how long it ran.
    pub time: f64,
    pub path_length: f64,
    /// The shortest path (straight line unless `NavMonitor::optimal` was set).
    pub optimal_length: f64,
    /// Success weighted by path length: `optimal / max(driven, optimal)` if reached, else 0.
    pub spl: f64,
    /// Collisions with anything but the floor, and the time spent touching.
    pub collisions: usize,
    pub collision_time: f64,
    /// The nearest obstacle seen from the robot's centre, less its radius (m); and the
    /// mean over the run.
    pub min_clearance: f64,
    pub mean_clearance: f64,
    /// The closest the robot's edge came to a person's (m; ∞ with nobody), and the time
    /// spent closer than `NavMonitor::personal_space`.
    pub min_person_distance: f64,
    pub personal_space_time: f64,
    /// Mean |angular acceleration| (rad/s²): lower is smoother.
    pub angular_roughness: f64,
}

/// Watches a robot drive to a goal.
#[derive(Debug, Clone)]
pub struct NavMonitor {
    pub goal: [f64; 2],
    pub tolerance: f64,
    /// The robot's footprint radius (m).
    pub radius: f64,
    /// The shortest path's length, if known (e.g. from `OccupancyGrid::plan`).
    pub optimal: Option<f64>,
    /// People to keep away from: their torso bodies and radii (see `actors::Person`).
    pub people: Vec<(usize, f64)>,
    /// How close to a person counts as intruding (m, edge to edge; 0.45 m is the
    /// "intimate" zone of proxemics).
    pub personal_space: f64,
    /// Clearance rays: how many, at what height above the base's origin, how often (Hz).
    pub clearance_rays: usize,
    pub clearance_height: f64,
    pub clearance_rate: f64,
    /// Contact again within this long (s) is the same collision.
    pub collision_gap: f64,
    base: usize,
    robot: Vec<usize>,
    /// The floor: the ground, and plane geoms of the world (MJCF floors).
    floor: Vec<usize>,
    start: Option<[f64; 2]>,
    last: Option<([f64; 2], f64, f64)>,
    length: f64,
    last_touch: f64,
    collisions: usize,
    collision_time: f64,
    clearance: (f64, f64, usize),
    next_clearance: f64,
    person: (f64, f64),
    rough: (f64, f64),
    yaw_rate: Option<f64>,
    reached: Option<f64>,
    time: f64,
}

impl NavMonitor {
    /// Watch the robot whose base is `base` (and every body below it) drive to `goal`,
    /// within `tolerance` (m); it is `radius` across (m, from its centre).
    pub fn new(model: &Model, base: usize, goal: [f64; 2], tolerance: f64, radius: f64) -> Self {
        let robot = (0..model.nbody())
            .filter(|&b| {
                let mut c = Some(b);
                while let Some(x) = c {
                    if x == base {
                        return true;
                    }
                    c = model.bodies.parent[x];
                }
                false
            })
            .collect();
        Self {
            goal,
            tolerance,
            radius,
            optimal: None,
            people: Vec::new(),
            personal_space: 0.45,
            clearance_rays: 72,
            clearance_height: 0.0,
            clearance_rate: 10.0,
            collision_gap: 0.5,
            base,
            robot,
            floor: (0..model.geoms.body.len())
                .filter(|&g| {
                    model.geoms.body[g] == crate::WORLD
                        && matches!(
                            model.geoms.shape[g],
                            crate::physics::model::GeomShape::Plane { .. }
                        )
                })
                .collect(),
            start: None,
            last: None,
            length: 0.0,
            last_touch: f64::NEG_INFINITY,
            collisions: 0,
            collision_time: 0.0,
            clearance: (f64::INFINITY, 0.0, 0),
            next_clearance: 0.0,
            person: (f64::INFINITY, 0.0),
            rough: (0.0, 0.0),
            yaw_rate: None,
            reached: None,
            time: 0.0,
        }
    }

    /// Keep away from these people.
    pub fn with_people(mut self, people: &[crate::nav::actors::Person]) -> Self {
        self.people = people.iter().map(|p| (p.torso, p.desc.radius)).collect();
        self
    }

    /// Call after every step; true once the goal is reached.
    pub fn update(&mut self, model: &Model, data: &mut Data) -> bool {
        crate::nav::lidar::sync(model, data);
        let t = data.time;
        let p = data.xpos[self.base];
        let xy = [p[0], p[1]];
        let q = data.xquat[self.base];
        let yaw =
            (2.0 * (q[0] * q[3] + q[1] * q[2])).atan2(1.0 - 2.0 * (q[2] * q[2] + q[3] * q[3]));
        self.start.get_or_insert(xy);
        if let Some((prev, prev_yaw, prev_t)) = self.last {
            let dt = t - prev_t;
            if dt > 0.0 && self.reached.is_none() {
                self.length += (xy[0] - prev[0]).hypot(xy[1] - prev[1]);
                // Angular acceleration from the yaw rate's change.
                let rate = crate::nav::drive::wrap(yaw - prev_yaw) / dt;
                if let Some(r0) = self.yaw_rate {
                    self.rough.0 += ((rate - r0) / dt).abs() * dt;
                    self.rough.1 += dt;
                }
                self.yaw_rate = Some(rate);
                // Contacts with anything that is not the floor or the robot itself.
                let touching = data.contacts.iter().any(|c| {
                    let c = &c.contact;
                    let mine = [0, 1].map(|k| self.robot.contains(&c.body[k]));
                    let floor = c.pair.iter().any(|p| match p {
                        Collider::Ground => true,
                        Collider::Geom(g) => self.floor.contains(g),
                        Collider::Sphere(_) => false,
                    });
                    mine[0] != mine[1] && !floor
                });
                if touching {
                    self.collision_time += dt;
                    if t - self.last_touch > self.collision_gap + dt {
                        self.collisions += 1;
                    }
                    self.last_touch = t;
                }
                // People.
                for &(torso, r) in &self.people {
                    let pp = data.xpos[torso];
                    let d = (pp[0] - xy[0]).hypot(pp[1] - xy[1]) - r - self.radius;
                    self.person.0 = self.person.0.min(d);
                    if d < self.personal_space {
                        self.person.1 += dt;
                    }
                }
            }
        }
        // Clearance, at its own rate.
        if self.reached.is_none() && t + 1e-9 >= self.next_clearance {
            self.next_clearance = t + 1.0 / self.clearance_rate;
            let scene = Scene::excluding(model, data, &self.robot);
            let origin = [p[0], p[1], p[2] + self.clearance_height];
            let mut nearest = f64::INFINITY;
            // Level rays (by heading alone: a pitching robot must not see the floor).
            for k in 0..self.clearance_rays {
                let a = yaw + std::f64::consts::TAU * k as f64 / self.clearance_rays as f64;
                let dir = [a.cos(), a.sin(), 0.0];
                if let Some(h) = scene.cast(model, origin, dir) {
                    nearest = nearest.min(h.dist);
                }
            }
            let c = nearest - self.radius;
            self.clearance.0 = self.clearance.0.min(c);
            if c.is_finite() {
                self.clearance.1 += c;
                self.clearance.2 += 1;
            }
        }
        self.last = Some((xy, yaw, t));
        self.time = t;
        if self.reached.is_none()
            && (xy[0] - self.goal[0]).hypot(xy[1] - self.goal[1]) <= self.tolerance
        {
            self.reached = Some(t);
        }
        self.reached.is_some()
    }

    /// The scores so far.
    pub fn result(&self) -> NavResult {
        let start = self.start.unwrap_or(self.goal);
        let optimal = self.optimal.unwrap_or_else(|| {
            ((self.goal[0] - start[0]).hypot(self.goal[1] - start[1]) - self.tolerance).max(0.0)
        });
        let reached = self.reached.is_some();
        NavResult {
            reached,
            time: self.reached.unwrap_or(self.time),
            path_length: self.length,
            optimal_length: optimal,
            spl: if reached {
                optimal / self.length.max(optimal).max(1e-12)
            } else {
                0.0
            },
            collisions: self.collisions,
            collision_time: self.collision_time,
            min_clearance: self.clearance.0,
            mean_clearance: if self.clearance.2 > 0 {
                self.clearance.1 / self.clearance.2 as f64
            } else {
                f64::INFINITY
            },
            min_person_distance: self.person.0,
            personal_space_time: self.person.1,
            angular_roughness: if self.rough.1 > 0.0 {
                self.rough.0 / self.rough.1
            } else {
                0.0
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nav::actors::{Person, PersonDesc, apply_all};
    use crate::nav::drive::{DiffDrive, DiffDriveDesc, DiffDriveRobot, add_diff_drive};
    use crate::step;

    fn world() -> (Model, DiffDriveRobot) {
        let mut m = Model::new(0.002);
        m.ground = Some(Default::default());
        let r = add_diff_drive(&mut m, "bot", [0.0, 0.0], 0.0, &DiffDriveDesc::default());
        (m, r)
    }

    /// Drive straight at `v` towards `goal` for at most `secs`.
    fn run(
        m: &Model,
        r: &DiffDriveRobot,
        people: &[Person],
        goal: [f64; 2],
        secs: f64,
    ) -> NavResult {
        let mut d = Data::new(m);
        let mut drive = DiffDrive::new(r, &DiffDriveDesc::default());
        let mut watch = NavMonitor::new(m, r.base, goal, 0.1, 0.12).with_people(people);
        drive.set_command(0.3, 0.0);
        while !watch.update(m, &mut d) && d.time < secs {
            apply_all(people, &mut d);
            drive.apply(m, &mut d);
            step(m, &mut d);
        }
        watch.result()
    }

    #[test]
    fn a_clear_run_scores_well() {
        let (m, r) = world();
        let res = run(&m, &r, &[], [1.5, 0.0], 10.0);
        assert!(res.reached && res.collisions == 0, "{res:?}");
        assert!(
            res.spl > 0.95 && (res.path_length - 1.4).abs() < 0.05,
            "{res:?}"
        );
        assert!(res.min_clearance.is_infinite() && res.min_person_distance.is_infinite());
        assert!(res.time > 1.4 / 0.3 && res.time < 1.4 / 0.3 + 1.0);
    }

    #[test]
    fn a_wall_in_the_way_is_one_collision_and_no_clearance() {
        let (mut m, r) = world();
        m.add_geom_box(
            crate::WORLD,
            [0.8, 0.0, 0.25],
            [1.0, 0.0, 0.0, 0.0],
            [0.05, 1.0, 0.25],
        );
        let res = run(&m, &r, &[], [1.5, 0.0], 6.0);
        assert!(!res.reached && res.spl == 0.0);
        assert_eq!(res.collisions, 1, "{res:?}");
        assert!(
            res.collision_time > 1.0 && res.min_clearance < 0.05,
            "{res:?}"
        );
    }

    #[test]
    fn a_person_crossing_comes_close() {
        let (mut m, r) = world();
        // Crosses the robot's path 1 m ahead, while it drives (back and forth, 1.2 m/s).
        let mut desc = PersonDesc::new(vec![[1.0, -3.0], [1.0, 3.0]]);
        desc.speed = 0.6;
        let p = Person::add(&mut m, "p", desc);
        let res = run(&m, &r, &[p], [2.5, 0.0], 20.0);
        assert!(
            res.min_person_distance < 0.45 && res.personal_space_time > 0.0,
            "{res:?}"
        );
        assert!(res.min_clearance < 0.6, "{res:?}");
    }
}
