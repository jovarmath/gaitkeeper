//! An office to walk, map and get lost in: rooms on a grid joined by doorways (a random
//! spanning tree, so every room can be reached, plus extra doors that make loops, which is
//! what SLAM's loop closure needs), furnished with what makes indoor navigation hard:
//!
//! - cabinets and shelves (tall boxes) and pillars;
//! - tables a small robot walks under: a lidar on its back sees only their legs;
//! - bins, and low clutter on the floor (boxes 8–15 cm high) that a lidar mounted on a
//!   robot's back sees only in its lower beams, and a planar one not at all.
//!
//! Every seed is a different office. `Office::truth_map` slices the world at the heights a
//! robot meets (feet, body, sensor), so tables count only by their legs.
//!
//! ```
//! use gaitkeeper::prelude::*;
//! use gaitkeeper::nav::office::{Office, OfficeDesc};
//! let mut model = Model::new(0.002);
//! model.ground = Some(Default::default());
//! let office = Office::build(&mut model, &OfficeDesc { seed: 3, ..Default::default() });
//! let mut data = Data::new(&model);
//! let map = office.truth_map(&model, &mut data, 0.05);
//! assert_eq!(office.rooms.len(), 9);
//! # let _ = map;
//! ```

use crate::WORLD;
use crate::math::quat_from_axis_angle;
use crate::nav::map::{FREE, OCCUPIED, OccupancyGrid};
use crate::physics::data::Data;
use crate::physics::model::{GeomShape, Model, UsedBy};
use crate::train::envs::Rng;

/// How an office is laid out.
#[derive(Debug, Clone, PartialEq)]
pub struct OfficeDesc {
    pub seed: u64,
    /// Rooms along x and y, and each room's size (m).
    pub rooms: [usize; 2],
    pub room: f64,
    /// Wall thickness and height, doorway width (m).
    pub wall: f64,
    pub wall_height: f64,
    pub door: f64,
    /// Doors beyond those needed to reach every room: loops.
    pub extra_doors: usize,
    /// Pieces of furniture and of low clutter per room (at most; they must fit).
    pub furniture: usize,
    pub clutter: usize,
}

impl Default for OfficeDesc {
    /// 3 × 3 rooms of 4 m, 1.2 m doors, two loops, three pieces of furniture and two of
    /// clutter a room.
    fn default() -> Self {
        Self {
            seed: 1,
            rooms: [3, 3],
            room: 4.0,
            wall: 0.15,
            wall_height: 2.0,
            door: 1.2,
            extra_doors: 2,
            furniture: 3,
            clutter: 2,
        }
    }
}

/// What kind a piece of the office is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    Wall,
    Cabinet,
    Table,
    Pillar,
    Bin,
    Clutter,
}

/// A built office.
#[derive(Debug, Clone, PartialEq)]
pub struct Office {
    pub desc: OfficeDesc,
    /// Its extent: from (0, 0) to `size` (m).
    pub size: [f64; 2],
    /// Room centres, row by row.
    pub rooms: Vec<[f64; 2]>,
    /// Doorway centres.
    pub doors: Vec<[f64; 2]>,
    /// Every geom added, and what it is part of.
    pub geoms: Vec<(usize, Kind)>,
}

impl Office {
    /// Build the office into `model` (static geoms on the world body).
    pub fn build(model: &mut Model, desc: &OfficeDesc) -> Self {
        let mut rng = Rng::new(desc.seed ^ 0x0ff1ce);
        let [nx, ny] = desc.rooms;
        let r = desc.room;
        let size = [nx as f64 * r, ny as f64 * r];
        let mut office = Office {
            desc: desc.clone(),
            size,
            rooms: (0..ny)
                .flat_map(|j| (0..nx).map(move |i| [(i as f64 + 0.5) * r, (j as f64 + 0.5) * r]))
                .collect(),
            doors: Vec::new(),
            geoms: Vec::new(),
        };

        // Which walls between rooms get a door: a random spanning tree, then loops.
        // Walls are (room, room) pairs; `true` once they have a door.
        let mut walls: Vec<(usize, usize)> = Vec::new();
        for j in 0..ny {
            for i in 0..nx {
                if i + 1 < nx {
                    walls.push((j * nx + i, j * nx + i + 1));
                }
                if j + 1 < ny {
                    walls.push((j * nx + i, (j + 1) * nx + i));
                }
            }
        }
        let mut door = vec![false; walls.len()];
        let mut seen = vec![false; nx * ny];
        let mut stack = vec![(rng.range(0.0, (nx * ny) as f64) as usize).min(nx * ny - 1)];
        seen[stack[0]] = true;
        while let Some(&room) = stack.last() {
            let next: Vec<usize> = (0..walls.len())
                .filter(|&w| {
                    let (a, b) = walls[w];
                    (a == room && !seen[b]) || (b == room && !seen[a])
                })
                .collect();
            if next.is_empty() {
                stack.pop();
                continue;
            }
            let w = next[(rng.uniform() * next.len() as f64) as usize % next.len()];
            door[w] = true;
            let (a, b) = walls[w];
            let other = if a == room { b } else { a };
            seen[other] = true;
            stack.push(other);
        }
        for _ in 0..desc.extra_doors {
            let closed: Vec<usize> = (0..walls.len()).filter(|&w| !door[w]).collect();
            if closed.is_empty() {
                break;
            }
            door[closed[(rng.uniform() * closed.len() as f64) as usize % closed.len()]] = true;
        }

        // Walls: the outside, then between rooms, split around their doors.
        let (t, h) = (desc.wall, desc.wall_height);
        let wall = |m: &mut Model, o: &mut Office, c: [f64; 2], half: [f64; 2]| {
            if half[0] > 0.01 && half[1] > 0.01 {
                let g = m.add_geom_box(
                    WORLD,
                    [c[0], c[1], 0.5 * h],
                    [1.0, 0.0, 0.0, 0.0],
                    [half[0], half[1], 0.5 * h],
                );
                m.geoms.rgba[g] = [0.82, 0.82, 0.8, 1.0];
                o.geoms.push((g, Kind::Wall));
            }
        };
        let (w, hgt) = (size[0], size[1]);
        wall(
            model,
            &mut office,
            [0.5 * w, -0.5 * t],
            [0.5 * w + t, 0.5 * t],
        );
        wall(
            model,
            &mut office,
            [0.5 * w, hgt + 0.5 * t],
            [0.5 * w + t, 0.5 * t],
        );
        wall(
            model,
            &mut office,
            [-0.5 * t, 0.5 * hgt],
            [0.5 * t, 0.5 * hgt],
        );
        wall(
            model,
            &mut office,
            [w + 0.5 * t, 0.5 * hgt],
            [0.5 * t, 0.5 * hgt],
        );
        for (k, &(a, b)) in walls.iter().enumerate() {
            let (ia, ja) = (a % nx, a / nx);
            let vertical = b == a + 1; // between rooms side by side: a wall along y
            // The wall's line and its extent along it.
            let (line, from) = if vertical {
                ((ia + 1) as f64 * r, ja as f64 * r)
            } else {
                ((ja + 1) as f64 * r, ia as f64 * r)
            };
            let place = |along: f64, len: f64| -> ([f64; 2], [f64; 2]) {
                if vertical {
                    ([line, along], [0.5 * t, 0.5 * len])
                } else {
                    ([along, line], [0.5 * len, 0.5 * t])
                }
            };
            if door[k] {
                // A door somewhere along the wall, clear of the corners.
                let margin = 0.4 + 0.5 * desc.door;
                let at = from + rng.range(margin, r - margin);
                let (lo, hi) = (at - 0.5 * desc.door, at + 0.5 * desc.door);
                let (c, half) = place(0.5 * (from + lo), lo - from);
                wall(model, &mut office, c, half);
                let (c, half) = place(0.5 * (hi + from + r), from + r - hi);
                wall(model, &mut office, c, half);
                office.doors.push(place(at, 0.0).0);
            } else {
                let (c, half) = place(from + 0.5 * r, r);
                wall(model, &mut office, c, half);
            }
        }

        // Furniture and clutter, room by room, clear of doors, walls and each other.
        let rooms = office.rooms.clone();
        let mut taken: Vec<([f64; 2], f64)> = office.doors.iter().map(|d| (*d, 1.1)).collect();
        for &centre in &rooms {
            for k in 0..desc.furniture + desc.clutter {
                let clutter = k >= desc.furniture;
                for _try in 0..30 {
                    let kind = if clutter {
                        Kind::Clutter
                    } else {
                        [Kind::Cabinet, Kind::Table, Kind::Pillar, Kind::Bin]
                            [(rng.uniform() * 4.0) as usize % 4]
                    };
                    let (half, radius) = match kind {
                        Kind::Cabinet => {
                            let h = [rng.range(0.2, 0.4), rng.range(0.2, 0.6)];
                            (h, h[0].hypot(h[1]))
                        }
                        Kind::Table => ([0.6, 0.35], 0.7),
                        Kind::Pillar => ([0.2, 0.2], 0.2),
                        Kind::Bin => ([0.2, 0.2], 0.2),
                        _ => {
                            let s = rng.range(0.08, 0.15);
                            ([s, s], s * 1.42)
                        }
                    };
                    let reach = 0.5 * r - 0.5 * t - radius - 0.1;
                    if reach <= 0.0 {
                        break;
                    }
                    let p = [
                        centre[0] + rng.range(-reach, reach),
                        centre[1] + rng.range(-reach, reach),
                    ];
                    // Room for a robot around it: 0.8 m between pieces.
                    if taken
                        .iter()
                        .any(|(q, rq)| (p[0] - q[0]).hypot(p[1] - q[1]) < radius + rq + 0.8)
                    {
                        continue;
                    }
                    taken.push((p, radius));
                    let yaw = rng.range(0.0, std::f64::consts::PI);
                    office.furnish(model, kind, p, half, yaw, &mut rng);
                    break;
                }
            }
        }
        office
    }

    fn furnish(
        &mut self,
        m: &mut Model,
        kind: Kind,
        p: [f64; 2],
        half: [f64; 2],
        yaw: f64,
        rng: &mut Rng,
    ) {
        let q = quat_from_axis_angle([0.0, 0.0, 1.0], yaw);
        let id = [1.0, 0.0, 0.0, 0.0];
        let mut add =
            |m: &mut Model, shape: GeomShape, pos: [f64; 3], quat: [f64; 4], rgba: [f32; 4]| {
                let g = m.add_geom(WORLD, pos, quat, shape, UsedBy::Constraint);
                m.geoms.rgba[g] = rgba;
                self.geoms.push((g, kind));
            };
        match kind {
            Kind::Cabinet => {
                let h = rng.range(0.4, 0.9);
                add(
                    m,
                    GeomShape::Box {
                        half: [half[0], half[1], h],
                    },
                    [p[0], p[1], h],
                    q,
                    [0.45, 0.5, 0.6, 1.0],
                );
            }
            Kind::Table => {
                let (top, legh) = (0.74, 0.35);
                add(
                    m,
                    GeomShape::Box {
                        half: [half[0], half[1], 0.02],
                    },
                    [p[0], p[1], top],
                    q,
                    [0.6, 0.45, 0.3, 1.0],
                );
                let (s, c) = yaw.sin_cos();
                for (sx, sy) in [(1.0, 1.0), (1.0, -1.0), (-1.0, 1.0), (-1.0, -1.0)] {
                    let (lx, ly) = (sx * (half[0] - 0.05), sy * (half[1] - 0.05));
                    let at = [p[0] + c * lx - s * ly, p[1] + s * lx + c * ly, legh + 0.01];
                    add(
                        m,
                        GeomShape::Cylinder {
                            radius: 0.025,
                            half_length: legh,
                        },
                        at,
                        id,
                        [0.3, 0.3, 0.3, 1.0],
                    );
                }
            }
            Kind::Pillar => {
                add(
                    m,
                    GeomShape::Cylinder {
                        radius: half[0],
                        half_length: 1.0,
                    },
                    [p[0], p[1], 1.0],
                    id,
                    [0.75, 0.72, 0.68, 1.0],
                );
            }
            Kind::Bin => {
                add(
                    m,
                    GeomShape::Cylinder {
                        radius: half[0],
                        half_length: 0.3,
                    },
                    [p[0], p[1], 0.3],
                    id,
                    [0.2, 0.5, 0.3, 1.0],
                );
            }
            Kind::Clutter | Kind::Wall => {
                let h = rng.range(0.04, 0.075);
                add(
                    m,
                    GeomShape::Box {
                        half: [half[0], half[1], h],
                    },
                    [p[0], p[1], h],
                    q,
                    [0.9, 0.55, 0.2, 1.0],
                );
            }
        }
    }

    /// The ground-truth map at `resolution`: occupied where the world is solid at a
    /// robot's feet (5 cm), body (25 cm) or sensor (45 cm) height. Table tops are above
    /// that; their legs and the low clutter are in it.
    pub fn truth_map(&self, model: &Model, data: &mut Data, resolution: f64) -> OccupancyGrid {
        crate::forward(model, data);
        let margin = self.desc.wall + 0.1;
        let origin = [-margin, -margin];
        let size = [self.size[0] + 2.0 * margin, self.size[1] + 2.0 * margin];
        // Only what is fixed to the world: robots and people move.
        let others: Vec<usize> = (1..model.nbody()).collect();
        let mut map =
            OccupancyGrid::from_world(model, data, origin, size, resolution, 0.05, &others);
        for z in [0.25, 0.45] {
            let slice =
                OccupancyGrid::from_world(model, data, origin, size, resolution, z, &others);
            for (c, s) in map.cells.iter_mut().zip(&slice.cells) {
                if *s == OCCUPIED {
                    *c = OCCUPIED;
                }
            }
        }
        // Outside the walls is not somewhere to go.
        for j in 0..map.height {
            for i in 0..map.width {
                let [x, y] = map.center(i, j);
                let outside = x < 0.0 || y < 0.0 || x > self.size[0] || y > self.size[1];
                if outside && map.get(i, j) == FREE {
                    map.set(i, j, OCCUPIED);
                }
            }
        }
        map
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_room_can_be_reached_and_the_map_has_what_was_built() {
        for seed in 1..6 {
            let mut m = Model::new(0.002);
            m.ground = Some(Default::default());
            let o = Office::build(
                &mut m,
                &OfficeDesc {
                    seed,
                    ..Default::default()
                },
            );
            assert_eq!(
                o.doors.len(),
                8 + 2,
                "a tree of 9 rooms has 8 doors, plus 2 loops"
            );
            let mut d = Data::new(&m);
            let map = o.truth_map(&m, &mut d, 0.05);
            // A robot 0.35 m across reaches every room centre from the first, if the
            // centre itself is free (else from a free spot near it).
            let grown = map.inflate(0.35);
            let free_near = |c: [f64; 2]| -> Option<[f64; 2]> {
                (0..200)
                    .map(|k| {
                        let a = k as f64 * 2.4;
                        let rr = 0.01 * k as f64;
                        [c[0] + rr * a.cos(), c[1] + rr * a.sin()]
                    })
                    .find(|p| grown.at(p[0], p[1]) == FREE)
            };
            let start = free_near(o.rooms[0]).unwrap();
            for (k, &c) in o.rooms.iter().enumerate().skip(1) {
                let goal = free_near(c).unwrap_or_else(|| panic!("seed {seed}: room {k} is full"));
                assert!(
                    grown.plan(start, goal).is_some(),
                    "seed {seed}: room {k} cut off"
                );
            }
            // Tables: their tops are not on the map, their legs are.
            for &(g, kind) in &o.geoms {
                let p = m.geoms.pos[g];
                if kind == Kind::Table && matches!(m.geoms.shape[g], GeomShape::Box { .. }) {
                    assert_eq!(map.at(p[0], p[1]), FREE, "under a table top");
                }
                if kind == Kind::Clutter || kind == Kind::Pillar {
                    assert_eq!(map.at(p[0], p[1]), OCCUPIED);
                }
            }
        }
    }
}
