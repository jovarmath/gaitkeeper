//! Occupancy grids, as ROS has them (`nav_msgs/OccupancyGrid`, and `map_server`'s PGM +
//! YAML files): worlds built from a map (an image, ASCII art, or a generated maze), the
//! ground-truth map of any world (to score a SLAM map against), and A* paths on a map
//! (a baseline for navigation tests).
//!
//! Cells are row-major from the map's `origin` (its lower-left corner, in the world):
//! `cells[iy * width + ix]`, `ix` along +x, `iy` along +y. Values as ROS: `-1` unknown,
//! `0` free, `100` occupied.
//!
//! ```
//! use gaitkeeper::prelude::*;
//! use gaitkeeper::nav::map::OccupancyGrid;
//! let map = OccupancyGrid::from_ascii(
//!     "#######\n\
//!      #.....#\n\
//!      #.###.#\n\
//!      #.....#\n\
//!      #######",
//!     0.5,
//!     [0.0, 0.0],
//! );
//! let mut model = Model::new(0.002);
//! model.ground = Some(Default::default());
//! let walls = map.build_walls(&mut model, 1.0);
//! assert_eq!(walls.len(), 5); // merged into rectangles: 4 sides and the middle block
//! // The world sliced at 0.5 m gives the map back.
//! let mut data = Data::new(&model);
//! forward(&model, &mut data);
//! let truth = OccupancyGrid::from_world(&model, &data, [0.0, 0.0], [3.5, 2.5], 0.5, 0.5, &[]);
//! assert_eq!(truth.cells, map.cells);
//! ```

use crate::math::{Vec3, dot, quat_rotate, sub};
use crate::physics::data::Data;
use crate::physics::model::{GeomShape, Model};

pub const UNKNOWN: i8 = -1;
pub const FREE: i8 = 0;
pub const OCCUPIED: i8 = 100;

/// A 2D map of cells: free, occupied or unknown.
#[derive(Debug, Clone, PartialEq)]
pub struct OccupancyGrid {
    /// Cell size (m).
    pub resolution: f64,
    /// World position of the lower-left corner of cell (0, 0).
    pub origin: [f64; 2],
    pub width: usize,
    pub height: usize,
    pub cells: Vec<i8>,
}

impl OccupancyGrid {
    /// A map of `width × height` cells, all `value`.
    pub fn new(width: usize, height: usize, resolution: f64, origin: [f64; 2], value: i8) -> Self {
        Self {
            resolution,
            origin,
            width,
            height,
            cells: vec![value; width * height],
        }
    }

    pub fn get(&self, ix: usize, iy: usize) -> i8 {
        self.cells[iy * self.width + ix]
    }

    pub fn set(&mut self, ix: usize, iy: usize, v: i8) {
        self.cells[iy * self.width + ix] = v;
    }

    /// The cell holding world point (x, y), if on the map.
    pub fn cell_of(&self, x: f64, y: f64) -> Option<(usize, usize)> {
        let fx = ((x - self.origin[0]) / self.resolution).floor();
        let fy = ((y - self.origin[1]) / self.resolution).floor();
        (fx >= 0.0 && fy >= 0.0 && (fx as usize) < self.width && (fy as usize) < self.height)
            .then_some((fx as usize, fy as usize))
    }

    /// The world position of a cell's centre.
    pub fn center(&self, ix: usize, iy: usize) -> [f64; 2] {
        [
            self.origin[0] + (ix as f64 + 0.5) * self.resolution,
            self.origin[1] + (iy as f64 + 0.5) * self.resolution,
        ]
    }

    /// The value at world point (x, y); unknown off the map.
    pub fn at(&self, x: f64, y: f64) -> i8 {
        self.cell_of(x, y)
            .map_or(UNKNOWN, |(ix, iy)| self.get(ix, iy))
    }

    /// From ASCII art, top line north (+y): `#` or `X` occupied, `.` or space free, `?`
    /// unknown. Short lines are padded with free cells.
    pub fn from_ascii(text: &str, resolution: f64, origin: [f64; 2]) -> Self {
        let lines: Vec<&str> = text
            .lines()
            .map(str::trim)
            .filter(|l| !l.is_empty())
            .collect();
        let width = lines.iter().map(|l| l.chars().count()).max().unwrap_or(0);
        let height = lines.len();
        let mut map = Self::new(width, height, resolution, origin, FREE);
        for (row, line) in lines.iter().enumerate() {
            for (ix, ch) in line.chars().enumerate() {
                let v = match ch {
                    '#' | 'X' => OCCUPIED,
                    '?' => UNKNOWN,
                    _ => FREE,
                };
                map.set(ix, height - 1 - row, v);
            }
        }
        map
    }

    /// As ASCII art, top line north: `#` occupied, `.` free, `?` unknown.
    pub fn to_ascii(&self) -> String {
        let mut s = String::new();
        for iy in (0..self.height).rev() {
            for ix in 0..self.width {
                s.push(match self.get(ix, iy) {
                    UNKNOWN => '?',
                    v if v >= 50 => '#',
                    _ => '.',
                });
            }
            s.push('\n');
        }
        s
    }

    /// A random maze of `cols × rows` passages (a perfect maze: one way between any two
    /// places), each `corridor` cells wide, walls `wall` cells thick, the same for the same
    /// `seed`.
    pub fn maze(
        cols: usize,
        rows: usize,
        corridor: usize,
        wall: usize,
        resolution: f64,
        seed: u64,
    ) -> Self {
        let pitch = corridor + wall;
        let (w, h) = (cols * pitch + wall, rows * pitch + wall);
        let mut map = Self::new(w, h, resolution, [0.0, 0.0], OCCUPIED);
        let carve = |map: &mut Self, x0: usize, y0: usize, nx: usize, ny: usize| {
            for iy in y0..y0 + ny {
                for ix in x0..x0 + nx {
                    map.set(ix, iy, FREE);
                }
            }
        };
        // Depth-first search, carving a passage to each unvisited neighbour.
        let mut rng = crate::train::envs::Rng::new(seed);
        let mut seen = vec![false; cols * rows];
        let mut stack = vec![(0usize, 0usize)];
        seen[0] = true;
        carve(&mut map, wall, wall, corridor, corridor);
        while let Some(&(cx, cy)) = stack.last() {
            let mut next = Vec::new();
            if cx > 0 && !seen[cy * cols + cx - 1] {
                next.push((cx - 1, cy));
            }
            if cx + 1 < cols && !seen[cy * cols + cx + 1] {
                next.push((cx + 1, cy));
            }
            if cy > 0 && !seen[(cy - 1) * cols + cx] {
                next.push((cx, cy - 1));
            }
            if cy + 1 < rows && !seen[(cy + 1) * cols + cx] {
                next.push((cx, cy + 1));
            }
            if next.is_empty() {
                stack.pop();
                continue;
            }
            let (nx, ny) = next[(rng.uniform() * next.len() as f64) as usize % next.len()];
            seen[ny * cols + nx] = true;
            let (x0, y0) = (wall + nx * pitch, wall + ny * pitch);
            carve(&mut map, x0, y0, corridor, corridor);
            // The wall between them.
            let (bx, by) = (wall + cx.min(nx) * pitch, wall + cy.min(ny) * pitch);
            if nx != cx {
                carve(&mut map, bx + corridor, by, wall, corridor);
            } else {
                carve(&mut map, bx, by + corridor, corridor, wall);
            }
            stack.push((nx, ny));
        }
        map
    }

    /// Fixed walls `height` tall on every occupied cell, standing on the ground. Runs of
    /// cells are merged into as few boxes as a greedy pass finds. Returns the geoms.
    pub fn build_walls(&self, model: &mut Model, height: f64) -> Vec<usize> {
        let ground = model.ground.map_or(0.0, |g| g.height);
        let mut used = vec![false; self.cells.len()];
        let occ = |ix: usize, iy: usize| self.get(ix, iy) >= 50;
        let mut geoms = Vec::new();
        for iy in 0..self.height {
            let mut ix = 0;
            while ix < self.width {
                if !occ(ix, iy) || used[iy * self.width + ix] {
                    ix += 1;
                    continue;
                }
                // The run along x, then as many rows up as have the same run free to take.
                let mut x1 = ix;
                while x1 + 1 < self.width && occ(x1 + 1, iy) && !used[iy * self.width + x1 + 1] {
                    x1 += 1;
                }
                let mut y1 = iy;
                while y1 + 1 < self.height
                    && (ix..=x1).all(|x| occ(x, y1 + 1) && !used[(y1 + 1) * self.width + x])
                {
                    y1 += 1;
                }
                for y in iy..=y1 {
                    for x in ix..=x1 {
                        used[y * self.width + x] = true;
                    }
                }
                let r = self.resolution;
                let half = [
                    0.5 * (x1 - ix + 1) as f64 * r,
                    0.5 * (y1 - iy + 1) as f64 * r,
                    0.5 * height,
                ];
                let c = [
                    self.origin[0] + ix as f64 * r + half[0],
                    self.origin[1] + iy as f64 * r + half[1],
                    ground + half[2],
                ];
                geoms.push(model.add_geom_box(crate::WORLD, c, [1.0, 0.0, 0.0, 0.0], half));
                ix = x1 + 1;
            }
        }
        geoms
    }

    /// The ground-truth map of a world: the slice at height `z` (m) of the rectangle from
    /// `origin` of `size` (m), a cell occupied where any shape covers any of 3 × 3 points
    /// in it. Shapes of `exclude` bodies (the robot) are left out, and so are planes and
    /// heightfields (floors). Reads `data`'s positions (after `forward` or `step`).
    pub fn from_world(
        model: &Model,
        data: &Data,
        origin: [f64; 2],
        size: [f64; 2],
        resolution: f64,
        z: f64,
        exclude: &[usize],
    ) -> Self {
        use crate::collision::narrowphase::quat_to_mat;
        let width = (size[0] / resolution).round() as usize;
        let height = (size[1] / resolution).round() as usize;
        let mut map = Self::new(width, height, resolution, origin, FREE);
        // Every solid in the world frame, with a bounding radius for a quick reject.
        let mut solids: Vec<(Vec3, [f64; 9], Solid, f64)> = Vec::new();
        let identity = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
        let gm = &model.geoms;
        for g in 0..gm.body.len() {
            if exclude.contains(&gm.body[g]) {
                continue;
            }
            let (pos, quat) = crate::collision::geom_pose(model, data, g);
            let (solid, r) = match &gm.shape[g] {
                GeomShape::Box { half } => {
                    (Solid::Box(*half), crate::math::dot(*half, *half).sqrt())
                }
                GeomShape::Sphere { radius } => (Solid::Sphere(*radius), *radius),
                GeomShape::Capsule {
                    radius,
                    half_length,
                } => (Solid::Capsule(*radius, *half_length), radius + half_length),
                GeomShape::Cylinder {
                    radius,
                    half_length,
                } => (
                    Solid::Cylinder(*radius, *half_length),
                    radius.hypot(*half_length),
                ),
                GeomShape::Ellipsoid { radii } => (
                    Solid::Ellipsoid(*radii),
                    radii.iter().fold(0.0f64, |a, &b| a.max(b)),
                ),
                GeomShape::Mesh(m) => {
                    let r = m
                        .vert
                        .iter()
                        .map(|v| (v[0] as f64).hypot(v[1] as f64).hypot(v[2] as f64))
                        .fold(0.0, f64::max);
                    (Solid::Mesh(m.clone()), r)
                }
                _ => continue,
            };
            solids.push((pos, quat_to_mat(quat), solid, r));
        }
        let sp = &model.spheres;
        for s in 0..sp.body.len() {
            let b = sp.body[s];
            if exclude.contains(&b) {
                continue;
            }
            let pos = crate::math::add(data.xpos[b], quat_rotate(data.xquat[b], sp.pos[s]));
            solids.push((pos, identity, Solid::Sphere(sp.radius[s]), sp.radius[s]));
        }
        for iy in 0..height {
            for ix in 0..width {
                let mut hit = false;
                'cell: for sy in 0..3 {
                    for sx in 0..3 {
                        let p = [
                            origin[0] + (ix as f64 + (sx as f64 + 0.5) / 3.0) * resolution,
                            origin[1] + (iy as f64 + (sy as f64 + 0.5) / 3.0) * resolution,
                            z,
                        ];
                        for (pos, mat, solid, r) in &solids {
                            let d = sub(p, *pos);
                            if dot(d, d) <= r * r && solid.contains(mat, d) {
                                hit = true;
                                break 'cell;
                            }
                        }
                    }
                }
                if hit {
                    map.set(ix, iy, OCCUPIED);
                }
            }
        }
        map
    }

    /// Mark every cell within `radius` (m) of an occupied one occupied too: where a robot of
    /// that radius cannot put its centre (a costmap's inflation).
    pub fn inflate(&self, radius: f64) -> Self {
        let mut out = self.clone();
        let k = (radius / self.resolution).ceil() as isize;
        let r2 = (radius / self.resolution).powi(2);
        for iy in 0..self.height {
            for ix in 0..self.width {
                if self.get(ix, iy) < 50 {
                    continue;
                }
                for dy in -k..=k {
                    for dx in -k..=k {
                        let (x, y) = (ix as isize + dx, iy as isize + dy);
                        if (dx * dx + dy * dy) as f64 <= r2
                            && x >= 0
                            && y >= 0
                            && (x as usize) < self.width
                            && (y as usize) < self.height
                        {
                            out.set(x as usize, y as usize, OCCUPIED);
                        }
                    }
                }
            }
        }
        out
    }

    /// Whether the straight segment from `a` to `b` crosses only free cells (every cell it
    /// touches, by grid traversal).
    pub fn line_of_sight(&self, a: [f64; 2], b: [f64; 2]) -> bool {
        let r = self.resolution;
        let (Some(mut c), Some(end)) = (self.cell_of(a[0], a[1]), self.cell_of(b[0], b[1])) else {
            return false;
        };
        let d = [b[0] - a[0], b[1] - a[1]];
        let step = d.map(|v| if v > 0.0 { 1i64 } else { -1 });
        // Ray parameter at the next cell boundary in x and y, and per cell.
        let mut next = [0.0; 2];
        let mut delta = [f64::INFINITY; 2];
        let cell = [c.0, c.1];
        for k in 0..2 {
            if d[k] != 0.0 {
                let edge =
                    self.origin[k] + r * (cell[k] as f64 + if d[k] > 0.0 { 1.0 } else { 0.0 });
                next[k] = (edge - a[k]) / d[k];
                delta[k] = r / d[k].abs();
            } else {
                next[k] = f64::INFINITY;
            }
        }
        loop {
            if self.get(c.0, c.1) != FREE {
                return false;
            }
            if c == end {
                return true;
            }
            // Through a corner exactly: both neighbours must be free (no corner cutting).
            let k = if (next[0] - next[1]).abs() < 1e-12 {
                let side = |dx: i64, dy: i64| {
                    let (x, y) = (c.0 as i64 + dx, c.1 as i64 + dy);
                    x >= 0
                        && y >= 0
                        && (x as usize) < self.width
                        && (y as usize) < self.height
                        && self.get(x as usize, y as usize) == FREE
                };
                if !side(step[0], 0) || !side(0, step[1]) {
                    return false;
                }
                2
            } else if next[0] < next[1] {
                0
            } else {
                1
            };
            if k != 1 {
                if next[0] > 1.0 + 1e-12 {
                    return true; // past b (rounding): b's cell was the last
                }
                c.0 = (c.0 as i64 + step[0]) as usize;
                next[0] += delta[0];
            }
            if k != 0 {
                if next[1] > 1.0 + 1e-12 && k == 1 {
                    return true;
                }
                c.1 = (c.1 as i64 + step[1]) as usize;
                next[1] += delta[1];
            }
            if c.0 >= self.width || c.1 >= self.height {
                return false;
            }
        }
    }

    /// A path with its needless corners taken out: each point joined straight to the
    /// furthest later one it can see (`line_of_sight`). Shorter than A*'s cell-by-cell path
    /// (up to 8% on open ground) and easier to follow.
    pub fn shortcut(&self, path: &[[f64; 2]]) -> Vec<[f64; 2]> {
        let mut out = Vec::new();
        let mut i = 0;
        while i < path.len() {
            out.push(path[i]);
            if i + 1 == path.len() {
                break;
            }
            let mut j = path.len() - 1;
            while j > i + 1 && !self.line_of_sight(path[i], path[j]) {
                j -= 1;
            }
            i = j;
        }
        out
    }

    /// The shortest path from world point `start` to `goal` through free cells (A*, eight
    /// neighbours), as cell centres from start to goal; `None` if there is none. Plan on
    /// `inflate`d maps so a robot fits; `shortcut` straightens it.
    pub fn plan(&self, start: [f64; 2], goal: [f64; 2]) -> Option<Vec<[f64; 2]>> {
        use std::cmp::Reverse;
        use std::collections::BinaryHeap;
        let s = self.cell_of(start[0], start[1])?;
        let g = self.cell_of(goal[0], goal[1])?;
        let free = |c: (usize, usize)| self.get(c.0, c.1) == FREE;
        if !free(s) || !free(g) {
            return None;
        }
        let idx = |c: (usize, usize)| c.1 * self.width + c.0;
        let h = |c: (usize, usize)| {
            let (dx, dy) = (c.0.abs_diff(g.0) as f64, c.1.abs_diff(g.1) as f64);
            dx.max(dy) + (std::f64::consts::SQRT_2 - 1.0) * dx.min(dy)
        };
        let mut cost = vec![f64::INFINITY; self.cells.len()];
        let mut from = vec![usize::MAX; self.cells.len()];
        let mut open = BinaryHeap::new();
        cost[idx(s)] = 0.0;
        // Costs as integers in µcells, for the heap's ordering.
        let key = |f: f64| Reverse((f * 1e6) as u64);
        open.push((key(h(s)), s));
        while let Some((_, c)) = open.pop() {
            if c == g {
                let mut path = vec![self.center(g.0, g.1)];
                let mut i = idx(g);
                while i != idx(s) {
                    i = from[i];
                    path.push(self.center(i % self.width, i / self.width));
                }
                path.reverse();
                return Some(path);
            }
            for dy in -1isize..=1 {
                for dx in -1isize..=1 {
                    if dx == 0 && dy == 0 {
                        continue;
                    }
                    let (x, y) = (c.0 as isize + dx, c.1 as isize + dy);
                    if x < 0 || y < 0 || x as usize >= self.width || y as usize >= self.height {
                        continue;
                    }
                    let n = (x as usize, y as usize);
                    // No cutting corners past walls.
                    if !free(n) || !free((n.0, c.1)) || !free((c.0, n.1)) {
                        continue;
                    }
                    let step = if dx != 0 && dy != 0 {
                        std::f64::consts::SQRT_2
                    } else {
                        1.0
                    };
                    let nc = cost[idx(c)] + step;
                    if nc < cost[idx(n)] {
                        cost[idx(n)] = nc;
                        from[idx(n)] = idx(c);
                        open.push((key(nc + h(n)), n));
                    }
                }
            }
        }
        None
    }

    /// As `map_server` writes it: an 8-bit PGM (occupied 0, free 254, unknown 205, top row
    /// north) and a YAML file naming it, `stem.pgm` and `stem.yaml`. Nav2 and SLAM tools
    /// read these. The free threshold is ROS 1's 0.196, below unknown's grey, so unknown
    /// cells read back as unknown.
    pub fn save_ros(&self, stem: impl AsRef<std::path::Path>) -> std::io::Result<()> {
        let stem = stem.as_ref();
        let pgm = stem.with_extension("pgm");
        let mut bytes = format!("P5\n{} {}\n255\n", self.width, self.height).into_bytes();
        for iy in (0..self.height).rev() {
            for ix in 0..self.width {
                bytes.push(match self.get(ix, iy) {
                    UNKNOWN => 205,
                    v if v >= 65 => 0,
                    v if v <= 25 => 254,
                    _ => 205,
                });
            }
        }
        std::fs::write(&pgm, bytes)?;
        let name = pgm.file_name().unwrap().to_string_lossy();
        let yaml = format!(
            "image: {name}\nmode: trinary\nresolution: {}\norigin: [{}, {}, 0.0]\nnegate: 0\noccupied_thresh: 0.65\nfree_thresh: 0.196\n",
            self.resolution, self.origin[0], self.origin[1]
        );
        std::fs::write(stem.with_extension("yaml"), yaml)
    }

    /// Read a `map_server` map: its YAML file, and the PGM or PNG image it names
    /// (`trinary` mode: the thresholds decide occupied, free and unknown).
    pub fn load_ros(yaml: impl AsRef<std::path::Path>) -> Result<Self, String> {
        let yaml = yaml.as_ref();
        let text = std::fs::read_to_string(yaml).map_err(|e| format!("{}: {e}", yaml.display()))?;
        let mut image = None;
        let (mut resolution, mut origin, mut negate) = (None, [0.0, 0.0], false);
        let (mut occ, mut free) = (0.65, 0.196);
        for line in text.lines() {
            let Some((k, v)) = line.split_once(':') else {
                continue;
            };
            let v = v.trim().trim_matches(|c| c == '"' || c == '\'');
            let num = |v: &str| {
                v.parse::<f64>()
                    .map_err(|_| format!("map yaml: bad number '{v}'"))
            };
            match k.trim() {
                "image" => image = Some(v.to_string()),
                "resolution" => resolution = Some(num(v)?),
                "origin" => {
                    let n: Vec<f64> = v
                        .trim_matches(|c| c == '[' || c == ']')
                        .split(',')
                        .map(|x| num(x.trim()))
                        .collect::<Result<_, _>>()?;
                    if n.len() < 2 {
                        return Err("map yaml: origin needs x, y".into());
                    }
                    origin = [n[0], n[1]];
                }
                "negate" => negate = v == "1" || v == "true",
                "occupied_thresh" => occ = num(v)?,
                "free_thresh" => free = num(v)?,
                _ => {}
            }
        }
        let image = image.ok_or("map yaml: no image")?;
        let resolution = resolution.ok_or("map yaml: no resolution")?;
        let path = yaml
            .parent()
            .unwrap_or(std::path::Path::new("."))
            .join(&image);
        let (w, h, pixels) = read_gray(&path)?;
        let mut map = Self::new(w, h, resolution, origin, UNKNOWN);
        for row in 0..h {
            for ix in 0..w {
                let p = pixels[row * w + ix] as f64 / 255.0;
                let darkness = if negate { p } else { 1.0 - p };
                let v = if darkness > occ {
                    OCCUPIED
                } else if darkness < free {
                    FREE
                } else {
                    UNKNOWN
                };
                map.set(ix, h - 1 - row, v);
            }
        }
        Ok(map)
    }
}

/// How well a map matches the truth.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MapScore {
    /// Of the cells the map calls occupied, the share that are (within the tolerance).
    pub precision: f64,
    /// Of the truly occupied cells, the share the map found (within the tolerance).
    pub recall: f64,
    /// Occupied cells: matched / (matched + false + missed).
    pub iou: f64,
    /// Of the truly free cells, the share the map knows (free or not): how much it explored.
    pub coverage: f64,
}

/// Score `map` against `truth` (from `from_world`), comparing at `map`'s cell centres; an
/// occupied cell counts as matched if the other map has one within `tolerance` cells.
pub fn score(map: &OccupancyGrid, truth: &OccupancyGrid, tolerance: usize) -> MapScore {
    let near = |m: &OccupancyGrid, x: f64, y: f64| {
        let t = tolerance as f64 * map.resolution;
        let k = tolerance as isize;
        (-k..=k).any(|dy| {
            (-k..=k).any(|dx| {
                let (px, py) = (
                    x + dx as f64 * map.resolution,
                    y + dy as f64 * map.resolution,
                );
                (dx as f64).hypot(dy as f64) * map.resolution <= t + 1e-9 && m.at(px, py) >= 50
            })
        })
    };
    let (mut tp, mut fp, mut found, mut truly, mut free, mut known) = (0, 0, 0, 0, 0, 0);
    for iy in 0..map.height {
        for ix in 0..map.width {
            let [x, y] = map.center(ix, iy);
            let (m, t) = (map.get(ix, iy), truth.at(x, y));
            if t == UNKNOWN {
                continue;
            }
            if m >= 50 {
                if near(truth, x, y) {
                    tp += 1;
                } else {
                    fp += 1;
                }
            }
            if t >= 50 {
                truly += 1;
                if near(map, x, y) {
                    found += 1;
                }
            } else {
                free += 1;
                if m != UNKNOWN {
                    known += 1;
                }
            }
        }
    }
    let ratio = |a: usize, b: usize| if b == 0 { 1.0 } else { a as f64 / b as f64 };
    let missed = truly - found;
    MapScore {
        precision: ratio(tp, tp + fp),
        recall: ratio(found, truly),
        iou: ratio(tp, tp + fp + missed),
        coverage: ratio(known, free),
    }
}

/// A solid for point-inside tests, in its own frame.
enum Solid {
    Box(Vec3),
    Sphere(f64),
    Capsule(f64, f64),
    Cylinder(f64, f64),
    Ellipsoid(Vec3),
    Mesh(std::sync::Arc<crate::collision::mesh::ConvexMesh>),
}

impl Solid {
    /// Whether `d` (from the solid's centre, world axes) is inside, `mat` its rotation.
    fn contains(&self, mat: &[f64; 9], d: Vec3) -> bool {
        // Into the solid's frame: Rᵀ d.
        let x = [
            mat[0] * d[0] + mat[3] * d[1] + mat[6] * d[2],
            mat[1] * d[0] + mat[4] * d[1] + mat[7] * d[2],
            mat[2] * d[0] + mat[5] * d[1] + mat[8] * d[2],
        ];
        let sq = |v: f64| v * v;
        match self {
            Solid::Box(h) => (0..3).all(|k| x[k].abs() <= h[k]),
            Solid::Sphere(r) => dot(x, x) <= r * r,
            Solid::Capsule(r, h) => {
                let z = x[2].clamp(-h, *h);
                sq(x[0]) + sq(x[1]) + sq(x[2] - z) <= r * r
            }
            Solid::Cylinder(r, h) => x[2].abs() <= *h && sq(x[0]) + sq(x[1]) <= r * r,
            Solid::Ellipsoid(e) => (0..3).map(|k| sq(x[k] / e[k])).sum::<f64>() <= 1.0,
            Solid::Mesh(m) => m.polygons.iter().zip(&m.poly_normal).all(|(poly, n)| {
                let v = m.vert[poly[0]];
                let v = [v[0] as f64, v[1] as f64, v[2] as f64];
                dot(*n, sub(x, v)) <= 0.0
            }),
        }
    }
}

/// An 8-bit grey image (PGM P5/P2 or PNG), rows top to bottom.
fn read_gray(path: &std::path::Path) -> Result<(usize, usize, Vec<u8>), String> {
    let bytes = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    if bytes.starts_with(b"P5") || bytes.starts_with(b"P2") {
        // Header: magic, width, height, maxval, separated by whitespace and comments.
        let mut fields = Vec::new();
        let mut i = 2;
        while fields.len() < 3 {
            while i < bytes.len() && bytes[i].is_ascii_whitespace() {
                i += 1;
            }
            if i < bytes.len() && bytes[i] == b'#' {
                while i < bytes.len() && bytes[i] != b'\n' {
                    i += 1;
                }
                continue;
            }
            let start = i;
            while i < bytes.len() && bytes[i].is_ascii_digit() {
                i += 1;
            }
            let s = std::str::from_utf8(&bytes[start..i]).unwrap_or("");
            fields.push(
                s.parse::<usize>()
                    .map_err(|_| "pgm: bad header".to_string())?,
            );
        }
        let (w, h, maxval) = (fields[0], fields[1], fields[2].max(1));
        let scale = |v: usize| (v * 255 / maxval) as u8;
        let pixels: Vec<u8> = if bytes.starts_with(b"P5") {
            if maxval > 255 {
                return Err("pgm: 16-bit images are not supported".into());
            }
            let data = bytes.get(i + 1..i + 1 + w * h).ok_or("pgm: too short")?;
            data.iter().map(|&v| scale(v as usize)).collect()
        } else {
            std::str::from_utf8(&bytes[i..])
                .map_err(|_| "pgm: not text")?
                .split_whitespace()
                .take(w * h)
                .map(|t| {
                    t.parse::<usize>()
                        .map(scale)
                        .map_err(|_| "pgm: bad pixel".to_string())
                })
                .collect::<Result<_, _>>()?
        };
        if pixels.len() != w * h {
            return Err("pgm: too short".into());
        }
        return Ok((w, h, pixels));
    }
    let decoder = png::Decoder::new(std::io::Cursor::new(bytes));
    let mut reader = decoder.read_info().map_err(|e| format!("png: {e}"))?;
    let mut buf = vec![0; reader.output_buffer_size().ok_or("png: too large")?];
    let info = reader
        .next_frame(&mut buf)
        .map_err(|e| format!("png: {e}"))?;
    if info.bit_depth != png::BitDepth::Eight {
        return Err("png: only 8-bit images".into());
    }
    let channels = info.color_type.samples();
    let (w, h) = (info.width as usize, info.height as usize);
    let pixels = (0..w * h)
        .map(|i| {
            let p = &buf[i * channels..(i + 1) * channels];
            if channels >= 3 {
                ((p[0] as u32 + p[1] as u32 + p[2] as u32) / 3) as u8
            } else {
                p[0]
            }
        })
        .collect();
    Ok((w, h, pixels))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Data, forward};

    #[test]
    fn ascii_round_trips_and_cells_are_where_they_say() {
        let text = "##?\n#..\n";
        let m = OccupancyGrid::from_ascii(text, 0.1, [1.0, 2.0]);
        assert_eq!(m.to_ascii(), text);
        assert_eq!((m.width, m.height), (3, 2));
        // Bottom-left is row 0: "#..".
        assert_eq!(m.get(0, 0), OCCUPIED);
        assert_eq!(m.get(1, 0), FREE);
        assert_eq!(m.get(2, 1), UNKNOWN);
        assert_eq!(m.cell_of(1.15, 2.05), Some((1, 0)));
        assert_eq!(m.at(0.9, 2.05), UNKNOWN);
        let c = m.center(2, 1);
        assert!((c[0] - 1.25).abs() < 1e-12 && (c[1] - 2.15).abs() < 1e-12);
    }

    #[test]
    fn a_maze_is_connected_and_walled_in() {
        let m = OccupancyGrid::maze(6, 4, 2, 1, 0.25, 3);
        assert_eq!((m.width, m.height), (19, 13));
        // Walled all round.
        assert!(
            (0..m.width).all(|x| m.get(x, 0) == OCCUPIED && m.get(x, m.height - 1) == OCCUPIED)
        );
        // Every passage reachable from the first: one corner to the far one.
        let a = m.center(1, 1);
        let b = m.center(m.width - 2, m.height - 2);
        assert!(m.plan(a, b).is_some());
        // Same seed, same maze; another seed, another.
        assert_eq!(m, OccupancyGrid::maze(6, 4, 2, 1, 0.25, 3));
        assert_ne!(m, OccupancyGrid::maze(6, 4, 2, 1, 0.25, 4));
    }

    #[test]
    fn walls_from_a_maze_slice_back_to_it() {
        let map = OccupancyGrid::maze(5, 5, 3, 1, 0.2, 1);
        let mut model = Model::new(0.002);
        model.ground = Some(Default::default());
        let walls = map.build_walls(&mut model, 0.6);
        assert!(walls.len() < map.cells.iter().filter(|&&c| c == OCCUPIED).count() / 2);
        let mut data = Data::new(&model);
        forward(&model, &mut data);
        let size = [map.width as f64 * 0.2, map.height as f64 * 0.2];
        let truth = OccupancyGrid::from_world(&model, &data, [0.0, 0.0], size, 0.2, 0.3, &[]);
        assert_eq!(truth.cells, map.cells);
        // Above the walls: all free.
        let high = OccupancyGrid::from_world(&model, &data, [0.0, 0.0], size, 0.2, 0.7, &[]);
        assert!(high.cells.iter().all(|&c| c == FREE));
    }

    #[test]
    fn round_shapes_slice_as_discs() {
        let mut model = Model::new(0.002);
        model.add_geom(
            crate::WORLD,
            [1.0, 1.0, 0.5],
            [1.0, 0.0, 0.0, 0.0],
            GeomShape::Cylinder {
                radius: 0.5,
                half_length: 0.5,
            },
            crate::physics::model::UsedBy::Constraint,
        );
        let mut data = Data::new(&model);
        forward(&model, &mut data);
        let m = OccupancyGrid::from_world(&model, &data, [0.0, 0.0], [2.0, 2.0], 0.05, 0.5, &[]);
        let area = m.cells.iter().filter(|&&c| c == OCCUPIED).count() as f64 * 0.05 * 0.05;
        // π r² ≈ 0.785, a little more for the cells the edge touches.
        assert!((0.75..0.86).contains(&area), "{area}");
    }

    #[test]
    fn ros_files_round_trip() {
        let map = OccupancyGrid::from_ascii("#?.\n..#\n", 0.05, [-1.0, 0.5]);
        let dir = std::env::temp_dir().join(format!("gk_map_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        map.save_ros(dir.join("lab")).unwrap();
        let back = OccupancyGrid::load_ros(dir.join("lab.yaml")).unwrap();
        assert_eq!(back, map);
        std::fs::remove_dir_all(dir).ok();
    }

    #[test]
    fn a_png_map_with_thresholds() {
        let dir = std::env::temp_dir().join(format!("gk_png_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        // Top row: black, grey, white; bottom row: white, white, black.
        let pixels = [0u8, 128, 255, 255, 255, 0];
        let f = std::fs::File::create(dir.join("m.png")).unwrap();
        let mut enc = png::Encoder::new(std::io::BufWriter::new(f), 3, 2);
        enc.set_color(png::ColorType::Grayscale);
        enc.set_depth(png::BitDepth::Eight);
        enc.write_header()
            .unwrap()
            .write_image_data(&pixels)
            .unwrap();
        std::fs::write(
            dir.join("m.yaml"),
            "image: m.png\nresolution: 0.1\norigin: [0, 0, 0]\nnegate: 0\noccupied_thresh: 0.65\nfree_thresh: 0.196\n",
        )
        .unwrap();
        let m = OccupancyGrid::load_ros(dir.join("m.yaml")).unwrap();
        assert_eq!(m.to_ascii(), "#?.\n..#\n");
        std::fs::remove_dir_all(dir).ok();
    }

    #[test]
    fn planning_goes_around_walls_and_inflation_keeps_clear() {
        let map = OccupancyGrid::from_ascii(
            "#########\n\
             #.......#\n\
             #.#####.#\n\
             #.......#\n\
             #########",
            1.0,
            [0.0, 0.0],
        );
        let path = map.plan([1.5, 1.5], [1.5, 3.5]).unwrap();
        assert_eq!(path.first(), Some(&[1.5, 1.5]));
        assert_eq!(path.last(), Some(&[1.5, 3.5]));
        assert_eq!(path.len(), 3, "straight up the left corridor");
        assert!(
            map.plan([1.5, 1.5], [0.5, 0.5]).is_none(),
            "the goal is a wall"
        );
        let fat = map.inflate(1.0);
        assert!(
            fat.plan([1.5, 1.5], [7.5, 1.5]).is_none(),
            "too wide for the corridors"
        );
    }

    #[test]
    fn shortcuts_go_straight_where_they_can_see() {
        let map = OccupancyGrid::from_ascii(
            "##########\n\
             #........#\n\
             #........#\n\
             #....#...#\n\
             #....#...#\n\
             ##########",
            1.0,
            [0.0, 0.0],
        );
        // Open ground: A*'s diagonal-then-straight becomes one segment.
        let p = map.plan([1.5, 1.5], [4.5, 3.5]).unwrap();
        let s = map.shortcut(&p);
        assert_eq!(s, vec![[1.5, 1.5], [4.5, 3.5]]);
        let len = |p: &[[f64; 2]]| {
            p.windows(2)
                .map(|w| (w[1][0] - w[0][0]).hypot(w[1][1] - w[0][1]))
                .sum::<f64>()
        };
        assert!(len(&s) < len(&p));
        // Round the post: the shortcut keeps clear of it and is still a path.
        let p = map.plan([3.5, 1.5], [7.5, 1.5]).unwrap();
        let s = map.shortcut(&p);
        assert!(s.len() >= 3, "{s:?}");
        for w in s.windows(2) {
            assert!(map.line_of_sight(w[0], w[1]));
        }
        // Sight lines: blocked by the post, clear over it, and never into a wall.
        assert!(!map.line_of_sight([4.5, 1.5], [6.5, 1.5]));
        assert!(map.line_of_sight([1.5, 3.5], [8.5, 3.7]));
        assert!(map.line_of_sight([8.5, 4.5], [1.2, 3.1]));
        assert!(!map.line_of_sight([1.5, 3.5], [9.5, 3.5]));
        // Diagonally between two walls touching at a corner: not through.
        let x = OccupancyGrid::from_ascii("..#\n.#.\n...", 1.0, [0.0, 0.0]);
        assert!(
            !x.line_of_sight([1.5, 2.5], [2.5, 1.5]) && x.line_of_sight([0.5, 0.5], [2.5, 0.5])
        );
    }

    #[test]
    fn scores_count_matches_misses_and_false_walls() {
        let truth = OccupancyGrid::from_ascii("####\n#..#\n####\n", 1.0, [0.0, 0.0]);
        assert_eq!(
            score(&truth, &truth, 0),
            MapScore {
                precision: 1.0,
                recall: 1.0,
                iou: 1.0,
                coverage: 1.0
            }
        );
        // Four of the ten walls found, one invented (a free cell), the rest unknown.
        let guess = OccupancyGrid::from_ascii("###.\n##??\n????\n", 1.0, [0.0, 0.0]);
        let s = score(&guess, &truth, 0);
        assert!((s.precision - 4.0 / 5.0).abs() < 1e-12, "{s:?}");
        assert!((s.recall - 4.0 / 10.0).abs() < 1e-12, "{s:?}");
        assert!((s.iou - 4.0 / 11.0).abs() < 1e-12, "{s:?}");
        // One of the two free cells is known (wrongly, as a wall).
        assert!((s.coverage - 0.5).abs() < 1e-12, "{s:?}");
        // A one-cell tolerance forgives the shifted wall.
        assert!(score(&guess, &truth, 1).precision == 1.0);
    }
}
