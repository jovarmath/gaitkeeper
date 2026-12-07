//! Build environments around a robot: stairs, ramps, rough ground, walls, and objects to
//! push. Each function adds geoms (and, for objects, bodies) to a model.
//!
//! ```
//! use gaitkeeper::{Model, GroundContact, world};
//! let mut model = Model::new(1e-3);
//! model.ground = Some(GroundContact::default());
//! world::stairs(&mut model, [1.0, 0.0], 0.0, 6, 0.08, 0.3, 1.2);
//! world::ramp(&mut model, [0.0, 2.0], 0.0, 15f64.to_radians(), 2.0, 1.0);
//! world::rough_ground(&mut model, [-4.0, -2.0], [3.0, 4.0], 0.08, 1);
//! world::add_crate(&mut model, "crate", [0.5, -1.0, 0.5], [0.15; 3], 2.0);
//! ```

#[cfg(feature = "planned")]
pub mod recording;
pub mod sandbox;
pub mod scene;
pub mod trot;

use crate::math::{quat_from_axis_angle, quat_mul, quat_rotate};
use crate::{BodyDesc, JointKind, Model, VisualShape, WORLD};

/// A flight of `n` steps going up along `yaw` (rad, 0 = +x), starting at `start` (x, y) on
/// the ground: each `rise` m high and `run` m deep, `width` m wide. Returns the top height.
pub fn stairs(
    model: &mut Model,
    start: [f64; 2],
    yaw: f64,
    n: usize,
    rise: f64,
    run: f64,
    width: f64,
) -> f64 {
    let q = quat_from_axis_angle([0.0, 0.0, 1.0], yaw);
    let ground = model.ground.map_or(0.0, |g| g.height);
    for k in 0..n {
        // Step k: a solid block from the ground up to its tread, so nothing falls under it.
        let top = ground + rise * (k + 1) as f64;
        let along = run * (k as f64 + 0.5);
        let c = quat_rotate(q, [along, 0.0, 0.0]);
        model.add_geom_box(
            WORLD,
            [start[0] + c[0], start[1] + c[1], 0.5 * (ground + top)],
            q,
            [0.5 * run, 0.5 * width, 0.5 * (top - ground)],
        );
    }
    ground + rise * n as f64
}

/// A ramp rising at `angle` (rad) along `yaw`, from ground level at `start` over `length` m,
/// `width` m wide. Returns the top height.
pub fn ramp(
    model: &mut Model,
    start: [f64; 2],
    yaw: f64,
    angle: f64,
    length: f64,
    width: f64,
) -> f64 {
    let thick = 0.1;
    let ground = model.ground.map_or(0.0, |g| g.height);
    // A thin slab tilted by `angle`, centred so its top surface starts at the ground.
    let q = quat_mul(
        quat_from_axis_angle([0.0, 0.0, 1.0], yaw),
        quat_from_axis_angle([0.0, 1.0, 0.0], -angle),
    );
    let top_mid = [0.5 * length * angle.cos(), 0.0, 0.5 * length * angle.sin()];
    let down = quat_rotate(q, [0.0, 0.0, -0.5 * thick]);
    let mid = quat_rotate(quat_from_axis_angle([0.0, 0.0, 1.0], yaw), top_mid);
    model.add_geom_box(
        WORLD,
        [
            start[0] + mid[0] + down[0],
            start[1] + mid[1] + down[1],
            ground + mid[2] + down[2],
        ],
        q,
        [0.5 * length, 0.5 * width, 0.5 * thick],
    );
    ground + length * angle.sin()
}

/// A wall (or any static block): a box from the ground up to `height`.
pub fn wall(
    model: &mut Model,
    center: [f64; 2],
    yaw: f64,
    length: f64,
    thickness: f64,
    height: f64,
) -> usize {
    let ground = model.ground.map_or(0.0, |g| g.height);
    let q = quat_from_axis_angle([0.0, 0.0, 1.0], yaw);
    model.add_geom_box(
        WORLD,
        [center[0], center[1], ground + 0.5 * height],
        q,
        [0.5 * length, 0.5 * thickness, 0.5 * height],
    )
}

/// Rough, hilly ground over the rectangle from `corner` (x, y) of `size` (m): smooth random
/// bumps up to about `amplitude` m, the same for the same `seed`. Its edges are at ground
/// level, so it blends into a flat floor.
pub fn rough_ground(
    model: &mut Model,
    corner: [f64; 2],
    size: [f64; 2],
    amplitude: f64,
    seed: u64,
) -> usize {
    let cell = 0.1;
    let (nx, ny) = (
        (size[0] / cell).round() as usize + 1,
        (size[1] / cell).round() as usize + 1,
    );
    let mut rng = crate::train::envs::Rng::new(seed);
    // A few random waves of different sizes add up to natural-looking bumps.
    let waves: Vec<[f64; 4]> = (0..12)
        .map(|k| {
            let wavelength = 0.4 + 1.6 * (k as f64 / 11.0);
            let dir = rng.range(0.0, std::f64::consts::TAU);
            let k_ = std::f64::consts::TAU / wavelength;
            [
                k_ * dir.cos(),
                k_ * dir.sin(),
                rng.range(0.0, std::f64::consts::TAU),
                wavelength,
            ]
        })
        .collect();
    let norm: f64 = waves.iter().map(|w| w[3]).sum();
    let ground = model.ground.map_or(0.0, |g| g.height);
    let mut heights = Vec::with_capacity(nx * ny);
    for j in 0..ny {
        for i in 0..nx {
            let (x, y) = (i as f64 * cell, j as f64 * cell);
            let h: f64 = waves
                .iter()
                .map(|w| w[3] * (w[0] * x + w[1] * y + w[2]).sin())
                .sum::<f64>()
                / norm;
            // Fade to zero at the edges, and keep it above the floor.
            let edge = |t: f64, len: f64| (t.min(len - t) / 0.5).clamp(0.0, 1.0);
            let fade = edge(x, size[0]) * edge(y, size[1]);
            heights.push(amplitude * (0.5 + 0.5 * h * 2.0).clamp(0.0, 1.0) * fade);
        }
    }
    model.add_heightfield([corner[0], corner[1], ground], cell, nx, ny, heights)
}

/// A free box of `mass` kg (half sizes `half`) at `pos`: it rests on the ground and terrain,
/// and robots and other objects can push it. Returns its body.
pub fn add_crate(model: &mut Model, name: &str, pos: [f64; 3], half: [f64; 3], mass: f64) -> usize {
    let [a, b, c] = half.map(|h| 2.0 * h);
    let inertia = [
        mass / 12.0 * (b * b + c * c),
        mass / 12.0 * (a * a + c * c),
        mass / 12.0 * (a * a + b * b),
    ];
    let body = free_body(model, name, pos, mass, inertia);
    let id = [1.0, 0.0, 0.0, 0.0];
    // Corner spheres for the penalty solver; the box itself for both (others push it, and
    // the constraint solver uses it exactly).
    let s0 = model.spheres.body.len();
    model.add_box_points(
        body,
        [0.0; 3],
        id,
        half,
        0.01_f64.min(0.2 * half.iter().copied().fold(f64::MAX, f64::min)),
    );
    model.only_for(s0, crate::physics::model::UsedBy::Penalty);
    model.add_geom_box(body, [0.0; 3], id, half);
    model.add_visual(
        body,
        [0.0; 3],
        id,
        VisualShape::Box { half },
        [0.72, 0.52, 0.3, 1.0],
    );
    body
}

/// A free ball of `mass` kg and `radius` m at `pos`. It rolls on terrain, pushes crates,
/// and bumps into other balls and robots.
pub fn add_ball(model: &mut Model, name: &str, pos: [f64; 3], radius: f64, mass: f64) -> usize {
    let body = free_body(model, name, pos, mass, [0.4 * mass * radius * radius; 3]);
    model.add_sphere(body, [0.0; 3], radius);
    model.add_visual(
        body,
        [0.0; 3],
        [1.0, 0.0, 0.0, 0.0],
        VisualShape::Sphere { radius },
        [0.85, 0.25, 0.25, 1.0],
    );
    body
}

fn free_body(model: &mut Model, name: &str, pos: [f64; 3], mass: f64, inertia: [f64; 3]) -> usize {
    let body = model.add_body(
        name,
        WORLD,
        BodyDesc {
            mass,
            inertia,
            ..Default::default()
        },
    );
    let jnt = model.add_joint(body, JointKind::Free, [0.0, 0.0, 1.0]);
    let qa = model.joints.qpos_adr[jnt];
    model.qpos0[qa..qa + 3].copy_from_slice(&pos);
    body
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Data, GroundContact, step};

    #[test]
    fn crate_settles_on_top_of_the_stairs() {
        let mut model = Model::new(5e-4);
        model.ground = Some(GroundContact::default());
        let top = stairs(&mut model, [0.0, 0.0], 0.0, 4, 0.1, 0.3, 1.0);
        assert!((top - 0.4).abs() < 1e-12);
        // Drop a crate over the 4th step (x from 0.9 to 1.2).
        add_crate(&mut model, "crate", [1.05, 0.0, 0.8], [0.1; 3], 1.0);
        let mut d = Data::new(&model);
        for _ in 0..6000 {
            step(&model, &mut d);
        }
        assert!(
            (d.qpos[2] - (0.4 + 0.1)).abs() < 0.01,
            "crate z = {}",
            d.qpos[2]
        );
    }

    #[test]
    fn stacked_crates_touch_once_with_normal_friction() {
        // A top crate given 2 m/s slides on the lower one with deceleration μ g (μ = 1):
        // 2² / (2 · 9.81) = 0.20 m. Counting the contact both ways would halve that.
        let mut model = Model::new(5e-4);
        model.ground = Some(GroundContact::default());
        add_crate(&mut model, "low", [0.0, 0.0, 0.2], [0.5, 0.5, 0.2], 50.0);
        // A flat slab: a cube with μ = 1 would tip onto its front edge while sliding.
        add_crate(&mut model, "top", [-0.3, 0.0, 0.45], [0.1, 0.1, 0.02], 1.0);
        let mut d = Data::new(&model);
        for _ in 0..2000 {
            step(&model, &mut d);
        }
        let x0 = d.qpos[7];
        d.qvel[6] = 2.0;
        for _ in 0..3000 {
            step(&model, &mut d);
        }
        let slid = d.qpos[7] - x0;
        assert!((slid - 0.204).abs() < 0.03, "slid {slid} m");
    }

    #[test]
    fn two_stacked_crates_touch_in_one_direction_only() {
        let mut model = Model::new(5e-4);
        model.ground = Some(GroundContact::default());
        let low = add_crate(&mut model, "low", [0.0, 0.0, 0.15], [0.15; 3], 2.0);
        let top = add_crate(&mut model, "top", [0.0, 0.0, 0.45], [0.15; 3], 1.0);
        let mut d = Data::new(&model);
        for _ in 0..2000 {
            step(&model, &mut d);
        }
        crate::forward(&model, &mut d);
        let between = |from: usize, to: usize| {
            d.contacts
                .iter()
                .filter(|c| c.contact.body == [to, from])
                .count()
        };
        assert_eq!(
            between(top, low),
            4,
            "top crate's 4 bottom corners rest on the low crate"
        );
        assert_eq!(between(low, top), 0, "and not also the other way round");
    }

    #[test]
    fn balls_collide_and_keep_their_momentum() {
        // Head-on, no gravity, no ground: a 1 kg ball at 2 m/s hits a 3 kg ball at rest.
        let mut model = Model::new(5e-4);
        model.gravity = [0.0; 3];
        add_ball(&mut model, "a", [0.0, 0.0, 0.0], 0.1, 1.0);
        add_ball(&mut model, "b", [0.5, 0.0, 0.0], 0.1, 3.0);
        let mut d = Data::new(&model);
        d.qvel[0] = 2.0;
        let mut touched = false;
        for _ in 0..2000 {
            step(&model, &mut d);
            touched |= !d.contacts.is_empty();
        }
        let (va, vb) = (d.qvel[0], d.qvel[6]);
        assert!(touched, "they never met");
        assert!(
            (va + 3.0 * vb - 2.0).abs() < 1e-9,
            "momentum: {va} + 3 × {vb}"
        );
        // Separating, and slower than an elastic bounce (the contact damps some energy).
        assert!(
            vb > va && vb > 0.5 && vb < 1.0 + 1e-9,
            "after: a {va}, b {vb}"
        );
        assert!(d.qpos[7] - d.qpos[0] > 0.2, "not overlapping at the end");
    }

    #[test]
    fn a_ball_rests_on_another_ball() {
        let mut model = Model::new(5e-4);
        model.ground = Some(GroundContact::default());
        add_ball(&mut model, "low", [0.0, 0.0, 0.1], 0.1, 1.0);
        add_ball(&mut model, "top", [0.0, 0.0, 0.32], 0.1, 0.5);
        let mut d = Data::new(&model);
        for _ in 0..4000 {
            step(&model, &mut d);
        }
        // Sunk in by weight / stiffness: 1.5 g / 2e4 at the floor, 0.5 g / 2e4 between.
        let k = GroundContact::default().stiffness;
        let low = 0.1 - 1.5 * 9.81 / k;
        let top = low + 0.2 - 0.5 * 9.81 / k;
        assert!(
            (d.qpos[2] - low).abs() < 1e-5 && (d.qpos[9] - top).abs() < 1e-5,
            "{} {}",
            d.qpos[2],
            d.qpos[9]
        );
        assert!(d.qvel.iter().all(|v| v.abs() < 1e-6));
    }

    #[test]
    fn ball_rolls_down_the_ramp_onto_the_floor() {
        let mut model = Model::new(5e-4);
        model.ground = Some(GroundContact::default());
        // Ramp going up along +x to 0.5 m high; the ball starts near its top.
        let top = ramp(&mut model, [0.0, 0.0], 0.0, 0.25, 2.0, 1.0);
        assert!((top - 2.0 * 0.25f64.sin()).abs() < 1e-12);
        add_ball(&mut model, "ball", [1.8, 0.0, top + 0.2], 0.1, 1.0);
        let mut d = Data::new(&model);
        for _ in 0..6000 {
            step(&model, &mut d);
        }
        assert!(
            d.qpos[0] < 0.0 && d.qvel[0] < -0.5,
            "ball should roll off the low end: x = {}, vx = {}",
            d.qpos[0],
            d.qvel[0]
        );
        assert!(
            (d.qpos[2] - 0.1).abs() < 0.01,
            "on the floor: z = {}",
            d.qpos[2]
        );
    }

    #[test]
    fn rough_ground_is_bumpy_inside_and_flat_at_the_edges() {
        let mut model = Model::new(1e-3);
        model.ground = Some(GroundContact::default());
        let g = rough_ground(&mut model, [0.0, 0.0], [3.0, 2.0], 0.1, 7);
        let crate::GeomShape::Heightfield { nx, heights, .. } = &model.geoms.shape[g] else {
            panic!()
        };
        assert!(
            heights[..*nx].iter().all(|&h| h == 0.0),
            "edge at ground level"
        );
        let max = heights.iter().copied().fold(0.0, f64::max);
        assert!((0.04..=0.1).contains(&max), "bumps up to {max}");
    }
}
