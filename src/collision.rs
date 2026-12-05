//! Collision detection: where a collision sphere touches the world.
//!
//! Every contact is a sphere against something: the ground plane, a box, a heightfield, or
//! another sphere (see `sphere_pairs` for which spheres touch each other).
//! A contact is a point on the other surface, the surface normal there (pointing out of it,
//! towards the sphere), and how deep the sphere has sunk in.
//!
//! The GPU shader (`gpu.rs`) has the same functions in WGSL; keep them in sync.

use crate::math::{Vec3, add, dot, quat_rotate, scale, sub};
use crate::model::GeomShape;
use crate::{Data, Model, WORLD};

/// One sphere touching one thing.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Contact {
    /// The collision sphere.
    pub sphere: usize,
    /// The body of the thing touched (`WORLD` for the ground and terrain).
    pub body: usize,
    /// The geom touched, `None` for the ground plane or another sphere.
    pub geom: Option<usize>,
    /// The other sphere, for sphere–sphere contact (it is on `body`).
    pub other_sphere: Option<usize>,
    /// Contact point, on the other surface (world frame).
    pub pos: Vec3,
    /// Unit surface normal at `pos`, pointing towards the sphere.
    pub normal: Vec3,
    /// How far the sphere has sunk in (> 0), counting the pair's `margin`: with a margin
    /// the contact starts before the surfaces touch (`depth − margin` is the real overlap).
    pub depth: f64,
    /// The pair's contact margin (constraint solver; 0 by default).
    pub margin: f64,
}

/// A raw sphere–shape hit: (point on the surface, normal, depth).
pub type Hit = (Vec3, Vec3, f64);

/// World pose of geom `g`, from its body's pose in `data` (needs `fwd_position`).
pub fn geom_pose(model: &Model, data: &Data, g: usize) -> (Vec3, [f64; 4]) {
    let gm = &model.geoms;
    let b = gm.body[g];
    let pos = add(data.xpos[b], quat_rotate(data.xquat[b], gm.pos[g]));
    (pos, crate::math::quat_mul(data.xquat[b], gm.quat[g]))
}

/// Sphere (`center`, `r`) against a flat ground at `height`.
pub fn sphere_plane(center: Vec3, r: f64, height: f64) -> Option<Hit> {
    let depth = height - (center[2] - r);
    (depth > 0.0).then_some(([center[0], center[1], height], [0.0, 0.0, 1.0], depth))
}

/// Sphere against a box at `pos`, rotated by `quat`, with half sizes `half`.
pub fn sphere_box(center: Vec3, r: f64, pos: Vec3, quat: [f64; 4], half: Vec3) -> Option<Hit> {
    let inv = [quat[0], -quat[1], -quat[2], -quat[3]];
    let l = quat_rotate(inv, sub(center, pos)); // centre in box coordinates
    // Quick reject: farther than r from the box along some axis.
    if (0..3).any(|k| l[k].abs() > half[k] + r) {
        return None;
    }
    let closest = [0, 1, 2].map(|k| l[k].clamp(-half[k], half[k]));
    let d = sub(l, closest);
    let dist = dot(d, d).sqrt();
    let (point, normal, depth) = if dist > 1e-9 {
        // Centre outside the box: the closest surface point.
        if dist >= r {
            return None;
        }
        (closest, scale(d, 1.0 / dist), r - dist)
    } else {
        // Centre inside: push out through the nearest face.
        let pen = [0, 1, 2].map(|k| half[k] - l[k].abs());
        let k = (0..3).min_by(|&a, &b| pen[a].total_cmp(&pen[b])).unwrap();
        let s = if l[k] >= 0.0 { 1.0 } else { -1.0 };
        let mut n = [0.0; 3];
        n[k] = s;
        let mut p = l;
        p[k] = s * half[k];
        (p, n, r + pen[k])
    };
    Some((
        add(pos, quat_rotate(quat, point)),
        quat_rotate(quat, normal),
        depth,
    ))
}

/// Surface height and slope (dh/dx, dh/dy) of a heightfield at a point in its own frame;
/// `None` outside the grid.
pub fn heightfield_sample(
    nx: usize,
    ny: usize,
    cell: f64,
    heights: &[f64],
    x: f64,
    y: f64,
) -> Option<(f64, f64, f64)> {
    let (fx, fy) = (x / cell, y / cell);
    if fx < 0.0 || fy < 0.0 || fx > (nx - 1) as f64 || fy > (ny - 1) as f64 {
        return None;
    }
    let ix = (fx.floor() as usize).min(nx - 2);
    let iy = (fy.floor() as usize).min(ny - 2);
    let (tx, ty) = (fx - ix as f64, fy - iy as f64);
    let h = |i: usize, j: usize| heights[(iy + j) * nx + ix + i];
    let (h00, h10, h01, h11) = (h(0, 0), h(1, 0), h(0, 1), h(1, 1));
    let height = h00 * (1.0 - tx) * (1.0 - ty)
        + h10 * tx * (1.0 - ty)
        + h01 * (1.0 - tx) * ty
        + h11 * tx * ty;
    let dx = ((h10 - h00) * (1.0 - ty) + (h11 - h01) * ty) / cell;
    let dy = ((h01 - h00) * (1.0 - tx) + (h11 - h10) * tx) / cell;
    Some((height, dx, dy))
}

/// Sphere against a heightfield whose grid corner is at `origin`. Treats the surface under
/// the sphere as locally flat (fine for terrain that is smooth at the scale of the sphere).
pub fn sphere_heightfield(
    center: Vec3,
    r: f64,
    origin: Vec3,
    nx: usize,
    ny: usize,
    cell: f64,
    heights: &[f64],
) -> Option<Hit> {
    let (h, dx, dy) = heightfield_sample(
        nx,
        ny,
        cell,
        heights,
        center[0] - origin[0],
        center[1] - origin[1],
    )?;
    let h = h + origin[2];
    let inv = 1.0 / (1.0 + dx * dx + dy * dy).sqrt();
    let n = [-dx * inv, -dy * inv, inv];
    // Distance from the centre to the (tangent) surface, measured along the normal.
    let gap = (center[2] - h) * n[2];
    let depth = r - gap;
    (depth > 0.0).then(|| (sub(center, scale(n, gap)), n, depth))
}

/// Sphere (`ci`, `ri`) against sphere (`cj`, `rj`); the normal points from `cj` to `ci`.
pub fn sphere_sphere(ci: Vec3, ri: f64, cj: Vec3, rj: f64) -> Option<Hit> {
    let d = sub(ci, cj);
    let dist = dot(d, d).sqrt();
    let depth = ri + rj - dist;
    if depth <= 0.0 {
        return None;
    }
    let n = if dist > 1e-9 {
        scale(d, 1.0 / dist)
    } else {
        [0.0, 0.0, 1.0]
    };
    Some((add(cj, scale(n, rj)), n, depth))
}

/// The body's ancestor attached to the world: which robot or object it belongs to.
pub fn tree_root(model: &Model, mut body: usize) -> usize {
    while let Some(p) = model.bodies.parent[body] {
        if p == WORLD {
            return body;
        }
        body = p;
    }
    body
}

/// Pairs of collision spheres `(i, j)`, `i < j`, that can touch each other:
/// - on different bodies, at least one of which can move;
/// - not on bodies with geoms (crates): those are touched through their box instead;
/// - not in the same robot (tree of bodies), unless `model.self_collision` is on; even then
///   never a parent and its child, which overlap at the joint (MuJoCo's rule too).
pub fn sphere_pairs(model: &Model) -> Vec<(usize, usize)> {
    let sp = &model.spheres;
    let parent = &model.bodies.parent;
    let ok: Vec<bool> = sp
        .body
        .iter()
        .map(|b| !model.geoms.body.contains(b))
        .collect();
    let root: Vec<usize> = sp.body.iter().map(|&b| tree_root(model, b)).collect();
    let moves = |b: usize| model.body_last_dof(b).is_some();
    let mut pairs = Vec::new();
    for i in (0..sp.body.len()).filter(|&i| ok[i]) {
        for j in (i + 1..sp.body.len()).filter(|&j| ok[j]) {
            let (a, b) = (sp.body[i], sp.body[j]);
            if a == b || !(moves(a) || moves(b)) {
                continue;
            }
            let same_robot = root[i] == root[j];
            let adjacent = parent[a] == Some(b) || parent[b] == Some(a);
            if same_robot && (!model.self_collision || adjacent) {
                continue;
            }
            pairs.push((i, j));
        }
    }
    pairs
}

/// Should sphere-carrying body `a` test against a geom on body `b`? Never its own geoms.
/// When both are objects (both have geoms, like two crates), only one direction counts:
/// otherwise each would touch the other twice (corners on box, both ways), doubling friction.
pub fn pair_allowed(model: &Model, a: usize, b: usize) -> bool {
    a != b && !(b != WORLD && a < b && model.geoms.body.contains(&a))
}

/// Call `f` for every contact of collision sphere `s`. Needs body poses (`fwd_position`).
/// See `pair_allowed` for which geoms a sphere can touch.
pub fn sphere_contacts(model: &Model, data: &Data, s: usize, mut f: impl FnMut(Contact)) {
    let sp = &model.spheres;
    let body = sp.body[s];
    let center = add(data.xpos[body], quat_rotate(data.xquat[body], sp.pos[s]));
    let r = sp.radius[s];
    let own_margin = sp.surface[s].margin;
    // With a margin m the contact starts m before touching: test a sphere m bigger.
    let mut emit = |b: usize, geom: Option<usize>, margin: f64, hit: Option<Hit>| {
        if let Some((pos, normal, depth)) = hit {
            f(Contact {
                sphere: s,
                body: b,
                geom,
                other_sphere: None,
                pos,
                normal,
                depth,
                margin,
            });
        }
    };
    if let Some(g) = model.ground {
        let m = own_margin + g.surface.margin;
        emit(WORLD, None, m, sphere_plane(center, r + m, g.height));
    }
    let gm = &model.geoms;
    for g in 0..gm.body.len() {
        if !pair_allowed(model, body, gm.body[g]) {
            continue;
        }
        let (pos, quat) = geom_pose(model, data, g);
        let m = own_margin + gm.surface[g].margin;
        let r = r + m;
        let hit = match &gm.shape[g] {
            GeomShape::Box { half } => sphere_box(center, r, pos, quat, *half),
            GeomShape::Heightfield {
                nx,
                ny,
                cell,
                heights,
            } => sphere_heightfield(center, r, pos, *nx, *ny, *cell, heights),
        };
        emit(gm.body[g], Some(g), m, hit);
    }
}

/// Smallest gap between sphere `s` and anything it could touch (negative = sunk in by that
/// much; `inf` if there is nothing nearby). Needs `fwd_position`.
pub fn sphere_clearance(model: &Model, data: &Data, s: usize) -> f64 {
    let mut deepest = 0.0f64;
    let mut touching = false;
    sphere_contacts(model, data, s, |c| {
        touching = true;
        deepest = deepest.max(c.depth);
    });
    if touching {
        return -deepest;
    }
    // Not touching: how high above the ground plane (the common case for feet).
    let sp = &model.spheres;
    let b = sp.body[s];
    let z = data.xpos[b][2] + quat_rotate(data.xquat[b], sp.pos[s])[2];
    match model.ground {
        Some(g) => z - sp.radius[s] - g.height,
        None => f64::INFINITY,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sphere_on_top_of_a_rotated_box() {
        // A box rotated 90° about z (so its x and y half sizes swap), top at z = 0.5.
        let q = crate::math::quat_from_axis_angle([0.0, 0.0, 1.0], std::f64::consts::FRAC_PI_2);
        let (p, n, d) =
            sphere_box([0.0, 1.5, 0.55], 0.1, [0.0, 0.0, 0.0], q, [2.0, 0.2, 0.5]).unwrap();
        assert!(
            (d - 0.05).abs() < 1e-12 && (n[2] - 1.0).abs() < 1e-12,
            "{n:?} {d}"
        );
        assert!((p[2] - 0.5).abs() < 1e-12 && (p[1] - 1.5).abs() < 1e-12);
        // Past the rotated box's end (local x = 2 is world y = 2): no contact.
        assert!(sphere_box([0.0, 2.2, 0.55], 0.1, [0.0; 3], q, [2.0, 0.2, 0.5]).is_none());
    }

    #[test]
    fn sphere_against_box_edge_and_inside() {
        // Near the top edge of a unit cube: the normal points diagonally out.
        let c = [0.55, 0.0, 0.55];
        let (_, n, d) = sphere_box(c, 0.1, [0.0; 3], [1.0, 0.0, 0.0, 0.0], [0.5; 3]).unwrap();
        let s = std::f64::consts::FRAC_1_SQRT_2;
        assert!((n[0] - s).abs() < 1e-9 && (n[2] - s).abs() < 1e-9);
        assert!((d - (0.1 - 0.05 * 2f64.sqrt())).abs() < 1e-9);
        // Centre inside, nearest face is +x.
        let (p, n, d) = sphere_box(
            [0.45, 0.0, 0.1],
            0.1,
            [0.0; 3],
            [1.0, 0.0, 0.0, 0.0],
            [0.5; 3],
        )
        .unwrap();
        assert_eq!(n, [1.0, 0.0, 0.0]);
        assert!((d - 0.15).abs() < 1e-12 && (p[0] - 0.5).abs() < 1e-12);
    }

    #[test]
    fn which_spheres_touch_each_other() {
        use crate::{BodyDesc, JointKind};
        let mut m = Model::new(1e-3);
        let desc = || BodyDesc {
            mass: 1.0,
            inertia: [0.01; 3],
            ..Default::default()
        };
        // A three-link arm, a sphere on each link...
        let mut links = vec![];
        let mut parent = WORLD;
        for k in 0..3 {
            let l = m.add_body(&format!("link{k}"), parent, desc());
            m.add_joint(l, JointKind::Hinge, [1.0, 0.0, 0.0]);
            links.push(m.add_sphere(l, [0.0; 3], 0.05));
            parent = l;
        }
        // ...two balls, and a crate.
        let b1 = crate::world::add_ball(&mut m, "b1", [1.0, 0.0, 0.0], 0.1, 1.0);
        let b2 = crate::world::add_ball(&mut m, "b2", [2.0, 0.0, 0.0], 0.1, 1.0);
        crate::world::add_crate(&mut m, "box", [3.0, 0.0, 0.0], [0.1; 3], 1.0);
        let s = |b: usize| m.spheres.body.iter().position(|&x| x == b).unwrap();
        let (s1, s2) = (s(b1), s(b2));
        let pairs = sphere_pairs(&m);
        assert!(pairs.contains(&(s1, s2)), "ball on ball");
        assert!(
            links.iter().all(|&l| pairs.contains(&(l, s1))),
            "ball on the arm"
        );
        assert!(
            !pairs.contains(&(links[0], links[2])),
            "no self-collision by default"
        );
        assert!(
            pairs.iter().all(|&(i, j)| m
                .geoms
                .body
                .iter()
                .all(|&g| g != m.spheres.body[i] && g != m.spheres.body[j])),
            "the crate is touched through its box, not its corner spheres"
        );
        m.self_collision = true;
        let pairs = sphere_pairs(&m);
        assert!(pairs.contains(&(links[0], links[2])), "first and last link");
        assert!(
            !pairs.contains(&(links[0], links[1])),
            "never parent and child"
        );
        let (_, n, d) = sphere_sphere([0.0, 0.0, 0.15], 0.1, [0.0; 3], 0.1).unwrap();
        assert!(n == [0.0, 0.0, 1.0] && (d - 0.05).abs() < 1e-12);
        assert!(sphere_sphere([0.0, 0.0, 0.21], 0.1, [0.0; 3], 0.1).is_none());
    }

    #[test]
    fn heightfield_slope_and_height() {
        // A plane rising 0.5 m per m along x: h = 0.5 x.
        let (nx, ny, cell) = (5, 3, 0.5);
        let heights: Vec<f64> = (0..ny)
            .flat_map(|_| (0..nx).map(move |i| 0.25 * i as f64))
            .collect();
        let (h, dx, dy) = heightfield_sample(nx, ny, cell, &heights, 1.3, 0.7).unwrap();
        assert!((h - 0.65).abs() < 1e-12 && (dx - 0.5).abs() < 1e-12 && dy.abs() < 1e-12);
        assert!(heightfield_sample(nx, ny, cell, &heights, 2.1, 0.5).is_none());
        // Sphere resting on the slope: the normal tilts back against the slope.
        let (_, n, d) =
            sphere_heightfield([1.0, 0.5, 0.5 + 0.1], 0.1, [0.0; 3], nx, ny, cell, &heights)
                .unwrap();
        assert!(n[0] < 0.0 && n[2] > 0.8);
        assert!(d > 0.0 && d < 0.1);
    }
}
