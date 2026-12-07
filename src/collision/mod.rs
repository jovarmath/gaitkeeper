//! Collision detection: where things touch.
//!
//! For the penalty solver (and the GPU) every contact is a collision sphere against
//! something: the ground plane, a box, a heightfield, or another sphere (see
//! `sphere_pairs`). The GPU shader (`train/gpu.rs`) has the same functions in WGSL; keep them in
//! sync.
//!
//! For the constraint solver (`shape_contacts`) any two shapes touch as in MuJoCo: the
//! ground, spheres, and geoms (boxes, capsules, cylinders), with MuJoCo's own collision
//! functions (`narrowphase`) and its rules for which pairs can touch.

pub mod ccd;
pub mod hfield;
pub mod mesh;
pub mod narrowphase;

use crate::math::{Vec3, add, dot, quat_rotate, scale, sub};
use crate::physics::model::GeomShape;
use crate::{Data, Model, WORLD};

/// Something that can touch things.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Collider {
    Ground,
    /// A collision sphere (`model.spheres`).
    Sphere(usize),
    /// A geom (`model.geoms`): box, heightfield, capsule, ...
    Geom(usize),
}

/// Two things touching at one point.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Contact {
    /// What touches: the normal points from `pair[0]` towards `pair[1]`. For the penalty
    /// solver `pair[1]` is always a collision sphere (see `Contact::sphere`).
    pub pair: [Collider; 2],
    /// Their bodies (`WORLD` for the ground and terrain).
    pub body: [usize; 2],
    /// Contact point (world frame). Penalty solver: on `pair[0]`'s surface; constraint
    /// solver: midway between the two surfaces, as MuJoCo.
    pub pos: Vec3,
    /// Unit surface normal, from `pair[0]` towards `pair[1]`.
    pub normal: Vec3,
    /// How far the sphere has sunk in (> 0), counting the pair's `margin`: with a margin
    /// the contact starts before the surfaces touch (`depth − margin` is the real overlap).
    pub depth: f64,
    /// The pair's contact margin (constraint solver; 0 by default).
    pub margin: f64,
    /// Second axis of the contact frame when the shapes fix one (along a capsule lying on
    /// the ground), else zero.
    pub tangent: Vec3,
    /// The explicit pair (`model.contact_pairs`) this contact comes from, if any.
    pub explicit: Option<usize>,
}

impl Contact {
    /// The collision sphere of a penalty contact (`pair[1]`).
    pub fn sphere(&self) -> usize {
        match self.pair[1] {
            Collider::Sphere(s) => s,
            other => panic!("not a sphere contact: {other:?}"),
        }
    }

    /// Is `body` one of the two touching?
    pub fn involves(&self, body: usize) -> bool {
        self.body.contains(&body)
    }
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

/// Sphere against the plane through `pos` with unit normal `n` (its front side).
pub fn sphere_tilted_plane(center: Vec3, r: f64, pos: Vec3, n: Vec3) -> Option<Hit> {
    let dist = dot(sub(center, pos), n);
    let depth = r - dist;
    (depth > 0.0).then(|| (sub(center, scale(n, dist)), n, depth))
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
    let ok: Vec<bool> = (0..sp.body.len())
        .map(|s| sp.used_by[s].penalty() && !has_penalty_geom(model, sp.body[s]))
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
    a != b && !(b != WORLD && a < b && has_penalty_geom(model, a))
}

/// Does `body` carry a geom the penalty solver uses (an object's box)?
pub fn has_penalty_geom(model: &Model, body: usize) -> bool {
    let gm = &model.geoms;
    (0..gm.body.len()).any(|g| gm.body[g] == body && gm.used_by[g].penalty())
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
    let mut emit = |b: usize, other: Collider, margin: f64, hit: Option<Hit>| {
        if let Some((pos, normal, depth)) = hit {
            f(Contact {
                pair: [other, Collider::Sphere(s)],
                body: [b, body],
                pos,
                normal,
                depth,
                margin,
                tangent: [0.0; 3],
                explicit: None,
            });
        }
    };
    if let Some(g) = model.ground {
        let m = own_margin + g.surface.margin;
        emit(
            WORLD,
            Collider::Ground,
            m,
            sphere_plane(center, r + m, g.height),
        );
    }
    let gm = &model.geoms;
    for g in 0..gm.body.len() {
        if !gm.used_by[g].penalty() || !pair_allowed(model, body, gm.body[g]) {
            continue;
        }
        let (pos, quat) = geom_pose(model, data, g);
        let m = own_margin + gm.surface[g].margin;
        let r = r + m;
        let hit = match &gm.shape[g] {
            GeomShape::Box { half } => sphere_box(center, r, pos, quat, *half),
            GeomShape::Plane { .. } => {
                sphere_tilted_plane(center, r, pos, quat_rotate(quat, [0.0, 0.0, 1.0]))
            }
            GeomShape::Heightfield {
                nx,
                ny,
                cell,
                heights,
            } => sphere_heightfield(center, r, pos, *nx, *ny, *cell, heights),
            _ => None, // constraint-solver shapes
        };
        emit(gm.body[g], Collider::Geom(g), m, hit);
    }
}

/// A shape for `shape_contacts`.
struct Shape<'a> {
    what: Collider,
    body: usize,
    prim: Option<narrowphase::Prim<'a>>,
    surface: crate::Surface,
    /// The primitive's bounding radius (`Prim::rbound`), found once a step.
    rb: f64,
}

/// The body that `body` moves with: itself if it has a joint or is a mocap body, else its
/// parent's (MuJoCo's `body_weldid`; `WORLD` for anything fixed to the world).
pub fn weld_ids(model: &Model) -> Vec<usize> {
    let mut has_joint = vec![false; model.nbody()];
    for &b in &model.joints.body {
        has_joint[b] = true;
    }
    let mut weld = vec![WORLD; model.nbody()];
    for b in 1..model.nbody() {
        weld[b] = if has_joint[b] || model.bodies.mocap[b].is_some() {
            b
        } else {
            weld[model.bodies.parent[b].unwrap_or(WORLD)]
        };
    }
    weld
}

/// Every contact for the constraint solver, as MuJoCo finds them (see `narrowphase`):
/// - every pair of shapes (the ground, spheres, geoms), except two on bodies welded
///   together or both fixed, a body and its parent, and pairs whose `contype`/`conaffinity`
///   bits do not match; shapes of one robot only with `model.self_collision`;
/// - ordered as MuJoCo orders them (by kind, then body), so the normal points the same way;
/// - margins add; `pos` is midway between the surfaces.
///
/// Heightfields are touched by sample points (sphere centres, capsule ends, box corners),
/// not MuJoCo's prism collision. Needs body poses (`fwd_position`).
pub fn shape_contacts(model: &Model, data: &Data, out: &mut Vec<Contact>) {
    use narrowphase::{Kind, Prim, quat_to_mat};
    let mut shapes = Vec::new();
    if let Some(g) = model.ground {
        shapes.push(Shape {
            what: Collider::Ground,
            body: WORLD,
            prim: Some(Prim {
                kind: Kind::Plane,
                pos: [0.0, 0.0, g.height],
                mat: quat_to_mat([1.0, 0.0, 0.0, 0.0]),
                size: [0.0; 3],
                mesh: None,
                hfield: None,
            }),
            surface: g.surface,
            rb: 0.0,
        });
    }
    let sp = &model.spheres;
    for s in (0..sp.body.len()).filter(|&s| sp.used_by[s].constraint()) {
        let b = sp.body[s];
        shapes.push(Shape {
            what: Collider::Sphere(s),
            body: b,
            prim: Some(Prim {
                kind: Kind::Sphere,
                pos: add(data.xpos[b], quat_rotate(data.xquat[b], sp.pos[s])),
                mat: quat_to_mat(data.xquat[b]),
                size: [sp.radius[s], 0.0, 0.0],
                mesh: None,
                hfield: None,
            }),
            surface: sp.surface[s],
            rb: 0.0,
        });
    }
    let gm = &model.geoms;
    for g in (0..gm.body.len()).filter(|&g| gm.used_by[g].constraint()) {
        let (pos, quat) = geom_pose(model, data, g);
        let (kind, size) = match gm.shape[g] {
            GeomShape::Box { half } => (Kind::Box, half),
            GeomShape::Plane { .. } => (Kind::Plane, [0.0; 3]),
            GeomShape::Sphere { radius } => (Kind::Sphere, [radius, 0.0, 0.0]),
            GeomShape::Capsule {
                radius,
                half_length,
            } => (Kind::Capsule, [radius, half_length, 0.0]),
            GeomShape::Cylinder {
                radius,
                half_length,
            } => (Kind::Cylinder, [radius, half_length, 0.0]),
            GeomShape::Ellipsoid { radii } => (Kind::Ellipsoid, radii),
            GeomShape::Heightfield { .. } => (Kind::Plane, [0.0; 3]), // marker, see below
            GeomShape::Mesh(_) => (Kind::Mesh, [0.0; 3]),
            GeomShape::HField(_) => (Kind::HField, [0.0; 3]),
            #[cfg(feature = "planned")]
            _ => crate::planned::not_yet("SDF geoms"),
        };
        let mesh = match &gm.shape[g] {
            GeomShape::Mesh(m) => Some(&**m),
            _ => None,
        };
        let hfield = match &gm.shape[g] {
            GeomShape::HField(h) => Some(&**h),
            _ => None,
        };
        let smooth = matches!(gm.shape[g], GeomShape::Heightfield { .. });
        shapes.push(Shape {
            what: Collider::Geom(g),
            body: gm.body[g],
            prim: (!smooth).then_some(Prim {
                kind,
                pos,
                mat: quat_to_mat(quat),
                size,
                mesh,
                hfield,
            }),
            surface: gm.surface[g],
            rb: 0.0,
        });
    }
    for s in &mut shapes {
        s.rb = s.prim.as_ref().map_or(0.0, |p| p.rbound());
    }

    let mut pre = Vec::new();
    PAIR_FILTER.with_borrow_mut(|filter| {
        let key = filter_key(model, &shapes);
        if filter.key != key || filter.n != shapes.len() {
            *filter = PairFilter::new(model, &shapes, key);
        }
        for (i, j) in broadphase(&shapes, filter) {
            let (a, b) = (&shapes[i], &shapes[j]);
            let (sa, sb) = (&a.surface, &b.surface);
            let (margin, gap) = (sa.margin + sb.margin, sa.gap + sb.gap);
            collide_shapes(model, data, a, b, margin, gap, None, &mut pre, out);
        }
    });
    // Explicit pairs: always tested (MuJoCo's `<pair>`).
    if !model.contact_pairs.is_empty() {
        let index = |c: Collider| shapes.iter().position(|s| s.what == c);
        for (k, p) in model.contact_pairs.iter().enumerate() {
            let (Some(i), Some(j)) = (index(p.pair[0]), index(p.pair[1])) else {
                continue;
            };
            let (a, b) = (&shapes[i], &shapes[j]);
            collide_shapes(model, data, a, b, p.margin, p.gap, Some(k), &mut pre, out);
        }
    }
    // MuJoCo's order (it matters to PGS, which sweeps the constraints in order): by body
    // pair (lower, higher body), its explicit pairs first, then the shapes in the order
    // they were added (MJCF: geom order). A pair's own contacts keep theirs.
    let order = |c: Collider| match c {
        Collider::Ground => 0,
        Collider::Sphere(s) => 1 + model.spheres.order[s],
        Collider::Geom(g) => 1 + model.geoms.order[g],
    };
    out.sort_by_key(|c| {
        let lo = usize::from(c.body[0] > c.body[1]);
        let pair = (c.body[lo], c.body[1 - lo]);
        match c.explicit {
            Some(k) => (pair, 0, k, 0),
            None => (pair, 1, order(c.pair[lo]), order(c.pair[1 - lo])),
        }
    });
}

/// The shape pairs that may collide, as far as the model alone decides (bodies, welds,
/// trees, excludes, contype/conaffinity, explicit pairs): bit `j` of row `i < j`.
#[derive(Default)]
struct PairFilter {
    key: u64,
    n: usize,
    words: usize,
    bits: Vec<u64>,
}

thread_local! {
    /// The last model's filter on this thread, found again by its key.
    static PAIR_FILTER: std::cell::RefCell<PairFilter> = std::cell::RefCell::new(PairFilter::default());
}

/// A fingerprint of everything `PairFilter::new` reads, so a model changed between steps
/// gets a new filter.
fn filter_key(model: &Model, shapes: &[Shape]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    let mut mix = |x: u64| h = (h.rotate_left(5) ^ x).wrapping_mul(0x517c_c1b7_2722_0a95);
    mix(model.nbody() as u64);
    mix(model.nv() as u64);
    mix(model.self_collision as u64);
    for s in shapes {
        let w = match s.what {
            Collider::Ground => 0,
            Collider::Sphere(i) => 1 + 2 * i as u64,
            Collider::Geom(i) => 2 + 2 * i as u64,
        };
        mix(w);
        mix(s.body as u64);
        mix(s.surface.contype as u64);
        mix(s.surface.conaffinity as u64);
    }
    for e in &model.contact_exclude {
        mix(e[0] as u64);
        mix(e[1] as u64);
    }
    for p in &model.contact_pairs {
        for c in p.pair {
            mix(match c {
                Collider::Ground => 0,
                Collider::Sphere(i) => 1 + 2 * i as u64,
                Collider::Geom(i) => 2 + 2 * i as u64,
            });
        }
    }
    h
}

impl PairFilter {
    fn new(model: &Model, shapes: &[Shape], key: u64) -> Self {
        let weld = weld_ids(model);
        let moves = |b: usize| model.body_last_dof(b).is_some();
        let weld_parent = |w: usize| weld[model.bodies.parent[w].unwrap_or(WORLD)];
        let root: Vec<usize> = (0..model.nbody()).map(|b| tree_root(model, b)).collect();
        let excluded = |a: usize, b: usize| {
            !model.contact_exclude.is_empty()
                && model.contact_exclude.contains(&[a.min(b), a.max(b)])
        };
        let explicit = |a: Collider, b: Collider| {
            model
                .contact_pairs
                .iter()
                .any(|p| p.pair == [a, b] || p.pair == [b, a])
        };
        let allowed = |a: &Shape, b: &Shape| {
            let (wa, wb) = (weld[a.body], weld[b.body]);
            if wa == wb || !(moves(a.body) || moves(b.body)) {
                return false;
            }
            if wa != WORLD && wb != WORLD && (wa == weld_parent(wb) || wb == weld_parent(wa)) {
                return false;
            }
            if a.body != WORLD
                && b.body != WORLD
                && root[a.body] == root[b.body]
                && !model.self_collision
            {
                return false;
            }
            if excluded(a.body, b.body) {
                return false;
            }
            let (sa, sb) = (&a.surface, &b.surface);
            if sa.contype & sb.conaffinity == 0 && sb.contype & sa.conaffinity == 0 {
                return false;
            }
            // An explicit pair takes its place (tested on its own).
            model.contact_pairs.is_empty() || !explicit(a.what, b.what)
        };
        let n = shapes.len();
        let words = n.div_ceil(64);
        let mut bits = vec![0u64; n * words];
        for i in 0..n {
            for j in i + 1..n {
                if allowed(&shapes[i], &shapes[j]) {
                    bits[i * words + j / 64] |= 1 << (j % 64);
                }
            }
        }
        PairFilter {
            key,
            n,
            words,
            bits,
        }
    }
}

/// Whether the boxes around two shapes are more than `margin` apart along one of the
/// 15 axes of the separating-axis test (MuJoCo's midphase test, `mj_collideOBB`): then the
/// shapes cannot touch, and their narrowphase is skipped.
fn obb_apart(a: &narrowphase::Prim, b: &narrowphase::Prim, margin: f64) -> bool {
    use narrowphase::col;
    let (Some((ca, ha)), Some((cb, hb))) = (a.obb(), b.obb()) else {
        return false;
    };
    let ax: [Vec3; 3] = std::array::from_fn(|i| col(&a.mat, i));
    let bx: [Vec3; 3] = std::array::from_fn(|i| col(&b.mat, i));
    let centre = |p: Vec3, axes: &[Vec3; 3], c: Vec3| {
        add(
            p,
            add(
                scale(axes[0], c[0]),
                add(scale(axes[1], c[1]), scale(axes[2], c[2])),
            ),
        )
    };
    let t = sub(centre(b.pos, &bx, cb), centre(a.pos, &ax, ca));
    // Rotation from b's axes to a's, with a little slack for (nearly) parallel edges.
    let r: [[f64; 3]; 3] = std::array::from_fn(|i| std::array::from_fn(|j| dot(ax[i], bx[j])));
    let ar: [[f64; 3]; 3] = std::array::from_fn(|i| std::array::from_fn(|j| r[i][j].abs() + 1e-12));
    let ta = [dot(t, ax[0]), dot(t, ax[1]), dot(t, ax[2])];
    for i in 0..3 {
        let rb = hb[0] * ar[i][0] + hb[1] * ar[i][1] + hb[2] * ar[i][2];
        if ta[i].abs() > ha[i] + rb + margin {
            return true;
        }
    }
    for j in 0..3 {
        let ra = ha[0] * ar[0][j] + ha[1] * ar[1][j] + ha[2] * ar[2][j];
        if dot(t, bx[j]).abs() > ra + hb[j] + margin {
            return true;
        }
    }
    for i in 0..3 {
        let (i1, i2) = ((i + 1) % 3, (i + 2) % 3);
        for j in 0..3 {
            let (j1, j2) = ((j + 1) % 3, (j + 2) % 3);
            // Axis a_i × b_j: its length scales both sides alike, but not the margin.
            let len = (1.0 - r[i][j] * r[i][j]).max(0.0).sqrt();
            let ra = ha[i1] * ar[i2][j] + ha[i2] * ar[i1][j];
            let rb = hb[j1] * ar[i][j2] + hb[j2] * ar[i][j1];
            let d = (ta[i2] * r[i1][j] - ta[i1] * r[i2][j]).abs();
            if d > ra + rb + margin * len + 1e-12 {
                return true;
            }
        }
    }
    false
}

/// The contacts between two shapes, found up to `margin + gap` apart (active from `margin`).
#[allow(clippy::too_many_arguments)]
fn collide_shapes(
    model: &Model,
    data: &Data,
    a: &Shape,
    b: &Shape,
    margin: f64,
    gap: f64,
    explicit: Option<usize>,
    pre: &mut Vec<narrowphase::PreContact>,
    out: &mut Vec<Contact>,
) {
    use narrowphase::Kind;
    let reach = margin + gap;
    let start = out.len();
    match (&a.prim, &b.prim) {
        (Some(pa), Some(pb)) => {
            // MuJoCo's order: lower kind first, then lower body.
            let swap = (pa.kind, a.body) > (pb.kind, b.body);
            let (s1, p1, s2, p2) = if swap { (b, pb, a, pa) } else { (a, pa, b, pb) };
            // Bounding spheres first.
            let near = if p1.kind == Kind::Plane {
                dot(sub(p2.pos, p1.pos), narrowphase::col(&p1.mat, 2)) <= reach + s2.rb
            } else {
                let r = s1.rb + s2.rb + reach;
                let d = sub(p2.pos, p1.pos);
                dot(d, d) <= r * r
            };
            if !near || obb_apart(p1, p2, reach) {
                return;
            }
            pre.clear();
            narrowphase::collide(p1, p2, reach, pre);
            // MuJoCo keeps a contact only while `dist < margin + gap`.
            for c in pre.iter().filter(|c| c.dist < reach) {
                out.push(Contact {
                    pair: [s1.what, s2.what],
                    body: [s1.body, s2.body],
                    pos: c.pos,
                    normal: c.normal,
                    depth: margin - c.dist,
                    margin,
                    tangent: c.tangent,
                    explicit,
                });
            }
        }
        // A heightfield and a plane never touch (as in MuJoCo).
        (None, Some(p)) | (Some(p), None) if p.kind == Kind::Plane => {}
        (None, Some(p)) => heightfield_points(model, data, a, b, p, margin, gap, out),
        (Some(p), None) => heightfield_points(model, data, b, a, p, margin, gap, out),
        (None, None) => {}
    }
    for c in &mut out[start..] {
        c.explicit = explicit;
    }
}

/// Candidate pairs `(i, j)`, `i < j`, ascending, that `filter` allows: those whose bounding boxes (around the
/// bounding spheres, widened by the margin) overlap, by sweep and prune along x. Planes and
/// heightfields have no bounds: they pair with every shape.
fn broadphase(shapes: &[Shape], filter: &PairFilter) -> Vec<(usize, usize)> {
    use narrowphase::Kind;
    let mut unbounded = Vec::new();
    let mut boxes = Vec::with_capacity(shapes.len());
    for (i, s) in shapes.iter().enumerate() {
        match &s.prim {
            Some(p) if !matches!(p.kind, Kind::Plane | Kind::HField) => {
                // World box around the shape's own box (else its bounding sphere), widened
                // by its margin and gap.
                let w = s.surface.margin + s.surface.gap;
                let (c, h) = match p.obb() {
                    Some((c, h)) => {
                        let m = &p.mat;
                        let c = add(p.pos, narrowphase::mat_vec(m, c));
                        let h: Vec3 = std::array::from_fn(|r| {
                            m[3 * r].abs() * h[0]
                                + m[3 * r + 1].abs() * h[1]
                                + m[3 * r + 2].abs() * h[2]
                        });
                        (c, h.map(|x| x * (1.0 + 1e-12) + w))
                    }
                    None => (p.pos, [s.rb + w; 3]),
                };
                boxes.push((i, c, h));
            }
            _ => unbounded.push(i),
        }
    }
    // Sweep along the axis the shapes spread most along (any axis finds the same pairs),
    // testing the other two.
    let spread = |k: usize| {
        let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
        for b in &boxes {
            lo = lo.min(b.1[k]);
            hi = hi.max(b.1[k]);
        }
        hi - lo
    };
    let ax = (0..3)
        .max_by(|&a, &b| spread(a).total_cmp(&spread(b)))
        .unwrap_or(0);
    let (o1, o2) = ((ax + 1) % 3, (ax + 2) % 3);
    boxes.sort_unstable_by(|a, b| (a.1[ax] - a.2[ax]).total_cmp(&(b.1[ax] - b.2[ax])));
    // Found pairs as bits (row: the lower index), read back in the order of the all-pairs
    // loop, which MuJoCo's contact order follows.
    let n = shapes.len();
    let words = n.div_ceil(64);
    let mut bits = vec![0u64; n * words];
    let mut set = |i: usize, j: usize| {
        let (lo, hi) = (i.min(j), i.max(j));
        bits[lo * words + hi / 64] |= 1 << (hi % 64);
    };
    for (a, &(i, ci, ri)) in boxes.iter().enumerate() {
        let hi = ci[ax] + ri[ax];
        for &(j, cj, rj) in &boxes[a + 1..] {
            if cj[ax] - rj[ax] > hi {
                break;
            }
            if (ci[o1] - cj[o1]).abs() <= ri[o1] + rj[o1]
                && (ci[o2] - cj[o2]).abs() <= ri[o2] + rj[o2]
            {
                set(i, j);
            }
        }
    }
    for &u in &unbounded {
        for j in (0..n).filter(|&j| j != u) {
            set(u, j);
        }
    }
    let mut pairs = Vec::new();
    for i in 0..n {
        for w in 0..words {
            let mut b = bits[i * words + w] & filter.bits[i * filter.words + w];
            while b != 0 {
                pairs.push((i, w * 64 + b.trailing_zeros() as usize));
                b &= b - 1;
            }
        }
    }
    pairs
}

/// A shape against heightfield `hf`: its sample points (see `shape_contacts`).
#[allow(clippy::too_many_arguments)]
fn heightfield_points(
    model: &Model,
    data: &Data,
    hf: &Shape,
    other: &Shape,
    p: &narrowphase::Prim,
    margin: f64,
    gap: f64,
    out: &mut Vec<Contact>,
) {
    use narrowphase::{Kind, col};
    let Collider::Geom(g) = hf.what else { return };
    let GeomShape::Heightfield {
        nx,
        ny,
        cell,
        heights,
    } = &model.geoms.shape[g]
    else {
        return;
    };
    let (origin, _) = geom_pose(model, data, g);
    let s = p.size;
    let (r, points): (f64, Vec<Vec3>) = match p.kind {
        Kind::Sphere => (s[0], vec![p.pos]),
        Kind::Capsule => {
            let a = scale(col(&p.mat, 2), s[1]);
            (s[0], vec![add(p.pos, a), sub(p.pos, a)])
        }
        Kind::Box | Kind::Cylinder => {
            let mut pts = Vec::new();
            for k in 0..8 {
                let sg = |bit: usize| if k >> bit & 1 == 1 { 1.0 } else { -1.0 };
                let local = if p.kind == Kind::Box {
                    [sg(0) * s[0], sg(1) * s[1], sg(2) * s[2]]
                } else {
                    let a = k as f64 * std::f64::consts::FRAC_PI_4;
                    [s[0] * a.cos(), s[0] * a.sin(), s[1]]
                };
                for z in if p.kind == Kind::Box {
                    [1.0].as_slice()
                } else {
                    [1.0, -1.0].as_slice()
                } {
                    let l = [local[0], local[1], local[2] * z];
                    let m = &p.mat;
                    pts.push(add(
                        p.pos,
                        [
                            m[0] * l[0] + m[1] * l[1] + m[2] * l[2],
                            m[3] * l[0] + m[4] * l[1] + m[5] * l[2],
                            m[6] * l[0] + m[7] * l[1] + m[8] * l[2],
                        ],
                    ));
                }
            }
            (0.0, pts)
        }
        // The lowest point.
        Kind::Ellipsoid => (
            0.0,
            vec![crate::collision::ccd::support_point(p, [0.0, 0.0, -1.0])],
        ),
        Kind::Mesh => {
            let Some(mesh) = p.mesh else { return };
            let m = &p.mat;
            let pts = mesh
                .hull
                .iter()
                .map(|&i| {
                    let l = mesh.vert[i].map(|x| x as f64);
                    add(
                        p.pos,
                        [
                            m[0] * l[0] + m[1] * l[1] + m[2] * l[2],
                            m[3] * l[0] + m[4] * l[1] + m[5] * l[2],
                            m[6] * l[0] + m[7] * l[1] + m[8] * l[2],
                        ],
                    )
                })
                .collect();
            (0.0, pts)
        }
        Kind::Plane | Kind::HField => return,
    };
    for c in points {
        if let Some((pos, normal, depth)) =
            sphere_heightfield(c, r + margin + gap, origin, *nx, *ny, *cell, heights)
        {
            let reach = margin + gap;
            let dist = reach - depth;
            if dist >= reach {
                continue;
            }
            out.push(Contact {
                pair: [hf.what, other.what],
                body: [hf.body, other.body],
                pos: add(pos, scale(normal, 0.5 * dist)),
                normal,
                depth: margin - dist,
                margin,
                tangent: [0.0; 3],
                explicit: None,
            });
        }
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

    /// The box test only skips pairs that cannot touch: for random boxes, capsules, spheres
    /// and ellipsoids, whenever narrowphase finds them within the margin, it lets them by.
    #[test]
    fn obb_filter_never_hides_a_contact() {
        use narrowphase::{Kind, Prim, quat_to_mat};
        let mut seed = 12345u64;
        let mut rnd = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed >> 11) as f64 / (1u64 << 53) as f64
        };
        let (mut touching, mut skipped) = (0, 0);
        let mut pre = Vec::new();
        for k in 0..20000 {
            let shape = |pos: Vec3, rnd: &mut dyn FnMut() -> f64| {
                let kind = [Kind::Box, Kind::Capsule, Kind::Sphere, Kind::Ellipsoid][k % 4];
                let q = [rnd() - 0.5, rnd() - 0.5, rnd() - 0.5, rnd() - 0.5];
                let l = q.iter().map(|x| x * x).sum::<f64>().sqrt();
                let q = q.map(|x| x / l);
                let size = [0.05 + rnd(), 0.05 + rnd(), 0.05 + rnd()];
                Prim {
                    kind,
                    pos,
                    mat: quat_to_mat(q),
                    size,
                    mesh: None,
                    hfield: None,
                }
            };
            let a = shape([0.0; 3], &mut rnd);
            let d = 2.5 * rnd();
            let dir = [rnd() - 0.5, rnd() - 0.5, rnd() - 0.5];
            let dir = scale(dir, 1.0 / dot(dir, dir).sqrt());
            let b = shape([d * dir[0], d * dir[1], d * dir[2]], &mut rnd);
            let margin = if k % 3 == 0 { 0.2 * rnd() } else { 0.0 };
            pre.clear();
            narrowphase::collide(&a, &b, margin, &mut pre);
            let contact = pre.iter().any(|c| c.dist < margin);
            if contact {
                touching += 1;
                assert!(!obb_apart(&a, &b, margin), "case {k}: hidden contact");
            } else if obb_apart(&a, &b, margin) {
                skipped += 1;
            }
        }
        // Both sides are exercised: real contacts, and pairs the test does skip.
        assert!(touching > 1000 && skipped > 1000, "{touching} {skipped}");
    }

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

    #[test]
    fn penalty_balls_rest_on_a_tilted_plane() {
        use crate::physics::model::{GeomShape, UsedBy};
        // A 15° slope (normal tilted about y), very grippy: the ball settles on it and stays.
        let mut model = Model::new(5e-4);
        let a = 15f64.to_radians();
        let q = [(a / 2.0).cos(), 0.0, (a / 2.0).sin(), 0.0];
        let shape = GeomShape::Plane { half: [1.0; 2] };
        model.add_geom(WORLD, [0.0; 3], q, shape, UsedBy::Both);
        let ball = model.add_body(
            "ball",
            WORLD,
            crate::BodyDesc {
                mass: 1.0,
                inertia: [4e-3; 3],
                ..Default::default()
            },
        );
        model.add_joint(ball, crate::JointKind::Free, [0.0, 0.0, 1.0]);
        model.add_sphere(ball, [0.0; 3], 0.1);
        model.qpos0[2] = 0.3;
        model.dof_damping[3..6].fill(0.05); // rolling resistance, so it stops
        let mut data = crate::Data::new(&model);
        for _ in 0..8000 {
            crate::step(&model, &mut data);
        }
        let n = quat_rotate(q, [0.0, 0.0, 1.0]);
        let height = dot([data.qpos[0], data.qpos[1], data.qpos[2]], n);
        assert!(
            height > 0.09 && height < 0.1,
            "centre {height} m off the slope"
        );
        assert!(
            data.contacts
                .iter()
                .all(|c| c.contact.pair[0] == Collider::Geom(0))
        );
        assert!(!data.contacts.is_empty());
    }
}
