//! Load a robot from a URDF file (the format used by ROS, Isaac, PyBullet, Gazebo...).
//!
//! ```no_run
//! use gaitkeeper::io::urdf::{Actuation, UrdfOptions, load_urdf_file};
//! let robot = load_urdf_file("assets/cartpole.urdf", &UrdfOptions {
//!     actuation: Actuation::Motor { gain: 1.0 },
//!     ..Default::default()
//! }).unwrap();
//! for w in &robot.warnings { eprintln!("urdf: {w}"); }
//! let model = robot.model;
//! ```
//!
//! What maps to what:
//! - `<link>` → a body (named after the link). `<inertial>` → mass, centre of mass, and
//!   inertia (a full tensor is diagonalized into principal moments + axes).
//! - `<joint>`: `revolute`/`continuous` → `Hinge`, `prismatic` → `Slide`, `fixed` → the child
//!   body is welded to its parent. `<origin>` places the child, `<axis>` is the joint axis,
//!   `<limit lower upper effort>` → joint range and actuator force limit,
//!   `<dynamics damping>` → joint damping.
//! - `<collision>`: `<sphere>` → a contact sphere; with `collision_shapes`, `<box>`,
//!   `<cylinder>` and `<mesh>` (STL or OBJ, as its convex hull) → exact shapes for the
//!   constraint solver, with stand-in spheres for the penalty solver.
//! - The root link is welded to the world, or gets a `Free` joint with `floating_base`.
//!
//! Visual meshes are ignored; the viewer draws bodies, joints and spheres.

use crate::math::{Vec3, quat_from_rpy, quat_mul, quat_rotate};
use crate::physics::model::{GeomShape, GroundContact, VisualShape};
use crate::{BodyDesc, JointKind, Model, WORLD};
use std::collections::HashMap;

/// What to put on each movable joint.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Actuation {
    /// Passive joints only (add actuators yourself with `model.add_*`).
    None,
    /// A position servo per joint: `ctrl` = target position.
    Position { kp: f64, kd: f64 },
    /// A torque/force motor per joint: force = `gain · ctrl`.
    Motor { gain: f64 },
}

#[derive(Debug, Clone)]
pub struct UrdfOptions {
    pub timestep: f64,
    /// Give the root link a `Free` joint (legged robots, anything not bolted down).
    pub floating_base: bool,
    /// Where the root link starts (for a floating base: initial `qpos[0..3]`; otherwise its
    /// fixed position).
    pub base_pos: Vec3,
    pub actuation: Actuation,
    /// Force/torque limit for joints whose `<limit effort>` is missing or zero.
    pub default_effort: f64,
    /// Add a ground plane.
    pub ground: Option<GroundContact>,
    /// Turn `<box>` and `<cylinder>` collisions into contact spheres too (corners / a row
    /// along the axis). `false`: only `<sphere>` collisions touch things (faster).
    pub collision_shapes: bool,
    /// Extra folders to look for `package://name/...` meshes: either the package folder
    /// itself or a folder containing it. The URDF's own folder and its parents are searched
    /// anyway.
    pub package_paths: Vec<std::path::PathBuf>,
    /// Folder that relative mesh paths start from. Set by `load_urdf_file`.
    pub base_dir: Option<std::path::PathBuf>,
}

impl Default for UrdfOptions {
    fn default() -> Self {
        Self {
            timestep: 1e-3,
            floating_base: false,
            base_pos: [0.0; 3],
            actuation: Actuation::None,
            default_effort: 100.0,
            ground: None,
            collision_shapes: true,
            package_paths: Vec::new(),
            base_dir: None,
        }
    }
}

/// A loaded robot: the model, plus anything in the file that was not used.
#[derive(Debug, Clone)]
pub struct Urdf {
    pub model: Model,
    pub warnings: Vec<String>,
}

#[derive(Debug)]
pub struct UrdfError(pub String);

impl std::fmt::Display for UrdfError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "URDF error: {}", self.0)
    }
}

impl std::error::Error for UrdfError {}

fn err<T>(msg: impl Into<String>) -> Result<T, UrdfError> {
    Err(UrdfError(msg.into()))
}

pub fn load_urdf_file(
    path: impl AsRef<std::path::Path>,
    opts: &UrdfOptions,
) -> Result<Urdf, UrdfError> {
    let path = path.as_ref();
    let text = std::fs::read_to_string(path)
        .map_err(|e| UrdfError(format!("cannot read {}: {e}", path.display())))?;
    let mut opts = opts.clone();
    if opts.base_dir.is_none() {
        opts.base_dir = path.parent().map(|p| p.to_path_buf());
    }
    load_urdf(&text, &opts)
}

/// A parsed `<origin xyz rpy>`: position and orientation.
#[derive(Clone, Copy)]
struct Origin {
    pos: Vec3,
    quat: [f64; 4],
}

struct Link<'a> {
    node: roxmltree::Node<'a, 'a>,
}

/// What `add_link` needs besides the link itself.
struct Env<'o> {
    opts: &'o UrdfOptions,
    /// Robot-level `<material name><color rgba/></material>` definitions.
    materials: HashMap<String, [f32; 4]>,
}

struct Joint {
    name: String,
    kind: String,
    parent: String,
    child: String,
    origin: Origin,
    axis: Vec3,
    limit: Option<(f64, f64, f64)>, // lower, upper, effort
    damping: f64,
}

pub fn load_urdf(xml: &str, opts: &UrdfOptions) -> Result<Urdf, UrdfError> {
    let doc = roxmltree::Document::parse(xml).map_err(|e| UrdfError(e.to_string()))?;
    let robot = doc.root_element();
    if robot.tag_name().name() != "robot" {
        return err("the top element must be <robot>");
    }
    let mut warnings = Vec::new();

    // ---- Named materials (colours), links and joints ----
    let mut env = Env {
        opts,
        materials: HashMap::new(),
    };
    for m in robot.children().filter(|n| n.has_tag_name("material")) {
        if let (Some(name), Some(rgba)) = (m.attribute("name"), material_color(m)) {
            env.materials.insert(name.to_string(), rgba);
        }
    }
    let mut links: HashMap<String, Link> = HashMap::new();
    let mut link_order = Vec::new();
    let mut joints = Vec::new();
    for node in robot.children().filter(|n| n.is_element()) {
        match node.tag_name().name() {
            "link" => {
                let name = attr(node, "name")?;
                link_order.push(name.to_string());
                if links.insert(name.to_string(), Link { node }).is_some() {
                    return err(format!("link '{name}' is defined twice"));
                }
            }
            "joint" => joints.push(parse_joint(node)?),
            _ => {}
        }
    }

    // ---- Find the root: the one link that is nobody's child ----
    let mut children: HashMap<&str, Vec<usize>> = HashMap::new();
    for (k, j) in joints.iter().enumerate() {
        for end in [&j.parent, &j.child] {
            if !links.contains_key(end) {
                return err(format!("joint '{}' refers to unknown link '{end}'", j.name));
            }
        }
        children.entry(j.parent.as_str()).or_default().push(k);
    }
    let is_child: std::collections::HashSet<&str> =
        joints.iter().map(|j| j.child.as_str()).collect();
    if is_child.len() != joints.len() {
        return err("a link is the child of more than one joint (loops are not supported)");
    }
    let roots: Vec<&String> = link_order
        .iter()
        .filter(|l| !is_child.contains(l.as_str()))
        .collect();
    let root = match roots.as_slice() {
        [r] => (*r).clone(),
        [] => return err("no root link (the joints form a loop)"),
        many => return err(format!("several root links: {many:?}")),
    };

    // ---- Build the model, parents before children (depth-first) ----
    let mut model = Model::new(opts.timestep);
    model.ground = opts.ground;
    let base = add_link(
        &mut model,
        &links[&root],
        &root,
        WORLD,
        Origin {
            pos: opts.base_pos,
            quat: [1.0, 0.0, 0.0, 0.0],
        },
        &env,
        &mut warnings,
    )?;
    if opts.floating_base {
        model.add_joint(base, JointKind::Free, [0.0, 0.0, 1.0]);
        model.set_joint_name(0, &root);
        model.qpos0[0..3].copy_from_slice(&opts.base_pos);
        // A free body's frame is set by qpos, not by its `pos` (that would be added twice).
        model.bodies.pos[base] = [0.0; 3];
    }

    let mut stack: Vec<(usize, usize)> = children
        .get(root.as_str())
        .map(|c| c.iter().rev().map(|&k| (k, base)).collect())
        .unwrap_or_default();
    while let Some((k, parent_body)) = stack.pop() {
        let j = &joints[k];
        let body = add_link(
            &mut model,
            &links[&j.child],
            &j.child,
            parent_body,
            j.origin,
            &env,
            &mut warnings,
        )?;
        let kind = match j.kind.as_str() {
            "revolute" | "continuous" => Some(JointKind::Hinge),
            "prismatic" => Some(JointKind::Slide),
            "fixed" => None,
            other => {
                return err(format!(
                    "joint '{}': type '{other}' is not supported",
                    j.name
                ));
            }
        };
        if let Some(kind) = kind {
            if j.axis.iter().all(|&x| x == 0.0) {
                return err(format!("joint '{}' has a zero axis", j.name));
            }
            let jnt = model.add_joint(body, kind, j.axis);
            model.set_joint_name(jnt, &j.name);
            model.set_joint_damping(jnt, j.damping);
            let mut effort = opts.default_effort;
            if let Some((lo, hi, eff)) = j.limit {
                if j.kind != "continuous" && lo < hi {
                    model.set_joint_range(jnt, lo, hi);
                    // Start inside the range (servos then hold this pose).
                    let q = &mut model.qpos0[model.joints.qpos_adr[jnt]];
                    *q = q.clamp(lo, hi);
                }
                if eff > 0.0 {
                    effort = eff;
                }
            }
            match opts.actuation {
                Actuation::None => {}
                Actuation::Position { kp, kd } => {
                    model.add_position_actuator(jnt, kp, kd, effort);
                }
                Actuation::Motor { gain } => {
                    model.add_motor(jnt, gain, effort);
                }
            }
        }
        if let Some(c) = children.get(j.child.as_str()) {
            stack.extend(c.iter().rev().map(|&k| (k, body)));
        }
    }

    // Every moving body needs some mass below it, or the dynamics are undefined.
    for jnt in 0..model.njoints() {
        let body = model.joints.body[jnt];
        if subtree_mass(&model, body) <= 0.0 {
            return err(format!(
                "joint '{}' moves only massless links: give them an <inertial>",
                model.joints.name[jnt]
            ));
        }
    }
    Ok(Urdf { model, warnings })
}

pub(crate) fn subtree_mass(model: &Model, body: usize) -> f64 {
    (body..model.nbody())
        .filter(|&b| {
            let mut a = Some(b);
            while let Some(x) = a {
                if x == body {
                    return true;
                }
                a = model.bodies.parent[x];
            }
            false
        })
        .map(|b| model.bodies.mass[b] + model.bodies.inertia[b].iter().sum::<f64>())
        .sum()
}

/// Add one link as a body under `parent`, placed at `origin`; also its collision spheres.
fn add_link(
    model: &mut Model,
    link: &Link,
    name: &str,
    parent: usize,
    origin: Origin,
    env: &Env,
    warnings: &mut Vec<String>,
) -> Result<usize, UrdfError> {
    let mut desc = BodyDesc {
        pos: origin.pos,
        quat: origin.quat,
        ..Default::default()
    };
    if let Some(inertial) = child(link.node, "inertial") {
        let o = parse_origin(child(inertial, "origin"))?;
        desc.ipos = o.pos;
        desc.mass = child(inertial, "mass")
            .map(|m| num_attr(m, "value"))
            .transpose()?
            .unwrap_or(0.0);
        if let Some(i) = child(inertial, "inertia") {
            let g = |k| num_attr(i, k);
            let (xx, xy, xz, yy, yz, zz) = (
                g("ixx")?,
                g("ixy")?,
                g("ixz")?,
                g("iyy")?,
                g("iyz")?,
                g("izz")?,
            );
            // Inertia in the <inertial> frame → principal moments and axes.
            // MuJoCo's principal axes: moments in decreasing order.
            let full = [xx, xy, xz, xy, yy, yz, xz, yz, zz];
            let (moments, q) = crate::collision::mesh::eig3(&full, 0.0);
            if moments.iter().any(|&m| m < -1e-12) {
                return err(format!("link '{name}': inertia is not positive"));
            }
            desc.inertia = moments.map(|m| m.max(0.0));
            desc.iquat = quat_mul(o.quat, q);
        }
        if desc.mass < 0.0 {
            return err(format!("link '{name}': negative mass"));
        }
    }
    let body = model.add_body(name, parent, desc);

    for col in link.node.children().filter(|n| n.has_tag_name("collision")) {
        let o = parse_origin(child(col, "origin"))?;
        let shape = child(col, "geometry").and_then(|g| g.children().find(|n| n.is_element()));
        let shapes = env.opts.collision_shapes;
        match shape {
            Some(s) if s.has_tag_name("sphere") => {
                model.add_sphere(body, o.pos, num_attr(s, "radius")?);
            }
            // Exact for the constraint solver, stand-in spheres for the penalty solver.
            Some(s) if shapes && s.has_tag_name("box") => {
                let half = vec3(attr(s, "size")?)?.map(|x| 0.5 * x);
                let r = (0.2 * half.iter().copied().fold(f64::MAX, f64::min)).min(0.01);
                model.add_shape(body, o.pos, o.quat, GeomShape::Box { half }, r);
            }
            Some(s) if shapes && s.has_tag_name("cylinder") => {
                let (r, len) = (num_attr(s, "radius")?, num_attr(s, "length")?);
                let shape = GeomShape::Cylinder {
                    radius: r,
                    half_length: 0.5 * len,
                };
                model.add_shape(body, o.pos, o.quat, shape, r);
            }
            Some(s) if shapes && s.has_tag_name("mesh") => {
                let file = attr(s, "filename")?;
                let scale = match s.attribute("scale") {
                    Some(v) => vec3(v)?,
                    None => [1.0; 3],
                };
                let Some(path) = resolve_mesh(file, env.opts) else {
                    warnings.push(format!(
                        "link '{name}': collision mesh '{file}' not found (see UrdfOptions::package_paths)"
                    ));
                    continue;
                };
                let opts = crate::collision::mesh::MeshOptions {
                    scale,
                    ..Default::default()
                };
                let mesh = crate::collision::mesh::load_file(&path).and_then(|(v, f)| {
                    crate::collision::mesh::ConvexMesh::compile(file, &v, &f, &opts)
                });
                match mesh {
                    Ok(m) => {
                        // Placed in the mesh's own frame (centre of mass, principal axes).
                        let (pos, quat) = crate::collision::mesh::frame_accum(o.pos, o.quat, m.pos, m.quat);
                        let half = [0, 1, 2].map(|k| 0.5 * (m.aamm[3 + k] - m.aamm[k]));
                        let r = (0.2 * half.iter().copied().fold(f64::MAX, f64::min)).min(0.01);
                        let shape = GeomShape::Mesh(std::sync::Arc::new(m));
                        model.add_shape(body, pos, quat, shape, r);
                    }
                    Err(e) => warnings.push(format!("link '{name}': {e}")),
                }
            }
            Some(s) if shapes => warnings.push(format!(
                "link '{name}': <{}> collision skipped (spheres, boxes, cylinders and meshes collide)",
                s.tag_name().name()
            )),
            _ => {}
        }
    }

    for vis in link.node.children().filter(|n| n.has_tag_name("visual")) {
        let o = parse_origin(child(vis, "origin"))?;
        let Some(s) = child(vis, "geometry").and_then(|g| g.children().find(|n| n.is_element()))
        else {
            continue;
        };
        // Colour: an inline <material><color>, or a named robot-level material.
        let rgba = vis
            .children()
            .filter(|n| n.has_tag_name("material"))
            .find_map(|m| {
                material_color(m).or_else(|| env.materials.get(m.attribute("name")?).copied())
            })
            .unwrap_or([0.7, 0.7, 0.72, 1.0]);
        let shape = match s.tag_name().name() {
            "box" => VisualShape::Box {
                half: vec3(attr(s, "size")?)?.map(|x| 0.5 * x),
            },
            "sphere" => VisualShape::Sphere {
                radius: num_attr(s, "radius")?,
            },
            "cylinder" => VisualShape::Cylinder {
                radius: num_attr(s, "radius")?,
                length: num_attr(s, "length")?,
            },
            "mesh" => {
                let file = attr(s, "filename")?;
                let scale = match s.attribute("scale") {
                    Some(v) => vec3(v)?,
                    None => [1.0; 3],
                };
                match resolve_mesh(file, env.opts) {
                    Some(path) => VisualShape::Mesh {
                        path: path.to_string_lossy().into_owned(),
                        scale,
                    },
                    None => {
                        warnings.push(format!("link '{name}': mesh '{file}' not found (see UrdfOptions::package_paths)"));
                        continue;
                    }
                }
            }
            other => {
                warnings.push(format!("link '{name}': <{other}> visual skipped"));
                continue;
            }
        };
        model.add_visual(body, o.pos, o.quat, shape, rgba);
    }
    Ok(body)
}

/// `<material><color rgba="r g b a"/></material>` → colour.
fn material_color(m: roxmltree::Node) -> Option<[f32; 4]> {
    let c: Vec<f32> = child(m, "color")?
        .attribute("rgba")?
        .split_whitespace()
        .filter_map(|x| x.parse().ok())
        .collect();
    (c.len() == 4).then(|| [c[0], c[1], c[2], c[3]])
}

/// Find a mesh file: `package://pkg/rest`, `file:///abs/path`, or a path relative to the URDF.
fn resolve_mesh(file: &str, opts: &UrdfOptions) -> Option<std::path::PathBuf> {
    use std::path::{Path, PathBuf};
    let base = opts.base_dir.clone().unwrap_or_else(|| PathBuf::from("."));
    if let Some(abs) = file.strip_prefix("file://") {
        return Path::new(abs).exists().then(|| PathBuf::from(abs));
    }
    let Some(rest) = file.strip_prefix("package://") else {
        let p = base.join(file);
        return p.exists().then_some(p);
    };
    let (pkg, rel) = rest.split_once('/')?;
    // Candidates: each search folder may *be* the package or *contain* it; search the
    // URDF's folder and all its parents too (URDFs usually live in <pkg>/urdf/).
    let mut dirs: Vec<PathBuf> = opts.package_paths.clone();
    dirs.extend(base.ancestors().map(Path::to_path_buf));
    for d in dirs {
        let named_pkg = d.file_name().is_some_and(|n| n == pkg);
        let candidates = [
            d.join(pkg).join(rel),
            if named_pkg {
                d.join(rel)
            } else {
                PathBuf::new()
            },
        ];
        if let Some(found) = candidates
            .into_iter()
            .find(|c| !c.as_os_str().is_empty() && c.exists())
        {
            return Some(found);
        }
    }
    None
}

fn parse_joint(node: roxmltree::Node) -> Result<Joint, UrdfError> {
    let name = attr(node, "name")?.to_string();
    let link = |tag: &str| -> Result<String, UrdfError> {
        let n =
            child(node, tag).ok_or_else(|| UrdfError(format!("joint '{name}' has no <{tag}>")))?;
        Ok(attr(n, "link")?.to_string())
    };
    let axis = match child(node, "axis") {
        Some(a) => vec3(attr(a, "xyz")?)?,
        None => [1.0, 0.0, 0.0], // the URDF default
    };
    let limit = match child(node, "limit") {
        Some(l) => {
            let opt = |k| l.attribute(k).map(parse_num).transpose();
            Some((
                opt("lower")?.unwrap_or(0.0),
                opt("upper")?.unwrap_or(0.0),
                opt("effort")?.unwrap_or(0.0),
            ))
        }
        None => None,
    };
    let damping = match child(node, "dynamics").and_then(|d| d.attribute("damping")) {
        Some(d) => parse_num(d)?,
        None => 0.0,
    };
    Ok(Joint {
        kind: attr(node, "type")?.to_string(),
        parent: link("parent")?,
        child: link("child")?,
        origin: parse_origin(child(node, "origin"))?,
        axis,
        limit,
        damping,
        name,
    })
}

fn parse_origin(node: Option<roxmltree::Node>) -> Result<Origin, UrdfError> {
    let get = |k| match node.and_then(|n| n.attribute(k)) {
        Some(v) => vec3(v),
        None => Ok([0.0; 3]),
    };
    Ok(Origin {
        pos: get("xyz")?,
        quat: quat_from_rpy(get("rpy")?),
    })
}

fn child<'a>(node: roxmltree::Node<'a, 'a>, tag: &str) -> Option<roxmltree::Node<'a, 'a>> {
    node.children().find(|n| n.has_tag_name(tag))
}

fn attr<'a>(node: roxmltree::Node<'a, 'a>, key: &str) -> Result<&'a str, UrdfError> {
    node.attribute(key).ok_or_else(|| {
        UrdfError(format!(
            "<{}> on line {} needs a '{key}' attribute",
            node.tag_name().name(),
            node.document().text_pos_at(node.range().start).row
        ))
    })
}

fn num_attr(node: roxmltree::Node, key: &str) -> Result<f64, UrdfError> {
    parse_num(attr(node, key)?)
}

fn parse_num(s: &str) -> Result<f64, UrdfError> {
    s.trim()
        .parse()
        .map_err(|_| UrdfError(format!("'{s}' is not a number")))
}

fn vec3(s: &str) -> Result<Vec3, UrdfError> {
    let v: Vec<f64> = s
        .split_whitespace()
        .map(parse_num)
        .collect::<Result<_, _>>()?;
    match v.as_slice() {
        [x, y, z] => Ok([*x, *y, *z]),
        _ => err(format!("'{s}' should be three numbers")),
    }
}

/// Where sphere `s` is in the world, for a model + positions computed by `fwd_position`.
pub fn sphere_world_pos(model: &Model, data: &crate::Data, s: usize) -> Vec3 {
    let b = model.spheres.body[s];
    let p = quat_rotate(data.xquat[b], model.spheres.pos[s]);
    [
        data.xpos[b][0] + p[0],
        data.xpos[b][1] + p[1],
        data.xpos[b][2] + p[2],
    ]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::pendulum_chain;
    use crate::{Data, step};

    /// `pendulum_chain(2)` written as URDF.
    const DOUBLE_PENDULUM: &str = r#"
<robot name="double_pendulum">
  <link name="base"/>
  <link name="link0">
    <inertial><origin xyz="0 0 -0.5"/><mass value="1"/>
      <inertia ixx="0.084" ixy="0" ixz="0" iyy="0.084" iyz="0" izz="0.002"/></inertial>
  </link>
  <link name="link1">
    <inertial><origin xyz="0 0 -0.5"/><mass value="1"/>
      <inertia ixx="0.084" ixy="0" ixz="0" iyy="0.084" iyz="0" izz="0.002"/></inertial>
  </link>
  <joint name="shoulder" type="continuous">
    <parent link="base"/><child link="link0"/><origin xyz="0 0 2"/><axis xyz="0 1 0"/>
  </joint>
  <joint name="elbow" type="continuous">
    <parent link="link0"/><child link="link1"/><origin xyz="0 0 -1"/><axis xyz="0 1 0"/>
  </joint>
</robot>"#;

    fn run(model: &Model, q0: &[f64], steps: usize) -> Data {
        let mut d = Data::new(model);
        d.qpos.copy_from_slice(q0);
        for _ in 0..steps {
            step(model, &mut d);
        }
        d
    }

    #[test]
    fn urdf_pendulum_matches_the_built_in_one() {
        let urdf = load_urdf(DOUBLE_PENDULUM, &UrdfOptions::default()).unwrap();
        assert!(urdf.warnings.is_empty(), "{:?}", urdf.warnings);
        let m = &urdf.model;
        assert_eq!((m.nq(), m.nv()), (2, 2));
        assert_eq!(m.joint_id("elbow"), Some(1));
        let a = run(m, &[0.4, -0.7], 2000);
        let b = run(&pendulum_chain(2, 1e-3), &[0.4, -0.7], 2000);
        for k in 0..2 {
            assert!(
                (a.qpos[k] - b.qpos[k]).abs() < 1e-9,
                "{:?} vs {:?}",
                a.qpos,
                b.qpos
            );
        }
    }

    #[test]
    fn rotated_inertia_frame_gives_the_same_dynamics() {
        // Same rod, but the inertia is given in a frame rotated 90° about y (so the long axis
        // is x there): rpy must rotate it back. And a full tensor with off-diagonal terms.
        let rotated = DOUBLE_PENDULUM.replacen(
            r#"<origin xyz="0 0 -0.5"/><mass value="1"/>
      <inertia ixx="0.084" ixy="0" ixz="0" iyy="0.084" iyz="0" izz="0.002"/>"#,
            r#"<origin xyz="0 0 -0.5" rpy="0 1.5707963267948966 0"/><mass value="1"/>
      <inertia ixx="0.002" ixy="0" ixz="0" iyy="0.084" iyz="0" izz="0.084"/>"#,
            1,
        );
        // Rod tilted 45° about x (so its inertia about the swing axis y changes), written
        // once as a full tensor with an off-diagonal term, once as a diagonal one + rpy.
        let (a, b) = ((0.084 + 0.002) / 2.0, (0.084 - 0.002) / 2.0);
        let tilted = DOUBLE_PENDULUM.replacen(
            r#"<inertia ixx="0.084" ixy="0" ixz="0" iyy="0.084" iyz="0" izz="0.002"/>"#,
            &format!(r#"<inertia ixx="0.084" ixy="0" ixz="0" iyy="{a}" iyz="{b}" izz="{a}"/>"#),
            1,
        );
        let tilted_ref = DOUBLE_PENDULUM.replacen(
            r#"<origin xyz="0 0 -0.5"/><mass value="1"/>"#,
            r#"<origin xyz="0 0 -0.5" rpy="0.7853981633974483 0 0"/><mass value="1"/>"#,
            1,
        );
        let sim = |xml: &str| {
            run(
                &load_urdf(xml, &UrdfOptions::default()).unwrap().model,
                &[0.4, -0.7],
                2000,
            )
        };
        let base = sim(DOUBLE_PENDULUM);
        let r = sim(&rotated);
        assert!((r.qpos[0] - base.qpos[0]).abs() < 1e-9 && (r.qpos[1] - base.qpos[1]).abs() < 1e-9);
        let (t, t_ref) = (sim(&tilted), sim(&tilted_ref));
        assert!(
            (t.qpos[0] - t_ref.qpos[0]).abs() < 1e-9,
            "{:?} vs {:?}",
            t.qpos,
            t_ref.qpos
        );
        assert!(
            (t.qpos[0] - base.qpos[0]).abs() > 1e-3,
            "tilt should change the motion"
        );
    }

    #[test]
    fn floating_base_limits_actuators_and_spheres() {
        let xml = r#"
<robot name="hopper">
  <link name="torso">
    <inertial><mass value="2"/><inertia ixx="0.01" ixy="0" ixz="0" iyy="0.01" iyz="0" izz="0.01"/></inertial>
  </link>
  <link name="sensor_mount"/>
  <link name="leg">
    <inertial><origin xyz="0 0 -0.1"/><mass value="0.5"/>
      <inertia ixx="0.001" ixy="0" ixz="0" iyy="0.001" iyz="0" izz="0.0001"/></inertial>
    <collision><origin xyz="0 0 -0.2"/><geometry><sphere radius="0.03"/></geometry></collision>
    <collision><geometry><mesh filename="leg.stl"/></geometry></collision>
  </link>
  <joint name="mount" type="fixed"><parent link="torso"/><child link="sensor_mount"/></joint>
  <joint name="hip" type="revolute">
    <parent link="torso"/><child link="leg"/><origin xyz="0 0 -0.05"/><axis xyz="0 1 0"/>
    <limit lower="0.2" upper="1.0" effort="7" velocity="10"/><dynamics damping="0.05"/>
  </joint>
</robot>"#;
        let opts = UrdfOptions {
            floating_base: true,
            base_pos: [0.0, 0.0, 0.5],
            actuation: Actuation::Position { kp: 50.0, kd: 1.0 },
            ground: Some(GroundContact::default()),
            ..Default::default()
        };
        let urdf = load_urdf(xml, &opts).unwrap();
        let m = &urdf.model;
        assert_eq!(
            urdf.warnings.len(),
            1,
            "mesh collision should warn: {:?}",
            urdf.warnings
        );
        assert_eq!((m.nq(), m.nv(), m.nu()), (8, 7, 1));
        assert_eq!(m.nbody(), 4); // world, torso, sensor_mount (welded), leg
        let hip = m.joint_id("hip").unwrap();
        assert_eq!(m.joints.range[hip], Some([0.2, 1.0]));
        assert_eq!(m.actuators.forcerange[0], Some([-7.0, 7.0]));
        assert_eq!(m.dof_damping[6], 0.05);
        assert_eq!(m.qpos0[7], 0.2, "start pose clamped into the joint range");
        assert_eq!(m.qpos0[2], 0.5);
        assert_eq!(m.spheres.radius, vec![0.03]);
        // It falls onto its foot and comes to rest without blowing up.
        let d = run(m, &m.qpos0.clone(), 3000);
        assert!(d.qpos.iter().all(|x| x.is_finite()));
        let mut d = d;
        crate::forward(m, &mut d);
        let foot = sphere_world_pos(m, &d, 0);
        assert!(
            foot[2] < 0.03 + 0.01,
            "foot should touch the ground: z = {}",
            foot[2]
        );
    }

    #[test]
    fn mesh_collision_is_its_convex_hull_in_its_own_frame() {
        let dir = std::env::temp_dir().join(format!("gk_urdf_mesh_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        // A tetrahedron in millimetres, scaled to metres below.
        let p = [
            [0.0, 0.0, 0.0],
            [100.0, 0.0, 0.0],
            [0.0, 100.0, 0.0],
            [0.0, 0.0, 100.0],
        ];
        let mut stl = String::from("solid t\n");
        for f in [[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]] {
            stl += " facet normal 0 0 0\n  outer loop\n";
            for i in f {
                stl += &format!("   vertex {} {} {}\n", p[i][0], p[i][1], p[i][2]);
            }
            stl += "  endloop\n endfacet\n";
        }
        std::fs::write(dir.join("tet.stl"), stl + "endsolid t\n").unwrap();
        let xml = r#"
<robot name="r">
  <link name="body">
    <inertial><mass value="1"/><inertia ixx="0.01" ixy="0" ixz="0" iyy="0.01" iyz="0" izz="0.01"/></inertial>
    <collision><origin xyz="0 0 0.5"/>
      <geometry><mesh filename="tet.stl" scale="0.001 0.001 0.001"/></geometry></collision>
  </link>
</robot>"#;
        let path = dir.join("robot.urdf");
        std::fs::write(&path, xml).unwrap();
        let urdf = load_urdf_file(&path, &UrdfOptions::default()).unwrap();
        std::fs::remove_dir_all(&dir).ok();
        assert!(urdf.warnings.is_empty(), "{:?}", urdf.warnings);
        let m = &urdf.model;
        let g = (0..m.geoms.body.len())
            .find(|&g| matches!(m.geoms.shape[g], GeomShape::Mesh(_)))
            .expect("a mesh geom");
        let GeomShape::Mesh(mesh) = &m.geoms.shape[g] else {
            unreachable!()
        };
        assert!((mesh.volume - 0.1f64.powi(3) / 6.0).abs() < 1e-9);
        // Its frame sits at the tetrahedron's centre of mass.
        let c = m.geoms.pos[g];
        for (k, want) in [0.025, 0.025, 0.525].into_iter().enumerate() {
            assert!((c[k] - want).abs() < 1e-7, "{c:?}");
        }
    }

    #[test]
    fn visuals_materials_meshes_and_collision_shapes() {
        // A package folder on disk: <tmp>/my_robot/{urdf/robot.urdf, meshes/body.stl}.
        let root = std::env::temp_dir().join(format!("gk_urdf_test_{}", std::process::id()));
        let pkg = root.join("my_robot");
        std::fs::create_dir_all(pkg.join("urdf")).unwrap();
        std::fs::create_dir_all(pkg.join("meshes")).unwrap();
        std::fs::write(pkg.join("meshes/body.stl"), "solid x\nendsolid x\n").unwrap();
        let xml = r#"
<robot name="r">
  <material name="orange"><color rgba="1 0.5 0 1"/></material>
  <link name="body">
    <inertial><mass value="1"/><inertia ixx="0.01" ixy="0" ixz="0" iyy="0.01" iyz="0" izz="0.01"/></inertial>
    <visual><geometry><mesh filename="package://my_robot/meshes/body.stl" scale="0.001 0.001 0.001"/></geometry>
      <material name="orange"/></visual>
    <visual><origin xyz="0 0 0.1"/><geometry><cylinder radius="0.02" length="0.1"/></geometry>
      <material name="inline"><color rgba="0 0 1 1"/></material></visual>
    <visual><geometry><mesh filename="package://my_robot/meshes/missing.stl"/></geometry></visual>
    <collision><geometry><box size="0.2 0.1 0.1"/></geometry></collision>
    <collision><origin xyz="0 0 -0.2"/><geometry><cylinder radius="0.02" length="0.2"/></geometry></collision>
  </link>
</robot>"#;
        let path = pkg.join("urdf/robot.urdf");
        std::fs::write(&path, xml).unwrap();
        let urdf = load_urdf_file(
            &path,
            &UrdfOptions {
                floating_base: true,
                ..Default::default()
            },
        )
        .unwrap();
        let m = &urdf.model;
        assert_eq!(m.visuals.body.len(), 2);
        assert!(
            matches!(&m.visuals.shape[0], VisualShape::Mesh { path, scale } if path.ends_with("body.stl") && scale[0] == 0.001)
        );
        assert_eq!(m.visuals.rgba[0], [1.0, 0.5, 0.0, 1.0]);
        assert_eq!(m.visuals.rgba[1], [0.0, 0.0, 1.0, 1.0]);
        assert!(
            urdf.warnings.iter().any(|w| w.contains("missing.stl")),
            "{:?}",
            urdf.warnings
        );
        // Box: 8 corner spheres whose outer extent is the box. Cylinder: a row along z.
        let n_box = 8;
        assert!(m.spheres.body.len() > n_box + 2);
        let max_x = (0..n_box)
            .map(|s| m.spheres.pos[s][0] + m.spheres.radius[s])
            .fold(f64::MIN, f64::max);
        assert!((max_x - 0.1).abs() < 1e-12);
        let lowest = (n_box..m.spheres.body.len())
            .map(|s| m.spheres.pos[s][2] - m.spheres.radius[s])
            .fold(f64::MAX, f64::min);
        assert!(
            (lowest + 0.3).abs() < 1e-12,
            "cylinder bottom at z = {lowest}"
        );
        // Spheres only, when asked.
        let only = load_urdf_file(
            &path,
            &UrdfOptions {
                floating_base: true,
                collision_shapes: false,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(only.model.spheres.body.len(), 0);
        std::fs::remove_dir_all(root).ok();
    }

    #[test]
    fn helpful_errors() {
        let e = load_urdf(
            "<robot><joint name='j' type='revolute'><parent link='a'/><child link='b'/></joint></robot>",
            &UrdfOptions::default(),
        );
        assert!(e.unwrap_err().0.contains("unknown link"));
        let e = load_urdf(
            r#"<robot><link name="a"/><link name="b"/>
            <joint name="j" type="revolute"><parent link="a"/><child link="b"/></joint></robot>"#,
            &UrdfOptions::default(),
        );
        assert!(e.unwrap_err().0.contains("massless"));
    }
}
