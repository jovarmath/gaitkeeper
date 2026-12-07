//! Load a model from MJCF, MuJoCo's own XML format, e.g. the robots in MuJoCo Menagerie.
//!
//! ```no_run
//! use gaitkeeper::io::mjcf::{MjcfOptions, load_mjcf_file};
//! let robot = load_mjcf_file("unitree_go2/scene.xml", &MjcfOptions::default()).unwrap();
//! for w in &robot.warnings { eprintln!("mjcf: {w}"); }
//! let mut data = gaitkeeper::Data::new(&robot.model);
//! if let Some(home) = robot.keyframe("home") { home.apply(&mut data); }
//! ```
//!
//! What is read, and how it maps:
//! - `<attach>` (a body of a `<model>` asset, with its defaults, compiler settings,
//!   tendons, equalities, actuators, sensors and contacts, under a name prefix).
//! - `<include>`, `<compiler angle meshdir eulerseq autolimits>`, `<option timestep gravity
//!   integrator cone impratio magnetic>`.
//! - `<default>` classes (nested, with `class` and `childclass`), for every element below.
//! - `<body pos quat|euler|axisangle|xyaxes|zaxis>` → a body; `<inertial>` (diagonal or full
//!   inertia) or, without one, mass and inertia computed from the body's geoms like MuJoCo.
//! - `<joint>` hinge/slide/ball/free and `<freejoint>`: `axis`, `range` (→ soft limits),
//!   `damping`, `armature`, `stiffness`, `springref`, `frictionloss`. A joint `pos` moves the body frame onto the joint, which is
//!   exact as long as all joints of a body share one `pos`.
//! - `<geom>` sphere/capsule/cylinder/box (`size` or `fromto`): if it collides
//!   (`contype`/`conaffinity`) → contact spheres (see `Model::add_box_points`); if it is in a
//!   visible group (0–2) → a visual, with meshes from `<asset><mesh>` and colours from
//!   `<material>` or `rgba`. A world `plane` → the ground; world boxes → terrain.
//! - `<site>` → `Model::sites`.
//! - `<tendon>`: `fixed` (joints) and `spatial` (sites, sphere/cylinder geoms with
//!   `sidesite`, pulleys) with stiffness, springlength, damping, frictionloss, range and
//!   their solref/solimp → `Model::tendons`.
//! - `<actuator>`: `motor`, `position`, `velocity`, `intvelocity`, `damper`, `cylinder`,
//!   `muscle` and `general` on a joint, tendon or site (`refsite`, six-number gear) →
//!   `Model::add_actuator` (gear, ranges,
//!   activation dynamics, `damping`/`armature` added to what they drive).
//! - `<equality>`: `connect` and `weld` (between bodies or sites), `joint` and `tendon` →
//!   `Model::equalities`.
//! - `<frame>` (nested, with `childclass`) around geoms, sites and bodies.
//! - `<sensor>`: every MuJoCo sensor in `sensor::SensorKind`, with `cutoff` and frame
//!   sensors' `reftype`/`refname` (a geom's frame becomes a site `geom:<name>`).
//! - `<option density viscosity wind>` and geom `fluidshape`/`fluidcoef` → `Model::fluid`
//!   (MuJoCo's fluid forces, see `fluid`).
//! - `<keyframe><key>` → `Mjcf::keyframes`.
//!
//! The physics is MuJoCo's: `tests/mujoco_match.rs` checks mass matrices, bias forces,
//! contacts, limits, joint friction, tendons, equality constraints, actuators, integrators, fluid forces
//! and sensors against MuJoCo
//! itself (with the default constraint solver; `MjcfOptions::constraint_solver = false`
//! uses this library's penalty contact instead, which ignores equality constraints and
//! tendon friction and limits). What would change the physics but is not supported
//! (meshes as collision shapes, tendon armature, ...) is listed in `Mjcf::warnings`.

use crate::math::{
    Quat, Vec3, add, cross, dot, quat_from_axis_angle, quat_from_matrix, quat_mul, quat_normalize,
    quat_rotate, scale, sub,
};
use crate::physics::model::{GeomShape, GroundContact, Surface, VisualShape};
use crate::{BodyDesc, Data, JointKind, Model, WORLD};
use roxmltree::Node;
use std::collections::{BTreeSet, HashMap};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use crate::collision::mesh::{ConvexMesh, MeshInertia, frame_accum};

#[derive(Debug, Clone)]
pub struct MjcfOptions {
    /// Use this timestep instead of the file's `<option timestep>` (MuJoCo's default is
    /// 0.002 s).
    pub timestep: Option<f64>,
    /// Resolve contacts and limits as MuJoCo does (`Solver::Constraint`, with the file's
    /// `<option cone impratio>`; CPU only). `false`: the penalty springs below.
    pub constraint_solver: bool,
    /// Penalty solver only: stiffness, damping and slip speed for contact (it usually wants
    /// a 0.0005–0.001 s timestep for small robots). The friction comes from the file's
    /// ground plane if it has one.
    pub contact: GroundContact,
    /// Turn box, capsule and cylinder collision geoms into contact spheres. `false`: only
    /// `sphere` geoms collide (fewer contacts, faster).
    pub collision_shapes: bool,
}

impl Default for MjcfOptions {
    fn default() -> Self {
        Self {
            timestep: None,
            constraint_solver: true,
            contact: GroundContact::default(),
            collision_shapes: true,
        }
    }
}

/// A named state from `<keyframe>`.
#[derive(Debug, Clone, PartialEq)]
pub struct Keyframe {
    pub name: String,
    pub qpos: Option<Vec<f64>>,
    pub qvel: Option<Vec<f64>>,
    pub ctrl: Option<Vec<f64>>,
    /// Mocap body positions (3 per mocap body) and orientations (4 each).
    pub mpos: Option<Vec<f64>>,
    pub mquat: Option<Vec<f64>>,
}

impl Keyframe {
    /// Put `data` in this state (what the keyframe doesn't give is left as it is).
    pub fn apply(&self, data: &mut Data) {
        for (src, dst) in [
            (&self.qpos, &mut data.qpos),
            (&self.qvel, &mut data.qvel),
            (&self.ctrl, &mut data.ctrl),
        ] {
            if let Some(v) = src {
                let n = v.len().min(dst.len());
                dst[..n].copy_from_slice(&v[..n]);
            }
        }
        if let Some(v) = &self.mpos {
            for (p, c) in data.mocap_pos.iter_mut().zip(v.as_chunks::<3>().0) {
                *p = *c;
            }
        }
        if let Some(v) = &self.mquat {
            for (q, c) in data.mocap_quat.iter_mut().zip(v.as_chunks::<4>().0) {
                *q = *c;
            }
        }
    }
}

/// A loaded model, its keyframes, and anything in the file that was not used.
#[derive(Debug, Clone)]
pub struct Mjcf {
    pub model: Model,
    pub keyframes: Vec<Keyframe>,
    pub warnings: Vec<String>,
}

impl Mjcf {
    /// The keyframe called `name` (Menagerie robots usually have a standing `"home"`).
    pub fn keyframe(&self, name: &str) -> Option<&Keyframe> {
        self.keyframes.iter().find(|k| k.name == name)
    }
}

#[derive(Debug)]
pub struct MjcfError(pub String);

impl std::fmt::Display for MjcfError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "MJCF error: {}", self.0)
    }
}

impl std::error::Error for MjcfError {}

type Result<T> = std::result::Result<T, MjcfError>;

fn err<T>(msg: impl Into<String>) -> Result<T> {
    Err(MjcfError(msg.into()))
}

/// Load an MJCF file. Includes and meshes are found relative to its folder.
pub fn load_mjcf_file(path: impl AsRef<Path>, opts: &MjcfOptions) -> Result<Mjcf> {
    let path = path.as_ref();
    let text = std::fs::read_to_string(path)
        .map_err(|e| MjcfError(format!("cannot read {}: {e}", path.display())))?;
    load_mjcf(&text, path.parent(), opts)
}

/// Load MJCF from a string; `dir` is where includes and meshes are looked up.
pub fn load_mjcf(xml: &str, dir: Option<&Path>, opts: &MjcfOptions) -> Result<Mjcf> {
    let xml = expand_includes(xml, dir, 0)?;
    let (xml, attached) = expand_attach(&xml, dir)?;
    let doc = roxmltree::Document::parse(&xml).map_err(|e| MjcfError(e.to_string()))?;
    let root = doc.root_element();
    if !root.has_tag_name("mujoco") {
        return err("the top element must be <mujoco>");
    }
    let sections = |tag: &'static str| root.children().filter(move |n| n.has_tag_name(tag));

    // ---- Compiler settings ----
    let mut b = Builder {
        compiler: Compiler::new(dir),
        scopes: attached,
        fitaabb: false,
        xf: ([0.0; 3], [1.0, 0.0, 0.0, 0.0]),
        shifts: vec![[0.0; 3]],
        classes: HashMap::new(),
        meshes: HashMap::new(),
        hfields: HashMap::new(),
        materials: HashMap::new(),
        named_geoms: HashMap::new(),
        colliders: HashMap::new(),
        pair_geoms: Default::default(),
        dampratio: Vec::new(),
        springdamper: Vec::new(),
        actuator_names: HashMap::new(),
        muscle_fallback: Default::default(),
        opts,
        warnings: BTreeSet::new(),
    };
    for c in sections("compiler") {
        b.compiler.read(c, dir)?;
        if let Some(a) = c.attribute("fitaabb") {
            b.fitaabb = a == "true";
        }
    }

    // ---- Options ----
    let mut timestep = 0.002;
    let mut gravity = [0.0, 0.0, -9.81];
    let mut copts = crate::physics::constraint::ConstraintOptions::default();
    let mut option_warnings = Vec::new();
    // MuJoCo's default (models built in code default to ImplicitFast).
    let mut integrator = crate::physics::model::Integrator::Euler;
    let mut euler_damping = true;
    let mut magnetic = [0.0, -0.5, 0.0];
    let mut fluid = crate::physics::fluid::Fluid::default();
    for o in sections("option") {
        if let Some(v) = o.attribute("density") {
            fluid.density = parse_num(v)?;
        }
        if let Some(v) = o.attribute("viscosity") {
            fluid.viscosity = parse_num(v)?;
        }
        if let Some(v) = o.attribute("wind") {
            fluid.wind = vec3(v)?;
        }
        match o.attribute("cone") {
            Some("elliptic") => copts.cone = crate::physics::constraint::Cone::Elliptic,
            Some("pyramidal") | None => {}
            Some(c) => return err(format!("option cone '{c}'")),
        }
        if let Some(m) = o.attribute("magnetic") {
            magnetic = vec3(m)?;
        }
        if let Some(r) = o.attribute("impratio") {
            copts.impratio = parse_num(r)?;
        }
        if let Some(t) = o.attribute("tolerance") {
            copts.tolerance = parse_num(t)?;
        }
        if let Some(n) = o.attribute("iterations") {
            copts.iterations = parse_num(n)? as usize;
        }
        if let Some(n) = o.attribute("noslip_iterations") {
            copts.noslip_iterations = parse_num(n)? as usize;
        }
        if let Some(t) = o.attribute("noslip_tolerance") {
            copts.noslip_tolerance = parse_num(t)?;
        }
        if let Some(n) = o.attribute("ls_iterations") {
            copts.ls_iterations = parse_num(n)? as usize;
        }
        if let Some(t) = o.attribute("ls_tolerance") {
            copts.ls_tolerance = parse_num(t)?;
        }
        match o.attribute("solver") {
            None | Some("Newton") => {}
            Some("CG") => copts.method = crate::physics::constraint::Method::CG,
            Some("PGS") => copts.method = crate::physics::constraint::Method::PGS,
            Some(s) => option_warnings.push(format!(
                "solver {s} is not supported: using Newton (same solution, other iterations)"
            )),
        }
        match o.attribute("integrator") {
            None | Some("Euler") => {}
            Some("RK4") => integrator = crate::physics::model::Integrator::RK4,
            Some("implicitfast") => integrator = crate::physics::model::Integrator::ImplicitFast,
            Some("implicit") => integrator = crate::physics::model::Integrator::Implicit,
            Some(i) => {
                option_warnings.push(format!("integrator {i} is not supported: using Euler"))
            }
        }
        if let Some(t) = o.attribute("timestep") {
            timestep = parse_num(t)?;
        }
        for f in o.children().filter(|n| n.has_tag_name("flag")) {
            for at in f.attributes() {
                let on = match at.value() {
                    "enable" => true,
                    "disable" => false,
                    v => return err(format!("flag {}: '{v}'", at.name())),
                };
                match (at.name(), on) {
                    ("eulerdamp", _) => euler_damping = on,
                    // Defaults, or collision details with no effect here.
                    ("multiccd" | "nativeccd", _) => {}
                    (n, _) => option_warnings.push(format!("flag {n} is not supported")),
                }
            }
        }
        if let Some(g) = o.attribute("gravity") {
            gravity = vec3(g)?;
        }
    }
    let mut model = Model::new(opts.timestep.unwrap_or(timestep));
    model.gravity = gravity;
    model.integrator = integrator;
    model.euler_damping = euler_damping;
    model.magnetic = magnetic;
    model.fluid.density = fluid.density;
    model.fluid.viscosity = fluid.viscosity;
    model.fluid.wind = fluid.wind;
    if opts.constraint_solver {
        model.solver = crate::Solver::Constraint(copts);
        // MuJoCo's rule: a robot's own parts touch each other (except parent and child),
        // filtered by contype/conaffinity.
        model.self_collision = true;
    }
    for w in option_warnings {
        b.warn(w);
    }

    // ---- Defaults, materials, meshes ----
    for d in sections("default") {
        b.collect_defaults(d, None);
    }
    for a in sections("asset") {
        for m in a.children().filter(|n| n.has_tag_name("material")) {
            if let (Some(name), Some(rgba)) = (m.attribute("name"), m.attribute("rgba")) {
                b.materials.insert(name.into(), rgba4(rgba)?);
            }
        }
        for m in a.children().filter(|n| n.has_tag_name("mesh")) {
            b.mesh_asset(m)?;
        }
        for h in a.children().filter(|n| n.has_tag_name("hfield")) {
            b.hfield_asset(h)?;
        }
    }

    // ---- Bodies ----
    for sec in sections("contact") {
        for p in sec.children().filter(|n| n.has_tag_name("pair")) {
            for key in ["geom1", "geom2"] {
                if let Some(n) = p.attribute(key) {
                    b.pair_geoms.insert(n.to_string());
                }
            }
        }
    }
    for wb in sections("worldbody") {
        let mut items = Vec::new();
        b.items(wb, "main", ([0.0; 3], [1.0, 0.0, 0.0, 0.0]), &mut items)?;
        for (node, class, xf) in items {
            b.xf = xf;
            match node.tag_name().name() {
                "body" => b.body(&mut model, node, WORLD, [0.0; 3], &class, false)?,
                "geom" => b.world_geom(&mut model, node, &class)?,
                "site" => b.site(&mut model, WORLD, node, &class, [0.0; 3])?,
                "camera" => b.camera(&mut model, WORLD, node, &class, [0.0; 3])?,
                "replicate" | "attach" => {
                    b.warn(format!("<{}> is not supported", node.tag_name().name()))
                }
                _ => {}
            }
        }
        b.xf = ([0.0; 3], [1.0, 0.0, 0.0, 0.0]);
    }

    // ---- Contact pairs and exclusions ----
    for sec in sections("contact") {
        for el in sec.children().filter(|n| n.is_element()) {
            b.contact(&mut model, el)?;
        }
    }

    // ---- Tendons ----
    for sec in sections("tendon") {
        for el in sec.children().filter(|n| n.is_element()) {
            b.tendon(&mut model, el)?;
        }
    }

    // ---- Actuators ----
    for sec in sections("actuator") {
        for a in sec.children().filter(|n| n.is_element()) {
            b.actuator(&mut model, a)?;
        }
    }

    // ---- Equality constraints ----
    for sec in sections("equality") {
        for el in sec.children().filter(|n| n.is_element()) {
            b.equality(&mut model, el)?;
        }
    }

    // ---- Joint springs from a time constant and damping ratio (MuJoCo's springdamper):
    // with the joint's mean inertia I at qpos0, stiffness I/(tc·dr)², damping 2I/tc ----
    if !b.springdamper.is_empty() {
        let (_, dof_w) = crate::physics::constraint::invweight0(&model);
        for &(jnt, [tc, dr], own) in &b.springdamper {
            let (adr, n) = (model.joints.dof_adr[jnt], model.joints.kind[jnt].nv());
            let inertia = n as f64 / dof_w[adr..adr + n].iter().sum::<f64>().max(1e-15);
            model.joints.stiffness[jnt] = inertia / (tc * tc * dr * dr).max(1e-15);
            // Replaces the joint's own damping (actuators' damping stays).
            let damping = 2.0 * inertia / tc.max(1e-15);
            for d in &mut model.dof_damping[adr..adr + n] {
                *d += damping - own;
            }
        }
    }

    // ---- Servo damping from a damping ratio: kv = ratio · 2 √(kp · reflected mass) ----
    if !b.dampratio.is_empty() {
        let w = crate::physics::actuator::actuator_inv_weight(&model);
        for &(i, dr) in &b.dampratio {
            let mass = if w[i] > 1e-15 { 1.0 / w[i] } else { 0.0 };
            let kp = model.actuators.gain[i][0];
            model.actuators.bias[i][2] = -dr * 2.0 * (kp * mass).sqrt();
        }
    }

    // ---- Sensors ----
    for sec in sections("sensor") {
        for el in sec.children().filter(|n| n.is_element()) {
            b.sensor(&mut model, el)?;
        }
    }

    // ---- Keyframes ----
    let mut keyframes = Vec::new();
    for sec in sections("keyframe") {
        for (k, key) in sec.children().filter(|n| n.has_tag_name("key")).enumerate() {
            let list = |a: &str| key.attribute(a).map(nums).transpose();
            let kf = Keyframe {
                name: key
                    .attribute("name")
                    .map(str::to_string)
                    .unwrap_or(format!("key{k}")),
                qpos: list("qpos")?,
                qvel: list("qvel")?,
                ctrl: list("ctrl")?,
                mpos: list("mpos")?,
                mquat: list("mquat")?,
            };
            for (what, v, n) in [
                ("qpos", &kf.qpos, model.nq()),
                ("qvel", &kf.qvel, model.nv()),
                ("ctrl", &kf.ctrl, model.nu()),
                ("mpos", &kf.mpos, 3 * model.nmocap()),
                ("mquat", &kf.mquat, 4 * model.nmocap()),
            ] {
                if v.as_ref().is_some_and(|v| v.len() != n) {
                    b.warn(format!(
                        "keyframe '{}': {what} has the wrong length",
                        kf.name
                    ));
                }
            }
            keyframes.push(kf);
        }
    }

    // Every moving body needs some mass below it, or the dynamics are undefined.
    for jnt in 0..model.njoints() {
        if crate::io::urdf::subtree_mass(&model, model.joints.body[jnt]) <= 0.0 {
            return err(format!(
                "joint '{}' moves only massless bodies",
                model.joints.name[jnt]
            ));
        }
    }
    Ok(Mjcf {
        model,
        keyframes,
        warnings: b.warnings.into_iter().collect(),
    })
}

/// Attributes that name something, or refer to something by name: given the prefix of an
/// attached model.
const NAME_ATTRS: &[&str] = &[
    "name",
    "class",
    "childclass",
    "body",
    "body1",
    "body2",
    "joint",
    "joint1",
    "joint2",
    "jointinparent",
    "site",
    "refsite",
    "sidesite",
    "slidersite",
    "cranksite",
    "tendon",
    "tendon1",
    "tendon2",
    "geom",
    "geom1",
    "geom2",
    "mesh",
    "material",
    "hfield",
    "texture",
    "actuator",
    "objname",
    "refname",
    "target",
    "flex",
    "skin",
];

/// Sections of an attached model that come along with its bodies.
const ATTACH_SECTIONS: &[&str] = &[
    "asset", "default", "tendon", "equality", "actuator", "sensor", "contact",
];

/// Write `n` (and what it holds) as XML, prefixing names and references with `prefix`;
/// `class` is given to `n` if it has none (the attached model's own `main`).
fn write_prefixed(n: Node, prefix: &str, class: Option<&str>, out: &mut String) {
    use std::fmt::Write as _;
    let esc = |v: &str| {
        v.replace('&', "&amp;")
            .replace('<', "&lt;")
            .replace('>', "&gt;")
            .replace('"', "&quot;")
    };
    if n.is_text() {
        out.push_str(&esc(n.text().unwrap_or("")));
        return;
    }
    if !n.is_element() {
        return;
    }
    let tag = n.tag_name().name();
    let _ = write!(out, "<{tag}");
    for a in n.attributes() {
        let v = if NAME_ATTRS.contains(&a.name()) {
            format!("{prefix}{}", a.value())
        } else {
            a.value().to_string()
        };
        let _ = write!(out, " {}=\"{}\"", a.name(), esc(&v));
    }
    // Assets named by their file get the prefix too.
    if matches!(tag, "mesh" | "hfield" | "texture" | "skin")
        && n.attribute("name").is_none()
        && let Some(stem) = n.attribute("file").and_then(|f| Path::new(f).file_stem())
    {
        let _ = write!(out, " name=\"{prefix}{}\"", esc(&stem.to_string_lossy()));
    }
    if let Some(c) = class {
        let key = if tag == "body" { "childclass" } else { "class" };
        if n.attribute(key).is_none() {
            let _ = write!(out, " {key}=\"{}\"", esc(c));
        }
    }
    out.push('>');
    for c in n.children() {
        write_prefixed(c, prefix, None, out);
    }
    let _ = write!(out, "</{tag}>");
}

/// Replace every `<attach model="m" body="b" prefix="p"/>` with body `b` of the model
/// `<asset><model name="m" file=".."/>` and what comes with it (assets, defaults,
/// tendons, equalities, actuators, sensors, contacts), every name prefixed with `p`, as
/// MuJoCo's model attaching. The attached model keeps its own defaults (as a class
/// `p` + `main` of its own) and `<compiler>` settings: returned with the byte range they
/// apply to.
fn expand_attach(xml: &str, dir: Option<&Path>) -> Result<(String, Scopes)> {
    let doc = roxmltree::Document::parse(xml).map_err(|e| MjcfError(e.to_string()))?;
    let attaches: Vec<Node> = doc
        .descendants()
        .filter(|n| n.has_tag_name("attach"))
        .collect();
    if attaches.is_empty() {
        return Ok((xml.to_string(), vec![]));
    }
    let models: HashMap<&str, &str> = doc
        .descendants()
        .filter(|n| n.has_tag_name("model") && n.parent().is_some_and(|p| p.has_tag_name("asset")))
        .filter_map(|n| Some((n.attribute("name")?, n.attribute("file")?)))
        .collect();
    let close = xml
        .rfind("</mujoco>")
        .ok_or_else(|| MjcfError("<attach> needs a closing </mujoco>".into()))?;
    let (mut out, mut extra, mut at) = (String::new(), Vec::new(), 0);
    let mut scopes = Vec::new();
    for att in attaches {
        let get = |k: &str| {
            att.attribute(k)
                .ok_or_else(|| MjcfError(format!("<attach> without {k}")))
        };
        let (mname, bname, prefix) = (
            get("model")?,
            get("body")?,
            att.attribute("prefix").unwrap_or(""),
        );
        let file = models.get(mname).ok_or_else(|| {
            MjcfError(format!("<attach>: no <model name=\"{mname}\"> in <asset>"))
        })?;
        let path = dir.map(|d| d.join(file)).unwrap_or_else(|| file.into());
        let text = std::fs::read_to_string(&path)
            .map_err(|e| MjcfError(format!("cannot read model {}: {e}", path.display())))?;
        let child_dir = path.parent();
        let text = expand_includes(&text, child_dir, 0)?;
        let sub = roxmltree::Document::parse(&text).map_err(|e| MjcfError(e.to_string()))?;
        let root = sub.root_element();
        let mut compiler = Compiler::new(child_dir);
        for c in root.children().filter(|n| n.has_tag_name("compiler")) {
            compiler.read(c, child_dir)?;
        }
        let main = format!("{prefix}main");
        let body = root
            .children()
            .filter(|n| n.has_tag_name("worldbody"))
            .flat_map(|w| w.descendants())
            .find(|n| n.has_tag_name("body") && n.attribute("name") == Some(bname))
            .ok_or_else(|| MjcfError(format!("<attach>: model '{mname}' has no body '{bname}'")))?;
        out.push_str(&xml[at..att.range().start]);
        let start = out.len();
        write_prefixed(body, prefix, Some(&main), &mut out);
        scopes.push((start..out.len(), compiler.clone()));
        at = att.range().end;

        let mut sections = String::new();
        for sec in root
            .children()
            .filter(|n| ATTACH_SECTIONS.iter().any(|t| n.has_tag_name(*t)))
        {
            let tag = sec.tag_name().name();
            if tag == "default" {
                // Its main class, as a class of its own (no parent: not the scene's main).
                let mut d = String::new();
                for c in sec.children() {
                    write_prefixed(c, prefix, None, &mut d);
                }
                sections.push_str(&format!("<default class=\"{main}\">{d}</default>"));
                continue;
            }
            sections.push_str(&format!("<{tag}>"));
            for c in sec.children().filter(|c| !c.has_tag_name("model")) {
                write_prefixed(c, prefix, Some(&main), &mut sections);
            }
            sections.push_str(&format!("</{tag}>"));
        }
        extra.push((sections, compiler));
    }
    out.push_str(&xml[at..close]);
    for (sections, compiler) in extra {
        let start = out.len();
        out.push_str(&sections);
        scopes.push((start..out.len(), compiler));
    }
    out.push_str(&xml[close..]);
    Ok((out, scopes))
}

/// Byte ranges of a document (attached models) and the `<compiler>` settings there.
type Scopes = Vec<(std::ops::Range<usize>, Compiler)>;

/// `<compiler>` settings that differ between a model and the models it attaches.
#[derive(Debug, Clone)]
struct Compiler {
    /// Radians per angle unit.
    angle: f64,
    eulerseq: [u8; 3],
    autolimits: bool,
    meshdir: PathBuf,
    /// Body inertia from the geoms: always (`Some(true)`), never (`Some(false)`), or when
    /// the body has no `<inertial>` (`None`, MuJoCo's "auto").
    inertiafromgeom: Option<bool>,
    /// Lower bounds on every body's mass and principal moments.
    boundmass: f64,
    boundinertia: f64,
}

impl Compiler {
    fn new(dir: Option<&Path>) -> Self {
        Compiler {
            angle: std::f64::consts::PI / 180.0, // MJCF angles are in degrees by default
            eulerseq: *b"xyz",
            autolimits: true,
            meshdir: dir.map(Path::to_path_buf).unwrap_or_default(),
            inertiafromgeom: None,
            boundmass: 0.0,
            boundinertia: 0.0,
        }
    }

    /// Apply a `<compiler>` element; `dir` is its file's directory.
    fn read(&mut self, c: Node, dir: Option<&Path>) -> Result<()> {
        if let Some(a) = c.attribute("angle") {
            self.angle = match a {
                "radian" => 1.0,
                "degree" => std::f64::consts::PI / 180.0,
                other => return err(format!("compiler angle '{other}'")),
            };
        }
        if let Some(s) = c.attribute("eulerseq") {
            let s = s.as_bytes();
            if s.len() != 3 || !s.iter().all(|c| b"xyzXYZ".contains(c)) {
                return err("compiler eulerseq must be 3 of x, y, z, X, Y, Z");
            }
            self.eulerseq = [s[0], s[1], s[2]];
        }
        if let Some(a) = c.attribute("autolimits") {
            self.autolimits = a == "true";
        }
        if let Some(d) = c.attribute("meshdir").or(c.attribute("assetdir")) {
            self.meshdir = dir.map(|p| p.join(d)).unwrap_or_else(|| d.into());
        }
        if let Some(v) = c.attribute("inertiafromgeom") {
            self.inertiafromgeom = match v {
                "true" => Some(true),
                "false" => Some(false),
                "auto" => None,
                o => return err(format!("compiler inertiafromgeom '{o}'")),
            };
        }
        if let Some(v) = c.attribute("boundmass") {
            self.boundmass = parse_num(v)?;
        }
        if let Some(v) = c.attribute("boundinertia") {
            self.boundinertia = parse_num(v)?;
        }
        Ok(())
    }
}

/// Replace every `<include file="..."/>` with the contents of that file's `<mujoco>`.
fn expand_includes(xml: &str, dir: Option<&Path>, depth: usize) -> Result<String> {
    if depth > 10 {
        return err("<include> nested too deeply (a loop?)");
    }
    let doc = roxmltree::Document::parse(xml).map_err(|e| MjcfError(e.to_string()))?;
    let mut out = String::new();
    let mut at = 0;
    for inc in doc.descendants().filter(|n| n.has_tag_name("include")) {
        let file = inc
            .attribute("file")
            .ok_or_else(|| MjcfError("<include> without file".into()))?;
        let path = dir.map(|d| d.join(file)).unwrap_or_else(|| file.into());
        let text = std::fs::read_to_string(&path)
            .map_err(|e| MjcfError(format!("cannot read include {}: {e}", path.display())))?;
        let text = expand_includes(&text, path.parent(), depth + 1)?;
        let sub = roxmltree::Document::parse(&text).map_err(|e| MjcfError(e.to_string()))?;
        let r = sub.root_element();
        let inner = match (r.first_child(), r.last_child()) {
            (Some(a), Some(z)) if r.has_tag_name("mujoco") => &text[a.range().start..z.range().end],
            _ => "",
        };
        out.push_str(&xml[at..inc.range().start]);
        out.push_str(inner);
        at = inc.range().end;
    }
    out.push_str(&xml[at..]);
    Ok(out)
}

/// A `<default class>`: its parent class and the `<default>` node holding its elements.
struct Class<'a> {
    parent: Option<String>,
    /// Every `<default>` that defines it, in file order: a model can have several top-level
    /// `<default>` sections (one per included file), which all add to `main`, later ones
    /// winning.
    nodes: Vec<Node<'a, 'a>>,
}

struct Builder<'a, 'o> {
    /// Fit primitives to meshes by their bounding box instead of their inertia box
    /// (`<compiler fitaabb>`).
    fitaabb: bool,
    /// Pose of the `<frame>`s around the element being read, in its body's frame
    /// (identity outside frames): applied to the element's own pose.
    xf: (Vec3, Quat),
    /// How far each body's frame was moved to its joint (`body`): a point given in the
    /// body's MJCF frame is at `point − shift` in ours.
    shifts: Vec<Vec3>,
    /// The model's `<compiler>` settings...
    compiler: Compiler,
    /// ...and those of models placed with `<attach>`, by their byte range in the document.
    scopes: Scopes,
    classes: HashMap<String, Class<'a>>,
    meshes: HashMap<String, MeshAsset>,
    hfields: HashMap<String, Arc<crate::collision::hfield::HField>>,
    materials: HashMap<String, [f32; 4]>,
    /// Position actuators given a damping ratio (filled in once the model is complete).
    dampratio: Vec<(usize, f64)>,
    /// Joints with `springdamper` (time constant, damping ratio) and their own damping
    /// (filled in once the model is complete).
    springdamper: Vec<(usize, [f64; 2], f64)>,
    /// Actuator names, for sensors.
    actuator_names: HashMap<String, usize>,
    /// Set when a muscle's length range came from its joint or tendon (warned once).
    muscle_fallback: std::cell::Cell<bool>,
    /// Named geoms (body, pose in the body frame, type, first size), for tendon wrapping.
    named_geoms: HashMap<String, (usize, Vec3, Quat, String, f64)>,
    /// Named geoms as colliders, with their surface, for `<contact><pair>`.
    colliders: HashMap<String, (crate::collision::Collider, Surface)>,
    /// Geoms named in a `<pair>`: built as colliders even with `contype=conaffinity=0`.
    pair_geoms: std::collections::HashSet<String>,
    opts: &'o MjcfOptions,
    /// Sorted and without repeats (one line per kind of problem).
    warnings: BTreeSet<String>,
}

/// A `<mesh>` asset: its file or inline data, compiled when a geom first needs it.
struct MeshAsset {
    file: Option<PathBuf>,
    vertex: Vec<f32>,
    face: Vec<usize>,
    opts: crate::collision::mesh::MeshOptions,
    compiled: Option<std::result::Result<Arc<ConvexMesh>, String>>,
}

/// One geom's contribution to its body's mass: mass, centre, orientation, principal moments.
type GeomMass = (f64, Vec3, Quat, Vec3);

impl<'a> Builder<'a, '_> {
    /// The `<compiler>` settings that apply to `n`: its attached model's, else the model's.
    fn at(&self, n: Node<'a, 'a>) -> &Compiler {
        let p = n.range().start;
        self.scopes
            .iter()
            .find(|(r, _)| r.contains(&p))
            .map_or(&self.compiler, |(_, c)| c)
    }

    /// Read a `<mesh>` asset (compiled later, when a geom uses it).
    fn mesh_asset(&mut self, m: Node<'a, 'a>) -> Result<()> {
        let class = m.attribute("class").unwrap_or("main");
        let file = m.attribute("file");
        let Some(name) = m.attribute("name").map(str::to_string).or_else(|| {
            file.and_then(|f| Path::new(f).file_stem())
                .map(|s| s.to_string_lossy().into_owned())
        }) else {
            return Ok(());
        };
        let mut opts = crate::collision::mesh::MeshOptions::default();
        if let Some(v) = self.get(m, class, "scale") {
            opts.scale = vec3(v)?;
        }
        if let Some(v) = self.get(m, class, "refpos") {
            opts.refpos = vec3(v)?;
        }
        if let Some(v) = self.get(m, class, "refquat") {
            opts.refquat = <[f64; 4]>::try_from(nums(v)?)
                .map_err(|_| MjcfError(format!("mesh '{name}': refquat needs 4 numbers")))?;
        }
        opts.inertia = match self.get(m, class, "inertia").unwrap_or("legacy") {
            "exact" => MeshInertia::Exact,
            "convex" => MeshInertia::Convex,
            "legacy" => MeshInertia::Legacy,
            "shell" => MeshInertia::Shell,
            other => {
                self.warn(format!(
                    "mesh inertia=\"{other}\" is not supported: using legacy"
                ));
                MeshInertia::Legacy
            }
        };
        if self
            .get(m, class, "maxhullvert")
            .is_some_and(|v| v.trim() != "-1")
        {
            self.warn("mesh maxhullvert is ignored (the full convex hull is used)".into());
        }
        if m.attribute("builtin").is_some() {
            self.warn(format!("mesh '{name}': builtin meshes are not supported"));
            return Ok(());
        }
        let vertex: Vec<f32> = match m.attribute("vertex") {
            Some(v) => v
                .split_whitespace()
                .map(|x| x.parse::<f32>())
                .collect::<std::result::Result<_, _>>()
                .map_err(|_| MjcfError(format!("mesh '{name}': bad vertex data")))?,
            None => vec![],
        };
        let face: Vec<usize> = match m.attribute("face") {
            Some(v) => v
                .split_whitespace()
                .map(|x| x.parse::<usize>())
                .collect::<std::result::Result<_, _>>()
                .map_err(|_| MjcfError(format!("mesh '{name}': bad face data")))?,
            None => vec![],
        };
        if file.is_none() && vertex.is_empty() {
            return Ok(());
        }
        let file = file.map(|f| self.at(m).meshdir.join(f));
        self.meshes.insert(
            name,
            MeshAsset {
                file,
                vertex,
                face,
                opts,
                compiled: None,
            },
        );
        Ok(())
    }

    /// Read an `<hfield>` asset: `size`, and `nrow`/`ncol` with `elevation` (top row first,
    /// as MuJoCo reads it) or a MuJoCo binary `file`.
    fn hfield_asset(&mut self, h: Node<'a, 'a>) -> Result<()> {
        let file = h.attribute("file");
        let Some(name) = h.attribute("name").map(str::to_string).or_else(|| {
            file.and_then(|f| Path::new(f).file_stem())
                .map(|s| s.to_string_lossy().into_owned())
        }) else {
            return Ok(());
        };
        let size = <[f64; 4]>::try_from(nums(h.attribute("size").unwrap_or(""))?)
            .map_err(|_| MjcfError(format!("hfield '{name}': size needs 4 numbers")))?;
        let (nrow, ncol, data) = match file {
            Some(f) if f.to_ascii_lowercase().ends_with(".png") => {
                crate::collision::hfield::HField::load_png(&self.at(h).meshdir.join(f))
                    .map_err(|e| MjcfError(format!("hfield '{name}': {e}")))?
            }
            Some(f) => crate::collision::hfield::HField::load_custom(&self.at(h).meshdir.join(f))
                .map_err(|e| MjcfError(format!("hfield '{name}': {e}")))?,
            None => {
                let nrow = parse_num(h.attribute("nrow").unwrap_or("0"))? as usize;
                let ncol = parse_num(h.attribute("ncol").unwrap_or("0"))? as usize;
                let n = nrow * ncol;
                let data = match h.attribute("elevation") {
                    Some(e) => {
                        let v: Vec<f32> = e
                            .split_whitespace()
                            .map(|x| x.parse::<f32>())
                            .collect::<std::result::Result<_, _>>()
                            .map_err(|_| MjcfError(format!("hfield '{name}': bad elevation")))?;
                        if v.len() != n {
                            return err(format!(
                                "hfield '{name}': elevation needs nrow·ncol = {n} numbers"
                            ));
                        }
                        // The XML lists the top row (largest y) first.
                        let mut flipped = vec![0.0; n];
                        for i in 0..nrow {
                            let r = nrow - 1 - i;
                            flipped[r * ncol..(r + 1) * ncol]
                                .copy_from_slice(&v[i * ncol..(i + 1) * ncol]);
                        }
                        flipped
                    }
                    None => vec![0.0; n],
                };
                (nrow, ncol, data)
            }
        };
        let hf = crate::collision::hfield::HField::new(&name, nrow, ncol, size, data)
            .map_err(MjcfError)?;
        self.hfields.insert(name, Arc::new(hf));
        Ok(())
    }

    /// The compiled mesh asset `name` (`None`, with a warning, if it cannot be used).
    fn convex_mesh(&mut self, name: &str) -> Option<Arc<ConvexMesh>> {
        let Some(asset) = self.meshes.get_mut(name) else {
            self.warn(format!("mesh '{name}' is not defined in <asset>"));
            return None;
        };
        let result = asset
            .compiled
            .get_or_insert_with(|| {
                let (vert, face) = if asset.vertex.is_empty() {
                    let path = asset.file.as_deref().unwrap_or(Path::new(""));
                    crate::collision::mesh::load_file(path).map_err(|e| e.0)?
                } else {
                    (asset.vertex.clone(), asset.face.clone())
                };
                ConvexMesh::compile(name, &vert, &face, &asset.opts)
                    .map(Arc::new)
                    .map_err(|e| e.0)
            })
            .clone();
        match result {
            Ok(m) => Some(m),
            Err(e) => {
                self.warn(e);
                None
            }
        }
    }

    fn warn(&mut self, msg: String) {
        self.warnings.insert(msg);
    }

    fn collect_defaults(&mut self, node: Node<'a, 'a>, parent: Option<&str>) {
        let name = node.attribute("class").unwrap_or("main").to_string();
        for c in node.children().filter(|n| n.has_tag_name("default")) {
            self.collect_defaults(c, Some(&name));
        }
        self.classes
            .entry(name)
            .or_insert_with(|| Class {
                parent: parent.map(str::to_string),
                nodes: Vec::new(),
            })
            .nodes
            .push(node);
    }

    /// The first of `keys` found the nearest to `el` (its own attributes, then its class
    /// chain as `get`), with its value: for attributes that replace each other, like a
    /// servo's `kv` and `dampratio`.
    fn get_either(
        &self,
        el: Node<'a, 'a>,
        class: &str,
        keys: &[&'static str],
    ) -> Option<(&'static str, &'a str)> {
        let own = |n: Node<'a, 'a>| keys.iter().find_map(|&k| n.attribute(k).map(|v| (k, v)));
        if let Some(r) = own(el) {
            return Some(r);
        }
        let tag = el.tag_name().name();
        let mut c = Some(el.attribute("class").unwrap_or(class).to_string());
        while let Some(name) = c {
            let cl = self.classes.get(&name)?;
            let defs = cl.nodes.iter().rev();
            for d in defs.flat_map(|n| n.children()).filter(|n| n.is_element()) {
                if (d.has_tag_name(tag) || (d.has_tag_name("general") && is_actuator(tag)))
                    && let Some(r) = own(d)
                {
                    return Some(r);
                }
            }
            c = cl.parent.clone();
        }
        None
    }

    /// Attribute `key` of `el`: its own, else from its class (`class` attribute, else the
    /// active `class`), else from that class's parents, up to `main`.
    fn get(&self, el: Node<'a, 'a>, class: &str, key: &str) -> Option<&'a str> {
        if let Some(v) = el.attribute(key) {
            return Some(v);
        }
        let tag = el.tag_name().name();
        let mut c = Some(el.attribute("class").unwrap_or(class).to_string());
        while let Some(name) = c {
            let cl = self.classes.get(&name)?;
            let defs = cl.nodes.iter().rev();
            for d in defs.flat_map(|n| n.children()).filter(|n| n.is_element()) {
                // Actuator shortcuts (motor, position) also take `general` defaults.
                let tag_ok = d.has_tag_name(tag)
                    || (d.has_tag_name("general") && is_actuator(tag))
                    || (d.has_tag_name("equality")
                        && matches!(tag, "connect" | "weld" | "joint" | "tendon" | "flex"))
                    || (d.has_tag_name("tendon") && matches!(tag, "fixed" | "spatial"));
                if tag_ok && let Some(v) = d.attribute(key) {
                    return Some(v);
                }
            }
            c = cl.parent.clone();
        }
        None
    }

    fn num(&self, el: Node<'a, 'a>, class: &str, key: &str, default: f64) -> Result<f64> {
        self.get(el, class, key).map_or(Ok(default), parse_num)
    }

    /// Frame orientation from whichever of quat / axisangle / euler / xyaxes / zaxis is given.
    fn orientation(&self, el: Node<'a, 'a>, class: &str) -> Result<Quat> {
        let g = |k| self.get(el, class, k);
        if let Some(q) = g("quat") {
            let v = nums(q)?;
            if v.len() != 4 {
                return err(format!("quat '{q}' needs 4 numbers"));
            }
            return Ok(quat_normalize([v[0], v[1], v[2], v[3]]));
        }
        if let Some(aa) = g("axisangle") {
            let v = nums(aa)?;
            if v.len() != 4 {
                return err(format!("axisangle '{aa}' needs 4 numbers"));
            }
            return Ok(quat_from_axis_angle(
                [v[0], v[1], v[2]],
                v[3] * self.at(el).angle,
            ));
        }
        if let Some(e) = g("euler") {
            let v = vec3(e)?;
            let mut q = [1.0, 0.0, 0.0, 0.0];
            for (k, &c) in self.at(el).eulerseq.iter().enumerate() {
                let axis = match c.to_ascii_lowercase() {
                    b'x' => [1.0, 0.0, 0.0],
                    b'y' => [0.0, 1.0, 0.0],
                    _ => [0.0, 0.0, 1.0],
                };
                let r = quat_from_axis_angle(axis, v[k] * self.at(el).angle);
                // Lowercase: about the rotating frame's axes; uppercase: about fixed axes.
                q = if c.is_ascii_lowercase() {
                    quat_mul(q, r)
                } else {
                    quat_mul(r, q)
                };
            }
            return Ok(q);
        }
        if let Some(xy) = g("xyaxes") {
            let v = nums(xy)?;
            if v.len() != 6 {
                return err(format!("xyaxes '{xy}' needs 6 numbers"));
            }
            let x = unit([v[0], v[1], v[2]])?;
            let y = unit(sub(
                [v[3], v[4], v[5]],
                scale(x, dot(x, [v[3], v[4], v[5]])),
            ))?;
            let z = cross(x, y);
            return Ok(quat_from_matrix([0, 1, 2].map(|i| [x[i], y[i], z[i]])));
        }
        if let Some(z) = g("zaxis") {
            return Ok(quat_z_to(unit(vec3(z)?)?));
        }
        Ok([1.0, 0.0, 0.0, 0.0])
    }

    fn body(
        &mut self,
        model: &mut Model,
        node: Node<'a, 'a>,
        parent: usize,
        parent_shift: Vec3,
        class: &str,
        parent_moves: bool,
    ) -> Result<()> {
        let class = node.attribute("childclass").unwrap_or(class).to_string();
        let class = class.as_str();
        let name = node
            .attribute("name")
            .map(str::to_string)
            .unwrap_or_else(|| format!("body{}", model.nbody()));
        let mocap = node.attribute("mocap") == Some("true");
        let (pos, quat) = self.placed(
            self.vec(node, class, "pos", [0.0; 3])?,
            self.orientation(node, class)?,
        );
        let pos = sub(pos, parent_shift);
        let identity = ([0.0; 3], [1.0, 0.0, 0.0, 0.0]);
        self.xf = identity;
        // Geoms, sites and child bodies, also those inside <frame>s.
        let mut items = Vec::new();
        self.items(node, class, identity, &mut items)?;

        // Joints. The body frame moves to the first joint's `pos` (everything in the body is
        // then given relative to the new origin); other joints keep theirs relative to it.
        let joints: Vec<Node> = node
            .children()
            .filter(|n| n.has_tag_name("joint") || n.has_tag_name("freejoint"))
            .collect();
        let kinds = joints
            .iter()
            .map(|&j| self.joint_kind(j, class))
            .collect::<Result<Vec<_>>>()?;
        let mut shift = None;
        for (&j, &kind) in joints.iter().zip(&kinds) {
            if kind == JointKind::Free {
                continue;
            }
            if shift.is_none() {
                shift = Some(self.vec(j, class, "pos", [0.0; 3])?);
            }
        }
        let shift = shift.unwrap_or([0.0; 3]);
        // A free body with nothing attached (a box, a ball) is an object others can touch.
        let is_free = kinds.contains(&JointKind::Free);
        let is_object = is_free && !items.iter().any(|(n, _, _)| n.has_tag_name("body"));
        // A mocap body moves too (by data, not forces): its geoms are not static terrain.
        let moves = parent_moves || !kinds.is_empty() || mocap;

        let mut desc = BodyDesc {
            pos: add(pos, quat_rotate(quat, shift)),
            quat,
            ..Default::default()
        };
        let inertial = node.children().find(|n| n.has_tag_name("inertial"));
        let cc = self.at(node).clone();
        let from_geoms = cc.inertiafromgeom.unwrap_or(inertial.is_none());
        if let Some(inertial) = inertial.filter(|_| !from_geoms) {
            desc.mass = self.num(inertial, class, "mass", 0.0)?;
            desc.ipos = sub(self.vec(inertial, class, "pos", [0.0; 3])?, shift);
            let frame = self.orientation(inertial, class)?;
            if let Some(d) = self.get(inertial, class, "diaginertia") {
                desc.inertia = vec3(d)?;
                desc.iquat = frame;
            } else if let Some(f) = self.get(inertial, class, "fullinertia") {
                let v = nums(f)?;
                if v.len() != 6 {
                    return err(format!("body '{name}': fullinertia needs 6 numbers"));
                }
                let (xx, yy, zz, xy, xz, yz) = (v[0], v[1], v[2], v[3], v[4], v[5]);
                // MuJoCo's principal axes: moments in decreasing order.
                let full = [xx, xy, xz, xy, yy, yz, xz, yz, zz];
                let (moments, q) = crate::collision::mesh::eig3(&full, 0.0);
                desc.inertia = moments.map(|m| m.max(0.0));
                desc.iquat = quat_mul(frame, q);
            }
        } else if from_geoms {
            // Like MuJoCo: mass and inertia from the geoms (density 1000 by default).
            let mut parts = Vec::new();
            for (g, cl, xf) in items.iter().filter(|(n, _, _)| n.has_tag_name("geom")) {
                self.xf = *xf;
                if let Some(p) = self.geom_mass(*g, cl, shift, &name)? {
                    parts.push(p);
                }
            }
            self.xf = identity;
            combine_inertia(&parts, &mut desc);
        } else {
            // Neither: no mass, the inertial frame at the body's own origin.
            desc.ipos = scale(shift, -1.0);
        }
        desc.mass = desc.mass.max(cc.boundmass);
        desc.inertia = desc.inertia.map(|i| i.max(cc.boundinertia));
        if desc.mass < 0.0 || desc.inertia.iter().any(|&i| i < 0.0) {
            return err(format!("body '{name}': negative mass or inertia"));
        }
        let body = model.add_body(&name, parent, desc);
        self.shifts.resize(body + 1, [0.0; 3]);
        self.shifts[body] = shift;
        model.bodies.origin[body] = scale(shift, -1.0);
        model.bodies.gravcomp[body] = match node.attribute("gravcomp") {
            Some(v) => parse_num(v)?,
            None => 0.0,
        };

        for (&j, &kind) in joints.iter().zip(&kinds) {
            self.joint(model, body, j, kind, class, &name)?;
            if kind != JointKind::Free {
                let p = self.vec(j, class, "pos", [0.0; 3])?;
                *model.joints.pos.last_mut().unwrap() = sub(p, shift);
            }
        }
        if mocap {
            if parent != WORLD || !joints.is_empty() {
                return err(format!("mocap body '{name}' is not a fixed child of world"));
            }
            model.set_mocap(body);
        }
        if is_free {
            if parent != WORLD || joints.len() > 1 {
                return err(format!(
                    "body '{name}': a free joint must be the only joint of a top-level body"
                ));
            }
            // A free body's pose lives in qpos, not in its fixed offset.
            let qa = model.joints.qpos_adr[model.njoints() - 1];
            model.qpos0[qa..qa + 3].copy_from_slice(&model.bodies.pos[body]);
            model.qpos0[qa + 3..qa + 7].copy_from_slice(&quat);
            model.bodies.pos[body] = [0.0; 3];
            model.bodies.quat[body] = [1.0, 0.0, 0.0, 0.0];
        }

        for (g, cl, xf) in items.iter().filter(|(n, _, _)| n.has_tag_name("geom")) {
            self.xf = *xf;
            self.geom(model, body, *g, cl, shift, moves, is_object)?;
        }
        for (c, cl, xf) in &items {
            self.xf = *xf;
            match c.tag_name().name() {
                "body" => self.body(model, *c, body, shift, cl, moves)?,
                "site" => self.site(model, body, *c, cl, shift)?,
                "camera" => self.camera(model, body, *c, cl, shift)?,
                "replicate" | "attach" => {
                    self.warn(format!("<{}> is not supported", c.tag_name().name()))
                }
                _ => {}
            }
        }
        self.xf = identity;
        Ok(())
    }

    /// A geom's contact attributes (friction, condim, priority, solref, solimp, margin).
    fn surface(&mut self, g: Node<'a, 'a>, class: &str) -> Result<Surface> {
        let mut s = Surface::default();
        if let Some(f) = self.get(g, class, "friction") {
            for (k, v) in nums(f)?.into_iter().take(3).enumerate() {
                s.friction[k] = v;
            }
        }
        s.condim = self.num(g, class, "condim", 3.0)? as usize;
        if ![1, 3, 4, 6].contains(&s.condim) {
            return err(format!("geom condim {} (must be 1, 3, 4 or 6)", s.condim));
        }
        s.priority = self.num(g, class, "priority", 0.0)? as i32;
        // As MuJoCo, fewer numbers than the array holds fill its start.
        s.solref = self.params(g, class, "solref", s.solref)?;
        if let Some(v) = self.get(g, class, "solimp") {
            let v = nums(v)?;
            for (k, x) in v.into_iter().take(5).enumerate() {
                s.solimp[k] = x;
            }
        }
        s.margin = self.num(g, class, "margin", 0.0)?;
        s.contype = self.num(g, class, "contype", 1.0)? as u32;
        s.conaffinity = self.num(g, class, "conaffinity", 1.0)? as u32;
        s.gap = self.num(g, class, "gap", 0.0)?;
        Ok(s)
    }

    /// `solref`/`solimp`-style attribute `key`, or `default`.
    fn params<const N: usize>(
        &self,
        el: Node<'a, 'a>,
        class: &str,
        key: &str,
        default: [f64; N],
    ) -> Result<[f64; N]> {
        let mut out = default;
        if let Some(v) = self.get(el, class, key) {
            for (k, x) in nums(v)?.into_iter().take(N).enumerate() {
                out[k] = x;
            }
        }
        Ok(out)
    }

    fn joint_kind(&self, j: Node<'a, 'a>, class: &str) -> Result<JointKind> {
        if j.has_tag_name("freejoint") {
            return Ok(JointKind::Free);
        }
        Ok(match self.get(j, class, "type").unwrap_or("hinge") {
            "hinge" => JointKind::Hinge,
            "slide" => JointKind::Slide,
            "ball" => JointKind::Ball,
            "free" => JointKind::Free,
            other => return err(format!("joint type '{other}'")),
        })
    }

    fn joint(
        &mut self,
        model: &mut Model,
        body: usize,
        j: Node<'a, 'a>,
        kind: JointKind,
        class: &str,
        body_name: &str,
    ) -> Result<()> {
        let axis = unit(self.vec(j, class, "axis", [0.0, 0.0, 1.0])?)?;
        let jnt = model.add_joint(body, kind, axis);
        let name = j.attribute("name").unwrap_or(body_name);
        model.set_joint_name(jnt, name);
        let unit = if kind == JointKind::Hinge {
            self.at(j).angle
        } else {
            1.0
        };
        // <freejoint> takes no defaults and none of these (MuJoCo); <joint type="free">
        // takes them all.
        if j.has_tag_name("freejoint") {
            return Ok(());
        }
        model.set_joint_spring(
            jnt,
            self.num(j, class, "stiffness", 0.0)?,
            unit * self.num(j, class, "springref", 0.0)?,
        );
        let damping = self.num(j, class, "damping", 0.0)?;
        model.set_joint_damping(jnt, damping);
        if let Some(v) = self.get(j, class, "springdamper") {
            let v = nums(v)?;
            let (tc, dr) = (
                v.first().copied().unwrap_or(0.0),
                v.get(1).copied().unwrap_or(0.0),
            );
            if tc != 0.0 || dr != 0.0 {
                if tc <= 0.0 || dr <= 0.0 {
                    return err(format!(
                        "joint '{name}': springdamper values must be positive"
                    ));
                }
                self.springdamper.push((jnt, [tc, dr], damping));
            }
        }
        model.set_joint_armature(jnt, self.num(j, class, "armature", 0.0)?);
        // The joint's value in the pose as built; the model starts there.
        let reference = unit * self.num(j, class, "ref", 0.0)?;
        model.joints.reference[jnt] = reference;
        model.qpos0[model.joints.qpos_adr[jnt]] = reference;
        let actfrcrange = match self.get(j, class, "actuatorfrcrange") {
            Some(r) => {
                let limited = match self.get(j, class, "actuatorfrclimited") {
                    Some("true") => true,
                    Some("false") => false,
                    _ => self.at(j).autolimits,
                };
                let [lo, hi] = <[f64; 2]>::try_from(nums(r)?)
                    .map_err(|_| MjcfError("joint actuatorfrcrange needs 2 numbers".into()))?;
                (limited && lo < hi).then_some([lo, hi])
            }
            None => None,
        };
        let jj = &mut model.joints;
        jj.actfrcrange[jnt] = actfrcrange;
        jj.actgravcomp[jnt] = self.get(j, class, "actuatorgravcomp") == Some("true");
        jj.frictionloss[jnt] = self.num(j, class, "frictionloss", 0.0)?;
        jj.limit_margin[jnt] = self.num(j, class, "margin", 0.0)?;
        jj.limit_solref[jnt] =
            self.params(j, class, "solreflimit", crate::physics::model::SOLREF)?;
        jj.limit_solimp[jnt] =
            self.params(j, class, "solimplimit", crate::physics::model::SOLIMP)?;
        jj.friction_solref[jnt] =
            self.params(j, class, "solreffriction", crate::physics::model::SOLREF)?;
        jj.friction_solimp[jnt] =
            self.params(j, class, "solimpfriction", crate::physics::model::SOLIMP)?;
        if let Some(r) = self
            .get(j, class, "range")
            .filter(|_| kind != JointKind::Free)
        {
            let limited = match self.get(j, class, "limited") {
                Some("true") => true,
                Some("false") => false,
                _ => self.at(j).autolimits,
            };
            let [lo, hi] = <[f64; 2]>::try_from(nums(r)?)
                .map_err(|_| MjcfError(format!("joint '{name}': range needs 2 numbers")))?;
            match kind {
                _ if !limited || lo >= hi => {}
                JointKind::Hinge | JointKind::Ball => {
                    model.set_joint_range(jnt, lo * self.at(j).angle, hi * self.at(j).angle)
                }
                _ => model.set_joint_range(jnt, lo, hi),
            }
        }
        Ok(())
    }

    /// Size, centre and orientation of a geom; `fromto` sets all three for capsules,
    /// cylinders, boxes and ellipsoids (the shape then runs along its local z).
    fn geom_frame(
        &self,
        g: Node<'a, 'a>,
        class: &str,
        shift: Vec3,
    ) -> Result<(Vec<f64>, Vec3, Quat)> {
        let mut size = match self.get(g, class, "size") {
            Some(s) => nums(s)?,
            None => vec![],
        };
        if let Some(ft) = self.get(g, class, "fromto") {
            let v = nums(ft)?;
            if v.len() != 6 {
                return err("geom fromto needs 6 numbers");
            }
            let (a, b) = ([v[0], v[1], v[2]], [v[3], v[4], v[5]]);
            let d = sub(b, a);
            let half = 0.5 * dot(d, d).sqrt();
            size.resize(3, 0.0);
            let ty = self.get(g, class, "type").unwrap_or("sphere");
            if ty == "box" || ty == "ellipsoid" {
                size[2] = half;
            } else {
                size[1] = half;
            }
            // MuJoCo's z axis points from `to` back to `from`.
            let quat = if half > 0.0 {
                quat_z_to(scale(d, -0.5 / half))
            } else {
                [1.0, 0.0, 0.0, 0.0]
            };
            let (pos, quat) = self.placed(scale(add(a, b), 0.5), quat);
            return Ok((size, sub(pos, shift), quat));
        }
        let (pos, quat) = self.placed(
            self.vec(g, class, "pos", [0.0; 3])?,
            self.orientation(g, class)?,
        );
        Ok((size, sub(pos, shift), quat))
    }

    /// A pose given inside the current `<frame>`s, in the body's frame.
    fn placed(&self, pos: Vec3, quat: Quat) -> (Vec3, Quat) {
        let (fp, fq) = self.xf;
        (add(fp, quat_rotate(fq, pos)), quat_mul(fq, quat))
    }

    /// The element children of a body (or the world), looking through `<frame>`s: each
    /// with its class (`childclass` of frames included) and the frames' pose.
    fn items(
        &self,
        node: Node<'a, 'a>,
        class: &str,
        xf: (Vec3, Quat),
        out: &mut Vec<(Node<'a, 'a>, String, (Vec3, Quat))>,
    ) -> Result<()> {
        for c in node.children().filter(|n| n.is_element()) {
            if c.has_tag_name("frame") {
                let class = c.attribute("childclass").unwrap_or(class);
                let (p, q) = (
                    self.vec(c, class, "pos", [0.0; 3])?,
                    self.orientation(c, class)?,
                );
                let inner = (add(xf.0, quat_rotate(xf.1, p)), quat_mul(xf.1, q));
                self.items(c, class, inner, out)?;
            } else {
                out.push((c, class.to_string(), xf));
            }
        }
        Ok(())
    }

    /// As `geom_frame`, with a primitive given a `mesh` fitted to it as MuJoCo does
    /// (`mjCMesh::FitGeom`): sized from the mesh's equivalent inertia box (or its bounding
    /// box with `<compiler fitaabb="true">`), times `fitscale`, in the mesh's frame.
    fn fitted_frame(
        &mut self,
        g: Node<'a, 'a>,
        class: &str,
        shift: Vec3,
    ) -> Result<(Vec<f64>, Vec3, Quat)> {
        let (size, pos, quat) = self.geom_frame(g, class, shift)?;
        let ty = self.get(g, class, "type").unwrap_or("sphere");
        let Some(name) = self.get(g, class, "mesh").filter(|_| ty != "mesh") else {
            return Ok((size, pos, quat));
        };
        let Some(m) = self.convex_mesh(name) else {
            return Ok((size, pos, quat));
        };
        let (mut center, mut out) = ([0.0; 3], [0.0; 3]);
        if !self.fitaabb {
            let b = m.box_half;
            match ty {
                "sphere" => out[0] = (b[0] + b[1] + b[2]) / 3.0,
                "capsule" => {
                    out[0] = (b[0] + b[1]) / 2.0;
                    out[1] = (b[2] - out[0] / 2.0).max(0.0);
                }
                "cylinder" => {
                    out[0] = (b[0] + b[1]) / 2.0;
                    out[1] = b[2];
                }
                "box" | "ellipsoid" => out = b,
                other => return err(format!("cannot fit a {other} geom to mesh '{name}'")),
            }
        } else {
            let a = m.aamm;
            center = [0, 1, 2].map(|k| (a[k] + a[3 + k]) / 2.0);
            let h = [0, 1, 2].map(|k| a[3 + k] - center[k]);
            match ty {
                "sphere" => out[0] = h[0].max(h[1]).max(h[2]),
                "capsule" | "cylinder" => {
                    out[0] = h[0].max(h[1]);
                    out[1] = h[2];
                    if ty == "capsule" {
                        out[1] -= out[0];
                    }
                }
                "box" | "ellipsoid" => out = h,
                other => return err(format!("cannot fit a {other} geom to mesh '{name}'")),
            }
        }
        let fs = self.num(g, class, "fitscale", 1.0)?;
        let size = out.iter().map(|x| x * fs).collect();
        let meshpos = add(quat_rotate(m.quat, center), m.pos);
        let (pos, quat) = frame_accum(pos, quat, meshpos, m.quat);
        Ok((size, pos, quat))
    }

    /// Mass properties of a geom, the way MuJoCo computes them (`None` for massless ones).
    fn geom_mass(
        &mut self,
        g: Node<'a, 'a>,
        class: &str,
        shift: Vec3,
        body: &str,
    ) -> Result<Option<GeomMass>> {
        let group = self.num(g, class, "group", 0.0)?;
        if !(0.0..=5.0).contains(&group) {
            return Ok(None);
        }
        let (size, mut pos, mut quat) = self.fitted_frame(g, class, shift)?;
        let s = |k: usize| size.get(k).copied().unwrap_or(0.0);
        let pi = std::f64::consts::PI;
        let ty = self.get(g, class, "type").unwrap_or("sphere");
        // Volume, and principal moments per unit mass.
        let (volume, unit_inertia) = match ty {
            "sphere" => {
                let r = s(0);
                (4.0 / 3.0 * pi * r.powi(3), [0.4 * r * r; 3])
            }
            "box" => {
                let [a, b, c] = [s(0), s(1), s(2)].map(|h| 2.0 * h);
                (
                    a * b * c,
                    [
                        (b * b + c * c) / 12.0,
                        (a * a + c * c) / 12.0,
                        (a * a + b * b) / 12.0,
                    ],
                )
            }
            "cylinder" => {
                let (r, h) = (s(0), 2.0 * s(1));
                let side = (3.0 * r * r + h * h) / 12.0;
                (pi * r * r * h, [side, side, r * r / 2.0])
            }
            "capsule" => {
                let (r, h) = (s(0), 2.0 * s(1));
                let volume = pi * r * r * h + 4.0 / 3.0 * pi * r.powi(3);
                // Split into the cylinder and the two end caps (as fractions of the mass).
                let caps = 4.0 * r / (4.0 * r + 3.0 * h);
                let cyl = 1.0 - caps;
                let sphere = caps * 0.4 * r * r;
                let side = cyl * (3.0 * r * r + h * h) / 12.0
                    + sphere
                    + caps * h * (3.0 * r + 2.0 * h) / 8.0;
                (volume, [side, side, cyl * r * r / 2.0 + sphere])
            }
            "ellipsoid" => {
                let [a, b, c] = [s(0), s(1), s(2)];
                (
                    4.0 / 3.0 * pi * a * b * c,
                    [
                        (b * b + c * c) / 5.0,
                        (a * a + c * c) / 5.0,
                        (a * a + b * b) / 5.0,
                    ],
                )
            }
            "plane" | "hfield" => return Ok(None),
            "mesh" => {
                let Some(m) = self.get(g, class, "mesh").and_then(|n| self.convex_mesh(n)) else {
                    return Ok(None);
                };
                // Like MuJoCo: the mesh's own frame (centre of mass, principal axes).
                (pos, quat) = frame_accum(pos, quat, m.pos, m.quat);
                (m.volume, m.unit_inertia())
            }
            other => {
                self.warn(format!(
                    "body '{body}': mass of <geom type=\"{other}\"> not computed; give the body an <inertial>"
                ));
                return Ok(None);
            }
        };
        let mass = match self.get(g, class, "mass") {
            Some(m) => parse_num(m)?,
            None => self.num(g, class, "density", 1000.0)? * volume,
        };
        Ok((mass > 0.0).then(|| (mass, pos, quat, unit_inertia.map(|i| i * mass))))
    }

    #[allow(clippy::too_many_arguments)]
    fn geom(
        &mut self,
        model: &mut Model,
        body: usize,
        g: Node<'a, 'a>,
        class: &str,
        shift: Vec3,
        moves: bool,
        is_object: bool,
    ) -> Result<()> {
        let ty = self.get(g, class, "type").unwrap_or("sphere");
        let (size, pos, quat) = self.fitted_frame(g, class, shift)?;
        let s = |k: usize| size.get(k).copied().unwrap_or(0.0);
        let collides = self.num(g, class, "contype", 1.0)? != 0.0
            || self.num(g, class, "conaffinity", 1.0)? != 0.0
            || g.attribute("name")
                .is_some_and(|n| self.pair_geoms.contains(n));
        // A mesh geom's frame is moved onto the mesh's own frame, as in MuJoCo.
        let mesh = match self.get(g, class, "mesh") {
            Some(n) if ty == "mesh" && (collides || g.attribute("name").is_some()) => {
                self.convex_mesh(n)
            }
            _ => None,
        };
        let (cpos, cquat, sz) = match &mesh {
            Some(m) => {
                let (p, q) = frame_accum(pos, quat, m.pos, m.quat);
                let a = m.aamm;
                (p, q, [0, 1, 2].map(|k| a[k].abs().max(a[3 + k].abs())))
            }
            None => (pos, quat, [s(0), s(1), s(2)]),
        };
        if let Some(n) = g.attribute("name") {
            let v = (body, cpos, cquat, ty.to_string(), sz[0]);
            self.named_geoms.insert(n.to_string(), v);
        }
        let visible = self.num(g, class, "group", 0.0)? <= 2.0;

        // Fluid forces from this geom's ellipsoid (else from the body's inertia box).
        match self.get(g, class, "fluidshape") {
            None | Some("none") => {}
            Some("ellipsoid") if body != WORLD => {
                let semi = match ty {
                    "sphere" => [s(0); 3],
                    "capsule" => [s(0), s(0), s(1) + s(0)],
                    "cylinder" => [s(0), s(0), s(1)],
                    _ => sz,
                };
                let coef = match self.get(g, class, "fluidcoef") {
                    Some(c) => {
                        let v = nums(c)?;
                        if v.len() != 5 {
                            return err(format!("fluidcoef needs 5 numbers: '{c}'"));
                        }
                        [v[0], v[1], v[2], v[3], v[4]]
                    }
                    None => crate::physics::fluid::FLUIDCOEF,
                };
                model
                    .fluid
                    .ellipsoids
                    .push(crate::physics::fluid::FluidEllipsoid::new(
                        body, cpos, cquat, semi, coef,
                    ));
            }
            Some("ellipsoid") => {}
            Some(o) => return err(format!("fluidshape '{o}'")),
        }

        if collides {
            let surface = self.surface(g, class)?;
            let (s0, g0) = (model.spheres.body.len(), model.geoms.body.len());
            let shapes = self.opts.collision_shapes;
            let (r, half) = (s(0), s(1));
            // Exact for the constraint solver, stand-in spheres for the penalty solver.
            let exact = match ty {
                "box" => Some(GeomShape::Box {
                    half: [s(0), s(1), s(2)],
                }),
                "plane" => Some(GeomShape::Plane { half: [s(0), s(1)] }),
                "capsule" => Some(GeomShape::Capsule {
                    radius: r,
                    half_length: half,
                }),
                "cylinder" => Some(GeomShape::Cylinder {
                    radius: r,
                    half_length: half,
                }),
                "ellipsoid" => Some(GeomShape::Ellipsoid {
                    radii: [s(0), s(1), s(2)],
                }),
                "mesh" => mesh.clone().map(GeomShape::Mesh),
                "hfield" => {
                    let name = self.get(g, class, "hfield").unwrap_or_default();
                    match self.hfields.get(name) {
                        Some(h) => Some(GeomShape::HField(h.clone())),
                        None => {
                            self.warn(format!("hfield '{name}' is not defined in <asset>"));
                            None
                        }
                    }
                }
                _ => None,
            };
            use crate::physics::model::UsedBy;
            let (pos, quat) = (cpos, cquat);
            if ty == "hfield" && !self.opts.constraint_solver {
                self.warn("heightfields only collide with the constraint solver".into());
            }
            match (ty, exact) {
                ("plane", Some(shape)) => {
                    // As MuJoCo: only where nothing moves it by forces (static or mocap).
                    if model.body_last_dof(body).is_some() {
                        return err(format!(
                            "a plane can only be on a body that does not move (body '{}')",
                            model.bodies.name[body]
                        ));
                    }
                    // Penalty spheres touch it too.
                    model.add_geom(body, pos, quat, shape, UsedBy::Both);
                }
                ("hfield", Some(shape)) => {
                    model.add_geom(body, pos, quat, shape, UsedBy::Constraint);
                }
                ("box", _) if !moves => {
                    model.add_geom_box(body, pos, quat, [s(0), s(1), s(2)]);
                }
                ("sphere", _) if !moves => {
                    let shape = GeomShape::Sphere { radius: r };
                    model.add_geom(body, pos, quat, shape, UsedBy::Constraint);
                }
                ("sphere", _) => {
                    model.add_sphere(body, pos, r);
                }
                (_, Some(shape)) if !moves => {
                    model.add_geom(body, pos, quat, shape, UsedBy::Constraint);
                }
                (_, Some(shape)) if shapes || (is_object && ty == "box") => {
                    let pr = (0.2 * sz.into_iter().fold(f64::MAX, f64::min)).min(0.01);
                    let g = model.add_shape(body, pos, quat, shape, pr);
                    if is_object && ty == "box" {
                        // A free box is also something penalty spheres can rest on and push.
                        model.geoms.used_by[g] = UsedBy::Both;
                    }
                }
                (_, Some(shape)) => {
                    model.add_geom(body, pos, quat, shape, UsedBy::Constraint);
                }
                _ => {}
            }
            model.spheres.surface[s0..].fill(surface);
            model.geoms.surface[g0..].fill(surface);
            if let Some(n) = g.attribute("name") {
                use crate::collision::Collider;
                let c = if model.geoms.body.len() > g0 {
                    Some(Collider::Geom(g0))
                } else if model.spheres.body.len() > s0 {
                    Some(Collider::Sphere(s0))
                } else {
                    None
                };
                if let Some(c) = c {
                    self.colliders.insert(n.to_string(), (c, surface));
                }
            }
        }

        // Fixed boxes are drawn as terrain already.
        if !visible || ty == "plane" || (collides && ty == "box" && !moves) {
            return Ok(());
        }
        let shape = match ty {
            "sphere" => VisualShape::Sphere { radius: s(0) },
            "ellipsoid" => VisualShape::Sphere {
                radius: (s(0) * s(1) * s(2)).cbrt(),
            },
            "box" => VisualShape::Box {
                half: [s(0), s(1), s(2)],
            },
            "capsule" => VisualShape::Capsule {
                radius: s(0),
                length: 2.0 * s(1),
            },
            "cylinder" => VisualShape::Cylinder {
                radius: s(0),
                length: 2.0 * s(1),
            },
            "mesh" => {
                let Some(name) = self.get(g, class, "mesh") else {
                    return Ok(());
                };
                let Some(asset) = self.meshes.get(name) else {
                    self.warn(format!("mesh '{name}' is not defined in <asset>"));
                    return Ok(());
                };
                // Inline meshes are drawn from their collision geom.
                let Some(path) = asset.file.clone() else {
                    return Ok(());
                };
                let sc = asset.opts.scale;
                if !path.exists() {
                    self.warn(format!("mesh files not found, e.g. {}", path.display()));
                    return Ok(());
                }
                VisualShape::Mesh {
                    path: path.to_string_lossy().into_owned(),
                    scale: sc,
                }
            }
            _ => return Ok(()),
        };
        // Colour: the geom's own (or its class's) rgba, else its material's, else grey.
        let rgba = match (g.attribute("rgba"), self.get(g, class, "material")) {
            (Some(c), _) => rgba4(c)?,
            (None, Some(m)) if self.materials.contains_key(m) => self.materials[m],
            _ => match self.get(g, class, "rgba") {
                Some(c) => rgba4(c)?,
                None => [0.5, 0.5, 0.5, 1.0],
            },
        };
        model.add_visual(body, pos, quat, shape, rgba);
        Ok(())
    }

    /// A geom directly in `<worldbody>`: the ground plane, or terrain.
    fn world_geom(&mut self, model: &mut Model, g: Node<'a, 'a>, class: &str) -> Result<()> {
        let ty = self.get(g, class, "type").unwrap_or("sphere");
        if ty == "plane" {
            let (_, pos, quat) = self.geom_frame(g, class, [0.0; 3])?;
            // The first level plane is the floor (`model.ground`: also the penalty solver's
            // fast path); tilted ones and any others are plane geoms.
            let level = quat_rotate(quat, [0.0, 0.0, 1.0])[2] >= 1.0 - 1e-12;
            if !level || model.ground.is_some() {
                return self.geom(model, WORLD, g, class, [0.0; 3], false, false);
            }
            let mut ground = self.opts.contact;
            ground.height = pos[2];
            ground.surface = self.surface(g, class)?;
            if self.get(g, class, "friction").is_some() {
                ground.friction = ground.surface.friction[0];
            }
            if let Some(n) = g.attribute("name") {
                let c = crate::collision::Collider::Ground;
                self.colliders.insert(n.to_string(), (c, ground.surface));
            }
            model.ground = Some(ground);
            return Ok(());
        }
        self.geom(model, WORLD, g, class, [0.0; 3], false, false)
    }

    /// A `<site>` on `body` (pose relative to the body frame moved by `shift`).
    fn site(
        &mut self,
        model: &mut Model,
        body: usize,
        el: Node<'a, 'a>,
        class: &str,
        shift: Vec3,
    ) -> Result<()> {
        use crate::physics::sensor::SiteShape;
        let name = el
            .attribute("name")
            .map(str::to_string)
            .unwrap_or_else(|| format!("site{}", model.sites.name.len()));
        let (pos, quat) = self.placed(
            self.vec(el, class, "pos", [0.0; 3])?,
            self.orientation(el, class)?,
        );
        let pos = sub(pos, shift);
        let shape = match self.get(el, class, "type").unwrap_or("sphere") {
            "capsule" => SiteShape::Capsule,
            "cylinder" => SiteShape::Cylinder,
            "box" => SiteShape::Box,
            "ellipsoid" => SiteShape::Ellipsoid,
            _ => SiteShape::Sphere,
        };
        let size = self.params(el, class, "size", [0.005, 0.005, 0.005])?;
        model.add_site(&name, body, pos, quat, shape, size);
        Ok(())
    }

    /// A `<camera>`: a fixed camera on its body (`mode="fixed"`; other modes are
    /// warned and treated as fixed).
    fn camera(
        &mut self,
        model: &mut Model,
        body: usize,
        el: Node<'a, 'a>,
        class: &str,
        shift: Vec3,
    ) -> Result<()> {
        let name = el
            .attribute("name")
            .map(str::to_string)
            .unwrap_or_else(|| format!("camera{}", model.cameras.len()));
        let (pos, quat) = self.placed(
            self.vec(el, class, "pos", [0.0; 3])?,
            self.orientation(el, class)?,
        );
        let pos = sub(pos, shift);
        let fovy = match self.get(el, class, "fovy") {
            Some(f) => parse_num(f)?,
            None => 45.0,
        };
        if let Some(m) = self.get(el, class, "mode")
            && m != "fixed"
        {
            self.warn(format!(
                "camera '{name}': mode {m} is not supported (fixed)"
            ));
        }
        model.add_camera(&name, body, pos, quat, fovy);
        Ok(())
    }

    /// One `<tendon>` element: `fixed` (joints) or `spatial` (sites, wrapping geoms,
    /// pulleys).
    fn tendon(&mut self, model: &mut Model, el: Node<'a, 'a>) -> Result<()> {
        use crate::physics::tendon::{PathElem, WrapShape};
        let tag = el.tag_name().name();
        let class = "main";
        let name = el.attribute("name").unwrap_or_default().to_string();
        let site = |n: Option<&str>| -> Result<usize> {
            let n = n.unwrap_or_default();
            model
                .site_id(n)
                .ok_or_else(|| MjcfError(format!("tendon '{name}': unknown site '{n}'")))
        };
        let t = match tag {
            "fixed" => {
                let mut joints = Vec::new();
                for c in el.children().filter(|n| n.has_tag_name("joint")) {
                    let jn = c.attribute("joint").unwrap_or_default();
                    let Some(j) = model.joint_id(jn) else {
                        return err(format!("tendon '{name}': unknown joint '{jn}'"));
                    };
                    if !matches!(model.joints.kind[j], JointKind::Hinge | JointKind::Slide) {
                        return err(format!(
                            "tendon '{name}': joint '{jn}' must be hinge or slide"
                        ));
                    }
                    let coef = c.attribute("coef").map_or(Ok(0.0), parse_num)?;
                    joints.push((j, coef));
                }
                if joints.is_empty() {
                    return err(format!("tendon '{name}' has no joints"));
                }
                model.add_fixed_tendon(&name, &joints)
            }
            "spatial" => {
                let mut path = Vec::new();
                for c in el.children().filter(|n| n.is_element()) {
                    match c.tag_name().name() {
                        "site" => path.push(PathElem::Site(site(c.attribute("site"))?)),
                        "geom" => {
                            let gn = c.attribute("geom").unwrap_or_default();
                            let Some((body, pos, quat, ty, radius)) =
                                self.named_geoms.get(gn).cloned()
                            else {
                                return err(format!("tendon '{name}': unknown geom '{gn}'"));
                            };
                            let shape = match ty.as_str() {
                                "sphere" => WrapShape::Sphere,
                                "cylinder" => WrapShape::Cylinder,
                                _ => {
                                    return err(format!(
                                        "tendon '{name}': geom '{gn}' must be a sphere or cylinder"
                                    ));
                                }
                            };
                            let side =
                                c.attribute("sidesite").map(|s| site(Some(s))).transpose()?;
                            path.push(PathElem::Geom {
                                body,
                                pos,
                                quat,
                                radius,
                                shape,
                                side,
                            });
                        }
                        "pulley" => {
                            let divisor = c.attribute("divisor").map_or(Ok(0.0), parse_num)?;
                            path.push(PathElem::Pulley { divisor });
                        }
                        _ => {}
                    }
                }
                let is_site = |k: usize| matches!(path.get(k), Some(PathElem::Site(_)));
                if path
                    .windows(2)
                    .any(|w| matches!(w, [PathElem::Geom { .. }, PathElem::Geom { .. }]))
                {
                    self.warn(format!(
                        "tendon '{name}': several wrapping geoms in a row are not supported, tendon skipped"
                    ));
                    return Ok(());
                }
                let valid = path.len() >= 2
                    && is_site(0)
                    && is_site(path.len() - 1)
                    && path.iter().enumerate().all(|(k, e)| match e {
                        PathElem::Geom { radius, .. } => *radius > 0.0 && is_site(k + 1),
                        PathElem::Pulley { divisor } => {
                            *divisor > 0.0 && is_site(k - 1) && is_site(k + 1)
                        }
                        _ => true,
                    });
                if !valid {
                    return err(format!(
                        "tendon '{name}': a path is sites, with geoms and pulleys between sites"
                    ));
                }
                model.add_spatial_tendon(&name, path)
            }
            other => {
                self.warn(format!("<tendon><{other}> is not supported"));
                return Ok(());
            }
        };
        let num = |k: &str| self.num(el, class, k, 0.0);
        let (stiffness, damping, frictionloss, margin) = (
            num("stiffness")?,
            num("damping")?,
            num("frictionloss")?,
            num("margin")?,
        );
        if num("armature")? != 0.0 {
            self.warn(format!("tendon '{name}': armature is ignored"));
        }
        let spring = match self.get(el, class, "springlength") {
            None => None,
            Some(v) => match nums(v)?.as_slice() {
                [a] | [a, -1.0] if *a != -1.0 => Some([*a, *a]),
                [a, b] if !(*a == -1.0 && *b == -1.0) => Some([*a, *b]),
                _ => None,
            },
        };
        let range = match self.get(el, class, "range") {
            None => None,
            Some(r) => {
                let on = match self.get(el, class, "limited") {
                    Some("true") => true,
                    Some("false") => false,
                    _ => self.at(el).autolimits,
                };
                let [lo, hi] = <[f64; 2]>::try_from(nums(r)?)
                    .map_err(|_| MjcfError(format!("tendon '{name}': range needs 2 numbers")))?;
                (on && lo < hi).then_some([lo, hi])
            }
        };
        let solref = |k: &str| self.params(el, class, k, crate::physics::model::SOLREF);
        let solimp = |k: &str| self.params(el, class, k, crate::physics::model::SOLIMP);
        let (lr, li, fr, fi) = (
            solref("solreflimit")?,
            solimp("solimplimit")?,
            solref("solreffriction")?,
            solimp("solimpfriction")?,
        );
        let tn = &mut model.tendons;
        tn.stiffness[t] = stiffness;
        tn.damping[t] = damping;
        tn.frictionloss[t] = frictionloss;
        tn.margin[t] = margin;
        tn.spring_length[t] = spring;
        tn.range[t] = range;
        tn.limit_solref[t] = lr;
        tn.limit_solimp[t] = li;
        tn.friction_solref[t] = fr;
        tn.friction_solimp[t] = fi;
        Ok(())
    }

    /// One element of `<contact>`: `<exclude body1 body2>` or `<pair geom1 geom2 ...>`.
    fn contact(&mut self, model: &mut Model, el: Node<'a, 'a>) -> Result<()> {
        let class = "main";
        match el.tag_name().name() {
            "exclude" => {
                let body = |key: &str| -> Result<usize> {
                    let n = el.attribute(key).unwrap_or_default();
                    model
                        .body_id(n)
                        .ok_or_else(|| MjcfError(format!("exclude: unknown body '{n}'")))
                };
                let (a, b) = (body("body1")?, body("body2")?);
                model.contact_exclude.push([a.min(b), a.max(b)]);
            }
            "pair" => {
                let geom = |key: &str| {
                    let n = el.attribute(key).unwrap_or_default();
                    self.colliders.get(n).copied().ok_or(n)
                };
                let (a, b) = match (geom("geom1"), geom("geom2")) {
                    (Ok(a), Ok(b)) => (a, b),
                    (Err(n), _) | (_, Err(n)) => {
                        self.warn(format!(
                            "<pair> with geom '{n}': not a collision shape here; skipped"
                        ));
                        return Ok(());
                    }
                };
                // Unset attributes take MuJoCo's pair defaults, not the geoms' values.
                let mut p = crate::physics::model::ContactPair::with_defaults([a.0, b.0]);
                if let Some(c) = self.get(el, class, "condim") {
                    p.condim = parse_num(c)? as usize;
                    if ![1, 3, 4, 6].contains(&p.condim) {
                        return err(format!("pair condim {} (must be 1, 3, 4 or 6)", p.condim));
                    }
                }
                if let Some(f) = self.get(el, class, "friction") {
                    for (k, v) in nums(f)?.into_iter().take(5).enumerate() {
                        p.friction[k] = v;
                    }
                }
                p.solref = self.params(el, class, "solref", p.solref)?;
                if let Some(v) = self.get(el, class, "solimp") {
                    for (k, x) in nums(v)?.into_iter().take(5).enumerate() {
                        p.solimp[k] = x;
                    }
                }
                if let Some(v) = self.get(el, class, "margin") {
                    p.margin = parse_num(v)?;
                }
                if let Some(v) = self.get(el, class, "gap") {
                    p.gap = parse_num(v)?;
                }
                if self
                    .get(el, class, "solreffriction")
                    .is_some_and(|v| nums(v).is_ok_and(|v| v.iter().any(|&x| x != 0.0)))
                {
                    self.warn("pair solreffriction is ignored".into());
                }
                model.contact_pairs.push(p);
            }
            other => self.warn(format!("<contact><{other}> is not supported")),
        }
        Ok(())
    }

    /// One element of `<equality>`: connect, weld, joint or tendon (bodies, not sites).
    fn equality(&mut self, model: &mut Model, el: Node<'a, 'a>) -> Result<()> {
        let tag = el.tag_name().name();
        let class = "main";
        let name = el.attribute("name").unwrap_or_default().to_string();
        let body = |key: &str| -> Result<Option<usize>> {
            match el.attribute(key) {
                None => Ok(None),
                Some(n) => match model.body_id(n) {
                    Some(b) => Ok(Some(b)),
                    None => err(format!("equality '{name}': unknown body '{n}'")),
                },
            }
        };
        let joint = |key: &str| -> Result<Option<usize>> {
            match el.attribute(key) {
                None => Ok(None),
                Some(n) => match model.joint_id(n) {
                    Some(j)
                        if matches!(model.joints.kind[j], JointKind::Hinge | JointKind::Slide) =>
                    {
                        Ok(Some(j))
                    }
                    Some(_) => err(format!(
                        "equality '{name}': joint '{n}' must be a hinge or slide"
                    )),
                    None => err(format!("equality '{name}': unknown joint '{n}'")),
                },
            }
        };
        let e =
            match tag {
                "connect" | "weld" if el.attribute("site1").is_some() => {
                    let site =
                        |key: &str| -> Result<usize> {
                            let n = el.attribute(key).unwrap_or_default();
                            model.sites.name.iter().position(|s| s == n).ok_or_else(|| {
                                MjcfError(format!("{tag} '{name}': unknown site '{n}'"))
                            })
                        };
                    let (s1, s2) = (site("site1")?, site("site2")?);
                    if tag == "connect" {
                        model.add_connect_sites(s1, s2)
                    } else {
                        let ts = self.num(el, class, "torquescale", 1.0)?;
                        model.add_weld_sites(s1, s2, ts)
                    }
                }
                "connect" => {
                    let Some(b1) = body("body1")? else {
                        return err(format!("connect '{name}' needs body1"));
                    };
                    let b2 = body("body2")?.unwrap_or(0);
                    // In body 1's MJCF frame.
                    let anchor = sub(self.params(el, class, "anchor", [0.0; 3])?, self.shifts[b1]);
                    model.add_connect(b1, b2, anchor)
                }
                "weld" => {
                    let Some(b1) = body("body1")? else {
                        return err(format!("weld '{name}' needs body1"));
                    };
                    let b2 = body("body2")?.unwrap_or(0);
                    let rp = self.params(el, class, "relpose", [0.0; 7])?;
                    // A zero quaternion (the default) means: the pose they start in.
                    // The anchor is in body 2's MJCF frame, relpose's position in body 1's.
                    let relpose = (rp[3..].iter().any(|&x| x != 0.0)).then(|| {
                        let p = sub([rp[0], rp[1], rp[2]], self.shifts[b1]);
                        (p, [rp[3], rp[4], rp[5], rp[6]])
                    });
                    let anchor = sub(self.params(el, class, "anchor", [0.0; 3])?, self.shifts[b2]);
                    let ts = self.num(el, class, "torquescale", 1.0)?;
                    model.add_weld(b1, b2, relpose, anchor, ts)
                }
                "tendon" => {
                    let tendon = |key: &str| -> Result<Option<usize>> {
                        match el.attribute(key) {
                            None => Ok(None),
                            Some(n) => match model.tendon_id(n) {
                                Some(t) => Ok(Some(t)),
                                None => err(format!("equality '{name}': unknown tendon '{n}'")),
                            },
                        }
                    };
                    let Some(t1) = tendon("tendon1")? else {
                        return err(format!("tendon equality '{name}' needs tendon1"));
                    };
                    let t2 = tendon("tendon2")?;
                    let poly = self.params(el, class, "polycoef", [0.0, 1.0, 0.0, 0.0, 0.0])?;
                    model.add_tendon_coupling(t1, t2, poly)
                }
                "joint" => {
                    let Some(j1) = joint("joint1")? else {
                        return err(format!("joint equality '{name}' needs joint1"));
                    };
                    let j2 = joint("joint2")?;
                    let poly = self.params(el, class, "polycoef", [0.0, 1.0, 0.0, 0.0, 0.0])?;
                    model.add_joint_coupling(j1, j2, poly)
                }
                other => {
                    self.warn(format!("<equality><{other}> is ignored"));
                    return Ok(());
                }
            };
        let eqs = &mut model.equalities;
        eqs.name[e] = name;
        eqs.active[e] = self.get(el, class, "active").is_none_or(|v| v == "true");
        eqs.solref[e] = self.params(el, class, "solref", eqs.solref[e])?;
        eqs.solimp[e] = self.params(el, class, "solimp", eqs.solimp[e])?;
        Ok(())
    }

    /// One `<actuator>` element: motor, position, velocity, intvelocity, damper, cylinder,
    /// muscle or general (MuJoCo's general actuator, see `model::Actuators`).
    fn actuator(&mut self, model: &mut Model, a: Node<'a, 'a>) -> Result<()> {
        use crate::physics::model::{
            ActuatorDesc, ActuatorDyn, ActuatorKind, Muscle, Transmission,
        };
        let tag = a.tag_name().name();
        let name = a.attribute("name").unwrap_or(tag).to_string();
        let class = "main";
        let kind = match tag {
            "motor" => ActuatorKind::Motor,
            "position" => ActuatorKind::Position,
            "velocity" => ActuatorKind::Velocity,
            "intvelocity" => ActuatorKind::IntVelocity,
            "damper" => ActuatorKind::Damper,
            "cylinder" => ActuatorKind::Cylinder,
            "muscle" => ActuatorKind::Muscle,
            "general" => ActuatorKind::General,
            // A motor on a body's contacts, its gain from `gain`.
            "adhesion" => ActuatorKind::Motor,
            other => {
                self.warn(format!("<{other}> actuators are not supported"));
                return Ok(());
            }
        };
        // What it drives.
        let target = if tag == "adhesion" {
            let bn = a.attribute("body").unwrap_or_default();
            let b = model
                .body_id(bn)
                .ok_or_else(|| MjcfError(format!("actuator '{name}': unknown body '{bn}'")))?;
            Transmission::Body(b)
        } else if let Some(sn) = a.attribute("site") {
            let site = |n: &str| {
                model
                    .site_id(n)
                    .ok_or_else(|| MjcfError(format!("actuator '{name}': unknown site '{n}'")))
            };
            let mut gear = [0.0; 6];
            gear[0] = 1.0;
            if let Some(g) = self.get(a, class, "gear") {
                for (k, x) in nums(g)?.into_iter().take(6).enumerate() {
                    gear[k] = x;
                }
            }
            let refsite = a.attribute("refsite").map(site).transpose()?;
            Transmission::Site(crate::physics::model::SiteTrn {
                site: site(sn)?,
                refsite,
                gear,
            })
        } else if let Some(tn) = a.attribute("tendon") {
            match model.tendon_id(tn) {
                Some(t) => Transmission::Tendon(t),
                None => return err(format!("actuator '{name}': unknown tendon '{tn}'")),
            }
        } else {
            let Some(joint) = a.attribute("joint") else {
                self.warn(format!(
                    "actuator '{name}': only joint and tendon actuators are supported"
                ));
                return Ok(());
            };
            let Some(jnt) = model.joint_id(joint) else {
                return err(format!("actuator '{name}': unknown joint '{joint}'"));
            };
            if !matches!(model.joints.kind[jnt], JointKind::Hinge | JointKind::Slide) {
                self.warn(format!(
                    "actuator '{name}': only hinge and slide joints can be driven"
                ));
                return Ok(());
            }
            Transmission::Joint(jnt)
        };
        if let Transmission::Site(s) = target
            && s.refsite.is_some()
            && s.gear[..3] == [0.0; 3]
            && matches!(kind, ActuatorKind::Position)
        {
            self.warn(format!(
                "actuator '{name}': a rotational position servo between sites does not wrap its setpoint (MuJoCo does)"
            ));
        }
        // The joint's or tendon's own range (for inheritrange and muscle lengths).
        let target_range = match target {
            Transmission::Joint(j) => model.joints.range[j],
            Transmission::Tendon(t) => model.tendons.range[t],
            Transmission::Site(_) | Transmission::Body(_) => None,
            #[cfg(feature = "planned")]
            _ => crate::planned::not_yet("this transmission"),
        };
        let gear = match self.get(a, class, "gear") {
            Some(g) => nums(g)?.first().copied().unwrap_or(1.0),
            None => 1.0,
        };
        let range = |key: &str, limited_key: &str| -> Result<Option<[f64; 2]>> {
            let Some(r) = self.get(a, class, key) else {
                return Ok(None);
            };
            let on = match self.get(a, class, limited_key) {
                Some("true") => true,
                Some("false") => false,
                _ => self.at(a).autolimits,
            };
            let v = nums(r)?;
            Ok((on && v.len() == 2 && v[0] < v[1]).then(|| [v[0], v[1]]))
        };
        let mut desc = ActuatorDesc {
            kind,
            gear,
            ctrlrange: range("ctrlrange", "ctrllimited")?,
            forcerange: range("forcerange", "forcelimited")?,
            actrange: range("actrange", "actlimited")?,
            actearly: self.get(a, class, "actearly") == Some("true"),
            ..Default::default()
        };
        let num = |k: &str, d: f64| self.num(a, class, k, d);
        // A servo's target range from its joint's: `inheritrange` times it, about its middle.
        let inherit = |scale: f64| -> Option<[f64; 2]> {
            let [lo, hi] = target_range?;
            let (mid, half) = (0.5 * (lo + hi), 0.5 * (hi - lo) * scale);
            (scale > 0.0).then_some([mid - half, mid + half])
        };
        let mut dampratio = None;
        match kind {
            ActuatorKind::Motor if tag == "adhesion" => {
                desc.gain = [num("gain", 1.0)?, 0.0, 0.0];
            }
            ActuatorKind::Motor => {}
            ActuatorKind::Position | ActuatorKind::IntVelocity => {
                // kv and dampratio replace each other: the nearest one counts.
                let (kv, dr) = match self.get_either(a, class, &["kv", "dampratio"]) {
                    Some(("kv", v)) => (parse_num(v)?, 0.0),
                    Some((_, v)) => (0.0, parse_num(v)?),
                    None => (0.0, 0.0),
                };
                let kp = num("kp", 1.0)?;
                desc.gain = [kp, 0.0, 0.0];
                desc.bias = [0.0, -kp, -kv];
                if dr > 0.0 {
                    dampratio = Some(dr);
                }
                let ir = num("inheritrange", 0.0)?;
                if kind == ActuatorKind::Position {
                    let tc = num("timeconst", 0.0)?;
                    if tc > 0.0 {
                        desc.dynamics = ActuatorDyn::FilterExact(tc);
                    }
                    if let Some(r) = inherit(ir) {
                        desc.ctrlrange = Some(r);
                    }
                } else {
                    desc.dynamics = ActuatorDyn::Integrator;
                    if let Some(r) = inherit(ir) {
                        desc.actrange = Some(r);
                    }
                }
            }
            ActuatorKind::Velocity => {
                let kv = num("kv", 1.0)?;
                desc.gain = [kv, 0.0, 0.0];
                desc.bias = [0.0, 0.0, -kv];
            }
            ActuatorKind::Damper => {
                let kv = num("kv", 1.0)?;
                desc.gain = [0.0, 0.0, -kv];
            }
            ActuatorKind::Cylinder => {
                desc.dynamics = ActuatorDyn::Filter(num("timeconst", 1.0)?);
                let d = num("diameter", -1.0)?;
                let area = if d > 0.0 {
                    std::f64::consts::PI / 4.0 * d * d
                } else {
                    num("area", 1.0)?
                };
                desc.gain = [area, 0.0, 0.0];
                desc.bias = self.params(a, class, "bias", [0.0; 3])?;
            }
            ActuatorKind::Muscle => {
                let tc = self.params(a, class, "timeconst", [0.01, 0.04])?;
                desc.dynamics = ActuatorDyn::Muscle([tc[0], tc[1], num("tausmooth", 0.0)?]);
                desc.ctrlrange = desc.ctrlrange.or(match self.get(a, class, "ctrllimited") {
                    Some("false") => None,
                    _ => Some([0.0, 1.0]),
                });
                let r = self.params(a, class, "range", [0.75, 1.05])?;
                let mut m = Muscle {
                    range: r,
                    force: num("force", -1.0)?,
                    scale: num("scale", 200.0)?,
                    lmin: num("lmin", 0.5)?,
                    lmax: num("lmax", 1.6)?,
                    vmax: num("vmax", 1.5)?,
                    fpmax: num("fpmax", 1.3)?,
                    fvmax: num("fvmax", 1.2)?,
                    ..Default::default()
                };
                let Some(lr) = self.muscle_lengthrange(a, class, gear, target_range)? else {
                    self.warn(format!(
                        "muscle '{name}': give lengthrange, or a range on its joint or tendon; skipped"
                    ));
                    return Ok(());
                };
                m.lengthrange = lr;
                desc.muscle = Some(m);
            }
            ActuatorKind::General => {
                let prm = |k: &str, d: [f64; 10]| self.params(a, class, k, d);
                let mut d10 = [0.0; 10];
                d10[0] = 1.0;
                let (dynprm, gainprm, biasprm) = (
                    prm("dynprm", d10)?,
                    prm("gainprm", d10)?,
                    prm("biasprm", [0.0; 10])?,
                );
                desc.dynamics = match self.get(a, class, "dyntype").unwrap_or("none") {
                    "none" => ActuatorDyn::None,
                    "integrator" => ActuatorDyn::Integrator,
                    "filter" => ActuatorDyn::Filter(dynprm[0]),
                    "filterexact" => ActuatorDyn::FilterExact(dynprm[0]),
                    "muscle" => ActuatorDyn::Muscle([dynprm[0], dynprm[1], dynprm[2]]),
                    other => {
                        self.warn(format!(
                            "actuator '{name}': dyntype {other} is not supported; skipped"
                        ));
                        return Ok(());
                    }
                };
                let gt = self.get(a, class, "gaintype").unwrap_or("fixed");
                let bt = self.get(a, class, "biastype").unwrap_or("none");
                match (gt, bt) {
                    ("muscle", "muscle") | ("muscle", "none") => {
                        let Some(lr) = self.muscle_lengthrange(a, class, gear, target_range)?
                        else {
                            self.warn(format!(
                                "muscle '{name}': give lengthrange, or a range on its joint or tendon; skipped"
                            ));
                            return Ok(());
                        };
                        let g = gainprm;
                        desc.muscle = Some(Muscle {
                            range: [g[0], g[1]],
                            force: g[2],
                            scale: g[3],
                            lmin: g[4],
                            lmax: g[5],
                            vmax: g[6],
                            fpmax: g[7],
                            fvmax: g[8],
                            lengthrange: lr,
                        });
                        if bt == "none" {
                            desc.muscle.as_mut().unwrap().fpmax = 0.0;
                        }
                    }
                    ("fixed" | "affine", "none" | "affine") => {
                        desc.gain = if gt == "fixed" {
                            [gainprm[0], 0.0, 0.0]
                        } else {
                            [gainprm[0], gainprm[1], gainprm[2]]
                        };
                        if bt == "affine" {
                            desc.bias = [biasprm[0], biasprm[1], biasprm[2]];
                            // A position-like actuator's positive biasprm[2] is a damping
                            // ratio, as <position dampratio> (MuJoCo's setDampRatio).
                            if gainprm[0] == -biasprm[1] && biasprm[2] > 0.0 {
                                dampratio = Some(biasprm[2]);
                                desc.bias[2] = 0.0;
                            }
                        }
                    }
                    _ => {
                        self.warn(format!(
                            "actuator '{name}': gaintype {gt} with biastype {bt} is not supported; skipped"
                        ));
                        return Ok(());
                    }
                }
            }
            #[cfg(feature = "planned")]
            _ => crate::planned::not_yet("this actuator kind"),
        }
        // Damping and armature the actuator adds to what it drives (gear² times).
        let (damping, armature) = (num("damping", 0.0)?, num("armature", 0.0)?);
        match target {
            Transmission::Joint(j) => {
                let d = model.joints.dof_adr[j];
                model.dof_damping[d] += gear * gear * damping;
                model.dof_armature[d] += gear * gear * armature;
            }
            Transmission::Site(_) | Transmission::Body(_) => {
                if damping != 0.0 || armature != 0.0 {
                    self.warn(format!(
                        "actuator '{name}': damping and armature on a site or body are ignored"
                    ));
                }
            }
            Transmission::Tendon(t) => {
                model.tendons.damping[t] += gear * gear * damping;
                if armature != 0.0 {
                    self.warn(format!(
                        "actuator '{name}': armature on a tendon is ignored"
                    ));
                }
            }
            #[cfg(feature = "planned")]
            _ => crate::planned::not_yet("this transmission"),
        }
        if self.muscle_fallback.take() {
            self.warn(
                "muscle without lengthrange: using its joint's or tendon's range (MuJoCo would find it by simulation)"
                    .into(),
            );
        }
        let i = model.add_actuator(target, desc);
        if let Some(n) = a.attribute("name") {
            self.actuator_names.insert(n.to_string(), i);
        }
        if let Some(dr) = dampratio {
            self.dampratio.push((i, dr));
        }
        Ok(())
    }

    /// One `<sensor>` element (see `sensor::SensorKind`; unsupported kinds are skipped
    /// with a warning, so `sensordata` then differs from MuJoCo's layout).
    fn sensor(&mut self, model: &mut Model, el: Node<'a, 'a>) -> Result<()> {
        use crate::physics::sensor::SensorKind as S;
        let tag = el.tag_name().name();
        let name = el
            .attribute("name")
            .map(str::to_string)
            .unwrap_or_else(|| format!("{tag}{}", model.sensors.name.len()));
        let attr = |k: &str| -> Result<&str> {
            el.attribute(k)
                .ok_or_else(|| MjcfError(format!("sensor '{name}': needs {k}")))
        };
        let site = |k: &str| -> Result<usize> {
            let n = attr(k)?;
            model
                .site_id(n)
                .ok_or_else(|| MjcfError(format!("sensor '{name}': unknown site '{n}'")))
        };
        let joint = || -> Result<usize> {
            let n = attr("joint")?;
            model
                .joint_id(n)
                .ok_or_else(|| MjcfError(format!("sensor '{name}': unknown joint '{n}'")))
        };
        let tendon = || -> Result<usize> {
            let n = attr("tendon")?;
            model
                .tendon_id(n)
                .ok_or_else(|| MjcfError(format!("sensor '{name}': unknown tendon '{n}'")))
        };
        let actuator = || -> Result<usize> {
            let n = attr("actuator")?;
            self.actuator_names
                .get(n)
                .copied()
                .ok_or_else(|| MjcfError(format!("sensor '{name}': unknown actuator '{n}'")))
        };
        let body = || -> Result<usize> {
            let n = attr("body")?;
            model
                .body_id(n)
                .ok_or_else(|| MjcfError(format!("sensor '{name}': unknown body '{n}'")))
        };
        let kind = match tag {
            "touch" => S::Touch(site("site")?),
            "accelerometer" => S::Accelerometer(site("site")?),
            "velocimeter" => S::Velocimeter(site("site")?),
            "gyro" => S::Gyro(site("site")?),
            "force" => S::Force(site("site")?),
            "torque" => S::Torque(site("site")?),
            "magnetometer" => S::Magnetometer(site("site")?),
            "rangefinder" if el.attribute("data").is_none_or(|d| d == "dist") => {
                S::Rangefinder(site("site")?)
            }
            "jointpos" => S::JointPos(joint()?),
            "jointvel" => S::JointVel(joint()?),
            "jointactuatorfrc" => S::JointActuatorForce(joint()?),
            "jointlimitpos" => S::JointLimitPos(joint()?),
            "jointlimitvel" => S::JointLimitVel(joint()?),
            "jointlimitfrc" => S::JointLimitForce(joint()?),
            "ballquat" => S::BallQuat(joint()?),
            "ballangvel" => S::BallAngVel(joint()?),
            "tendonpos" => S::TendonPos(tendon()?),
            "tendonvel" => S::TendonVel(tendon()?),
            "tendonactuatorfrc" => S::TendonActuatorForce(tendon()?),
            "tendonlimitpos" => S::TendonLimitPos(tendon()?),
            "tendonlimitvel" => S::TendonLimitVel(tendon()?),
            "tendonlimitfrc" => S::TendonLimitForce(tendon()?),
            "actuatorpos" => S::ActuatorPos(actuator()?),
            "actuatorvel" => S::ActuatorVel(actuator()?),
            "actuatorfrc" => S::ActuatorForce(actuator()?),
            "subtreecom" => S::SubtreeCom(body()?),
            "subtreelinvel" => S::SubtreeLinVel(body()?),
            "subtreeangmom" => S::SubtreeAngMom(body()?),
            "clock" => S::Clock,
            "e_potential" => S::PotentialEnergy,
            "e_kinetic" => S::KineticEnergy,
            "framepos" | "framequat" | "framexaxis" | "frameyaxis" | "framezaxis"
            | "framelinvel" | "frameangvel" | "framelinacc" | "frameangacc" => {
                let Some(f) = self.sensor_frame(
                    model,
                    &name,
                    el.attribute("objtype"),
                    el.attribute("objname"),
                )?
                else {
                    return Ok(());
                };
                match tag {
                    "framepos" => S::FramePos(f),
                    "framequat" => S::FrameQuat(f),
                    "framexaxis" => S::FrameXAxis(f),
                    "frameyaxis" => S::FrameYAxis(f),
                    "framezaxis" => S::FrameZAxis(f),
                    "framelinvel" => S::FrameLinVel(f),
                    "frameangvel" => S::FrameAngVel(f),
                    "framelinacc" => S::FrameLinAcc(f),
                    _ => S::FrameAngAcc(f),
                }
            }
            other => {
                self.warn(format!(
                    "<{other}> sensors are not supported; sensordata differs from MuJoCo's layout"
                ));
                return Ok(());
            }
        };
        for key in ["delay", "interval", "nsample"] {
            if el
                .attribute(key)
                .is_some_and(|v| nums(v).is_ok_and(|v| v.iter().any(|&x| x != 0.0)))
            {
                self.warn(format!(
                    "sensor '{name}': {key} is ignored (readings are immediate)"
                ));
            }
        }
        let reference = match (el.attribute("reftype"), el.attribute("refname")) {
            // MuJoCo reads accelerations in the world frame regardless.
            _ if matches!(tag, "framelinacc" | "frameangacc") => None,
            (t @ Some(_), n @ Some(_)) => match self.sensor_frame(model, &name, t, n)? {
                Some(f) => Some(f),
                None => return Ok(()),
            },
            _ => None,
        };
        let i = match reference {
            Some(f) => model.add_sensor_in_frame(&name, kind, f),
            None => model.add_sensor(&name, kind),
        };
        if let Some(c) = el.attribute("cutoff") {
            model.sensors.cutoff[i] = parse_num(c)?;
        }
        Ok(())
    }

    /// The frame named by a sensor's `objtype`/`objname` (or `reftype`/`refname`). A geom
    /// gets a site at its pose, a camera is its site.
    fn sensor_frame(
        &mut self,
        model: &mut Model,
        name: &str,
        objtype: Option<&str>,
        objname: Option<&str>,
    ) -> Result<Option<crate::physics::sensor::Frame>> {
        use crate::physics::sensor::Frame;
        let (Some(ty), Some(n)) = (objtype, objname) else {
            return err(format!("sensor '{name}': needs objtype and objname"));
        };
        let unknown = || MjcfError(format!("sensor '{name}': unknown {ty} '{n}'"));
        Ok(Some(match ty {
            "site" => Frame::Site(model.site_id(n).ok_or_else(unknown)?),
            "camera" => Frame::Site(model.cameras.site[model.camera_id(n).ok_or_else(unknown)?]),
            "body" => Frame::Inertial(model.body_id(n).ok_or_else(unknown)?),
            "xbody" => Frame::Body(model.body_id(n).ok_or_else(unknown)?),
            "geom" => {
                let site_name = format!("geom:{n}");
                match model.site_id(&site_name) {
                    Some(s) => Frame::Site(s),
                    None => {
                        let (b, pos, quat, _, _) =
                            self.named_geoms.get(n).cloned().ok_or_else(unknown)?;
                        let s = model.add_site(
                            &site_name,
                            b,
                            pos,
                            quat,
                            crate::physics::sensor::SiteShape::Sphere,
                            [0.005; 3],
                        );
                        Frame::Site(s)
                    }
                }
            }
            other => {
                self.warn(format!(
                    "sensor '{name}': {other} frames are not supported; skipped"
                ));
                return Ok(None);
            }
        }))
    }

    /// A muscle's length range: its `lengthrange`, else its joint's or tendon's range
    /// times `gear` (MuJoCo would also find it by simulation; not supported).
    fn muscle_lengthrange(
        &self,
        a: Node<'a, 'a>,
        class: &str,
        gear: f64,
        target_range: Option<[f64; 2]>,
    ) -> Result<Option<[f64; 2]>> {
        if let Some(v) = self.get(a, class, "lengthrange") {
            let v = nums(v)?;
            if v.len() == 2 && v[0] < v[1] {
                return Ok(Some([v[0], v[1]]));
            }
        }
        let r = target_range.map(|[lo, hi]| {
            let (a, b) = (gear * lo, gear * hi);
            [a.min(b), a.max(b)]
        });
        if r.is_some() {
            self.muscle_fallback.set(true);
        }
        Ok(r)
    }

    fn vec(&self, el: Node<'a, 'a>, class: &str, key: &str, default: Vec3) -> Result<Vec3> {
        self.get(el, class, key).map_or(Ok(default), vec3)
    }
}

fn is_actuator(tag: &str) -> bool {
    matches!(
        tag,
        "motor"
            | "position"
            | "velocity"
            | "general"
            | "intvelocity"
            | "damper"
            | "cylinder"
            | "muscle"
            | "adhesion"
    )
}

/// Total mass, centre of mass and principal inertia of several geoms, into `desc`.
fn combine_inertia(parts: &[GeomMass], desc: &mut BodyDesc) {
    // Like MuJoCo, geoms of negligible mass are left out, and a single geom's own frame
    // becomes the inertial frame as it is (diagonalizing would find the same moments,
    // but perhaps in other, equally principal, axes).
    let parts: Vec<GeomMass> = parts.iter().copied().filter(|p| p.0 > 1e-14).collect();
    if let [(m, pos, quat, diag)] = parts[..] {
        desc.mass = m;
        desc.ipos = pos;
        desc.iquat = quat;
        desc.inertia = diag;
        return;
    }
    let mass: f64 = parts.iter().map(|p| p.0).sum();
    if mass <= 0.0 {
        return;
    }
    let com = scale(
        parts.iter().fold([0.0; 3], |c, p| add(c, scale(p.1, p.0))),
        1.0 / mass,
    );
    let mut i = [[0.0; 3]; 3];
    for &(m, pos, quat, diag) in &parts {
        // Rotate the geom's principal inertia into the body frame: R diag Rᵀ...
        let r = [0, 1, 2].map(|c| {
            let mut e = [0.0; 3];
            e[c] = 1.0;
            quat_rotate(quat, e) // column c of R
        });
        let d = sub(pos, com);
        for a in 0..3 {
            for b in 0..3 {
                i[a][b] += (0..3).map(|k| r[k][a] * diag[k] * r[k][b]).sum::<f64>()
                    // ...plus the parallel axis term m (|d|² I − d dᵀ).
                    + m * (if a == b { dot(d, d) } else { 0.0 } - d[a] * d[b]);
            }
        }
    }
    // MuJoCo's principal axes: moments in decreasing order.
    let full = [
        i[0][0], i[0][1], i[0][2], i[1][0], i[1][1], i[1][2], i[2][0], i[2][1], i[2][2],
    ];
    let (moments, q) = crate::collision::mesh::eig3(&full, 0.0);
    desc.mass = mass;
    desc.ipos = com;
    desc.inertia = moments.map(|m| m.max(0.0));
    desc.iquat = q;
}

/// The rotation taking the z axis to unit vector `v` (the shortest one).
fn quat_z_to(v: Vec3) -> Quat {
    let z = [0.0, 0.0, 1.0];
    let c = dot(z, v);
    if c < -1.0 + 1e-12 {
        return [0.0, 1.0, 0.0, 0.0]; // half a turn about x
    }
    let axis = cross(z, v);
    // q = (1 + c, axis) normalized is the half-angle rotation from z to v.
    quat_normalize([1.0 + c, axis[0], axis[1], axis[2]])
}

fn unit(v: Vec3) -> Result<Vec3> {
    let n = dot(v, v).sqrt();
    if n < 1e-12 {
        return err("zero-length axis");
    }
    Ok(scale(v, 1.0 / n))
}

fn parse_num(s: &str) -> Result<f64> {
    s.trim()
        .parse()
        .map_err(|_| MjcfError(format!("'{s}' is not a number")))
}

fn nums(s: &str) -> Result<Vec<f64>> {
    s.split_whitespace().map(parse_num).collect()
}

fn vec3(s: &str) -> Result<Vec3> {
    <[f64; 3]>::try_from(nums(s)?).map_err(|_| MjcfError(format!("'{s}' needs 3 numbers")))
}

fn rgba4(s: &str) -> Result<[f32; 4]> {
    let v = nums(s)?;
    if v.len() != 4 {
        return err(format!("rgba '{s}' needs 4 numbers"));
    }
    Ok([v[0] as f32, v[1] as f32, v[2] as f32, v[3] as f32])
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::step;

    #[test]
    fn defaults_classes_and_frames() {
        let xml = r#"
<mujoco>
  <compiler angle="degree"/>
  <option timestep="0.001"/>
  <default>
    <joint damping="0.5"/>
    <default class="leg">
      <joint axis="0 1 0" range="-90 45" armature="0.02"/>
      <geom type="capsule" size="0.03"/>
    </default>
  </default>
  <worldbody>
    <geom type="plane" size="5 5 0.1" friction="0.7"/>
    <body name="torso" pos="0 0 1" euler="0 0 90">
      <freejoint name="root"/>
      <geom type="box" size="0.2 0.1 0.05"/>
      <body name="leg" childclass="leg" pos="0.2 0 0">
        <joint name="hip" pos="0 0 0.1"/>
        <geom fromto="0 0 0 0 0 -0.4"/>
      </body>
    </body>
  </worldbody>
  <actuator>
    <motor joint="hip" gear="20" ctrlrange="-1 1"/>
  </actuator>
  <keyframe><key name="home" qpos="0 0 0.8 1 0 0 0 0.3"/></keyframe>
</mujoco>"#;
        let m = load_mjcf(xml, None, &MjcfOptions::default()).unwrap();
        assert!(m.warnings.is_empty(), "{:?}", m.warnings);
        let model = &m.model;
        assert_eq!(
            (model.timestep, model.nq(), model.nv(), model.nu()),
            (0.001, 8, 7, 1)
        );
        assert_eq!(model.ground.unwrap().friction, 0.7);
        // The free body's pose is in qpos0: at z = 1, turned 90° about z.
        let s = std::f64::consts::FRAC_1_SQRT_2;
        let q0 = &model.qpos0;
        assert!(
            (q0[2] - 1.0).abs() < 1e-12 && (q0[3] - s).abs() < 1e-12 && (q0[6] - s).abs() < 1e-12
        );
        // The hinge got its class's axis, range (degrees → radians), armature, and the
        // main class's damping. Its pos moved the leg's frame up by 0.1.
        let hip = model.joint_id("hip").unwrap();
        assert_eq!(model.joints.axis[hip], [0.0, 1.0, 0.0]);
        let [lo, hi] = model.joints.range[hip].unwrap();
        assert!(
            (lo + std::f64::consts::FRAC_PI_2).abs() < 1e-12
                && (hi - std::f64::consts::FRAC_PI_4).abs() < 1e-12
        );
        let d = model.joints.dof_adr[hip];
        assert_eq!((model.dof_damping[d], model.dof_armature[d]), (0.5, 0.02));
        let leg = model.body_id("leg").unwrap();
        assert_eq!(model.bodies.pos[leg], [0.2, 0.0, 0.1]);
        // Capsule mass from density 1000, centred 0.3 below the new frame.
        let r: f64 = 0.03;
        let vol = std::f64::consts::PI * r * r * (0.4 + 4.0 / 3.0 * r);
        assert!((model.bodies.mass[leg] - 1000.0 * vol).abs() < 1e-9);
        assert!((model.bodies.ipos[leg][2] + 0.3).abs() < 1e-12);
        // Motor: torque = gear 20 × ctrl, ctrl clamped to ±1 (as MuJoCo).
        let a = &model.actuators;
        assert_eq!(
            (a.gear[0], a.gain[0], a.ctrlrange[0]),
            (20.0, [1.0, 0.0, 0.0], Some([-1.0, 1.0]))
        );
        // Collision spheres: 8 box corners, plus a row along the leg.
        assert!(model.spheres.body.iter().filter(|&&b| b == leg).count() >= 2);
        let mut data = Data::new(model);
        m.keyframe("home").unwrap().apply(&mut data);
        assert_eq!(data.qpos[7], 0.3);
        for _ in 0..100 {
            step(model, &mut data);
        }
        assert!(data.qpos.iter().all(|x| x.is_finite()));
    }

    #[test]
    fn euler_sequences_and_xyaxes() {
        // 90° about x, then about the new y (intrinsic "xyz"); and xyaxes for the same frame.
        let xml = r#"
<mujoco>
  <compiler angle="radian"/>
  <worldbody>
    <body name="a" euler="1.5707963267948966 1.5707963267948966 0"><joint/><geom size="0.1"/></body>
    <body name="b" xyaxes="0 1 0 0 0 1"><joint/><geom size="0.1"/></body>
    <body name="c" zaxis="1 0 0"><joint/><geom size="0.1"/></body>
  </worldbody>
</mujoco>"#;
        let m = load_mjcf(xml, None, &MjcfOptions::default()).unwrap().model;
        let ex = |b: &str, v: Vec3| quat_rotate(m.bodies.quat[m.body_id(b).unwrap()], v);
        let close = |a: Vec3, b: Vec3| (0..3).all(|k| (a[k] - b[k]).abs() < 1e-9);
        // Intrinsic x then y: local x ends up along world y, local y along world z.
        for v in [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]] {
            assert!(
                close(ex("a", v), ex("b", v)),
                "{v:?}: {:?} vs {:?}",
                ex("a", v),
                ex("b", v)
            );
        }
        assert!(close(ex("c", [0.0, 0.0, 1.0]), [1.0, 0.0, 0.0]));
    }

    #[test]
    fn includes_and_helpful_errors() {
        let dir = std::env::temp_dir().join(format!("gk_mjcf_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(
            dir.join("robot.xml"),
            r#"<mujoco><worldbody><body name="arm"><joint/><geom size="0.1"/></body></worldbody></mujoco>"#,
        )
        .unwrap();
        std::fs::write(
            dir.join("scene.xml"),
            r#"<mujoco><include file="robot.xml"/><worldbody><geom type="plane" size="1 1 1"/></worldbody></mujoco>"#,
        )
        .unwrap();
        let m = load_mjcf_file(dir.join("scene.xml"), &MjcfOptions::default()).unwrap();
        assert!(m.model.body_id("arm").is_some() && m.model.ground.is_some());
        std::fs::remove_dir_all(&dir).ok();

        let e = |x: &str| load_mjcf(x, None, &MjcfOptions::default()).unwrap_err().0;
        assert!(e("<robot/>").contains("<mujoco>"));
        assert!(
            e(r#"<mujoco><worldbody><body><joint/></body></worldbody></mujoco>"#)
                .contains("massless")
        );
        assert!(
            e(r#"<mujoco><actuator><motor joint="nope"/></actuator></mujoco>"#)
                .contains("unknown joint")
        );
    }
}
