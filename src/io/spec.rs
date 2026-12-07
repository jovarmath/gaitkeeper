//! **Coming soon** (feature `planned`): editing a model as a tree and compiling it again
//! (MuJoCo's `mjSpec`, the `mjs_*` functions, `mj_compile`, `mj_recompile`, `mjs_attach`).
//!
//! A `Spec` is what an MJCF file says, before compiling: bodies in a tree, defaults,
//! assets, actuators, sensors. Load one from MJCF or start empty, add, find, change,
//! delete or attach whole models, then `compile` it into a `Model`, or `recompile` to keep
//! a running simulation's state across the change. Attributes are set by their MJCF names,
//! so everything MJCF can say, a `Spec` can say.
//!
//! ```no_run
//! use gaitkeeper::io::spec::{ObjectKind, Spec};
//! let mut spec = Spec::from_mjcf_file("unitree_go2/scene.xml")?;
//! let gripper = Spec::from_mjcf_file("robotiq_2f85/2f85.xml")?;
//! let base = spec.find(ObjectKind::Body, "base").unwrap();
//! let arm = spec.add_body(base, "arm")?;
//! spec.set(arm, "pos", "0 0 0.1")?;
//! let geom = spec.add(arm, ObjectKind::Geom, "arm_link")?;
//! spec.set(geom, "type", "capsule")?;
//! spec.set(geom, "fromto", "0 0 0 0 0 0.3")?;
//! spec.set(geom, "size", "0.02")?;
//! spec.attach(&gripper, arm, "gripper/")?;
//! let compiled = spec.compile()?;
//! let model = compiled.model;
//! std::fs::write("go2_with_arm.xml", spec.to_mjcf()).unwrap();
//! # let _ = model;
//! # Ok::<(), String>(())
//! ```

use crate::io::mjcf::Mjcf;
use crate::physics::data::Data;
use crate::physics::model::Model;

/// Kinds of things in a model (MuJoCo's `mjtObj`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ObjectKind {
    Body,
    Frame,
    Joint,
    Geom,
    Site,
    Camera,
    Light,
    Flex,
    Mesh,
    Skin,
    HField,
    Texture,
    Material,
    Pair,
    Exclude,
    Equality,
    Tendon,
    Actuator,
    Sensor,
    Numeric,
    Text,
    Tuple,
    Key,
    Plugin,
    Default,
}

/// One element of a spec.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Element {
    pub kind: ObjectKind,
    id: usize,
}

/// Ready-made settings for an actuator (MuJoCo's `mjs_setTo*`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ActuatorPreset {
    Motor,
    Position {
        kp: f64,
        kv: f64,
        dampratio: Option<f64>,
        timeconst: f64,
    },
    IntVelocity {
        kp: f64,
        kv: f64,
    },
    Velocity {
        kv: f64,
    },
    Damper {
        kv: f64,
    },
    Cylinder {
        timeconst: f64,
        bias: [f64; 3],
        area: f64,
    },
    Muscle {
        timeconst: [f64; 2],
        range: [f64; 2],
        force: f64,
        scale: f64,
    },
    Adhesion {
        gain: f64,
    },
    DcMotor,
    Pid {
        kp: f64,
        ki: f64,
        kd: f64,
    },
    Orientation {
        kp: f64,
        kv: f64,
    },
}

/// An editable model.
#[derive(Debug, Clone, Default)]
pub struct Spec {
    _private: (),
}

#[allow(unused_variables)]
impl Spec {
    /// **Coming soon.** An empty model: just the world body.
    pub fn new() -> Self {
        crate::planned::not_yet("Spec::new")
    }
    /// **Coming soon.** From MJCF text; `dir` is where its files are.
    pub fn from_mjcf(xml: &str, dir: Option<&std::path::Path>) -> Result<Self, String> {
        crate::planned::not_yet("Spec::from_mjcf")
    }
    /// **Coming soon.**
    pub fn from_mjcf_file(path: &str) -> Result<Self, String> {
        crate::planned::not_yet("Spec::from_mjcf_file")
    }
    /// **Coming soon.** As MJCF text (`mj_saveXMLString`).
    pub fn to_mjcf(&self) -> String {
        crate::planned::not_yet("Spec::to_mjcf")
    }
    /// **Coming soon.** Into a model (`mj_compile`).
    pub fn compile(&self) -> Result<Mjcf, String> {
        crate::planned::not_yet("Spec::compile")
    }
    /// **Coming soon.** Into a model, carrying a running simulation's state over by name
    /// (`mj_recompile`): change a robot while it runs.
    pub fn recompile(&self, model: &Model, data: &Data) -> Result<(Model, Data), String> {
        crate::planned::not_yet("Spec::recompile")
    }
    /// **Coming soon.** The world body.
    pub fn world(&self) -> Element {
        crate::planned::not_yet("Spec::world")
    }
    /// **Coming soon.** A body under `parent` (a body or a frame).
    pub fn add_body(&mut self, parent: Element, name: &str) -> Result<Element, String> {
        crate::planned::not_yet("Spec::add_body")
    }
    /// **Coming soon.** Any other element: joints, geoms, sites, cameras, lights and frames
    /// under a body; actuators, sensors, tendons, equalities, pairs, excludes, assets,
    /// custom data, keyframes and defaults at the top (pass `world()`).
    pub fn add(
        &mut self,
        parent: Element,
        kind: ObjectKind,
        name: &str,
    ) -> Result<Element, String> {
        crate::planned::not_yet("Spec::add")
    }
    /// **Coming soon.** Set an attribute by its MJCF name and text (`mjs_set*`).
    pub fn set(&mut self, el: Element, attribute: &str, value: &str) -> Result<(), String> {
        crate::planned::not_yet("Spec::set")
    }
    /// **Coming soon.** An attribute's value as MJCF text, if set (`mjs_get*`).
    pub fn get(&self, el: Element, attribute: &str) -> Option<String> {
        crate::planned::not_yet("Spec::get")
    }
    /// **Coming soon.** Configure an actuator as one of MJCF's shortcuts (`mjs_setTo*`).
    pub fn set_actuator(&mut self, el: Element, preset: ActuatorPreset) -> Result<(), String> {
        crate::planned::not_yet("Spec::set_actuator")
    }
    /// **Coming soon.** Give an element a default class (`mjs_setDefault`).
    pub fn set_class(&mut self, el: Element, class: &str) -> Result<(), String> {
        crate::planned::not_yet("Spec::set_class")
    }
    /// **Coming soon.** By kind and name (`mjs_findElement`, `mjs_findBody`).
    pub fn find(&self, kind: ObjectKind, name: &str) -> Option<Element> {
        crate::planned::not_yet("Spec::find")
    }
    /// **Coming soon.** Its name.
    pub fn name(&self, el: Element) -> String {
        crate::planned::not_yet("Spec::name")
    }
    /// **Coming soon.** Its parent body or frame (`mjs_getParent`).
    pub fn parent(&self, el: Element) -> Option<Element> {
        crate::planned::not_yet("Spec::parent")
    }
    /// **Coming soon.** Its children of a kind, in order (`mjs_firstChild`, `mjs_nextChild`).
    pub fn children(&self, el: Element, kind: ObjectKind) -> Vec<Element> {
        crate::planned::not_yet("Spec::children")
    }
    /// **Coming soon.** Every element of a kind (`mjs_firstElement`, `mjs_nextElement`).
    pub fn elements(&self, kind: ObjectKind) -> Vec<Element> {
        crate::planned::not_yet("Spec::elements")
    }
    /// **Coming soon.** Remove it, and everything under it (`mjs_delete`).
    pub fn delete(&mut self, el: Element) -> Result<(), String> {
        crate::planned::not_yet("Spec::delete")
    }
    /// **Coming soon.** Copy `other`'s world (bodies, and the assets, defaults, actuators,
    /// sensors... that go with them) under `at`, names prefixed (`mjs_attach`). Returns the
    /// frame holding it.
    pub fn attach(&mut self, other: &Spec, at: Element, prefix: &str) -> Result<Element, String> {
        crate::planned::not_yet("Spec::attach")
    }
    /// **Coming soon.** Turn a body into a frame, merging it into its parent
    /// (`mjs_bodyToFrame`).
    pub fn body_to_frame(&mut self, body: Element) -> Result<Element, String> {
        crate::planned::not_yet("Spec::body_to_frame")
    }
    /// **Coming soon.** Merge bodies without joints into their parents
    /// (`mjs_fuseStatic`).
    pub fn fuse_static(&mut self) {
        crate::planned::not_yet("Spec::fuse_static")
    }
    /// **Coming soon.** Drop what is only drawn (`mjs_discardVisual`).
    pub fn discard_visual(&mut self) {
        crate::planned::not_yet("Spec::discard_visual")
    }
    /// **Coming soon.** Merge identical assets (`mjs_dedupAssets`).
    pub fn dedup_assets(&mut self) {
        crate::planned::not_yet("Spec::dedup_assets")
    }
    /// **Coming soon.** Compiler settings (`<compiler>`) by attribute name.
    pub fn set_compiler(&mut self, attribute: &str, value: &str) -> Result<(), String> {
        crate::planned::not_yet("Spec::set_compiler")
    }
    /// **Coming soon.** Simulation options (`<option>`, `<size>`, `<visual>`,
    /// `<statistic>`) by section and attribute name.
    pub fn set_option(
        &mut self,
        section: &str,
        attribute: &str,
        value: &str,
    ) -> Result<(), String> {
        crate::planned::not_yet("Spec::set_option")
    }
}
