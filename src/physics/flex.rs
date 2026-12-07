//! **Coming soon** (feature `planned`): soft bodies. Cables and rods, cloth and membranes,
//! soft solids: MuJoCo's `<flexcomp>`, `<composite type="cable">` and the elasticity
//! plugins' physics.
//!
//! Plan:
//! - **Cables** first: a chain of rigid segments (bodies with ball joints, as MuJoCo's
//!   cable composite) with bending and twisting stiffness from Young's and shear moduli
//!   (discrete elastic rods). No new kind of state: they are ordinary bodies and joints, so
//!   they work with every solver, sensor and the GPU batch.
//! - **Flex** next: vertices as point masses (each a body with three slide joints, as
//!   MuJoCo), with elements (edges, triangles, tetrahedra) between them: edge springs or
//!   edge equality constraints, linear-elastic (St. Venant–Kirchhoff) membranes and solids,
//!   bending of shells, and flex–geom and flex–flex contact.
//! - MJCF `<flexcomp>`, `<composite>`, `<flex>` and `<deformable>` read into these.
//! - Checked against MuJoCo as everything else (`tests/mujoco_match.rs`).
//!
//! ```no_run
//! use gaitkeeper::{Model, WORLD, physics::flex::{CableDesc, CablePin}};
//! let mut model = Model::new(0.002);
//! let cable = model.add_cable("rope", WORLD, CableDesc {
//!     count: 40,
//!     length: 1.0,
//!     pos: [0.0, 0.0, 1.0],
//!     pin: CablePin::First,
//!     ..Default::default()
//! });
//! assert_eq!(cable.bodies.len(), 40);
//! ```

use crate::math::Vec3;
use crate::physics::data::Data;
use crate::physics::model::Model;

/// Which ends of a cable are fixed to its parent.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum CablePin {
    /// Free at both ends.
    None,
    /// The first segment is welded to the parent (a hanging rope).
    #[default]
    First,
    /// Both ends fixed (a cable strung between two points).
    Both,
}

/// A cable or rod: `count` rigid segments in a row along the local x axis.
#[derive(Debug, Clone, PartialEq)]
pub struct CableDesc {
    pub count: usize,
    /// Total length (m).
    pub length: f64,
    /// Radius of each segment (m): collision capsules, and the bending section.
    pub radius: f64,
    /// Total mass (kg).
    pub mass: f64,
    /// Young's modulus (Pa): bending stiffness.
    pub young: f64,
    /// Shear modulus (Pa): twisting stiffness.
    pub shear: f64,
    /// Damping of bending and twisting.
    pub damping: f64,
    /// Whether the segments twist (false: bending only, as MuJoCo's `twist="false"`).
    pub twist: bool,
    pub pin: CablePin,
    /// Where the first segment starts and which way it points, in the parent's frame.
    pub pos: Vec3,
    pub quat: [f64; 4],
}

impl Default for CableDesc {
    fn default() -> Self {
        Self {
            count: 20,
            length: 1.0,
            radius: 0.005,
            mass: 0.1,
            young: 1e6,
            shear: 1e6,
            damping: 0.0,
            twist: true,
            pin: CablePin::First,
            pos: [0.0; 3],
            quat: [1.0, 0.0, 0.0, 0.0],
        }
    }
}

/// What `add_cable` made: one body and one joint per segment, first to last.
#[derive(Debug, Clone, PartialEq)]
pub struct Cable {
    pub bodies: Vec<usize>,
    pub joints: Vec<usize>,
}

/// How many dimensions a flex's elements have.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FlexDim {
    /// Edges: strings, nets.
    Line,
    /// Triangles: cloth, membranes, shells.
    Surface,
    /// Tetrahedra: soft solids.
    Volume,
}

/// A soft body: point masses (vertices) joined by elements.
#[derive(Debug, Clone, PartialEq)]
pub struct FlexDesc {
    pub dim: FlexDim,
    /// Vertex positions in the parent's frame.
    pub vertices: Vec<Vec3>,
    /// Elements: 2 (Line), 3 (Surface) or 4 (Volume) vertex indices each.
    pub elements: Vec<Vec<usize>>,
    /// Total mass, spread over the vertices (kg).
    pub mass: f64,
    /// Collision radius around every vertex and element (m).
    pub radius: f64,
    /// Linear elasticity: Young's modulus (Pa) and Poisson's ratio; 0 for none.
    pub young: f64,
    pub poisson: f64,
    pub damping: f64,
    /// Shell thickness for Surface flexes (m).
    pub thickness: f64,
    /// Keep every edge's length with an equality constraint (MuJoCo's `<edge equality>`).
    pub edge_equality: bool,
    /// Vertices fixed to the parent.
    pub pinned: Vec<usize>,
    /// Whether its elements touch each other.
    pub self_collide: bool,
}

impl Default for FlexDesc {
    fn default() -> Self {
        Self {
            dim: FlexDim::Surface,
            vertices: Vec::new(),
            elements: Vec::new(),
            mass: 1.0,
            radius: 0.005,
            young: 0.0,
            poisson: 0.0,
            damping: 0.0,
            thickness: 0.001,
            edge_equality: false,
            pinned: Vec::new(),
            self_collide: false,
        }
    }
}

impl FlexDesc {
    /// A regular grid of `count` vertices `spacing` apart, centred on the origin
    /// (MuJoCo's `<flexcomp type="grid">`): a line, a sheet of triangles, or a block of
    /// tetrahedra, by `dim`.
    pub fn grid(dim: FlexDim, count: [usize; 3], spacing: [f64; 3]) -> Self {
        let _ = (dim, count, spacing);
        crate::planned::not_yet("FlexDesc::grid")
    }
}

impl Model {
    /// **Coming soon.** Add a cable of `desc.count` segments under `parent`.
    pub fn add_cable(&mut self, name: &str, parent: usize, desc: CableDesc) -> Cable {
        let _ = (name, parent, desc);
        crate::planned::not_yet("Model::add_cable")
    }

    /// **Coming soon.** Add a soft body under `parent`. Returns its index.
    pub fn add_flex(&mut self, name: &str, parent: usize, desc: FlexDesc) -> usize {
        let _ = (name, parent, desc);
        crate::planned::not_yet("Model::add_flex")
    }
}

/// **Coming soon.** Where flex `flex`'s vertices are (world frame), at `data`'s positions.
pub fn flex_vertices(model: &Model, data: &Data, flex: usize) -> Vec<Vec3> {
    let _ = (model, data, flex);
    crate::planned::not_yet("flex_vertices")
}
