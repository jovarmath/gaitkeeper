//! gaitkeeper: a robot simulator and training stack in Rust, matching MuJoCo's physics.
//!
//! The crate in layers, each using only the ones above it:
//!
//! | module | what it does |
//! |---|---|
//! | [`math`] | vectors, quaternions, small matrices |
//! | [`physics`] | the `Model`, its `Data`, and `step`: kinematics, actuators, tendons, the constraint solver, sensors |
//! | [`collision`] | where things touch: broadphase, MuJoCo's narrowphase, convex meshes, heightfields |
//! | [`io`] | robots from MJCF and URDF files |
//! | [`world`] | terrain and objects around a robot, a text scene format, a live `Sandbox` |
//! | [`models`] | built-in robots for tests and examples |
//! | [`train`] | batched simulation, RL environments and tasks, domain randomization, sensor and motor realism, PPO, policy export |
//! | [`ui`] | the studio app, the Rerun viewer (features `studio`, `viz`, `gui`) |
//!
//! The common types are at the root (`gaitkeeper::Model`, `gaitkeeper::step`, ...), and
//! `use gaitkeeper::prelude::*` brings in what most programs need. Tutorials are in
//! `docs/tutorial/`.
//!
//! ```
//! use gaitkeeper::prelude::*;
//! let model = gaitkeeper::models::pendulum_chain(2, 1e-3);
//! let mut data = Data::new(&model);
//! data.qpos[0] = 0.5;
//! for _ in 0..1000 {
//!     step(&model, &mut data); // one second
//! }
//! assert!(data.time > 0.999);
//! ```

pub mod collision;
pub mod io;
pub mod math;
pub mod models;
pub mod physics;
pub mod train;
pub mod ui;
pub mod world;

pub use physics::data::Data;
pub use physics::dynamics::{energy, forward, step};
pub use physics::model::{
    ActuatorDesc, ActuatorDyn, ActuatorKind, BodyDesc, GeomShape, GroundContact, Integrator,
    JointKind, Model, Solver, Surface, Transmission, VisualShape, WORLD,
};
pub use train::batch::{BatchSim, CpuBatch};

/// What most programs need: `use gaitkeeper::prelude::*;`.
pub mod prelude {
    pub use crate::io::mjcf::{MjcfOptions, load_mjcf_file};
    pub use crate::io::urdf::{UrdfOptions, load_urdf_file};
    pub use crate::train::envs::{Ctx, Outcome, Rng, Task, VecEnv};
    pub use crate::train::policy::Policy;
    pub use crate::train::randomize::Randomization;
    pub use crate::train::realism::Realism;
    pub use crate::{
        ActuatorKind, BatchSim, BodyDesc, CpuBatch, Data, GroundContact, JointKind, Model, WORLD,
        forward, step,
    };
}

/// The tutorial chapters (`docs/tutorial/`): `cargo test` compiles and runs their code.
#[cfg(doctest)]
mod tutorial {
    #[doc = include_str!("../docs/tutorial/README.md")]
    struct Index;
    #[doc = include_str!("../docs/tutorial/01-first-simulation.md")]
    struct FirstSimulation;
    #[doc = include_str!("../docs/tutorial/02-robots-from-files.md")]
    struct RobotsFromFiles;
    #[doc = include_str!("../docs/tutorial/03-worlds.md")]
    struct Worlds;
    #[doc = include_str!("../docs/tutorial/04-tasks.md")]
    struct Tasks;
    #[cfg(feature = "rl")]
    #[doc = include_str!("../docs/tutorial/05-training.md")]
    struct Training;
    #[doc = include_str!("../docs/tutorial/06-sim-to-real.md")]
    struct SimToReal;
}
