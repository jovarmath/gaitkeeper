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
//! | [`ui`] | the studio app (feature `studio`) |
//!
//! The common types are at the root (`gaitkeeper::Model`, `gaitkeeper::step`, ...), and
//! `use gaitkeeper::prelude::*` brings in what most programs need. The book, `docs/book/`,
//! teaches it chapter by chapter (`mdbook serve docs/book`).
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
pub mod nav;
pub mod physics;
#[cfg(feature = "planned")]
mod planned;
pub mod train;
pub mod ui;
pub mod world;

pub use physics::data::Data;
pub use physics::dynamics::{energy, forward, inverse, step};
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

/// The book (`docs/book/`): `cargo test` compiles and runs the code in every chapter.
#[cfg(doctest)]
mod book {
    #[doc = include_str!("../docs/book/src/introduction.md")]
    struct Introduction;
    #[doc = include_str!("../docs/book/src/getting-started.md")]
    struct GettingStarted;
    #[doc = include_str!("../docs/book/src/ch01-first-simulation.md")]
    struct FirstSimulation;
    #[doc = include_str!("../docs/book/src/ch02-robots-from-files.md")]
    struct RobotsFromFiles;
    #[doc = include_str!("../docs/book/src/ch03-worlds.md")]
    struct Worlds;
    #[doc = include_str!("../docs/book/src/ch04-contact.md")]
    struct Contact;
    #[doc = include_str!("../docs/book/src/ch05-sensors-and-cameras.md")]
    struct SensorsAndCameras;
    #[doc = include_str!("../docs/book/src/ch06-studio.md")]
    struct Studio;
    #[doc = include_str!("../docs/book/src/ch07-tasks.md")]
    struct Tasks;
    #[cfg(feature = "rl")]
    #[doc = include_str!("../docs/book/src/ch08-training.md")]
    struct Training;
    #[doc = include_str!("../docs/book/src/ch09-sim-to-real.md")]
    struct SimToReal;
    #[doc = include_str!("../docs/book/src/ch10-control.md")]
    struct Control;
    #[doc = include_str!("../docs/book/src/ch14-lidar-slam-navigation.md")]
    struct LidarSlamNavigation;
    #[doc = include_str!("../docs/book/src/ch11-how-it-works.md")]
    struct HowItWorks;
    #[doc = include_str!("../docs/book/src/ch12-mujoco.md")]
    struct MatchingMujoco;
    #[cfg(feature = "planned")]
    #[doc = include_str!("../docs/book/src/ch13-roadmap.md")]
    struct Roadmap;
    #[doc = include_str!("../docs/book/src/appendix-commands.md")]
    struct Commands;
    #[doc = include_str!("../docs/book/src/appendix-mujoco-api.md")]
    struct MujocoApi;
    #[doc = include_str!("../docs/book/src/appendix-mujoco-model.md")]
    struct MujocoModel;
}
