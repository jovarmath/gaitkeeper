//! Learning to control a robot, and taking the result to hardware.
//!
//! - `batch`: many copies of a world stepped together (`CpuBatch`; `gpu::GpuBatch` with
//!   feature `gpu`).
//! - `envs`: the reinforcement-learning loop around them: a `Task` says what to observe,
//!   how actions drive the motors and what is rewarded; `VecEnv` runs it.
//! - `tasks`: ready-made tasks (`tasks::walk`).
//! - `randomize` and `realism`: train on varied robots, noisy sensors and late commands,
//!   so the policy survives the move to a real robot.
//! - `rl`: PPO (feature `rl`).
//! - `policy`: the trained policy on its own, for a robot (pure Rust or ONNX).

pub mod batch;
pub mod envs;
#[cfg(feature = "gpu")]
pub mod gpu;
pub mod policy;
pub mod randomize;
pub mod realism;
#[cfg(feature = "rl")]
pub mod rl;
pub mod tasks;
