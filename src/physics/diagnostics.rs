//! **Coming soon** (feature `planned`): what went wrong and where the time went (MuJoCo's
//! `mjWARN_*` counters, `mjTIMER_*` timers and solver statistics in `mjData`).

use crate::physics::data::Data;

/// Problems MuJoCo counts (`mjtWarning`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Warning {
    /// A body's inertia is not physical.
    Inertia,
    /// More contacts than there is room for.
    ContactFull,
    /// More constraint rows than there is room for.
    ConstraintFull,
    /// NaN or huge values in qpos, qvel, qacc or ctrl (with `Flags::autoreset`, the state
    /// was reset).
    BadQpos,
    BadQvel,
    BadQacc,
    BadCtrl,
}

/// Pipeline stages MuJoCo times (`mjtTimer`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Timer {
    Step,
    Forward,
    Inverse,
    Position,
    Velocity,
    Actuation,
    Constraint,
    Advance,
    Kinematics,
    Inertia,
    Collision,
    MakeConstraint,
    Project,
    Broadphase,
    Narrowphase,
}

/// **Coming soon.** How often each warning happened, and the step of its last time.
pub fn warnings(data: &Data) -> Vec<(Warning, usize, usize)> {
    let _ = data;
    crate::planned::not_yet("warnings")
}

/// **Coming soon.** Total seconds and calls per stage (timing on: `Data::set_timing`).
pub fn timers(data: &Data) -> Vec<(Timer, f64, usize)> {
    let _ = data;
    crate::planned::not_yet("timers")
}

/// **Coming soon.** The constraint solver's last run: per iteration, the improvement,
/// gradient, line-search steps and active rows (MuJoCo's `mjSolverStat`).
pub fn solver_stats(data: &Data) -> Vec<[f64; 6]> {
    let _ = data;
    crate::planned::not_yet("solver_stats")
}
