//! **Coming soon** (feature `planned`): MuJoCo's `<option><flag>` switches (`mjtDisableBit`,
//! `mjtEnableBit`), contact parameter overrides, and how two surfaces' friction and
//! softness mix (`fricmix`, `solmix`). `eulerdamp` exists already (`Model::euler_damping`).

use crate::physics::model::Model;

/// Every switch of MuJoCo's `<flag>`, with MuJoCo's defaults (`Default`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Flags {
    // On by default (MuJoCo's disable bits).
    pub constraint: bool,
    pub equality: bool,
    pub frictionloss: bool,
    pub limit: bool,
    pub contact: bool,
    pub spring: bool,
    pub damper: bool,
    pub gravity: bool,
    pub clampctrl: bool,
    pub warmstart: bool,
    /// No contacts between a body and its parent.
    pub filterparent: bool,
    pub actuation: bool,
    /// Keep `solref` time constants at least two timesteps.
    pub refsafe: bool,
    pub sensor: bool,
    /// Bounding-volume filtering of geom pairs inside two bodies.
    pub midphase: bool,
    /// Reset `Data` when the state goes bad (NaN, huge values).
    pub autoreset: bool,
    pub nativeccd: bool,
    /// Find constraint islands and solve them separately.
    pub island: bool,
    pub multiccd: bool,
    // Off by default (MuJoCo's enable bits).
    /// Use `ContactOverride` for every contact.
    pub override_contacts: bool,
    /// Compute potential and kinetic energy every step.
    pub energy: bool,
    /// Compare forward and inverse dynamics every step (solver statistics).
    pub fwdinv: bool,
    /// Discrete-time inverse dynamics (see `inverse_discrete`).
    pub invdiscrete: bool,
    /// Let bodies at rest sleep (`physics::sleep`).
    pub sleep: bool,
    /// Exact diagonal of the constraint inertia (instead of MuJoCo's approximation).
    pub diagexact: bool,
    /// IPC flex contact in the discrete integrator.
    pub ipc: bool,
    /// Speculative contacts: found before shapes touch, from their velocities.
    pub speculative: bool,
}

impl Default for Flags {
    fn default() -> Self {
        Self {
            constraint: true,
            equality: true,
            frictionloss: true,
            limit: true,
            contact: true,
            spring: true,
            damper: true,
            gravity: true,
            clampctrl: true,
            warmstart: true,
            filterparent: true,
            actuation: true,
            refsafe: true,
            sensor: true,
            midphase: true,
            autoreset: true,
            nativeccd: true,
            island: true,
            multiccd: false,
            override_contacts: false,
            energy: false,
            fwdinv: false,
            invdiscrete: false,
            sleep: false,
            diagexact: false,
            ipc: false,
            speculative: false,
        }
    }
}

/// Contact parameters used for every contact when `Flags::override_contacts` is on
/// (MuJoCo's `o_margin`, `o_solref`, `o_solimp`, `o_friction`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ContactOverride {
    pub margin: f64,
    pub solref: [f64; 2],
    pub solimp: [f64; 5],
    pub friction: [f64; 5],
}

/// How two surfaces' friction coefficients combine (MuJoCo's `fricmix`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum FrictionMix {
    /// The larger (MuJoCo's default; what gaitkeeper does now).
    #[default]
    Max,
    Geometric,
    Min,
}

/// How two surfaces' softness combines (MuJoCo's `solmix`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SoftnessMix {
    /// Weighted average (MuJoCo's default; what gaitkeeper does now).
    #[default]
    Average,
    /// As two springs in series: the softer dominates.
    Series,
}

impl Model {
    /// **Coming soon.** The model's switches.
    pub fn flags(&self) -> Flags {
        crate::planned::not_yet("Model::flags")
    }
    /// **Coming soon.** Change them.
    pub fn set_flags(&mut self, flags: Flags) {
        let _ = flags;
        crate::planned::not_yet("Model::set_flags")
    }
    /// **Coming soon.**
    pub fn set_contact_override(&mut self, o: ContactOverride) {
        let _ = o;
        crate::planned::not_yet("Model::set_contact_override")
    }
    /// **Coming soon.**
    pub fn set_mixing(&mut self, friction: FrictionMix, softness: SoftnessMix) {
        let _ = (friction, softness);
        crate::planned::not_yet("Model::set_mixing")
    }
}
