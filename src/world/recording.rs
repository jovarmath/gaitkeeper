//! **Coming soon** (feature `planned`): recordings. Save a run to a file and play it back,
//! inspect it, or compare it with another (what Rerun's `.rrd` files did before the
//! studio replaced Rerun).
//!
//! Plan: a recording is the model (as MJCF or a compact binary) plus, per frame, the
//! state (`qpos`, `qvel`, `act`, `ctrl`, `time`, mocap poses) and optionally sensor
//! readings and contacts, compressed. Any frame can be restored into a `Data` exactly, so
//! a recording can be resumed, not just watched. The studio opens recordings
//! (`gaitkeeper run.gkrec`) with the same plots and rewind; training can record
//! episodes of interest (falls, best returns) for later viewing.
//!
//! ```no_run
//! use gaitkeeper::prelude::*;
//! use gaitkeeper::world::recording::{Recorder, Recording};
//! let model = gaitkeeper::models::pendulum_chain(2, 1e-3);
//! let mut data = Data::new(&model);
//! let mut rec = Recorder::new(&model);
//! for _ in 0..1000 {
//!     step(&model, &mut data);
//!     rec.push(&data);
//! }
//! rec.save("swing.gkrec")?;
//!
//! let back = Recording::load("swing.gkrec")?;
//! back.restore(500, &mut data); // half a second in, exactly
//! # Ok::<(), String>(())
//! ```

use crate::{Data, Model};

/// Collects frames while a simulation runs.
pub struct Recorder {
    _private: (),
}

impl Recorder {
    /// **Coming soon.** Start recording runs of `model`.
    pub fn new(model: &Model) -> Self {
        let _ = model;
        crate::planned::not_yet("Recorder::new")
    }

    /// **Coming soon.** Add `data`'s state as the next frame.
    pub fn push(&mut self, data: &Data) {
        let _ = data;
        crate::planned::not_yet("Recorder::push")
    }

    /// **Coming soon.** Write everything recorded so far.
    pub fn save(&self, path: &str) -> Result<(), String> {
        let _ = path;
        crate::planned::not_yet("Recorder::save")
    }
}

/// A recording read back from a file.
#[non_exhaustive]
pub struct Recording {
    pub model: Model,
}

impl Recording {
    /// **Coming soon.**
    pub fn load(path: &str) -> Result<Self, String> {
        let _ = path;
        crate::planned::not_yet("Recording::load")
    }

    /// **Coming soon.** How many frames it holds.
    pub fn len(&self) -> usize {
        crate::planned::not_yet("Recording::len")
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// **Coming soon.** Put frame `frame`'s state into `data`, exactly.
    pub fn restore(&self, frame: usize, data: &mut Data) {
        let _ = (frame, data);
        crate::planned::not_yet("Recording::restore")
    }
}
