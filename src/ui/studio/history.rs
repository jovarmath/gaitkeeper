//! The last seconds of a simulation, for plots and for rewinding.
//!
//! The simulation thread records a `Frame` every `period` of simulated time; the window
//! plots any recorded quantity over time and can put the world back at any frame.
//! History is cleared when time goes backwards (a reset) or the model is rebuilt.

use crate::{Data, Model};
use std::collections::VecDeque;

/// The state and readings at one moment.
#[derive(Debug, Clone, PartialEq)]
pub struct Frame {
    pub time: f64,
    pub qpos: Vec<f64>,
    pub qvel: Vec<f64>,
    pub act: Vec<f64>,
    pub ctrl: Vec<f64>,
    pub actuator_force: Vec<f64>,
    pub sensordata: Vec<f64>,
    pub ten_length: Vec<f64>,
    pub mocap_pos: Vec<[f64; 3]>,
    pub mocap_quat: Vec<[f64; 4]>,
    pub actuator_play: Vec<f64>,
    /// Kinetic and potential energy.
    pub energy: [f64; 2],
}

impl Frame {
    pub fn of(model: &Model, data: &Data) -> Self {
        let (k, p) = crate::energy(model, data);
        Self {
            time: data.time,
            qpos: data.qpos.clone(),
            qvel: data.qvel.clone(),
            act: data.act.clone(),
            ctrl: data.ctrl.clone(),
            actuator_force: data.actuator_force.clone(),
            sensordata: data.sensordata.clone(),
            ten_length: data.ten_length.clone(),
            mocap_pos: data.mocap_pos.clone(),
            mocap_quat: data.mocap_quat.clone(),
            actuator_play: data.actuator_play.clone(),
            energy: [k, p],
        }
    }

    /// Put `data` back in this frame's state (positions and the rest are recomputed by the
    /// next `forward` or `step`).
    pub fn restore(&self, data: &mut Data) {
        data.time = self.time;
        data.qpos.copy_from_slice(&self.qpos);
        data.qvel.copy_from_slice(&self.qvel);
        data.act.copy_from_slice(&self.act);
        data.ctrl.copy_from_slice(&self.ctrl);
        data.mocap_pos.copy_from_slice(&self.mocap_pos);
        data.mocap_quat.copy_from_slice(&self.mocap_quat);
        data.actuator_play.copy_from_slice(&self.actuator_play);
        data.qacc_warmstart.fill(0.0);
    }
}

/// Something to plot: one number per frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Series {
    Kinetic,
    Potential,
    Total,
    Qpos(usize),
    Qvel(usize),
    Ctrl(usize),
    Force(usize),
    Sensor(usize),
    Tendon(usize),
}

impl Series {
    /// Its value in `f`, if the frame has it.
    pub fn value(self, f: &Frame) -> Option<f64> {
        match self {
            Series::Kinetic => Some(f.energy[0]),
            Series::Potential => Some(f.energy[1]),
            Series::Total => Some(f.energy[0] + f.energy[1]),
            Series::Qpos(i) => f.qpos.get(i).copied(),
            Series::Qvel(i) => f.qvel.get(i).copied(),
            Series::Ctrl(i) => f.ctrl.get(i).copied(),
            Series::Force(i) => f.actuator_force.get(i).copied(),
            Series::Sensor(i) => f.sensordata.get(i).copied(),
            Series::Tendon(i) => f.ten_length.get(i).copied(),
        }
    }
}

pub struct History {
    frames: VecDeque<Frame>,
    /// Simulated seconds between frames.
    pub period: f64,
    /// Simulated seconds kept.
    pub span: f64,
    version: u64,
}

impl History {
    pub fn new(period: f64, span: f64) -> Self {
        Self {
            frames: VecDeque::new(),
            period,
            span,
            version: u64::MAX,
        }
    }

    /// Record `data` if a frame is due. `version` is the sandbox's model version: a
    /// rebuilt model starts a new history (its sizes may differ).
    pub fn record(&mut self, model: &Model, data: &Data, version: u64) {
        if version != self.version
            || self
                .frames
                .back()
                .is_some_and(|f| data.time < f.time - 1e-12)
        {
            self.frames.clear();
            self.version = version;
        }
        if let Some(last) = self.frames.back()
            && data.time < last.time + self.period - 1e-9
        {
            return;
        }
        self.frames.push_back(Frame::of(model, data));
        while self
            .frames
            .front()
            .is_some_and(|f| data.time - f.time > self.span)
        {
            self.frames.pop_front();
        }
    }

    pub fn frames(&self) -> &VecDeque<Frame> {
        &self.frames
    }

    /// The first and last recorded times.
    pub fn range(&self) -> Option<[f64; 2]> {
        Some([self.frames.front()?.time, self.frames.back()?.time])
    }

    /// The last frame at or before `time`.
    pub fn at(&self, time: f64) -> Option<&Frame> {
        let k = self.frames.partition_point(|f| f.time <= time + 1e-12);
        self.frames.get(k.checked_sub(1)?)
    }

    /// Forget everything after `time` (the world was rewound there and goes on anew).
    pub fn cut_after(&mut self, time: f64) {
        while self.frames.back().is_some_and(|f| f.time > time + 1e-12) {
            self.frames.pop_back();
        }
    }

    pub fn clear(&mut self) {
        self.frames.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pendulum() -> (Model, Data) {
        let m = crate::models::pendulum_chain(1, 1e-3);
        let mut d = Data::new(&m);
        d.qpos[0] = 1.0;
        (m, d)
    }

    #[test]
    fn records_every_period_and_keeps_the_span() {
        let (m, mut d) = pendulum();
        let mut h = History::new(0.01, 0.5);
        for _ in 0..1000 {
            h.record(&m, &d, 0);
            crate::step(&m, &mut d);
        }
        let [t0, t1] = h.range().unwrap();
        assert!((t1 - 0.99).abs() < 1e-6, "{t1}");
        assert!(t1 - t0 <= 0.5 + 1e-9 && t1 - t0 > 0.48, "{t0} {t1}");
        assert!(
            (h.frames().len() as i64 - 50).abs() <= 1,
            "{}",
            h.frames().len()
        );
        // Energy is recorded and nearly kept.
        let e = |f: &Frame| Series::Total.value(f).unwrap();
        assert!((e(&h.frames()[0]) - e(h.frames().back().unwrap())).abs() < 0.05);
    }

    #[test]
    fn rewinding_replays_the_same_motion() {
        let (m, mut d) = pendulum();
        let mut h = History::new(0.01, 10.0);
        for _ in 0..500 {
            h.record(&m, &d, 0);
            crate::step(&m, &mut d);
        }
        let later = d.qpos[0];
        // Back to t = 0.2, then run the same 0.3 s again.
        let f = h.at(0.2).unwrap().clone();
        assert!((f.time - 0.2).abs() < 1e-9);
        f.restore(&mut d);
        h.cut_after(f.time);
        assert_eq!(h.range().unwrap()[1], f.time);
        for _ in 0..300 {
            crate::step(&m, &mut d);
        }
        assert!((d.qpos[0] - later).abs() < 1e-9, "{} vs {later}", d.qpos[0]);
    }

    #[test]
    fn a_reset_or_new_model_starts_over() {
        let (m, mut d) = pendulum();
        let mut h = History::new(0.01, 10.0);
        for _ in 0..100 {
            h.record(&m, &d, 0);
            crate::step(&m, &mut d);
        }
        assert!(h.frames().len() > 5);
        let mut fresh = Data::new(&m);
        h.record(&m, &fresh, 0); // time went back: a reset
        assert_eq!(h.frames().len(), 1);
        crate::step(&m, &mut fresh);
        h.record(&m, &fresh, 1); // a rebuilt model
        assert_eq!(h.frames().len(), 1);
    }
}
