//! What separates a robot's real loop from a perfect simulation, for training: its sensors
//! are noisy, biased, late and sometimes drop out; its commands arrive late and imprecise.
//! A policy trained with these (on top of `randomize`) does not lean on perfect, instant
//! information, and so it keeps working on hardware.
//!
//! Turn on with `VecEnv::realism`. Each episode draws its own bias and delays.

use crate::train::envs::Rng;

/// Imperfect observations. Every number is in the observation's own units, times the
/// task's per-element scale (`Task::obs_noise`: 0 for things that are exact, such as a
/// command).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Sensing {
    /// Standard deviation of fresh noise on every reading.
    pub noise: f64,
    /// Standard deviation of an offset that stays for the whole episode.
    pub bias: f64,
    /// Readings reach the policy this many control steps late (drawn per episode).
    pub delay: [usize; 2],
    /// Chance that a reading is lost: the policy sees the previous one again.
    pub dropout: f64,
}

impl Default for Sensing {
    /// Mild: 1% noise, 1% bias, no delay, no dropouts.
    fn default() -> Self {
        Self {
            noise: 0.01,
            bias: 0.01,
            delay: [0, 0],
            dropout: 0.0,
        }
    }
}

/// Imperfect actuation.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Actuation {
    /// A new command takes effect this many physics steps after the policy sent it
    /// (drawn per episode; up to one control step, i.e. `Task::substeps`).
    pub delay: [usize; 2],
    /// Standard deviation of noise on each action (actions are in [-1, 1]).
    pub noise: f64,
}

/// Both, as `VecEnv::realism` takes them.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Realism {
    pub sensing: Option<Sensing>,
    pub actuation: Option<Actuation>,
}

impl Realism {
    /// Typical values for a legged robot at a 50 Hz policy and 500 Hz physics: 2% sensor
    /// noise and bias, up to one control step late, 1% dropouts; commands 0-20 ms late.
    pub fn legged() -> Self {
        Self {
            sensing: Some(Sensing {
                noise: 0.02,
                bias: 0.02,
                delay: [0, 1],
                dropout: 0.01,
            }),
            actuation: Some(Actuation {
                delay: [0, 10],
                noise: 0.01,
            }),
        }
    }
}

/// One env's draws for the episode, and what it has seen.
#[derive(Debug, Clone, Default)]
pub(crate) struct EnvRealism {
    pub bias: Vec<f32>,
    pub obs_delay: usize,
    /// Past readings, newest last (`obs_delay + 1` of them).
    pub history: std::collections::VecDeque<Vec<f32>>,
    /// What the policy saw last (repeated on a dropout).
    pub last: Vec<f32>,
    pub act_delay: usize,
    /// The command in force before the latest one.
    pub prev_ctrl: Vec<f64>,
}

impl EnvRealism {
    /// New draws for an episode.
    pub fn reset(&mut self, r: &Realism, scale: &[f32], substeps: usize, nu: usize, rng: &mut Rng) {
        self.history.clear();
        self.last.clear();
        self.bias = match r.sensing {
            Some(s) => scale
                .iter()
                .map(|&k| (s.bias * rng.normal()) as f32 * k)
                .collect(),
            None => vec![0.0; scale.len()],
        };
        self.obs_delay = r.sensing.map_or(0, |s| draw(s.delay, rng));
        self.act_delay = r.actuation.map_or(0, |a| draw(a.delay, rng).min(substeps));
        self.prev_ctrl.clear();
        self.prev_ctrl.resize(nu, 0.0);
    }

    /// Turn a true reading (`obs`, overwritten) into what the policy gets.
    pub fn sense(&mut self, s: &Sensing, scale: &[f32], obs: &mut [f32], rng: &mut Rng) {
        let mut reading: Vec<f32> = obs.to_vec();
        for ((x, &k), b) in reading.iter_mut().zip(scale).zip(&self.bias) {
            *x += b + (s.noise * rng.normal()) as f32 * k;
        }
        if self.history.is_empty() {
            // Episode start: as if the robot had been reading this all along.
            for _ in 0..=self.obs_delay {
                self.history.push_back(reading.clone());
            }
        } else {
            self.history.push_back(reading);
            while self.history.len() > self.obs_delay + 1 {
                self.history.pop_front();
            }
        }
        let fresh = &self.history[0];
        if self.last.is_empty() || rng.uniform() >= s.dropout {
            self.last.clone_from(fresh);
        }
        obs.copy_from_slice(&self.last);
    }
}

/// A whole number from an inclusive range.
fn draw(r: [usize; 2], rng: &mut Rng) -> usize {
    let (lo, hi) = (r[0].min(r[1]), r[0].max(r[1]));
    (lo + (rng.uniform() * (hi - lo + 1) as f64) as usize).min(hi)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sensing(noise: f64, bias: f64, delay: usize, dropout: f64) -> Sensing {
        Sensing {
            noise,
            bias,
            delay: [delay, delay],
            dropout,
        }
    }

    #[test]
    fn delayed_readings_arrive_late() {
        let s = sensing(0.0, 0.0, 2, 0.0);
        let r = Realism {
            sensing: Some(s),
            actuation: None,
        };
        let mut rng = Rng::new(1);
        let mut e = EnvRealism::default();
        e.reset(&r, &[1.0], 20, 0, &mut rng);
        let mut seen = Vec::new();
        for t in 0..6 {
            let mut obs = [t as f32];
            e.sense(&s, &[1.0], &mut obs, &mut rng);
            seen.push(obs[0]);
        }
        assert_eq!(seen, [0.0, 0.0, 0.0, 1.0, 2.0, 3.0]);
    }

    #[test]
    fn bias_stays_noise_changes_and_scale_zero_is_exact() {
        let s = sensing(0.1, 0.5, 0, 0.0);
        let r = Realism {
            sensing: Some(s),
            actuation: None,
        };
        let mut rng = Rng::new(2);
        let mut e = EnvRealism::default();
        let scale = [1.0, 0.0];
        e.reset(&r, &scale, 20, 0, &mut rng);
        let n = 4000;
        let (mut sum, mut sq) = (0.0f64, 0.0f64);
        for _ in 0..n {
            let mut obs = [0.0, 7.0];
            e.sense(&s, &scale, &mut obs, &mut rng);
            assert_eq!(obs[1], 7.0);
            sum += obs[0] as f64;
            sq += (obs[0] as f64).powi(2);
        }
        let mean = sum / n as f64;
        let sd = (sq / n as f64 - mean * mean).sqrt();
        assert!(
            (mean - e.bias[0] as f64).abs() < 0.01,
            "{mean} vs bias {}",
            e.bias[0]
        );
        assert!((sd - 0.1).abs() < 0.01, "{sd}");
    }

    #[test]
    fn dropouts_repeat_the_last_reading() {
        let s = sensing(0.0, 0.0, 0, 0.5);
        let r = Realism {
            sensing: Some(s),
            actuation: None,
        };
        let mut rng = Rng::new(3);
        let mut e = EnvRealism::default();
        e.reset(&r, &[1.0], 20, 0, &mut rng);
        let mut repeats = 0;
        let mut prev = -1.0;
        for t in 0..1000 {
            let mut obs = [t as f32];
            e.sense(&s, &[1.0], &mut obs, &mut rng);
            assert!(obs[0] <= t as f32 && obs[0] >= prev);
            if obs[0] == prev {
                repeats += 1;
            }
            prev = obs[0];
        }
        assert!((400..600).contains(&repeats), "{repeats}");
    }
}
