//! Sensor noise, as Gazebo models it (`<noise type="gaussian">`): fresh noise on every
//! reading, a bias drawn once per sensor, a bias that wanders (a first-order Gauss–Markov
//! process, as a real gyro's), and quantization to the sensor's resolution.
//!
//! ```
//! use gaitkeeper::nav::noise::{Noise, NoiseChannel};
//! // A range sensor: 1 cm noise, a fixed offset of about 5 mm, readings in whole mm.
//! let noise = Noise { stddev: 0.01, bias_stddev: 0.005, precision: 0.001, ..Noise::NONE };
//! let mut channel = NoiseChannel::new(noise, 7);
//! let reading = channel.apply(2.0, 0.1);
//! assert!((reading - 2.0).abs() < 0.1);
//! assert!((reading * 1000.0 - (reading * 1000.0).round()).abs() < 1e-9);
//! ```

use crate::train::envs::Rng;

/// Gazebo's Gaussian noise model; every field as its SDF element of the same name.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Noise {
    /// Mean of the fresh noise.
    pub mean: f64,
    /// Standard deviation of the fresh noise on every reading.
    pub stddev: f64,
    /// The bias drawn once, `N(bias_mean, bias_stddev)`, its sign then flipped at random.
    pub bias_mean: f64,
    pub bias_stddev: f64,
    /// A bias that wanders: its steady standard deviation, and how long it remembers
    /// (s). Both must be positive for it to act.
    pub dynamic_bias_stddev: f64,
    pub dynamic_bias_correlation_time: f64,
    /// Readings are rounded to a multiple of this (0: not quantized).
    pub precision: f64,
}

impl Noise {
    /// No noise at all.
    pub const NONE: Noise = Noise {
        mean: 0.0,
        stddev: 0.0,
        bias_mean: 0.0,
        bias_stddev: 0.0,
        dynamic_bias_stddev: 0.0,
        dynamic_bias_correlation_time: 0.0,
        precision: 0.0,
    };

    /// Plain white noise of standard deviation `stddev`.
    pub fn gaussian(stddev: f64) -> Self {
        Self {
            stddev,
            ..Self::NONE
        }
    }
}

impl Default for Noise {
    fn default() -> Self {
        Self::NONE
    }
}

/// One noisy signal: a `Noise` with its own random numbers and current bias. Keep one per
/// signal (a lidar shares one across its beams, as Gazebo's).
#[derive(Debug, Clone)]
pub struct NoiseChannel {
    pub noise: Noise,
    rng: Rng,
    bias: f64,
}

impl NoiseChannel {
    /// The same `seed` gives the same noise.
    pub fn new(noise: Noise, seed: u64) -> Self {
        let mut rng = Rng::new(seed);
        let mut bias = noise.bias_mean + noise.bias_stddev * rng.normal();
        if rng.uniform() < 0.5 {
            bias = -bias;
        }
        Self { noise, rng, bias }
    }

    /// The current bias.
    pub fn bias(&self) -> f64 {
        self.bias
    }

    /// `x` as the sensor reports it, `dt` seconds after the previous reading (for the
    /// wandering bias).
    pub fn apply(&mut self, x: f64, dt: f64) -> f64 {
        let n = self.noise;
        // (No draw without white noise: a noiseless channel costs nothing.)
        let white = if n.stddev != 0.0 {
            n.mean + n.stddev * self.rng.normal()
        } else {
            n.mean
        };
        let (sb, tau) = (n.dynamic_bias_stddev, n.dynamic_bias_correlation_time);
        if sb > 0.0 && tau > 0.0 && dt > 0.0 {
            // Exact discretization of db = −b/τ dt + σ √(2/τ) dW.
            let sd = (-sb * sb * (-2.0 * dt / tau).exp_m1()).sqrt();
            self.bias = (-dt / tau).exp() * self.bias + sd * self.rng.normal();
        }
        let y = x + self.bias + white;
        if n.precision > 0.0 {
            (y / n.precision).round() * n.precision
        } else {
            y
        }
    }

    /// Fresh noise only (no bias, no quantization), for a value that has its own bias
    /// elsewhere: `x + mean + stddev · N(0, 1)`.
    pub fn white(&mut self, x: f64) -> f64 {
        x + self.noise.mean + self.noise.stddev * self.rng.normal()
    }

    /// The random number generator, for jitter of your own.
    pub fn rng(&mut self) -> &mut Rng {
        &mut self.rng
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn stats(x: &[f64]) -> (f64, f64) {
        let m = x.iter().sum::<f64>() / x.len() as f64;
        let v = x.iter().map(|a| (a - m) * (a - m)).sum::<f64>() / x.len() as f64;
        (m, v.sqrt())
    }

    #[test]
    fn white_noise_has_its_mean_and_spread() {
        let mut c = NoiseChannel::new(
            Noise {
                mean: 0.1,
                stddev: 0.5,
                ..Noise::NONE
            },
            1,
        );
        let x: Vec<f64> = (0..200_000).map(|_| c.apply(3.0, 0.01)).collect();
        let (m, s) = stats(&x);
        assert!((m - 3.1).abs() < 0.01, "{m}");
        assert!((s - 0.5).abs() < 0.01, "{s}");
    }

    #[test]
    fn a_fixed_bias_is_drawn_once_with_either_sign() {
        let n = Noise {
            bias_mean: 1.0,
            ..Noise::NONE
        };
        let signs: Vec<f64> = (0..200).map(|s| NoiseChannel::new(n, s).bias()).collect();
        assert!(signs.iter().all(|b| b.abs() == 1.0));
        let plus = signs.iter().filter(|&&b| b > 0.0).count();
        assert!((60..140).contains(&plus), "{plus}");
        let mut c = NoiseChannel::new(n, 3);
        let b = c.bias();
        assert!((0..10).all(|_| c.apply(0.0, 0.1) == b));
    }

    #[test]
    fn a_wandering_bias_settles_at_its_stddev_and_remembers_for_its_time() {
        let (sb, tau, dt) = (0.2, 5.0, 0.01);
        let mut c = NoiseChannel::new(
            Noise {
                dynamic_bias_stddev: sb,
                dynamic_bias_correlation_time: tau,
                ..Noise::NONE
            },
            9,
        );
        let x: Vec<f64> = (0..2_000_000).map(|_| c.apply(0.0, dt)).collect();
        let (_, s) = stats(&x);
        assert!((s - sb).abs() < 0.02, "steady stddev {s}");
        // Autocorrelation one correlation time apart: e⁻¹.
        let lag = (tau / dt) as usize;
        let r = x.iter().zip(&x[lag..]).map(|(a, b)| a * b).sum::<f64>()
            / (x.len() - lag) as f64
            / (s * s);
        assert!((r - (-1.0f64).exp()).abs() < 0.08, "autocorrelation {r}");
    }

    #[test]
    fn readings_are_quantized() {
        let mut c = NoiseChannel::new(
            Noise {
                stddev: 0.3,
                precision: 0.25,
                ..Noise::NONE
            },
            4,
        );
        for _ in 0..100 {
            let y = c.apply(1.1, 0.1) / 0.25;
            assert!((y - y.round()).abs() < 1e-12);
        }
    }
}
