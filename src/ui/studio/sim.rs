//! The simulation runs on its own thread, in real time (or faster or slower), so the
//! window never slows the physics and the physics never freezes the window. Both sides
//! share `Shared` behind a mutex, holding it only briefly.

use super::history::History;
use crate::math::{add, cross, dot, quat_rotate, scale, sub};
use crate::world::sandbox::Sandbox;
use crate::{Data, Model, forward};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

/// A body pulled by the mouse: a spring from a point on it (`local`, in the body's frame)
/// to `target` (world), as MuJoCo's viewer does.
#[derive(Clone, Copy, Debug)]
pub struct Perturb {
    pub body: usize,
    pub local: [f64; 3],
    pub target: [f64; 3],
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Stats {
    /// Wall time per physics step, µs (smoothed).
    pub step_us: f64,
    /// Simulated seconds per wall-clock second, recently.
    pub realtime: f64,
    /// The physics can't keep up with the asked-for speed.
    pub slow: bool,
}

pub struct Shared {
    pub sb: Sandbox,
    /// Simulated seconds per wall-clock second asked for.
    pub speed: f64,
    /// One step while paused.
    pub step_once: bool,
    pub perturb: Option<Perturb>,
    pub stats: Stats,
    /// The state was changed by hand: recompute positions before showing it.
    pub dirty: bool,
    pub quit: bool,
    /// The last seconds, for plots and rewinding.
    pub history: History,
    /// The world was put back to an earlier moment: the recorded future goes once it
    /// runs on from there.
    pub rewound: bool,
}

impl Shared {
    pub fn new(sb: Sandbox) -> Self {
        Self {
            sb,
            speed: 1.0,
            step_once: false,
            perturb: None,
            stats: Stats::default(),
            dirty: true,
            quit: false,
            history: History::new(0.01, 30.0),
            rewound: false,
        }
    }

    /// Put the world back at recorded time `t` (paused), keeping the later frames until it
    /// runs on.
    pub fn rewind(&mut self, t: f64) {
        if let Some(f) = self.history.at(t) {
            f.restore(&mut self.sb.data);
            self.sb.resync();
            self.sb.paused = true;
            self.rewound = true;
            self.dirty = true;
        }
    }

    /// One step, with the mouse's pull applied.
    fn advance(&mut self) {
        let sb = &mut self.sb;
        perturb_force(&sb.model, &mut sb.data, self.perturb.as_ref());
        let was = sb.paused;
        sb.paused = false;
        if std::mem::take(&mut self.rewound) {
            self.history.cut_after(sb.data.time);
        }
        self.history.record(&sb.model, &sb.data, sb.version);
        sb.step();
        sb.paused = was;
    }
}

/// Start the simulation thread. It stops when `quit` is set.
pub fn spawn(shared: Arc<Mutex<Shared>>) -> std::thread::JoinHandle<()> {
    std::thread::spawn(move || {
        // Real-time pacing: simulated time `anchor.1` was at wall time `anchor.0`.
        let mut anchor: Option<(Instant, f64, u64)> = None;
        // Measuring the achieved speed over half-second windows.
        let mut window = (Instant::now(), 0.0f64);
        loop {
            let mut g = shared.lock().unwrap();
            if g.quit {
                return;
            }
            if std::mem::take(&mut g.dirty) {
                let sb = &mut g.sb;
                forward(&sb.model, &mut sb.data);
            }
            if g.sb.paused {
                if std::mem::take(&mut g.step_once) {
                    g.advance();
                    let sb = &mut g.sb;
                    forward(&sb.model, &mut sb.data);
                }
                anchor = None;
                g.stats.realtime = 0.0;
                g.stats.slow = false;
                drop(g);
                std::thread::sleep(Duration::from_millis(3));
                continue;
            }
            let now = Instant::now();
            let (time, version, speed) = (g.sb.data.time, g.sb.version, g.speed);
            let (w0, s0, v0) = *anchor.get_or_insert((now, time, version));
            let (w0, s0) = if v0 != version || time < s0 {
                // Reset or rebuilt: start pacing again from here.
                anchor = Some((now, time, version));
                window = (now, time);
                (now, time)
            } else {
                (w0, s0)
            };
            let target = s0 + (now - w0).as_secs_f64() * speed;
            let mut n = 0u32;
            while g.sb.data.time < target {
                g.advance();
                n += 1;
                // Hand the lock back now and then, so the window stays responsive.
                if n.is_multiple_of(4) && now.elapsed() > Duration::from_millis(3) {
                    break;
                }
            }
            if n > 0 {
                let us = now.elapsed().as_secs_f64() * 1e6 / n as f64;
                let s = &mut g.stats.step_us;
                *s = if *s == 0.0 { us } else { 0.95 * *s + 0.05 * us };
            }
            // Far behind: the physics is slower than asked; stop trying to catch up.
            if target - g.sb.data.time > 0.1 * speed.max(0.05) {
                anchor = Some((Instant::now(), g.sb.data.time, version));
                g.stats.slow = true;
            }
            let wall = window.0.elapsed().as_secs_f64();
            if wall > 0.5 {
                g.stats.realtime = (g.sb.data.time - window.1) / wall;
                if g.stats.realtime > 0.95 * speed {
                    g.stats.slow = false;
                }
                window = (Instant::now(), g.sb.data.time);
            }
            let dt = g.sb.model.timestep;
            drop(g);
            if n == 0 {
                let wait = (dt / speed.max(1e-3)).min(0.002);
                std::thread::sleep(Duration::from_secs_f64(wait));
            } else {
                std::thread::sleep(Duration::from_micros(50));
            }
        }
    })
}

/// The DOFs that move `body`: its own and its ancestors', from the body up.
pub fn chain(model: &Model, body: usize) -> Vec<usize> {
    let b = &model.bodies;
    let mut k = body;
    while k != 0 && b.dof_num[k] == 0 {
        k = b.parent[k].unwrap_or(0);
    }
    let mut out = Vec::new();
    let mut d = (k != 0).then(|| b.dof_adr[k] + b.dof_num[k] - 1);
    while let Some(i) = d {
        out.push(i);
        d = model.dof_parent[i];
    }
    out
}

/// Mass of the whole tree `body` belongs to (everything under its top ancestor).
pub fn tree_mass(model: &Model, body: usize) -> f64 {
    let b = &model.bodies;
    let top = |mut k: usize| {
        while let Some(p) = b.parent[k]
            && p != 0
        {
            k = p;
        }
        k
    };
    if body == 0 {
        return 0.0;
    }
    let root = top(body);
    (1..model.nbody())
        .filter(|&k| top(k) == root)
        .map(|k| b.mass[k])
        .sum()
}

/// World position of a point given in `body`'s frame.
pub fn world_point(data: &Data, body: usize, local: [f64; 3]) -> [f64; 3] {
    add(data.xpos[body], quat_rotate(data.xquat[body], local))
}

/// `qfrc_applied ← Jᵀ f` for a critically damped spring (about 1.5 Hz, scaled by the mass
/// of the pulled tree) from the grabbed point to the target. Zero when nothing is pulled.
pub fn perturb_force(model: &Model, data: &mut Data, p: Option<&Perturb>) {
    data.qfrc_applied.fill(0.0);
    let Some(p) = p else {
        return;
    };
    if p.body == 0 || p.body >= model.nbody() {
        return;
    }
    let point = world_point(data, p.body, p.local);
    let dofs = chain(model, p.body);
    // Columns of the point's Jacobian: v = Σ J_d q̇_d.
    let jac = |d: usize| {
        let c = &data.cdof[d];
        add([c[3], c[4], c[5]], cross([c[0], c[1], c[2]], point))
    };
    let mut vel = [0.0; 3];
    for &d in &dofs {
        vel = add(vel, scale(jac(d), data.qvel[d]));
    }
    let mass = tree_mass(model, p.body).max(1e-3);
    let w = std::f64::consts::TAU * 1.5;
    let mut f = scale(
        sub(scale(sub(p.target, point), w * w), scale(vel, 2.0 * w)),
        mass,
    );
    let g = dot(model.gravity, model.gravity).sqrt().max(1.0);
    let limit = 30.0 * mass * g;
    let n = dot(f, f).sqrt();
    if n > limit {
        f = scale(f, limit / n);
    }
    for &d in &dofs {
        data.qfrc_applied[d] += dot(jac(d), f);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{BodyDesc, JointKind, WORLD};

    #[test]
    fn pulling_a_free_ball_moves_it_to_the_target() {
        let mut m = Model::new(2e-3);
        m.gravity = [0.0; 3];
        let b = m.add_body(
            "ball",
            WORLD,
            BodyDesc {
                mass: 2.0,
                inertia: [0.01; 3],
                ..Default::default()
            },
        );
        m.add_joint(b, JointKind::Free, [0.0, 0.0, 1.0]);
        let mut sb = Sandbox::new(m);
        sb.data.qpos[2] = 1.0;
        let mut sh = Shared::new(sb);
        sh.perturb = Some(Perturb {
            body: 1,
            local: [0.0; 3],
            target: [0.5, 0.0, 1.0],
        });
        forward(&sh.sb.model, &mut sh.sb.data);
        for _ in 0..2000 {
            sh.advance();
        }
        let q = &sh.sb.data.qpos;
        assert!(
            (q[0] - 0.5).abs() < 0.01 && (q[2] - 1.0).abs() < 0.01,
            "{q:?}"
        );
        // Let go: no force left behind.
        sh.perturb = None;
        sh.advance();
        assert!(sh.sb.data.qfrc_applied.iter().all(|&f| f == 0.0));
    }
}
