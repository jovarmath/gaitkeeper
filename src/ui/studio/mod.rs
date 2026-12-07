//! The simulator app (`gaitkeeper` binary, feature `studio`): one window with the 3D view
//! and panels to run and change the world.
//!
//! - The physics runs on its own thread in real time (`sim`); the window reads a copy of
//!   the state each frame, so neither slows the other.
//! - The 3D view is drawn with wgpu (`render`) into a texture shown inside egui.
//! - Every change to the world is a `sandbox` command, the same ones the terminal takes.
//! - The last 30 s are recorded (`history`): plot anything over time (`plot`), and rewind
//!   to any moment with the slider or by clicking in a plot.
//!
//! Mouse: drag to turn the view, right-drag (or Shift+drag) to slide it, scroll to zoom,
//! double-click a body to select it, Ctrl+drag a body to pull it. Keys: Space play/pause,
//! → one step while paused, Backspace reset.

pub mod history;
pub mod look;
pub mod plot;
pub mod render;
pub mod shapes;
pub mod sim;

use crate::Model;
use crate::math::{quat_rotate, sub};
use crate::physics::model::Solver;
use crate::ui::forms::{self, AddForm, ThrowForm};
use crate::world::sandbox::Sandbox;
use eframe::{egui, wgpu};
use history::Series;
use look::{Camera, Meshes, Part, z_to};
use render::{Draw, Instance, Renderer};
use sim::{Perturb, Shared, Stats};
use std::sync::{Arc, Mutex};

/// What the app starts with.
pub struct Start {
    pub sandbox: Sandbox,
    /// Shown in the title bar.
    pub title: String,
    /// Controls to start from (and go back to on reset), e.g. an MJCF keyframe's.
    pub ctrl0: Option<Vec<f64>>,
}

/// Open the window; returns when it is closed. Must run on the main thread.
pub fn run(start: Start) -> Result<(), String> {
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_title(format!("gaitkeeper — {}", start.title))
            .with_inner_size([1400.0, 860.0]),
        renderer: eframe::Renderer::Wgpu,
        ..Default::default()
    };
    eframe::run_native(
        "gaitkeeper",
        options,
        Box::new(|cc| {
            let rs = cc
                .wgpu_render_state
                .as_ref()
                .ok_or("the window has no wgpu device")?;
            Ok(Box::new(Studio::new(start, &rs.device)))
        }),
    )
    .map_err(|e| format!("cannot open the window: {e}"))
}

/// Draw one frame of `sandbox` off screen and save it as a PNG (no window needed).
pub fn screenshot(start: Start, path: &str, size: [u32; 2]) -> Result<(), String> {
    let instance = wgpu::Instance::default();
    let adapter = pollster::block_on(instance.request_adapter(&Default::default()))
        .map_err(|e| format!("no GPU adapter: {e}"))?;
    let (device, queue) = pollster::block_on(adapter.request_device(&Default::default()))
        .map_err(|e| format!("no GPU device: {e}"))?;
    let mut app = Studio::new(start, &device);
    let snap = app.snapshot();
    let draws = app.draw_list(&snap, &device);
    let view = app.cam.view(app.floor, app.shadows);
    app.renderer.render(&device, &queue, &view, &draws, size);
    let (w, h, px) = app
        .renderer
        .read_pixels(&device, &queue)
        .ok_or("cannot read the picture back")?;
    let file = std::fs::File::create(path).map_err(|e| format!("{path}: {e}"))?;
    let mut enc = png::Encoder::new(std::io::BufWriter::new(file), w, h);
    enc.set_color(png::ColorType::Rgba);
    enc.set_depth(png::BitDepth::Eight);
    enc.write_header()
        .and_then(|mut wr| wr.write_image_data(&px))
        .map_err(|e| format!("{path}: {e}"))?;
    app.quit();
    Ok(())
}

/// What the window shows of the simulation this frame, copied under the lock.
struct Snapshot {
    xpos: Vec<[f64; 3]>,
    xquat: Vec<[f64; 4]>,
    /// Contact point, normal, and the force on it.
    contacts: Vec<([f64; 3], [f64; 3], [f64; 3])>,
    /// Spatial tendons: straight pieces between their attachment points.
    tendons: Vec<[[f64; 3]; 2]>,
    time: f64,
    paused: bool,
    speed: f64,
    stats: Stats,
    items: Vec<String>,
    ctrl: Vec<f64>,
    /// The controller driving the actuators (its name), and whether it is on.
    driver: Option<(String, bool)>,
    /// What the operator asks (when the controller follows it).
    drive: Option<crate::world::sandbox::Drive>,
    perturb: Option<Perturb>,
    version: u64,
    /// First and last recorded times (for rewinding).
    recorded: Option<[f64; 2]>,
    /// The plotted series over the plot window: (time, one value per series).
    rows: Vec<(f64, Vec<f64>)>,
}

/// A change asked for from the panels or the view, applied all at once after drawing.
enum Action {
    Command(String),
    Speed(f64),
    StepOnce,
    Ctrl(usize, f64),
    ZeroCtrl,
    Driver(bool),
    Timestep(f64),
    Gravity(bool),
    Iterations(usize),
    Grab(Option<Perturb>),
    Rewind(f64),
}

/// A body being pulled: where the pull plane is (through the grabbed point, facing the
/// camera).
struct Grab {
    body: usize,
    local: [f64; 3],
    plane: [f64; 3],
}

/// Labels and ranges of the model's controls.
#[derive(Default)]
struct ModelInfo {
    name: Vec<String>,
    actuators: Vec<(String, [f64; 2])>,
    nv: usize,
    timestep: f64,
    gravity: [f64; 3],
    iterations: Option<usize>,
    /// Everything that can be plotted: (group, label, series).
    series: Vec<(&'static str, String, Series)>,
}

struct Studio {
    shared: Arc<Mutex<Shared>>,
    thread: Option<std::thread::JoinHandle<()>>,
    renderer: Renderer,
    meshes: Meshes,
    parts: Vec<Part>,
    version: Option<u64>,
    model: Model,
    info: ModelInfo,
    texture: Option<egui::TextureId>,
    cam: Camera,
    floor: Option<f32>,
    shadows: bool,
    collision: bool,
    contacts: bool,
    forces: bool,
    /// Contact-force arrow length, metres per newton.
    force_scale: f64,
    track: bool,
    selected: Option<usize>,
    grab: Option<Grab>,
    add: AddForm,
    throw: ThrowForm,
    file: String,
    log: Vec<String>,
    ctrl0: Option<Vec<f64>>,
    gravity0: [f64; 3],
    /// Bodies of the starting model (the robot); added objects come after.
    robot_bodies: usize,
    /// The plot panel: shown, what it plots, how many seconds.
    plots: bool,
    plotted: Vec<Series>,
    plot_window: f64,
    /// Each series in its own strip (own scale), or all in one.
    plot_stacked: bool,
    /// The command line (any sandbox command).
    command: String,
}

impl Studio {
    fn new(start: Start, device: &wgpu::Device) -> Self {
        let mut sb = start.sandbox;
        if let Some(c) = &start.ctrl0 {
            let n = c.len().min(sb.data.ctrl.len());
            sb.data.ctrl[..n].copy_from_slice(&c[..n]);
        }
        crate::forward(&sb.model, &mut sb.data);
        let robot_bodies = sb.robot_bodies();
        let cam = Camera::frame(&sb.data.xpos[..robot_bodies.min(sb.data.xpos.len())]);
        let gravity0 = sb.model.gravity;
        let start_model = sb.model.clone();
        let shared = Arc::new(Mutex::new(Shared::new(sb)));
        let thread = Some(sim::spawn(shared.clone()));
        Self {
            shared,
            thread,
            renderer: Renderer::new(device),
            meshes: Meshes::default(),
            parts: Vec::new(),
            version: None,
            model: Model::new(1e-3),
            info: ModelInfo::default(),
            texture: None,
            cam,
            floor: None,
            shadows: true,
            collision: false,
            contacts: false,
            forces: true,
            force_scale: 0.002,
            track: false,
            selected: None,
            grab: None,
            add: AddForm::default(),
            throw: ThrowForm::default(),
            file: "my.scene".into(),
            log: Vec::new(),
            ctrl0: start.ctrl0,
            robot_bodies,
            plots: false,
            plotted: default_plot(&start_model),
            plot_window: 10.0,
            plot_stacked: true,
            command: String::new(),
            gravity0: if gravity0 == [0.0; 3] {
                [0.0, 0.0, -9.81]
            } else {
                gravity0
            },
        }
    }

    fn quit(&mut self) {
        self.shared.lock().unwrap().quit = true;
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }

    fn say(&mut self, msg: impl Into<String>) {
        let msg = msg.into();
        if !msg.is_empty() {
            self.log.push(msg);
            let n = self.log.len();
            if n > 40 {
                self.log.drain(..n - 40);
            }
        }
    }

    /// Copy what this frame needs; take a new copy of the model when it changed.
    fn snapshot(&mut self) -> Snapshot {
        let mut g = self.shared.lock().unwrap();
        // Replies of commands run at set times (`--at`).
        for m in g.sb.take_messages() {
            self.log.push(m);
        }
        let (sb, d) = (&g.sb, &g.sb.data);
        if self.version != Some(sb.version) {
            self.model = sb.model.clone();
            self.info = model_info(&sb.model);
        }
        Snapshot {
            xpos: d.xpos.clone(),
            xquat: d.xquat.clone(),
            contacts: d
                .contacts
                .iter()
                .map(|c| (c.contact.pos, c.contact.normal, c.force))
                .collect(),
            tendons: d
                .ten_path
                .iter()
                .flatten()
                .flat_map(|strand| strand.windows(2).map(|w| [w[0], w[1]]))
                .collect(),
            time: d.time,
            paused: sb.paused,
            speed: g.speed,
            stats: g.stats,
            items: sb.items().to_vec(),
            ctrl: d.ctrl.clone(),
            driver: sb
                .controller
                .as_ref()
                .map(|c| (c.name(), sb.controller_on())),
            drive: sb
                .controller
                .as_ref()
                .filter(|c| c.takes_drive())
                .map(|_| sb.drive),
            perturb: g.perturb,
            version: sb.version,
            recorded: g.history.range(),
            rows: if self.plots && !self.plotted.is_empty() {
                let end = g.history.range().map_or(0.0, |r| r[1]);
                g.history
                    .frames()
                    .iter()
                    .filter(|f| f.time >= end - self.plot_window)
                    .map(|f| {
                        let v = self.plotted.iter().map(|s| s.value(f).unwrap_or(f64::NAN));
                        (f.time, v.collect())
                    })
                    .collect()
            } else {
                Vec::new()
            },
        }
    }

    /// Rebuild the drawn parts if the model changed; then this frame's draw list.
    fn draw_list(&mut self, snap: &Snapshot, device: &wgpu::Device) -> Vec<Draw> {
        if self.version != Some(snap.version) {
            self.parts = look::parts(&self.model, &mut self.meshes, &mut self.renderer, device);
            for w in std::mem::take(&mut self.meshes.warnings) {
                self.say(w);
            }
            self.floor = self.model.ground.map(|g| g.height as f32);
            self.version = Some(snap.version);
            if self.selected.is_some_and(|b| b >= self.model.nbody()) {
                self.selected = None;
            }
        }
        let mut draws = look::draws(
            &self.parts,
            &snap.xpos,
            &snap.xquat,
            self.collision,
            self.selected,
        );
        let sphere = self.meshes.sphere(&mut self.renderer, device);
        let cylinder = self.meshes.cylinder(&mut self.renderer, device);
        let one = [1.0, 0.0, 0.0, 0.0];
        if self.contacts {
            let r = (0.012 * self.cam.dist / 3.0).clamp(0.004, 0.05);
            for &(p, n, _) in &snap.contacts {
                draws.push(Draw {
                    mesh: sphere,
                    inst: Instance::new(p, one, [r; 3], [0.9, 0.15, 0.1, 1.0]),
                });
                // The normal: a thin rod 8 radii long.
                let len = 8.0 * r as f64;
                let mid = std::array::from_fn(|k| p[k] + 0.5 * len * n[k]);
                draws.push(Draw {
                    mesh: cylinder,
                    inst: Instance::new(
                        mid,
                        z_to(n),
                        [0.25 * r, 0.25 * r, 0.5 * len as f32],
                        [0.95, 0.8, 0.2, 1.0],
                    ),
                });
            }
        }
        // A thin rod from a to b.
        let rod = |a: [f64; 3], b: [f64; 3], r: f32, color: [f32; 4]| {
            let d = sub(b, a);
            let len = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
            (len > 1e-9).then(|| Draw {
                mesh: cylinder,
                inst: Instance::new(
                    std::array::from_fn(|k| 0.5 * (a[k] + b[k])),
                    z_to(d.map(|x| x / len)),
                    [r, r, 0.5 * len as f32],
                    color,
                ),
            })
        };
        // Contact forces: arrows along the force (1 cm per 5 N to start).
        if self.forces {
            let s = self.force_scale;
            let r = (0.006 * self.cam.dist / 3.0).clamp(0.002, 0.02);
            for &(p, _, f) in &snap.contacts {
                let tip = std::array::from_fn(|k| p[k] + s * f[k]);
                if let Some(d) = rod(p, tip, r, [0.89, 0.34, 0.34, 1.0]) {
                    draws.push(d);
                    draws.push(Draw {
                        mesh: sphere,
                        inst: Instance::new(tip, one, [1.8 * r; 3], [0.89, 0.34, 0.34, 1.0]),
                    });
                }
            }
        }
        // Spatial tendons: strings along their path.
        for &[a, b] in &snap.tendons {
            draws.extend(rod(a, b, 0.004, [0.85, 0.75, 0.35, 1.0]));
        }
        if let Some(p) = &snap.perturb
            && p.body < snap.xpos.len()
        {
            let from =
                crate::math::add(snap.xpos[p.body], quat_rotate(snap.xquat[p.body], p.local));
            let r = (0.01 * self.cam.dist / 3.0).clamp(0.004, 0.04);
            let d = sub(p.target, from);
            let len = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
            for (at, c) in [
                (from, [1.0, 0.3, 0.2, 1.0]),
                (p.target, [1.0, 0.85, 0.2, 1.0]),
            ] {
                draws.push(Draw {
                    mesh: sphere,
                    inst: Instance::new(at, one, [r; 3], c),
                });
            }
            if len > 1e-6 {
                let mid = std::array::from_fn(|k| from[k] + 0.5 * d[k]);
                let dir = d.map(|x| x / len);
                draws.push(Draw {
                    mesh: cylinder,
                    inst: Instance::new(
                        mid,
                        z_to(dir),
                        [0.35 * r, 0.35 * r, 0.5 * len as f32],
                        [1.0, 0.6, 0.2, 1.0],
                    ),
                });
            }
        }
        draws
    }

    /// Apply the frame's actions under one lock.
    fn apply(&mut self, actions: Vec<Action>) {
        if actions.is_empty() {
            return;
        }
        let mut replies = Vec::new();
        {
            let mut g = self.shared.lock().unwrap();
            for a in actions {
                match a {
                    Action::Command(cmd) => {
                        let r = g.sb.command(&cmd);
                        if cmd == "reset"
                            && let Some(c) = &self.ctrl0
                        {
                            let n = c.len().min(g.sb.data.ctrl.len());
                            g.sb.data.ctrl[..n].copy_from_slice(&c[..n]);
                        }
                        g.dirty = true;
                        replies.push(match r {
                            Ok(m) => m,
                            Err(e) => format!("error: {e}"),
                        });
                    }
                    Action::Speed(s) => g.speed = s,
                    Action::StepOnce => {
                        g.sb.paused = true;
                        g.step_once = true;
                    }
                    Action::Ctrl(i, v) => {
                        if let Some(c) = g.sb.data.ctrl.get_mut(i) {
                            *c = v;
                        }
                    }
                    Action::ZeroCtrl => g.sb.data.ctrl.fill(0.0),
                    Action::Rewind(t) => g.rewind(t),
                    Action::Driver(on) => g.sb.set_controller_on(on),
                    Action::Timestep(dt) => g.sb.edit_model(|m| m.timestep = dt),
                    Action::Gravity(on) => {
                        let g0 = self.gravity0;
                        g.sb.edit_model(|m| m.gravity = if on { g0 } else { [0.0; 3] });
                    }
                    Action::Iterations(n) => g.sb.edit_model(|m| {
                        if let Solver::Constraint(o) = &mut m.solver {
                            o.iterations = n;
                        }
                    }),
                    Action::Grab(p) => g.perturb = p,
                }
            }
            // Settings edits change the model in place: show the new values.
            self.info = model_info(&g.sb.model);
        }
        for r in replies {
            self.say(r);
        }
    }

    // ---------------- Panels ----------------

    fn panel(&mut self, ui: &mut egui::Ui, snap: &Snapshot, act: &mut Vec<Action>) {
        egui::ScrollArea::vertical().show(ui, |ui| {
            // ---- Time ----
            ui.heading("Simulation");
            ui.horizontal(|ui| {
                let label = if snap.paused { "Play" } else { "Pause" };
                if ui.button(label).on_hover_text("Space").clicked() {
                    act.push(Action::Command(
                        if snap.paused { "play" } else { "pause" }.into(),
                    ));
                }
                if ui.button("Step").on_hover_text("→ (pauses)").clicked() {
                    act.push(Action::StepOnce);
                }
                if ui.button("Reset").on_hover_text("Backspace").clicked() {
                    act.push(Action::Command("reset".into()));
                }
            });
            let mut speed = snap.speed;
            if ui
                .add(
                    egui::Slider::new(&mut speed, 0.01..=10.0)
                        .logarithmic(true)
                        .text("× real time"),
                )
                .changed()
            {
                act.push(Action::Speed(speed));
            }
            if let Some([t0, t1]) = snap.recorded
                && t1 > t0
            {
                let mut t = snap.time.clamp(t0, t1);
                let r = ui
                    .add(
                        egui::Slider::new(&mut t, t0..=t1)
                            .text("rewind")
                            .suffix(" s"),
                    )
                    .on_hover_text("back to any moment of the last 30 s (pauses)");
                if r.changed() {
                    act.push(Action::Rewind(t));
                }
            }
            ui.checkbox(&mut self.plots, "plots")
                .on_hover_text("energy, joints, controls, forces, sensors over time");
            let st = snap.stats;
            ui.label(format!(
                "t = {:.2} s   step {:.0} µs   running at {:.2}×",
                snap.time, st.step_us, st.realtime
            ));
            if st.slow && !snap.paused {
                ui.colored_label(
                    egui::Color32::from_rgb(230, 160, 60),
                    "the physics can't keep up with this speed",
                );
            }
            ui.label(
                egui::RichText::new(format!(
                    "{} bodies, {} DOFs, {} controls, {} contacts",
                    self.info.name.len().saturating_sub(1),
                    self.info.nv,
                    self.info.actuators.len(),
                    snap.contacts.len()
                ))
                .weak(),
            );
            ui.separator();

            // ---- Selected body ----
            if let Some(b) = self.selected.filter(|&b| b < snap.xpos.len()) {
                ui.heading("Selected");
                let p = snap.xpos[b];
                ui.label(format!(
                    "{}   mass {:.3} kg\nat ({:.3}, {:.3}, {:.3})",
                    self.info.name.get(b).map_or("", |s| s.as_str()),
                    self.model.bodies.mass.get(b).copied().unwrap_or(0.0),
                    p[0],
                    p[1],
                    p[2]
                ));
                ui.horizontal(|ui| {
                    ui.checkbox(&mut self.track, "camera follows it");
                    if ui.button("deselect").clicked() {
                        self.selected = None;
                        self.track = false;
                    }
                });
                ui.separator();
            }

            // ---- Driving: a controller that follows walk / stop / left / right ----
            if let Some(d) = snap.drive {
                ui.heading("Drive");
                ui.horizontal(|ui| {
                    let (label, cmd) = if d.walking {
                        ("Stop", "stop")
                    } else {
                        ("Walk", "walk")
                    };
                    if ui.button(label).clicked() {
                        act.push(Action::Command(cmd.into()));
                    }
                    for (label, cmd) in [
                        ("Left", "left"),
                        ("Straight", "straight"),
                        ("Right", "right"),
                    ] {
                        if ui.button(label).clicked() {
                            act.push(Action::Command(cmd.into()));
                        }
                    }
                });
                let mut speed = d.speed;
                if ui
                    .add(egui::Slider::new(&mut speed, 0.2..=1.5).text("stride"))
                    .on_hover_text("stride length (moving it starts walking)")
                    .changed()
                {
                    act.push(Action::Command(format!("walk {speed:.2}")));
                }
                ui.label(
                    egui::RichText::new(format!(
                        "{}, turn {:+.1}",
                        if d.walking { "walking" } else { "standing" },
                        d.turn
                    ))
                    .weak(),
                );
                ui.separator();
            }

            // ---- Controls ----
            if !self.info.actuators.is_empty() {
                egui::CollapsingHeader::new(format!("Controls ({})", self.info.actuators.len()))
                    .default_open(self.info.actuators.len() <= 12)
                    .show(ui, |ui| {
                        // A controller (a trained policy) may be driving: then the sliders
                        // show what it commands, and the person can take over.
                        let driven = match &snap.driver {
                            Some((name, on)) => {
                                let mut drive = *on;
                                if ui
                                    .checkbox(&mut drive, format!("driven by {name}"))
                                    .on_hover_text("off: the sliders are yours")
                                    .changed()
                                {
                                    act.push(Action::Driver(drive));
                                }
                                *on
                            }
                            None => false,
                        };
                        ui.add_enabled_ui(!driven, |ui| {
                            ui.horizontal(|ui| {
                                if ui.button("all to 0").clicked() {
                                    act.push(Action::ZeroCtrl);
                                }
                                if let Some(c) = &self.ctrl0
                                    && ui.button("starting values").clicked()
                                {
                                    for (i, &v) in c.iter().enumerate() {
                                        act.push(Action::Ctrl(i, v));
                                    }
                                }
                            });
                            egui::Grid::new("ctrl").num_columns(2).show(ui, |ui| {
                                for (i, (name, range)) in self.info.actuators.iter().enumerate() {
                                    let mut v = snap.ctrl.get(i).copied().unwrap_or(0.0);
                                    ui.label(name);
                                    // Wide enough for the value it has (no clamping on display).
                                    let (lo, hi) = (range[0].min(v), range[1].max(v));
                                    if ui.add(egui::Slider::new(&mut v, lo..=hi)).changed() {
                                        act.push(Action::Ctrl(i, v));
                                    }
                                    ui.end_row();
                                }
                            });
                        });
                    });
            }

            // ---- Adding things ----
            egui::CollapsingHeader::new("Add to the world")
                .default_open(true)
                .show(ui, |ui| {
                    if let Some(cmd) = self.add.ui(ui) {
                        act.push(Action::Command(cmd));
                    }
                    ui.separator();
                    if let Some(cmd) = self.throw.ui(ui) {
                        act.push(Action::Command(cmd));
                    }
                });
            egui::CollapsingHeader::new(format!("Added ({})", snap.items.len()))
                .default_open(true)
                .show(ui, |ui| {
                    if let Some(cmd) = forms::items_ui(ui, &snap.items) {
                        act.push(Action::Command(cmd));
                    }
                    ui.horizontal(|ui| {
                        if ui.button("Clear all").clicked() {
                            act.push(Action::Command("clear".into()));
                        }
                    });
                    ui.horizontal(|ui| {
                        ui.add(egui::TextEdit::singleline(&mut self.file).desired_width(140.0));
                        if ui.button("Save").clicked() {
                            act.push(Action::Command(format!("save {}", self.file)));
                        }
                        if ui.button("Load").clicked() {
                            act.push(Action::Command(format!("load {}", self.file)));
                        }
                    });
                });

            // ---- Physics ----
            egui::CollapsingHeader::new("Physics").show(ui, |ui| {
                let mut ms = self.info.timestep * 1e3;
                ui.horizontal(|ui| {
                    ui.label("timestep");
                    if ui
                        .add(
                            egui::DragValue::new(&mut ms)
                                .speed(0.01)
                                .range(0.05..=20.0)
                                .suffix(" ms"),
                        )
                        .changed()
                    {
                        act.push(Action::Timestep(ms * 1e-3));
                    }
                });
                let mut on = self.info.gravity != [0.0; 3];
                if ui.checkbox(&mut on, "gravity").changed() {
                    act.push(Action::Gravity(on));
                }
                if let Some(mut n) = self.info.iterations {
                    ui.horizontal(|ui| {
                        ui.label("solver iterations");
                        if ui
                            .add(egui::DragValue::new(&mut n).range(1..=1000))
                            .changed()
                        {
                            act.push(Action::Iterations(n));
                        }
                    });
                }
            });

            // ---- View ----
            egui::CollapsingHeader::new("View").show(ui, |ui| {
                ui.checkbox(&mut self.shadows, "shadows");
                ui.checkbox(&mut self.collision, "collision shapes");
                ui.checkbox(&mut self.contacts, "contact points");
                ui.horizontal(|ui| {
                    ui.checkbox(&mut self.forces, "contact forces");
                    let mut cm_per_n = 100.0 * self.force_scale;
                    if ui
                        .add(
                            egui::Slider::new(&mut cm_per_n, 0.01..=10.0)
                                .logarithmic(true)
                                .text("cm/N"),
                        )
                        .changed()
                    {
                        self.force_scale = cm_per_n / 100.0;
                    }
                });
                if ui.button("frame the model").clicked() {
                    let n = self.robot_bodies.min(snap.xpos.len());
                    self.cam = Camera::frame(&snap.xpos[..n]);
                }
            });

            // ---- Messages ----
            egui::CollapsingHeader::new("Messages")
                .default_open(true)
                .show(ui, |ui| {
                    // Any sandbox command, as typed in a terminal (`help` lists them).
                    let r = ui.add(
                        egui::TextEdit::singleline(&mut self.command)
                            .hint_text("command, e.g. help, throw, walk")
                            .desired_width(f32::INFINITY),
                    );
                    if r.lost_focus()
                        && ui.input(|i| i.key_pressed(egui::Key::Enter))
                        && !self.command.trim().is_empty()
                    {
                        let cmd = std::mem::take(&mut self.command);
                        self.log.push(format!("> {cmd}"));
                        act.push(Action::Command(cmd.trim().to_string()));
                        r.request_focus();
                    }
                    if self.log.is_empty() {
                        ui.label(egui::RichText::new("none yet").weak());
                    }
                    for m in self.log.iter().rev().take(8) {
                        ui.label(egui::RichText::new(m).small());
                    }
                });
            ui.add_space(6.0);
            ui.label(
                egui::RichText::new(
                    "drag: turn · right-drag: slide · scroll: zoom\n\
                     double-click: select · Ctrl+drag: pull a body",
                )
                .small()
                .weak(),
            );
        });
    }

    // ---------------- Plots ----------------

    /// What to plot (left) and the plot (right). Clicking or dragging in the plot rewinds
    /// the world to that moment.
    fn plot_panel(&mut self, ui: &mut egui::Ui, snap: &Snapshot, act: &mut Vec<Action>) {
        ui.horizontal_top(|ui| {
            ui.vertical(|ui| {
                ui.set_width(230.0);
                ui.horizontal(|ui| {
                    ui.add(
                        egui::Slider::new(&mut self.plot_window, 1.0..=30.0)
                            .text("s shown")
                            .integer(),
                    );
                    if ui.button("clear").clicked() {
                        self.plotted.clear();
                    }
                });
                ui.checkbox(&mut self.plot_stacked, "each in its own strip")
                    .on_hover_text("off: all in one plot, one scale");
                egui::ScrollArea::vertical()
                    .id_salt("series")
                    .show(ui, |ui| {
                        let series = &self.info.series;
                        let plotted = &mut self.plotted;
                        let mut groups: Vec<&str> = series.iter().map(|x| x.0).collect();
                        groups.dedup();
                        for g in groups {
                            let items: Vec<_> = series.iter().filter(|x| x.0 == g).collect();
                            egui::CollapsingHeader::new(format!("{g} ({})", items.len()))
                                .id_salt(g)
                                .show(ui, |ui| {
                                    for (_, label, s) in items {
                                        let mut on = plotted.contains(s);
                                        if ui.checkbox(&mut on, label).changed() {
                                            if on {
                                                plotted.push(*s);
                                            } else {
                                                plotted.retain(|x| x != s);
                                            }
                                        }
                                    }
                                });
                        }
                    });
            });
            ui.separator();
            let rect = ui.available_rect_before_wrap();
            let labels: Vec<String> = self
                .plotted
                .iter()
                .map(|s| {
                    self.info
                        .series
                        .iter()
                        .find(|x| x.2 == *s)
                        .map_or(format!("{s:?}"), |x| format!("{}: {}", x.0, x.1))
                })
                .collect();
            let cursor = snap.paused.then_some(snap.time);
            // One strip per series (each its own scale), or one plot for all.
            let n = if self.plot_stacked {
                labels.len().max(1)
            } else {
                1
            };
            let h = rect.height() / n as f32;
            for k in 0..n {
                let strip = egui::Rect::from_min_size(
                    rect.min + egui::vec2(0.0, h * k as f32),
                    egui::vec2(rect.width(), h - 2.0),
                );
                let (rows, names): (Vec<(f64, Vec<f64>)>, &[String]) = if n == 1 {
                    (snap.rows.clone(), &labels[..])
                } else {
                    let one = snap.rows.iter().map(|(t, v)| (*t, vec![v[k]])).collect();
                    (one, &labels[k..k + 1])
                };
                let first_color = if n == 1 { 0 } else { k };
                let resp = plot::draw(ui, strip, &rows, names, first_color, cursor);
                if (resp.clicked() || resp.dragged())
                    && let Some(p) = resp.interact_pointer_pos()
                    && let Some(t) = plot::time_at(strip, &rows, p.x)
                {
                    act.push(Action::Rewind(t));
                }
            }
        });
    }

    // ---------------- The 3D view ----------------

    fn view3d(
        &mut self,
        ui: &mut egui::Ui,
        frame: &eframe::Frame,
        snap: &Snapshot,
        act: &mut Vec<Action>,
    ) {
        let Some(rs) = frame.wgpu_render_state() else {
            ui.label("no wgpu device");
            return;
        };
        let rect = ui.available_rect_before_wrap();
        let resp = ui.allocate_rect(rect, egui::Sense::click_and_drag());
        let size = rect.size();
        let aspect = size.x / size.y.max(1.0);
        // Pointer position in -1..1 (up positive).
        let ndc = |p: egui::Pos2| {
            (
                2.0 * (p.x - rect.left()) / size.x - 1.0,
                1.0 - 2.0 * (p.y - rect.top()) / size.y,
            )
        };
        let (ctrl_down, shift) =
            ui.input(|i| (i.modifiers.command || i.modifiers.ctrl, i.modifiers.shift));

        // ---- Pulling a body (Ctrl+drag) ----
        if resp.drag_started_by(egui::PointerButton::Primary)
            && ctrl_down
            && let Some(p) = resp.interact_pointer_pos()
        {
            let (u, v) = ndc(p);
            let (o, d) = self.cam.ray(u, v, aspect);
            let g = self.shared.lock().unwrap();
            if let Some((body, at)) = look::pick(&g.sb.model, &g.sb.data, o, d) {
                let (bp, bq) = (g.sb.data.xpos[body], g.sb.data.xquat[body]);
                let local = quat_rotate([bq[0], -bq[1], -bq[2], -bq[3]], sub(at, bp));
                drop(g);
                self.grab = Some(Grab {
                    body,
                    local,
                    plane: at,
                });
                self.selected = Some(body);
                act.push(Action::Grab(Some(Perturb {
                    body,
                    local,
                    target: at,
                })));
            }
        }
        if let Some(gr) = &self.grab {
            if resp.dragged()
                && let Some(p) = resp.interact_pointer_pos()
            {
                let (u, v) = ndc(p);
                let (o, d) = self.cam.ray(u, v, aspect);
                if let Some(t) = look::on_plane(o, d, gr.plane, self.cam.forward()) {
                    act.push(Action::Grab(Some(Perturb {
                        body: gr.body,
                        local: gr.local,
                        target: t,
                    })));
                }
            }
            if resp.drag_stopped() || !ui.input(|i| i.pointer.any_down()) {
                self.grab = None;
                act.push(Action::Grab(None));
            }
        } else if resp.dragged() {
            // ---- Camera ----
            let dl = resp.drag_delta();
            let pan = resp.dragged_by(egui::PointerButton::Secondary)
                || resp.dragged_by(egui::PointerButton::Middle)
                || (shift && resp.dragged_by(egui::PointerButton::Primary));
            if pan {
                self.cam.pan(dl.x, dl.y, size.y);
                self.track = false;
            } else if resp.dragged_by(egui::PointerButton::Primary) {
                self.cam.orbit(dl.x, dl.y);
            }
        }
        if resp.hovered() {
            let (scroll, zoom) = ui.input(|i| (i.smooth_scroll_delta().y, i.zoom_delta()));
            if scroll != 0.0 {
                self.cam.zoom((-scroll * 0.0015).exp());
            }
            if zoom != 1.0 {
                self.cam.zoom(1.0 / zoom);
            }
        }
        if resp.double_clicked()
            && let Some(p) = resp.interact_pointer_pos()
        {
            let (u, v) = ndc(p);
            let (o, d) = self.cam.ray(u, v, aspect);
            let g = self.shared.lock().unwrap();
            self.selected = look::pick(&g.sb.model, &g.sb.data, o, d).map(|(b, _)| b);
        }
        if self.track
            && let Some(b) = self.selected.filter(|&b| b < snap.xpos.len())
        {
            self.cam.target = snap.xpos[b].map(|x| x as f32);
        }

        // ---- Draw ----
        let draws = self.draw_list(snap, &rs.device);
        let ppp = ui.ctx().pixels_per_point();
        let px = [(size.x * ppp).round() as u32, (size.y * ppp).round() as u32];
        let view = self.cam.view(self.floor, self.shadows);
        let recreated = self
            .renderer
            .render(&rs.device, &rs.queue, &view, &draws, px);
        if let Some(tex) = self.renderer.view() {
            let mut r = rs.renderer.write();
            match self.texture {
                Some(id) if recreated => r.update_egui_texture_from_wgpu_texture(
                    &rs.device,
                    tex,
                    wgpu::FilterMode::Linear,
                    id,
                ),
                Some(_) => {}
                None => {
                    self.texture =
                        Some(r.register_native_texture(&rs.device, tex, wgpu::FilterMode::Linear))
                }
            }
        }
        if let Some(id) = self.texture {
            let uv = egui::Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0));
            ui.painter().image(id, rect, uv, egui::Color32::WHITE);
        }
        if snap.paused {
            ui.painter().text(
                rect.left_top() + egui::vec2(12.0, 10.0),
                egui::Align2::LEFT_TOP,
                "paused",
                egui::FontId::proportional(16.0),
                egui::Color32::from_white_alpha(200),
            );
        }
    }
}

fn model_info(m: &Model) -> ModelInfo {
    let a = &m.actuators;
    // Named after the joint it drives, when it drives one.
    let actuators: Vec<(String, [f64; 2])> = (0..m.nu())
        .map(|i| {
            let on_joint = a.tendon[i].is_none() && a.site[i].is_none() && a.body[i].is_none();
            let name = match a.joint.get(i) {
                Some(&j) if on_joint && j < m.njoints() => m.joints.name[j].clone(),
                _ => format!("actuator {i}"),
            };
            // Without a control range: the joint's range (servo targets), else ±1.
            let joint_range = match a.joint.get(i) {
                Some(&j) if on_joint && j < m.njoints() => m.joints.range[j],
                _ => None,
            };
            (name, a.ctrlrange[i].or(joint_range).unwrap_or([-1.0, 1.0]))
        })
        .collect();
    ModelInfo {
        name: m.bodies.name.clone(),
        series: plottable(m, &actuators),
        actuators,
        nv: m.nv(),
        timestep: m.timestep,
        gravity: m.gravity,
        iterations: match m.solver {
            Solver::Constraint(o) => Some(o.iterations),
            Solver::Penalty => None,
        },
    }
}

/// What to plot first: a floating robot's height, else its first joint, else energy.
fn default_plot(m: &Model) -> Vec<Series> {
    use crate::JointKind;
    let j = &m.joints;
    match j.kind.first() {
        Some(JointKind::Free) => vec![Series::Qpos(j.qpos_adr[0] + 2)],
        Some(JointKind::Hinge | JointKind::Slide) => vec![Series::Qpos(j.qpos_adr[0])],
        _ => vec![Series::Total],
    }
}

/// Everything of `m` that can be plotted, grouped, with readable labels.
fn plottable(m: &Model, actuators: &[(String, [f64; 2])]) -> Vec<(&'static str, String, Series)> {
    use crate::JointKind;
    let mut out = vec![
        ("Energy", "kinetic".to_string(), Series::Kinetic),
        ("Energy", "potential".into(), Series::Potential),
        ("Energy", "total".into(), Series::Total),
    ];
    let j = &m.joints;
    let name = |k: usize| {
        if j.name[k].is_empty() {
            format!("joint {k}")
        } else {
            j.name[k].clone()
        }
    };
    for k in 0..m.njoints() {
        let q = j.qpos_adr[k];
        match j.kind[k] {
            JointKind::Free => {
                for (i, c) in ["x", "y", "z"].iter().enumerate() {
                    out.push((
                        "Joint positions",
                        format!("{} {c}", name(k)),
                        Series::Qpos(q + i),
                    ));
                }
            }
            JointKind::Ball => {}
            _ => out.push(("Joint positions", name(k), Series::Qpos(q))),
        }
    }
    for k in 0..m.njoints() {
        let d = j.dof_adr[k];
        let parts: &[&str] = match j.kind[k] {
            JointKind::Free => &["vx", "vy", "vz", "wx", "wy", "wz"],
            JointKind::Ball => &["wx", "wy", "wz"],
            _ => &[""],
        };
        for (i, c) in parts.iter().enumerate() {
            let label = if c.is_empty() {
                name(k)
            } else {
                format!("{} {c}", name(k))
            };
            out.push(("Joint velocities", label, Series::Qvel(d + i)));
        }
    }
    for (i, (n, _)) in actuators.iter().enumerate() {
        out.push(("Controls", n.clone(), Series::Ctrl(i)));
    }
    for (i, (n, _)) in actuators.iter().enumerate() {
        out.push(("Actuator forces", n.clone(), Series::Force(i)));
    }
    let s = &m.sensors;
    for k in 0..s.name.len() {
        let dim = s.kind[k].dim();
        for i in 0..dim {
            let label = if dim == 1 {
                s.name[k].clone()
            } else {
                format!("{}[{i}]", s.name[k])
            };
            out.push(("Sensors", label, Series::Sensor(s.adr[k] + i)));
        }
    }
    for (k, n) in m.tendons.name.iter().enumerate() {
        out.push(("Tendons", n.clone(), Series::Tendon(k)));
    }
    out
}

impl eframe::App for Studio {
    fn ui(&mut self, ui: &mut egui::Ui, frame: &mut eframe::Frame) {
        // The simulation moves on its own: draw continuously.
        ui.ctx().request_repaint();
        let snap = self.snapshot();
        let mut act = Vec::new();

        // ---- Keys (unless a text box has them) ----
        if !ui.ctx().egui_wants_keyboard_input() {
            let (space, right, back) = ui.input(|i| {
                (
                    i.key_pressed(egui::Key::Space),
                    i.key_pressed(egui::Key::ArrowRight),
                    i.key_pressed(egui::Key::Backspace),
                )
            });
            if space {
                act.push(Action::Command(
                    if snap.paused { "play" } else { "pause" }.into(),
                ));
            }
            if right {
                act.push(Action::StepOnce);
            }
            if back {
                act.push(Action::Command("reset".into()));
            }
        }

        egui::Panel::left("controls")
            .resizable(true)
            .default_size(340.0)
            .show(ui, |ui| self.panel(ui, &snap, &mut act));
        if self.plots {
            egui::Panel::bottom("plots")
                .resizable(true)
                .default_size(240.0)
                .show(ui, |ui| self.plot_panel(ui, &snap, &mut act));
        }
        egui::CentralPanel::default()
            .frame(egui::Frame::NONE)
            .show(ui, |ui| self.view3d(ui, frame, &snap, &mut act));
        self.apply(act);
    }
}

impl Drop for Studio {
    fn drop(&mut self) {
        self.quit();
    }
}
