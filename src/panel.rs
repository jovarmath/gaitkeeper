//! A small control window for a running `sandbox` (enable with `--features gui`): add
//! things, throw balls, pause, reset, save. It sits beside the Rerun viewer, which shows the
//! result; Rerun itself is not changed.
//!
//! The panel never touches the simulation directly: every button sends a text command (the
//! same ones you can type, see `sandbox::COMMANDS`) down a channel, and the simulation
//! thread reports back through `Status`. So the simulation can run on its own thread at its
//! own pace, and the panel can be closed without stopping it.

use crate::sandbox::SharedStatus;
use crate::scene;
use eframe::egui;
use std::sync::mpsc::Sender;

/// Open the panel; returns when its window is closed. Must run on the main thread.
pub fn run(commands: Sender<String>, status: SharedStatus) -> Result<(), String> {
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_title("gaitkeeper sandbox")
            .with_inner_size([380.0, 720.0]),
        ..Default::default()
    };
    eframe::run_native(
        "gaitkeeper sandbox",
        options,
        Box::new(|_| Ok(Box::new(Panel::new(commands, status)))),
    )
    .map_err(|e| format!("cannot open the panel: {e}"))
}

/// One form field: numbers (edited with drag boxes) or text.
enum Field {
    Nums(Vec<f64>),
    Text(String),
}

struct Kind {
    name: &'static str,
    what: &'static str,
    fields: Vec<(&'static str, Field)>,
}

struct Panel {
    tx: Sender<String>,
    status: SharedStatus,
    kinds: Vec<Kind>,
    selected: usize,
    throw_speed: f64,
    walk_speed: f64,
    throw_radius: f64,
    throw_mass: f64,
    file: String,
    typed: String,
}

impl Panel {
    fn new(tx: Sender<String>, status: SharedStatus) -> Self {
        // A form for every kind of scene item, filled with its defaults.
        let kinds = scene::kinds()
            .into_iter()
            .map(|(name, keys, what)| Kind {
                name,
                what,
                fields: keys
                    .into_iter()
                    .map(|(key, default)| {
                        let default = match (default, key) {
                            ("-", "pos") => "1,0,1",
                            ("-", _) => "1,0",
                            (d, _) => d,
                        };
                        let nums: Option<Vec<f64>> =
                            default.split(',').map(|x| x.parse().ok()).collect();
                        let field = match nums {
                            Some(v) if key != "name" => Field::Nums(v),
                            _ => Field::Text(default.to_string()),
                        };
                        (key, field)
                    })
                    .collect(),
            })
            .collect::<Vec<_>>();
        let selected = kinds.iter().position(|k| k.name == "ball").unwrap_or(0);
        Self {
            tx,
            status,
            kinds,
            selected,
            throw_speed: 5.0,
            walk_speed: 1.0,
            throw_radius: 0.1,
            throw_mass: 1.0,
            file: "my.scene".into(),
            typed: String::new(),
        }
    }

    fn send(&self, cmd: String) {
        if self.tx.send(cmd).is_err() {
            self.status
                .lock()
                .unwrap()
                .say("the simulation has stopped");
        }
    }

    /// The scene line for the form of the selected kind.
    fn spec(&self) -> String {
        let k = &self.kinds[self.selected];
        let mut s = k.name.to_string();
        for (key, f) in &k.fields {
            match f {
                Field::Nums(v) => {
                    let v: Vec<String> = v.iter().map(|x| short(*x)).collect();
                    s += &format!(" {key}={}", v.join(","));
                }
                Field::Text(t) if !t.trim().is_empty() => s += &format!(" {key}={}", t.trim()),
                Field::Text(_) => {}
            }
        }
        s
    }
}

/// A number without needless digits: 0.1, 2, 0.333.
fn short(x: f64) -> String {
    let r = (x * 1000.0).round() / 1000.0;
    format!("{r}")
}

impl eframe::App for Panel {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        // The simulation changes on its own: look again a few times a second.
        ui.ctx()
            .request_repaint_after(std::time::Duration::from_millis(150));
        let st = self.status.lock().unwrap().clone();

        egui::CentralPanel::default().show(ui, |ui| {
            egui::ScrollArea::vertical().show(ui, |ui| {
                // ---- Time ----
                ui.heading("Simulation");
                ui.label(format!("t = {:.1} s    {}", st.time, st.info));
                ui.horizontal(|ui| {
                    let (label, cmd) = if st.paused {
                        ("▶ Play", "play")
                    } else {
                        ("⏸ Pause", "pause")
                    };
                    if ui.button(label).clicked() {
                        self.send(cmd.into());
                    }
                    if ui
                        .button("⟲ Reset")
                        .on_hover_text("back to the start, keeping what was added")
                        .clicked()
                    {
                        self.send("reset".into());
                    }
                    if ui
                        .button("🗑 Clear all")
                        .on_hover_text("remove everything that was added")
                        .clicked()
                    {
                        self.send("clear".into());
                    }
                });
                ui.separator();

                // ---- Driving the robot (its controller decides how; see `sandbox::Drive`) ----
                ui.heading("Robot");
                ui.horizontal(|ui| {
                    for (label, cmd) in [
                        ("🚶 Walk", "walk"),
                        ("✋ Stop", "stop"),
                        ("⬅ Left", "left"),
                        ("⬆ Straight", "straight"),
                        ("Right ➡", "right"),
                        ("🙃 Stand up", "upright"),
                    ] {
                        if ui.button(label).clicked() {
                            self.send(cmd.into());
                        }
                    }
                });
                ui.horizontal(|ui| {
                    ui.add(egui::Slider::new(&mut self.walk_speed, 0.2..=1.5).text("speed"));
                    if ui.button("set").clicked() {
                        self.send(format!("walk {}", short(self.walk_speed)));
                    }
                });
                ui.separator();

                // ---- Add ----
                ui.heading("Add");
                let names: Vec<&str> = self.kinds.iter().map(|k| k.name).collect();
                egui::ComboBox::from_id_salt("kind")
                    .selected_text(names[self.selected])
                    .show_ui(ui, |ui| {
                        for (i, n) in names.iter().enumerate() {
                            ui.selectable_value(&mut self.selected, i, *n);
                        }
                    });
                let kind = &mut self.kinds[self.selected];
                ui.label(egui::RichText::new(kind.what).weak());
                egui::Grid::new("fields").num_columns(2).show(ui, |ui| {
                    for (key, f) in kind.fields.iter_mut() {
                        ui.label(*key);
                        ui.horizontal(|ui| match f {
                            Field::Nums(v) => {
                                let whole = matches!(*key, "steps" | "seed");
                                let speed = match *key {
                                    "yaw" | "angle" => 1.0,
                                    _ if whole => 1.0,
                                    "pos" | "at" => 0.05,
                                    _ => 0.01,
                                };
                                for x in v.iter_mut() {
                                    let mut d = egui::DragValue::new(x).speed(speed);
                                    if whole {
                                        d = d.fixed_decimals(0).range(0.0..=200.0);
                                    } else if matches!(*key, "mass" | "radius" | "size") {
                                        d = d.range(0.001..=1000.0);
                                    }
                                    ui.add(d);
                                }
                            }
                            Field::Text(t) => {
                                ui.add(egui::TextEdit::singleline(t).desired_width(120.0));
                            }
                        });
                        ui.end_row();
                    }
                });
                let spec = self.spec();
                ui.horizontal(|ui| {
                    if ui.button("➕ Add").clicked() {
                        self.send(spec.clone());
                    }
                    ui.label(egui::RichText::new(&spec).monospace().small().weak());
                });
                ui.separator();

                // ---- Throw ----
                ui.heading("Throw a ball at the robot");
                ui.add(egui::Slider::new(&mut self.throw_speed, 1.0..=15.0).text("speed m/s"));
                ui.add(egui::Slider::new(&mut self.throw_radius, 0.03..=0.4).text("radius m"));
                ui.add(
                    egui::Slider::new(&mut self.throw_mass, 0.05..=20.0)
                        .logarithmic(true)
                        .text("mass kg"),
                );
                if ui.button("🏐 Throw").clicked() {
                    self.send(format!(
                        "throw speed={} radius={} mass={}",
                        short(self.throw_speed),
                        short(self.throw_radius),
                        short(self.throw_mass)
                    ));
                }
                ui.separator();

                // ---- What is in the world ----
                ui.heading(format!("In the world ({})", st.items.len()));
                if st.items.is_empty() {
                    ui.label(egui::RichText::new("nothing added yet").weak());
                }
                for (k, item) in st.items.iter().enumerate() {
                    ui.horizontal(|ui| {
                        if ui.small_button("✕").on_hover_text("remove").clicked() {
                            // By name when it has one (numbers shift as things go).
                            let name = item
                                .split_whitespace()
                                .find_map(|w| w.strip_prefix("name="));
                            self.send(match name {
                                Some(n) => format!("remove {n}"),
                                None => format!("remove {}", k + 1),
                            });
                        }
                        ui.label(egui::RichText::new(item).monospace().small());
                    });
                }
                ui.separator();

                // ---- Scene file ----
                ui.heading("Scene file");
                ui.horizontal(|ui| {
                    ui.add(egui::TextEdit::singleline(&mut self.file).desired_width(160.0));
                    if ui.button("💾 Save").clicked() {
                        self.send(format!("save {}", self.file));
                    }
                    if ui.button("📂 Load").clicked() {
                        self.send(format!("load {}", self.file));
                    }
                });
                ui.separator();

                // ---- Command line ----
                ui.heading("Command");
                let edit = ui.add(
                    egui::TextEdit::singleline(&mut self.typed)
                        .hint_text("e.g. ball pos=0,0,2 radius=0.2   (help)")
                        .desired_width(f32::INFINITY),
                );
                if edit.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter)) {
                    let cmd = std::mem::take(&mut self.typed);
                    self.send(cmd);
                    edit.request_focus();
                }
                ui.separator();

                // ---- Replies ----
                for line in st.log.iter().rev().take(8) {
                    let text = egui::RichText::new(line).monospace().small();
                    ui.label(if line.starts_with("error") {
                        text.color(egui::Color32::from_rgb(220, 90, 80))
                    } else {
                        text
                    });
                }
            });
        });
    }
}
