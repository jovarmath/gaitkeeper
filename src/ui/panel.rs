//! A small control window for a running `sandbox` (enable with `--features gui`): add
//! things, throw balls, pause, reset, save. It sits beside the Rerun viewer, which shows the
//! result; Rerun itself is not changed.
//!
//! The panel never touches the simulation directly: every button sends a text command (the
//! same ones you can type, see `sandbox::COMMANDS`) down a channel, and the simulation
//! thread reports back through `Status`. So the simulation can run on its own thread at its
//! own pace, and the panel can be closed without stopping it.

use crate::ui::forms::{self, AddForm, ThrowForm, short};
use crate::world::sandbox::SharedStatus;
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

struct Panel {
    tx: Sender<String>,
    status: SharedStatus,
    add: AddForm,
    throw: ThrowForm,
    walk_speed: f64,
    file: String,
    typed: String,
}

impl Panel {
    fn new(tx: Sender<String>, status: SharedStatus) -> Self {
        Self {
            tx,
            status,
            add: AddForm::default(),
            throw: ThrowForm::default(),
            walk_speed: 1.0,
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
                if let Some(cmd) = self.add.ui(ui) {
                    self.send(cmd);
                }
                ui.separator();

                // ---- Throw ----
                ui.heading("Throw a ball at the robot");
                if let Some(cmd) = self.throw.ui(ui) {
                    self.send(cmd);
                }
                ui.separator();

                // ---- What is in the world ----
                ui.heading(format!("In the world ({})", st.items.len()));
                if let Some(cmd) = forms::items_ui(ui, &st.items) {
                    self.send(cmd);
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
