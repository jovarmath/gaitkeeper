//! egui forms for changing a running `sandbox`: add any scene item, throw a ball, the list
//! of what was added. Each returns the text command to run (see `sandbox::COMMANDS`), so
//! the caller decides how it reaches the simulation. Used by the sandbox panel (`panel`)
//! and the simulator app (`studio`).

use crate::world::scene;
use eframe::egui;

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

/// A form for every kind of scene item, filled with its defaults.
pub struct AddForm {
    kinds: Vec<Kind>,
    selected: usize,
}

impl Default for AddForm {
    fn default() -> Self {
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
        Self { kinds, selected }
    }
}

impl AddForm {
    /// The scene line for the form of the selected kind.
    pub fn spec(&self) -> String {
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

    /// Draw the form; the item to add when its button is pressed.
    pub fn ui(&mut self, ui: &mut egui::Ui) -> Option<String> {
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
        let mut out = None;
        ui.horizontal(|ui| {
            if ui.button("Add").clicked() {
                out = Some(spec.clone());
            }
            ui.label(egui::RichText::new(&spec).monospace().small().weak());
        });
        out
    }
}

/// Sliders for a thrown ball.
pub struct ThrowForm {
    pub speed: f64,
    pub radius: f64,
    pub mass: f64,
}

impl Default for ThrowForm {
    fn default() -> Self {
        Self {
            speed: 5.0,
            radius: 0.1,
            mass: 1.0,
        }
    }
}

impl ThrowForm {
    /// Draw the sliders; the `throw` command when its button is pressed.
    pub fn ui(&mut self, ui: &mut egui::Ui) -> Option<String> {
        ui.add(egui::Slider::new(&mut self.speed, 1.0..=15.0).text("speed m/s"));
        ui.add(egui::Slider::new(&mut self.radius, 0.03..=0.4).text("radius m"));
        ui.add(
            egui::Slider::new(&mut self.mass, 0.05..=20.0)
                .logarithmic(true)
                .text("mass kg"),
        );
        ui.button("Throw").clicked().then(|| {
            format!(
                "throw speed={} radius={} mass={}",
                short(self.speed),
                short(self.radius),
                short(self.mass)
            )
        })
    }
}

/// The added items, each with a remove button; the `remove` command when one is pressed.
pub fn items_ui(ui: &mut egui::Ui, items: &[String]) -> Option<String> {
    if items.is_empty() {
        ui.label(egui::RichText::new("nothing added yet").weak());
    }
    let mut out = None;
    for (k, item) in items.iter().enumerate() {
        ui.horizontal(|ui| {
            if ui.small_button("x").on_hover_text("remove").clicked() {
                // By name when it has one (numbers shift as things go).
                let name = item
                    .split_whitespace()
                    .find_map(|w| w.strip_prefix("name="));
                out = Some(match name {
                    Some(n) => format!("remove {n}"),
                    None => format!("remove {}", k + 1),
                });
            }
            ui.label(egui::RichText::new(item).monospace().small());
        });
    }
    out
}

/// A number without needless digits: 0.1, 2, 0.333.
pub fn short(x: f64) -> String {
    let r = (x * 1000.0).round() / 1000.0;
    format!("{r}")
}
