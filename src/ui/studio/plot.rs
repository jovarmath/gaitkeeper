//! Line plots of recorded quantities over time, drawn with egui's painter.

use eframe::egui::{self, Color32, Pos2, Rect, Stroke};

/// Line colours, one per series in turn.
pub const COLORS: [Color32; 8] = [
    Color32::from_rgb(76, 120, 168),
    Color32::from_rgb(245, 133, 24),
    Color32::from_rgb(84, 162, 75),
    Color32::from_rgb(228, 87, 86),
    Color32::from_rgb(114, 183, 178),
    Color32::from_rgb(178, 121, 162),
    Color32::from_rgb(238, 202, 59),
    Color32::from_rgb(157, 117, 93),
];

/// Round tick spacing for a span: 1, 2 or 5 times a power of ten, about `n` ticks.
pub fn tick_step(span: f64, n: f64) -> f64 {
    if span.is_nan() || span <= 0.0 || !span.is_finite() {
        return 1.0;
    }
    let raw = span / n;
    let p = 10f64.powf(raw.log10().floor());
    let m = raw / p;
    p * if m < 1.5 {
        1.0
    } else if m < 3.5 {
        2.0
    } else if m < 7.5 {
        5.0
    } else {
        10.0
    }
}

/// The y range to show: the data's, padded, never empty.
pub fn y_range(rows: &[(f64, Vec<f64>)]) -> [f64; 2] {
    let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
    for (_, v) in rows {
        for &y in v.iter().filter(|y| y.is_finite()) {
            lo = lo.min(y);
            hi = hi.max(y);
        }
    }
    if !lo.is_finite() {
        return [-1.0, 1.0];
    }
    let pad = ((hi - lo) * 0.08).max(1e-6 * (1.0 + lo.abs().max(hi.abs())));
    [lo - pad, hi + pad]
}

/// Draw `rows` (time, one value per series) in `rect`; `cursor` marks a time (rewinding).
/// The response says where the plot was clicked or dragged (see `time_at`).
pub fn draw(
    ui: &mut egui::Ui,
    rect: Rect,
    rows: &[(f64, Vec<f64>)],
    labels: &[String],
    first_color: usize,
    cursor: Option<f64>,
) -> egui::Response {
    let resp = ui.allocate_rect(rect, egui::Sense::click_and_drag());
    let p = ui.painter_at(rect);
    let style = ui.visuals();
    p.rect_filled(rect, 2.0, style.extreme_bg_color);
    let (Some(first), Some(last)) = (rows.first(), rows.last()) else {
        p.text(
            rect.center(),
            egui::Align2::CENTER_CENTER,
            "nothing recorded yet: play the simulation",
            egui::FontId::proportional(13.0),
            style.weak_text_color(),
        );
        return resp;
    };
    let plot = Rect::from_min_max(
        rect.min + egui::vec2(52.0, 6.0),
        rect.max - egui::vec2(8.0, 18.0),
    );
    let [t0, t1] = [first.0, last.0.max(first.0 + 1e-6)];
    let [y0, y1] = y_range(rows);
    let x = |t: f64| plot.left() + ((t - t0) / (t1 - t0)) as f32 * plot.width();
    let y = |v: f64| plot.bottom() - ((v - y0) / (y1 - y0)) as f32 * plot.height();
    let grid = Stroke::new(1.0, style.faint_bg_color.gamma_multiply(2.0));
    let small = egui::FontId::proportional(10.0);
    let weak = style.weak_text_color();

    // Grid and ticks.
    let dy = tick_step(y1 - y0, 4.0);
    let mut v = (y0 / dy).ceil() * dy;
    while v <= y1 {
        let yy = y(v);
        p.hline(plot.x_range(), yy, grid);
        let txt = if dy >= 1.0 {
            format!("{v:.0}")
        } else {
            format!("{v:.*}", (-dy.log10()).ceil() as usize)
        };
        p.text(
            Pos2::new(plot.left() - 4.0, yy),
            egui::Align2::RIGHT_CENTER,
            txt,
            small.clone(),
            weak,
        );
        v += dy;
    }
    let dt = tick_step(t1 - t0, 6.0);
    let mut t = (t0 / dt).ceil() * dt;
    while t <= t1 {
        let xx = x(t);
        p.vline(xx, plot.y_range(), grid);
        p.text(
            Pos2::new(xx, plot.bottom() + 2.0),
            egui::Align2::CENTER_TOP,
            format!("{t:.1} s"),
            small.clone(),
            weak,
        );
        t += dt;
    }

    // Lines (at most ~2 points per pixel).
    let n = labels.len();
    let stride = (rows.len() / (2.0 * plot.width()).max(1.0) as usize).max(1);
    for k in 0..n {
        let pts: Vec<Pos2> = rows
            .iter()
            .step_by(stride)
            .chain(std::iter::once(last))
            .filter_map(|(t, v)| {
                v.get(k)
                    .filter(|y| y.is_finite())
                    .map(|&yv| Pos2::new(x(*t), y(yv)))
            })
            .collect();
        p.add(egui::Shape::line(
            pts,
            Stroke::new(1.5, COLORS[(first_color + k) % COLORS.len()]),
        ));
    }

    // Legend, top left.
    for (k, l) in labels.iter().enumerate() {
        let at = plot.left_top() + egui::vec2(6.0, 4.0 + 13.0 * k as f32);
        p.text(
            at,
            egui::Align2::LEFT_TOP,
            l,
            small.clone(),
            COLORS[(first_color + k) % COLORS.len()],
        );
    }

    // The rewind cursor, and the values under the mouse.
    if let Some(c) = cursor.filter(|c| (t0..=t1).contains(c)) {
        p.vline(
            x(c),
            plot.y_range(),
            Stroke::new(1.5, style.strong_text_color()),
        );
    }
    if let Some(m) = resp.hover_pos().filter(|m| plot.contains(*m)) {
        let tm = t0 + ((m.x - plot.left()) / plot.width()) as f64 * (t1 - t0);
        let k = rows.partition_point(|r| r.0 < tm).min(rows.len() - 1);
        let (tr, vals) = &rows[k];
        p.vline(x(*tr), plot.y_range(), Stroke::new(1.0, weak));
        let mut txt = format!("t = {tr:.3} s");
        for (l, v) in labels.iter().zip(vals) {
            txt += &format!("\n{l}: {v:.4}");
        }
        p.text(
            m + egui::vec2(10.0, 0.0),
            egui::Align2::LEFT_TOP,
            txt,
            small,
            style.text_color(),
        );
    }
    resp
}

/// The time at screen x `px` in a plot drawn in `rect` over `rows` (for click-to-rewind).
pub fn time_at(rect: Rect, rows: &[(f64, Vec<f64>)], px: f32) -> Option<f64> {
    let (t0, t1) = (rows.first()?.0, rows.last()?.0);
    let left = rect.left() + 52.0;
    let width = (rect.width() - 60.0).max(1.0);
    Some(t0 + (((px - left) / width).clamp(0.0, 1.0) as f64) * (t1 - t0))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ticks_are_round_and_ranges_padded() {
        assert_eq!(tick_step(10.0, 5.0), 2.0);
        assert_eq!(tick_step(0.3, 4.0), 0.1);
        assert_eq!(tick_step(7.0, 4.0), 2.0);
        assert!((tick_step(0.0012, 4.0) - 0.0002).abs() < 1e-12);
        let r = y_range(&[(0.0, vec![1.0, 3.0]), (1.0, vec![2.0, f64::NAN])]);
        assert!(r[0] < 1.0 && r[1] > 3.0);
        assert_eq!(y_range(&[]), [-1.0, 1.0]);
        let flat = y_range(&[(0.0, vec![5.0]), (1.0, vec![5.0])]);
        assert!(flat[0] < 5.0 && flat[1] > 5.0);
    }
}
