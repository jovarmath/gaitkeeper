//! How close are we to MuJoCo on every robot in MuJoCo Menagerie?
//!
//! Loads each scene `scripts/menagerie_reference.py` recorded, runs it from the same start
//! as MuJoCo, and reports per scene: whether it loads, the warnings (features we skip), the
//! error in the starting acceleration and along 500 steps, and our time per step against
//! MuJoCo's. Then the warnings ranked by how many robots they affect: the to-do list.
//!
//! ```text
//! git clone --depth 1 https://github.com/google-deepmind/mujoco_menagerie assets/menagerie_full
//! uv run --no-project --with mujoco --with numpy python -I scripts/menagerie_reference.py \
//!     assets/menagerie_full target/menagerie
//! cargo run --release --example menagerie -- assets/menagerie_full target/menagerie [FILTER]
//! ```
//!
//! Also writes `target/menagerie/REPORT.md`.

use gaitkeeper::io::mjcf::{MjcfOptions, load_mjcf_file};
use gaitkeeper::{Data, forward, step};
use serde_json::Value;
use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::time::Instant;

fn vec(v: &Value) -> Vec<f64> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_f64().unwrap())
        .collect()
}

/// Largest difference, relative to the largest reference value (at least 1).
fn rel_err(ours: &[f64], theirs: &[f64]) -> f64 {
    if ours.len() != theirs.len() {
        return f64::INFINITY;
    }
    let size = theirs.iter().fold(1.0f64, |m, x| m.max(x.abs()));
    ours.iter()
        .zip(theirs)
        // NaN (a blown-up state) is no match: f64::max would skip it.
        .map(|(a, b)| (a - b).abs())
        .map(|d| if d.is_nan() { f64::INFINITY } else { d })
        .fold(0.0, f64::max)
        / size
}

/// A warning with the model-specific names (in quotes) taken out, to count it across models.
fn generic(w: &str) -> String {
    let mut out = String::new();
    let mut quoted = false;
    for c in w.chars() {
        match c {
            '\'' => {
                quoted = !quoted;
                out.push_str(if quoted { "'…" } else { "'" });
            }
            _ if quoted => {}
            _ => out.push(c),
        }
    }
    out.split(", e.g.").next().unwrap().to_string()
}

fn panic_text(p: &Box<dyn std::any::Any + Send>) -> String {
    p.downcast_ref::<String>()
        .cloned()
        .or_else(|| p.downcast_ref::<&str>().map(|s| s.to_string()))
        .unwrap_or_default()
}

#[derive(Default)]
struct Row {
    name: String,
    nv: usize,
    status: &'static str,
    note: String,
    qacc: f64,
    traj: Vec<(u64, f64)>,
    ours_us: f64,
    mj_us: f64,
    warnings: Vec<String>,
}

fn run(root: &str, rec: &Value, name: &str) -> Row {
    let mut row = Row {
        name: name.to_string(),
        nv: rec["nv"].as_u64().unwrap_or(0) as usize,
        mj_us: rec["us_per_step"].as_f64().unwrap_or(0.0),
        ..Default::default()
    };
    let path = format!("{root}/{}", rec["path"].as_str().unwrap());
    if let Some(e) = rec.get("error") {
        row.status = "MJ-ERR";
        row.note = format!("MuJoCo failed: {e}");
        return row;
    }
    let mjcf = match std::panic::catch_unwind(|| load_mjcf_file(&path, &MjcfOptions::default())) {
        Ok(Ok(m)) => m,
        Ok(Err(e)) => {
            row.status = "LOAD";
            row.note = e.to_string();
            return row;
        }
        Err(p) => {
            row.status = "PANIC";
            row.note = format!("loader panicked: {}", panic_text(&p));
            return row;
        }
    };
    row.warnings = mjcf.warnings.clone();
    let mut model = mjcf.model;
    let dims = (model.nq(), model.nv(), model.nu());
    let want = (
        rec["nq"].as_u64().unwrap() as usize,
        row.nv,
        rec["nu"].as_u64().unwrap() as usize,
    );
    if dims != want {
        row.status = "DIMS";
        row.note = format!("nq/nv/nu {dims:?}, MuJoCo {want:?}");
        return row;
    }
    let start = &rec["start"];
    let set = |data: &mut Data| {
        data.qpos.copy_from_slice(&vec(&start["qpos"]));
        data.qvel.copy_from_slice(&vec(&start["qvel"]));
        data.ctrl.copy_from_slice(&vec(&start["ctrl"]));
        let act = vec(&start["act"]);
        if act.len() == data.act.len() {
            data.act.copy_from_slice(&act);
        }
    };

    // Timing first, with the model's own solver options (as MuJoCo's timing run).
    let timed = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let mut best = f64::INFINITY;
        let mut data = Data::new(&model);
        for _ in 0..3 {
            set(&mut data);
            let t = Instant::now();
            for _ in 0..1000 {
                step(&model, &mut data);
            }
            best = best.min(t.elapsed().as_secs_f64() / 1000.0 * 1e6);
        }
        best
    }));
    let us = match timed {
        Ok(us) => us,
        Err(p) => {
            row.status = "PANIC";
            row.note = format!("stepping panicked: {}", panic_text(&p));
            return row;
        }
    };
    row.ours_us = us;

    // Accuracy, with the reference's solver tolerance.
    if let gaitkeeper::Solver::Constraint(o) = &mut model.solver {
        o.tolerance = 1e-15;
        o.iterations = o.iterations.max(1000);
    }
    let mut data = Data::new(&model);
    set(&mut data);
    forward(&model, &mut data);
    row.qacc = rel_err(&data.qacc, &vec(&rec["first"]["qacc"])); // for information
    let first = &rec["first"];
    let nefc = first["nefc"].as_u64().unwrap() as usize;
    if data.efc.len() != nefc {
        row.note = format!("{} constraint rows, MuJoCo {nefc}", data.efc.len());
    }
    // The first term that disagrees at the start, in the order they are computed.
    let nv = model.nv();
    let qm_diag: Vec<f64> = (0..nv).map(|i| data.qm[i * nv + i]).collect();
    for (key, ours) in [
        ("qM_diag", &qm_diag),
        ("qfrc_bias", &data.qfrc_bias),
        ("qfrc_passive", &data.qfrc_passive),
        ("qfrc_actuator", &data.qfrc_actuator),
        ("qfrc_constraint", &data.qfrc_contact),
    ] {
        if let Some(v) = first.get(key) {
            let e = rel_err(ours, &vec(v));
            if e > 1e-8 {
                let worst = (0..nv)
                    .max_by(|&a, &b| {
                        let d = |i: usize| (ours[i] - v[i].as_f64().unwrap()).abs();
                        d(a).total_cmp(&d(b))
                    })
                    .unwrap_or(0);
                let dof_joint = (0..model.njoints())
                    .find(|&j| {
                        let a = model.joints.dof_adr[j];
                        (a..a + model.joints.kind[j].nv()).contains(&worst)
                    })
                    .map(|j| model.joints.name[j].clone())
                    .unwrap_or_default();
                row.note = format!(
                    "{key} differs by {e:.0e} (worst at DOF {worst}, joint '{dof_joint}') {}",
                    row.note
                );
                break;
            }
        }
    }
    set(&mut data);
    let mut done = 0;
    for cp in rec["checkpoints"].as_array().unwrap() {
        let target = cp["step"].as_u64().unwrap();
        while done < target {
            step(&model, &mut data);
            done += 1;
        }
        let e = rel_err(&data.qpos, &vec(&cp["qpos"])).max(rel_err(&data.qvel, &vec(&cp["qvel"])));
        row.traj
            .push((target, if e.is_nan() { f64::INFINITY } else { e }));
    }
    let at = |k: u64| {
        row.traj
            .iter()
            .find(|t| t.0 == k)
            .map_or(f64::INFINITY, |t| t.1)
    };
    // Graded on the state: MuJoCo's `mj_forward` acceleration leaves out the implicit
    // integrators' damping correction (applied in `mj_step`), ours includes it.
    row.status = if at(100) < 1e-6 {
        "MATCH"
    } else if at(10) < 1e-6 {
        "CLOSE" // same physics; chaotic contact makes the long run drift apart
    } else {
        "DIFF"
    };
    row
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let root = args.first().map_or("assets/menagerie_full", String::as_str);
    let refs = args.get(1).map_or("target/menagerie", String::as_str);
    let filter = args.get(2).cloned().unwrap_or_default();
    let mut files: Vec<_> = std::fs::read_dir(refs)
        .expect("run scripts/menagerie_reference.py first")
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|e| e == "json"))
        .filter(|p| p.to_string_lossy().contains(&filter))
        .collect();
    files.sort();
    std::panic::set_hook(Box::new(|_| {}));

    let mut rows = Vec::new();
    for f in &files {
        let rec: Value = serde_json::from_str(&std::fs::read_to_string(f).unwrap()).unwrap();
        let name = f.file_stem().unwrap().to_string_lossy().to_string();
        let row = run(root, &rec, &name);
        println!(
            "{:<48} {:<6} nv={:<3} qacc {:>7.1e}  traj {}  {:>7.1} µs vs MuJoCo {:>6.1} ({:.2}×)  {} warnings {}",
            row.name,
            row.status,
            row.nv,
            row.qacc,
            row.traj
                .iter()
                .map(|(_, e)| format!("{e:.0e}"))
                .collect::<Vec<_>>()
                .join("/"),
            row.ours_us,
            row.mj_us,
            row.ours_us / row.mj_us.max(1e-9),
            row.warnings.len(),
            row.note
        );
        rows.push(row);
    }

    // Summary and the ranked to-do list.
    let mut report = String::new();
    let count = |s: &str| rows.iter().filter(|r| r.status == s).count();
    let _ = writeln!(report, "# Menagerie vs MuJoCo\n");
    let _ = writeln!(
        report,
        "{} scenes: {} match (100 steps to 1e-6), {} close (10 steps), {} differ, {} fail to load, {} panic, {} wrong sizes.\n",
        rows.len(),
        count("MATCH"),
        count("CLOSE"),
        count("DIFF"),
        count("LOAD"),
        count("PANIC"),
        count("DIMS")
    );
    let clean = rows
        .iter()
        .filter(|r| r.warnings.is_empty() && matches!(r.status, "MATCH" | "CLOSE"))
        .count();
    let _ = writeln!(report, "{clean} of them load with no warning and match.\n");
    let timed: Vec<&Row> = rows
        .iter()
        .filter(|r| r.ours_us > 0.0 && r.mj_us > 0.0)
        .collect();
    if !timed.is_empty() {
        let geo = (timed
            .iter()
            .map(|r| (r.ours_us / r.mj_us).ln())
            .sum::<f64>()
            / timed.len() as f64)
            .exp();
        let faster = timed.iter().filter(|r| r.ours_us < r.mj_us).count();
        let _ = writeln!(
            report,
            "Speed: {geo:.2}× MuJoCo's time per step (geometric mean over {}), faster on {faster}.\n",
            timed.len()
        );
    }
    let mut by_warning: BTreeMap<String, Vec<&str>> = BTreeMap::new();
    for r in &rows {
        let mut seen: Vec<String> = r.warnings.iter().map(|w| generic(w)).collect();
        seen.sort();
        seen.dedup();
        for w in seen {
            by_warning.entry(w).or_default().push(&r.name);
        }
    }
    let mut ranked: Vec<_> = by_warning.into_iter().collect();
    ranked.sort_by_key(|(_, v)| std::cmp::Reverse(v.len()));
    let _ = writeln!(report, "## Missing features, by scenes affected\n");
    for (w, v) in &ranked {
        let _ = writeln!(
            report,
            "- **{}** {w} ({})",
            v.len(),
            v.iter().take(4).cloned().collect::<Vec<_>>().join(", ")
        );
    }
    let _ = writeln!(report, "\n## Failures\n");
    for r in rows
        .iter()
        .filter(|r| !matches!(r.status, "MATCH" | "CLOSE"))
    {
        let _ = writeln!(
            report,
            "- {} **{}** qacc {:.1e} {}",
            r.name, r.status, r.qacc, r.note
        );
    }
    let _ = writeln!(report, "\n## Speed (µs per step, ours / MuJoCo)\n");
    let mut by_speed: Vec<&Row> = timed.clone();
    by_speed.sort_by(|a, b| (b.ours_us / b.mj_us).total_cmp(&(a.ours_us / a.mj_us)));
    for r in by_speed {
        let _ = writeln!(
            report,
            "- {} nv={}: {:.1} / {:.1} = {:.2}×",
            r.name,
            r.nv,
            r.ours_us,
            r.mj_us,
            r.ours_us / r.mj_us
        );
    }
    std::fs::write(format!("{refs}/REPORT.md"), &report).unwrap();
    println!("\n{}", report.split("\n## Failures").next().unwrap());
}
