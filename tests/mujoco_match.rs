//! Same model, same state: do we compute what MuJoCo computes?
//!
//! `tests/fixtures/*.json` hold MuJoCo's own numbers (made by `scripts/mujoco_reference.py`)
//! for the MJCF model next to them: mass matrices, bias forces, damping and actuator forces at
//! random states, and a 200-step trajectory. Contact and joint limits are off on both sides:
//! that is where this library deliberately differs (soft contact). Everything else should
//! agree to rounding error.

use gaitkeeper::io::mjcf::{MjcfOptions, load_mjcf_file};
use gaitkeeper::{Data, Model, forward, step};
use serde_json::Value;

fn fixture(name: &str) -> (Model, Value) {
    let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/");
    let mjcf = load_mjcf_file(format!("{dir}{name}.xml"), &MjcfOptions::default()).unwrap();
    let mut model = mjcf.model;
    // MuJoCo ran without limits, contact and joint friction.
    model.joints.range.fill(None);
    model.joints.frictionloss.fill(0.0);
    model.ground = None;
    model
        .spheres
        .surface
        .iter_mut()
        .for_each(|s| (s.contype, s.conaffinity) = (0, 0));
    model
        .geoms
        .surface
        .iter_mut()
        .for_each(|s| (s.contype, s.conaffinity) = (0, 0));
    let json = std::fs::read_to_string(format!("{dir}{name}.json")).unwrap();
    (model, serde_json::from_str(&json).unwrap())
}

fn vec(v: &Value) -> Vec<f64> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_f64().unwrap())
        .collect()
}

/// Largest error, relative to the size of the numbers compared.
fn rel_err(ours: &[f64], theirs: &[f64]) -> f64 {
    assert_eq!(ours.len(), theirs.len());
    let size = theirs.iter().fold(1.0f64, |m, x| m.max(x.abs()));
    ours.iter()
        .zip(theirs)
        // NaN (a blown-up state) is no match: f64::max would skip it.
        .map(|(a, b)| (a - b).abs())
        .map(|d| if d.is_nan() { f64::INFINITY } else { d })
        .fold(0.0, f64::max)
        / size
}

fn set_state(data: &mut Data, s: &Value) {
    data.qpos.copy_from_slice(&vec(&s["qpos"]));
    data.qvel.copy_from_slice(&vec(&s["qvel"]));
    data.ctrl.copy_from_slice(&vec(&s["ctrl"]));
    if let Some(a) = s.get("act") {
        data.act.copy_from_slice(&vec(a));
    }
    if let Some(t) = s.get("time") {
        data.time = t.as_f64().unwrap();
    }
}

fn check(name: &str) {
    let (model, refs) = fixture(name);
    assert_eq!(
        (model.nq(), model.nv(), model.nu()),
        (
            refs["nq"].as_u64().unwrap() as usize,
            refs["nv"].as_u64().unwrap() as usize,
            refs["nu"].as_u64().unwrap() as usize
        ),
        "{name}: model sizes"
    );
    assert_eq!(model.timestep, refs["timestep"].as_f64().unwrap());
    let mut data = Data::new(&model);
    let mut worst = [0.0f64; 5];

    for (k, s) in refs["samples"].as_array().unwrap().iter().enumerate() {
        set_state(&mut data, s);
        forward(&model, &mut data);
        let checks = [
            ("mass matrix", &data.qm, "mass_matrix"),
            ("bias forces", &data.qfrc_bias, "bias"),
            ("damping", &data.qfrc_passive, "passive"),
            ("actuator forces", &data.qfrc_actuator, "actuator"),
        ];
        for (i, (what, ours, key)) in checks.into_iter().enumerate() {
            let e = rel_err(ours, &vec(&s[key]));
            worst[i] = worst[i].max(e);
            assert!(e < 1e-12, "{name}, state {k}: {what} differ by {e:e}");
        }
    }

    // Simulate from the first state, controls held, and compare along the way.
    let t = &refs["trajectory"];
    set_state(&mut data, t);
    let mut done = 0;
    for cp in t["checkpoints"].as_array().unwrap() {
        let target = cp["step"].as_u64().unwrap() as usize;
        while done < target {
            step(&model, &mut data);
            done += 1;
        }
        let eq = rel_err(&data.qpos, &vec(&cp["qpos"]));
        let ev = rel_err(&data.qvel, &vec(&cp["qvel"]));
        assert!(
            eq < 1e-11 && ev < 1e-11,
            "{name}, step {target}: qpos off by {eq:e}, qvel by {ev:e}"
        );
        worst[4] = worst[4].max(eq).max(ev);
    }
    eprintln!(
        "{name}: worst relative error vs MuJoCo: mass matrix {:.0e}, bias {:.0e}, damping {:.0e}, actuators {:.0e}, 200-step trajectory {:.0e}",
        worst[0], worst[1], worst[2], worst[3], worst[4]
    );
}

#[test]
fn features_model_matches_mujoco() {
    check("features");
}

#[test]
fn menagerie_go2_matches_mujoco() {
    check("go2");
}

/// Contacts and joint limits on: the constraint solver against MuJoCo's own.
#[test]
fn contacts_and_limits_match_mujoco() {
    check_contact("contact", 1e-8);
}

/// condim 4 and 6, priority, solref/solimp, margins, joint friction, limit parameters.
#[test]
fn contact_features_match_mujoco_pyramidal() {
    check_contact("contact_pyramid", 1e-8);
}

/// The same with elliptic friction cones and impratio.
#[test]
fn contact_features_match_mujoco_elliptic() {
    check_contact("contact_elliptic", 1e-8);
}

/// Boxes, capsules and cylinders: MuJoCo's own collision functions for each pair of shapes.
#[test]
fn shape_contacts_match_mujoco() {
    check_contact("contact_shapes", 1e-8);
}

/// Cylinders on boxes and each other, a capsule on a cylinder, ellipsoids: MuJoCo's general
/// convex collision (GJK, EPA, multi-point face clipping).
///
/// The trajectory is compared for the first 10 steps only. Once a cylinder rests flat on a
/// face, MuJoCo keeps 4 of its 16 rim points by a greedy area search that runs through
/// exact ties; which equally good set it keeps is decided by the last bit of the state, so
/// MuJoCo itself would follow another path after a 1e-15 nudge. The sampled states (up
/// to step 400, cylinders settled) still have to match exactly.
#[test]
fn convex_contacts_match_mujoco() {
    check_contact_until("contact_convex", 1e-8, 10);
}

/// Meshes: convex hulls on the floor (plane multi-contact), on each other (GJK, EPA,
/// polygon clipping), every primitive on a static mesh, mass and inertia from the mesh
/// volume, refpos/refquat/scale, a rangefinder hitting a mesh.
///
/// With MuJoCo's own polygon lists everything agrees to rounding. With ours (the same
/// polygons, but each may start at another corner: MuJoCo's order comes from qhull's
/// internals) contacts move by float32 rounding: the vertices are stored as floats, so
/// they sit up to ~1e-8 off the plane of their face, and clipping measures depth from the
/// polygon's first corner.
#[test]
fn mesh_contacts_match_mujoco() {
    check_contact_full("mesh", 1e-9, 1e-9, usize::MAX, true);
    check_contact_full("mesh", 1e-6, 1e-6, usize::MAX, false);
}

/// Heightfields: each grid cell as two triangular prisms (GJK/EPA per prism), rotated and
/// tilted fields, every primitive and a mesh on them, over 50 contacts thinned out the way
/// MuJoCo does, rangefinders hitting the surface.
///
/// The trajectory is compared for the first 10 steps only: MuJoCo itself, nudged by 1e-14,
/// leaves its own path by 1e-3 within 50 steps here (the thinning runs through exact ties
/// on the regular grid, and a cylinder rocks over prism edges). Given our states at every
/// step, MuJoCo computes the same constraint forces; the sampled states (up to step 400)
/// must match exactly.
#[test]
fn hfield_contacts_match_mujoco() {
    check_contact_until("hfield", 1e-8, 10);
}

/// Equality constraints: a four-bar linkage closed by a connect, welds (relative pose from
/// the starting pose, and given with an anchor and torque scale), coupled joints.
#[test]
fn equality_constraints_match_mujoco() {
    check_contact("equality", 1e-8);
}

/// Tendons: fixed and spatial, wrapping around a cylinder and a sphere (side sites outside
/// and inside), a pulley, springs, damping, friction, limits, a tendon coupling and tendon
/// actuators.
#[test]
fn tendons_match_mujoco() {
    check_contact("tendon", 1e-8);
}

/// Every actuator type (motor, position with a filter, velocity, intvelocity, damper,
/// cylinder, muscle, general with affine gain and an integrator, a damping ratio), with
/// MuJoCo's default Euler integrator.
#[test]
fn actuators_match_mujoco_euler() {
    check_contact("actuators_euler", 1e-8);
}

/// The same with the implicitfast integrator (actuator, tendon and gyroscopic damping taken
/// implicitly).
#[test]
fn actuators_match_mujoco_implicitfast() {
    check_contact("actuators_implicitfast", 1e-8);
}

/// The same with RK4.
#[test]
fn actuators_match_mujoco_rk4() {
    check_contact("actuators_rk4", 1e-8);
}

/// Every supported sensor (joint, tendon, actuator, limit, frame with reference frames,
/// IMU, magnetometer, rangefinder, force/torque, touch, subtree, energy, clock), joint
/// springs in hinge, ball and free joints. The trajectory may drift to 1e-8 when the
/// dumbbell lands (an impact on elliptic cones amplifies rounding), then settles back.
#[test]
fn sensors_match_mujoco() {
    check_contact("sensors", 1e-7);
}

/// The Menagerie Go2 dropped on the floor with random motor torques: elliptic cones
/// (impratio 100), condim 6 feet with priority and their own solimp, joint friction, box
/// and cylinder links.
#[test]
fn go2_on_the_floor_matches_mujoco() {
    check_contact("go2_floor", 1e-6);
}

/// `traj_tol`: how far 400 steps may drift. Stiff contact (elliptic cones, impratio 100)
/// amplifies rounding at every stick/slip switch; the forces themselves must agree to 1e-9.
/// `<contact>`: an excluded body pair, explicit pairs (own friction, condim, solref,
/// margin and gap, from default classes, with the floor and geoms that collide with nothing
/// else), and geom `gap`.
#[test]
fn contact_pairs_match_mujoco() {
    check_contact("contact_pairs", 1e-8);
}

/// Primitives fitted to a mesh (sphere, capsule, cylinder, box, ellipsoid; fitscale), by
/// the inertia box and by the bounding box (`fitaabb`): shape, pose and mass.
/// (100 steps: later, one borderline contact makes the full scene rounding-sensitive;
/// each body on its own matches for all 400.)
#[test]
fn mesh_fit_matches_mujoco() {
    check_contact_until("mesh_fit", 1e-8, 100);
}

#[test]
fn mesh_fit_aabb_matches_mujoco() {
    check_contact("mesh_fit_aabb", 1e-8);
}

/// Gravity compensation (passive and through actuators, partial and on a free body) and
/// joint actuator force limits.
#[test]
fn gravcomp_matches_mujoco() {
    check_contact("gravcomp", 1e-8);
}

/// Euler with `eulerdamp` off and a solver stopped at two iterations: the unconverged
/// acceleration is integrated and warm-starts the next step, as in MuJoCo, with its line
/// search held to `ls_iterations`. 100 steps: past them a capped line search meets a tie
/// at a friction kink (the Newton point lands on the bracket's end, inside or out by the
/// last bit), and the two runs part; each step from MuJoCo's own state still agrees.
#[test]
fn eulerdamp_unconverged_matches_mujoco() {
    check_contact_until("eulerdamp_unconverged", 1e-10, 100);
}

/// implicitfast, one Newton iteration and three line-search evaluations: the warm start
/// is the solver's unconverged answer, not the integrator's acceleration.
#[test]
fn solver_capped_matches_mujoco() {
    check_contact_until("solver_capped", 1e-10, 100);
}

/// `<frame>`: nested, rotated, with childclass, in bodies and in the world.
#[test]
fn frames_match_mujoco() {
    check_contact("frames", 1e-8);
}

/// A position-like `<general>` with a positive `biasprm[2]`: a damping ratio.
#[test]
fn general_dampratio_matches_mujoco() {
    check_contact("general_dampratio", 1e-8);
}

/// `<joint type="free">` takes its class's damping, armature and frictionloss;
/// `<freejoint>` takes none.
#[test]
fn free_joint_defaults_match_mujoco() {
    check_contact("free_joint_defaults", 1e-8);
}

/// Connect and weld anchors, and a weld's relpose, on bodies whose joint is away from
/// the body origin.
#[test]
fn equality_joint_pos_matches_mujoco() {
    check_contact("equality_joint_pos", 1e-8);
}

/// `<compiler inertiafromgeom="true" boundmass boundinertia>`.
#[test]
fn inertia_compiler_matches_mujoco() {
    check_contact("inertia_compiler", 1e-8);
}

/// `<adhesion>`: a body pulled along the mean normal of its contacts (gap ones too).
#[test]
fn adhesion_matches_mujoco() {
    check_contact("adhesion", 1e-8);
}

/// Joint `springdamper`: stiffness and damping from a time constant and damping ratio.
#[test]
fn springdamper_matches_mujoco() {
    check_contact("springdamper", 1e-8);
}

/// A heightfield read from a PNG (grey from the red channel, rows flipped).
#[test]
fn hfield_png_matches_mujoco() {
    check_contact("hfield_png", 1e-8);
}

/// Mesh `inertia="shell"`: mass on the surface, also for a flat mesh.
#[test]
fn mesh_shell_matches_mujoco() {
    check_contact("mesh_shell", 1e-8);
}

/// A `<pair>` that sets nothing takes MuJoCo's fixed defaults, not its geoms' values.
#[test]
fn pair_defaults_match_mujoco() {
    check_contact("pair_defaults", 1e-8);
}

/// `<attach>`: a body of another model file, with its defaults, compiler settings,
/// tendons, equalities and actuators, under a name prefix.
#[test]
fn attach_matches_mujoco() {
    check_contact("attach", 1e-8);
}

/// Joints in one body at different positions: each turns about its own anchor.
#[test]
fn joints_apart_match_mujoco() {
    check_contact("joints_apart", 1e-8);
}

/// Joint `ref`: bodies turn (or slide) by `qpos − ref`, and the model starts at `ref`.
#[test]
fn joint_ref_matches_mujoco() {
    check_contact("joint_ref", 1e-8);
}

/// Several top-level `<default>` sections merge into the main class.
#[test]
fn default_merge_matches_mujoco() {
    check_contact("default_merge", 1e-8);
}

/// Site transmissions: thrusters without a reference site, and actuators relative to one.
#[test]
fn site_actuators_match_mujoco() {
    check_contact("site_actuators", 1e-8);
}

/// Connect and weld between sites (rotated and off-centre, and to a world site).
#[test]
fn equality_sites_match_mujoco() {
    check_contact("equality_sites", 1e-8);
}

/// Ball joint limits: one row on the rotation angle, in a chain and on a free body.
#[test]
fn ball_limits_match_mujoco() {
    check_contact("ball_limits", 1e-8);
}

/// The noslip post-pass: boxes, a capsule (condim 4) and a ball (condim 6) on a ramp and the
/// floor, a hinge chain with joint and tendon dry friction, each its own island.
#[test]
fn noslip_matches_mujoco_pyramidal() {
    check_contact("noslip", 1e-8);
}

#[test]
fn noslip_matches_mujoco_elliptic() {
    check_contact("noslip_elliptic", 1e-8);
}

/// The full `implicit` integrator (Coriolis and centrifugal forces taken implicitly,
/// unsymmetric LU): actuators with a spinning free body and ball joint, fluid forces, and
/// contacts with joint friction on elliptic cones.
#[test]
fn implicit_matches_mujoco_actuators() {
    check_contact("actuators_implicit", 1e-8);
}

#[test]
fn implicit_matches_mujoco_fluid() {
    check_contact("fluid_implicit", 1e-8);
}

#[test]
fn implicit_matches_mujoco_contacts() {
    check_contact("contact_implicit", 1e-8);
}

/// Fluid forces (inertia-box and ellipsoid models, wind) with each integrator: the
/// passive forces at random states to rounding error, and 400-step trajectories.
#[test]
fn fluid_forces_match_mujoco_implicitfast() {
    check_contact("fluid", 1e-8);
}

#[test]
fn fluid_forces_match_mujoco_euler() {
    check_contact("fluid_euler", 1e-8);
}

#[test]
fn fluid_forces_match_mujoco_rk4() {
    check_contact("fluid_rk4", 1e-8);
}

fn check_contact(name: &str, traj_tol: f64) {
    check_contact_until(name, traj_tol, usize::MAX);
}

/// As `check_contact`, comparing the trajectory up to step `until`.
fn check_contact_until(name: &str, traj_tol: f64, until: usize) {
    check_contact_full(name, 1e-9, traj_tol, until, false);
}

/// Replace each mesh's polygons by MuJoCo's (recorded in the fixture).
fn use_mujoco_polygons(model: &mut Model, refs: &Value) {
    use gaitkeeper::physics::model::GeomShape;
    let idx = |v: &Value| -> Vec<usize> {
        v.as_array()
            .unwrap()
            .iter()
            .map(|x| x.as_u64().unwrap() as usize)
            .collect()
    };
    let list = |v: &Value| v.as_array().unwrap().clone();
    for shape in &mut model.geoms.shape {
        let GeomShape::Mesh(m) = shape else { continue };
        let p = &refs["meshes"][m.name.as_str()];
        let mut mesh = (**m).clone();
        mesh.polygons = list(&p["polygons"]).iter().map(idx).collect();
        mesh.poly_normal = list(&p["normals"])
            .iter()
            .map(|n| <[f64; 3]>::try_from(vec(n)).unwrap())
            .collect();
        mesh.polymap = list(&p["polymap"]).iter().map(idx).collect();
        *m = std::sync::Arc::new(mesh);
    }
}

/// As `check_contact_until`, with the tolerance on constraint forces, and optionally with
/// MuJoCo's mesh polygons.
fn check_contact_full(
    name: &str,
    force_tol: f64,
    traj_tol: f64,
    until: usize,
    mujoco_polygons: bool,
) {
    let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/");
    let mjcf = load_mjcf_file(format!("{dir}{name}.xml"), &MjcfOptions::default()).unwrap();
    assert!(mjcf.warnings.is_empty(), "{:?}", mjcf.warnings);
    let mut model = mjcf.model;
    let refs: Value =
        serde_json::from_str(&std::fs::read_to_string(format!("{dir}{name}.json")).unwrap())
            .unwrap();
    if mujoco_polygons {
        use_mujoco_polygons(&mut model, &refs);
    }
    // The reference ran MuJoCo to tolerance 1e-15 (scripts/mujoco_reference.py), unless
    // it kept the model's own solver options: then each state's forces depend on the warm
    // start, and only the trajectory is compared.
    let keep_solver = refs["keep_solver"].as_bool().unwrap_or(false);
    if let gaitkeeper::Solver::Constraint(o) = &mut model.solver
        && !keep_solver
    {
        o.tolerance = 1e-15;
        o.iterations = 1000;
        o.ls_tolerance = 1e-15;
    }
    assert_eq!(model.nv(), refs["nv"].as_u64().unwrap() as usize);
    let mut data = Data::new(&model);
    let (mut worst_f, mut worst_rows) = (0.0f64, 0.0f64);
    let samples = if keep_solver {
        &[][..]
    } else {
        refs["samples"].as_array().unwrap()
    };
    for s in samples {
        set_state(&mut data, s);
        forward(&model, &mut data);
        let step = s["step"].as_u64().unwrap();
        // Same rows (count), same forces on the joints.
        let nefc = s["nefc"].as_u64().unwrap() as usize;
        assert_eq!(
            data.efc.len(),
            nefc,
            "step {step}: number of constraint rows"
        );
        let e = rel_err(&data.qfrc_contact, &vec(&s["qfrc_constraint"]));
        worst_f = worst_f.max(e);
        // Row by row (sorted, since rows may come in a different order).
        let sorted = |mut v: Vec<f64>| {
            v.sort_by(f64::total_cmp);
            v
        };
        let er = rel_err(
            &sorted(data.efc.force.clone()),
            &sorted(vec(&s["efc_force"])),
        );
        worst_rows = worst_rows.max(er);
        // Newer fixtures also hold tendon lengths and the forces before constraints.
        for (key, ours) in [
            ("ten_length", &data.ten_length),
            ("ten_velocity", &data.ten_velocity),
            ("qfrc_passive", &data.qfrc_passive),
            ("qfrc_actuator", &data.qfrc_actuator),
            ("sensordata", &data.sensordata),
        ] {
            if let Some(v) = s.get(key) {
                let e = rel_err(ours, &vec(v));
                assert!(e < 1e-12, "step {step}: {key} differs by {e:e}");
            }
        }
        eprintln!("step {step}: {nefc} rows, constraint force error {e:.1e}, row forces {er:.1e}");
    }
    let t = &refs["trajectory"];
    set_state(&mut data, t);
    let (mut done, mut worst_t) = (0, 0.0f64);
    for cp in t["checkpoints"].as_array().unwrap() {
        let target = cp["step"].as_u64().unwrap() as usize;
        if target > until {
            break;
        }
        while done < target {
            step(&model, &mut data);
            done += 1;
        }
        let mut e =
            rel_err(&data.qpos, &vec(&cp["qpos"])).max(rel_err(&data.qvel, &vec(&cp["qvel"])));
        if let Some(a) = cp.get("act") {
            e = e.max(rel_err(&data.act, &vec(a)));
        }
        eprintln!("{name} step {target}: state error {e:.1e}");
        worst_t = worst_t.max(e);
    }
    eprintln!(
        "{name} vs MuJoCo: constraint forces {worst_f:.0e}, rows {worst_rows:.0e}, trajectory {worst_t:.0e}"
    );
    assert!(
        worst_f < force_tol && worst_rows < force_tol,
        "constraint forces differ"
    );
    assert!(worst_t < traj_tol, "trajectory differs");
}

/// `∂ qfrc_bias / ∂ q̇` (what `implicit` adds over `implicitfast`) against central
/// differences, on models with free, ball, hinge and slide joints.
#[test]
fn bias_velocity_derivative_matches_finite_differences() {
    for name in ["actuators_implicitfast", "fluid", "features"] {
        let (model, _) = fixture_model(name);
        let nv = model.nv();
        let mut data = Data::new(&model);
        for (k, v) in data.qvel.iter_mut().enumerate() {
            *v = ((k * 7919) % 13) as f64 / 6.0 - 1.0;
        }
        forward(&model, &mut data);
        let d = gaitkeeper::physics::dynamics::bias_velocity_derivative(&model, &data);
        let h = 1e-6;
        let mut worst = 0.0f64;
        for j in 0..nv {
            let bias = |dv: f64| {
                let mut x = data.clone();
                x.qvel[j] += dv;
                forward(&model, &mut x);
                x.qfrc_bias
            };
            let (p, m) = (bias(h), bias(-h));
            for i in 0..nv {
                let fd = (p[i] - m[i]) / (2.0 * h);
                worst = worst.max((fd - d[i * nv + j]).abs() / (1.0 + fd.abs()));
            }
        }
        eprintln!("{name}: worst {worst:.1e}");
        assert!(worst < 1e-6, "{name}: derivative differs by {worst:e}");
    }
}

fn fixture_model(name: &str) -> (Model, ()) {
    let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/");
    let m = load_mjcf_file(format!("{dir}{name}.xml"), &MjcfOptions::default()).unwrap();
    (m.model, ())
}

/// Mocap bodies moved along set paths (as `scripts/mocap_reference.py`): one pushes a
/// crate across the floor (contacts with a body moved by data), one holds a capsule by a
/// weld and carries a pendulum (a jointed child). Also the keyframe's `mpos`.
#[test]
fn mocap_bodies_match_mujoco() {
    let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/");
    let mjcf = load_mjcf_file(format!("{dir}mocap.xml"), &MjcfOptions::default()).unwrap();
    assert!(mjcf.warnings.is_empty(), "{:?}", mjcf.warnings);
    let model = mjcf.model.clone();
    let refs: Value =
        serde_json::from_str(&std::fs::read_to_string(format!("{dir}mocap.json")).unwrap())
            .unwrap();
    assert_eq!(model.nv(), refs["nv"].as_u64().unwrap() as usize);
    assert_eq!(model.nmocap(), 2);
    let mut data = Data::new(&model);
    let flat = |v: &Value| -> Vec<f64> { v.as_array().unwrap().iter().flat_map(vec).collect() };
    let ours: Vec<f64> = data.mocap_pos.iter().flatten().copied().collect();
    assert!(rel_err(&ours, &flat(&refs["mocap0"])) < 1e-12);

    // The keyframe.
    mjcf.keyframe("raised").unwrap().apply(&mut data);
    let ours: Vec<f64> = data.mocap_pos.iter().flatten().copied().collect();
    assert!(rel_err(&ours, &flat(&refs["key_mocap_pos"])) < 1e-12);
    assert!(rel_err(&data.qpos, &vec(&refs["key_qpos"])) < 1e-12);

    let paths = |t: f64| {
        let pusher = (
            [-0.4 + 0.4 * t, 0.0, 0.1],
            [(0.25 * t).cos(), 0.0, 0.0, (0.25 * t).sin()],
        );
        let hand = (
            [0.2 * (3.0 * t).sin(), 1.0, 1.0 + 0.1 * (3.0 * t).cos()],
            [0.9, 0.2 * (2.0 * t).sin(), 0.3, 0.0],
        );
        [pusher, hand]
    };
    let mut data = Data::new(&model);
    let mut worst = 0.0f64;
    let mut k = 0;
    for i in 0..1000 {
        for (m, (p, q)) in paths(data.time).into_iter().enumerate() {
            data.mocap_pos[m] = p;
            data.mocap_quat[m] = q;
        }
        step(&model, &mut data);
        if (i + 1) % 50 == 0 {
            let r = &refs["steps"][k];
            k += 1;
            let ours_x: Vec<f64> = data.xpos.iter().flatten().copied().collect();
            assert!(
                rel_err(&ours_x, &flat(&r["xpos"])) < 1e-6,
                "body poses, step {}",
                i + 1
            );
            assert_eq!(data.contacts.len(), r["ncon"].as_u64().unwrap() as usize);
            worst = worst.max(rel_err(&data.qpos, &vec(&r["qpos"])));
        }
    }
    println!("mocap: worst qpos difference {worst:.1e}");
    assert!(worst < 1e-6, "trajectory differs: {worst:.1e}");
    assert!(
        data.qpos[0] > 0.2,
        "the pusher moved the crate: {}",
        data.qpos[0]
    );
}

/// Inverse dynamics (`scripts/inverse_reference.py`): at states along a trajectory with an
/// acceleration near the real one, the joint forces that give it (`qfrc_inverse`) and the
/// constraint forces it implies: contacts (pyramidal and elliptic), equalities, limits,
/// joint and tendon friction.
#[test]
fn inverse_dynamics_matches_mujoco() {
    let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/");
    for name in [
        "contact",
        "contact_elliptic",
        "equality",
        "ball_limits",
        "go2_floor",
        "noslip",
        "tendon",
    ] {
        let mjcf = load_mjcf_file(format!("{dir}{name}.xml"), &MjcfOptions::default()).unwrap();
        let model = mjcf.model;
        let refs: Value = serde_json::from_str(
            &std::fs::read_to_string(format!("{dir}inverse_{name}.json")).unwrap(),
        )
        .unwrap();
        assert_eq!(model.nv(), refs["nv"].as_u64().unwrap() as usize);
        let mut data = Data::new(&model);
        let (mut worst, mut worst_c) = (0.0f64, 0.0f64);
        for s in refs["samples"].as_array().unwrap() {
            data.qpos.copy_from_slice(&vec(&s["qpos"]));
            data.qvel.copy_from_slice(&vec(&s["qvel"]));
            data.qacc.copy_from_slice(&vec(&s["qacc"]));
            gaitkeeper::inverse(&model, &mut data);
            assert_eq!(
                data.efc.len(),
                s["nefc"].as_u64().unwrap() as usize,
                "{name}: constraint rows"
            );
            worst = worst.max(rel_err(&data.qfrc_inverse, &vec(&s["qfrc_inverse"])));
            worst_c = worst_c.max(rel_err(&data.qfrc_contact, &vec(&s["qfrc_constraint"])));
        }
        println!("{name}: qfrc_inverse {worst:.1e}, constraint forces {worst_c:.1e}");
        assert!(worst < 1e-9 && worst_c < 1e-9, "{name} differs");
    }
}

/// Forward then inverse gives back the forces that went in: whatever the controls, contacts
/// and constraints, inverse(forward's acceleration) = applied + actuator forces, as far as
/// the forward solve converged (on the Go2 it stops at 4e-8; MuJoCo's round trip of the same
/// state is off by the same 3.9e-8).
#[test]
fn inverse_undoes_forward() {
    let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/");
    for name in ["go2_floor", "contact_elliptic", "equality"] {
        let mjcf = load_mjcf_file(format!("{dir}{name}.xml"), &MjcfOptions::default()).unwrap();
        let mut model = mjcf.model;
        if let gaitkeeper::Solver::Constraint(o) = &mut model.solver {
            o.tolerance = 1e-15;
            o.iterations = 1000;
            o.ls_tolerance = 1e-15;
        }
        let mut data = Data::new(&model);
        for i in 0..300 {
            for (k, c) in data.ctrl.iter_mut().enumerate() {
                *c = 0.3 * ((i * 7 + k * 13) as f64 * 0.1).sin();
            }
            data.qfrc_applied[0] = 2.0 * (i as f64 * 0.05).cos();
            step(&model, &mut data);
        }
        forward(&model, &mut data);
        let want: Vec<f64> = (0..model.nv())
            .map(|d| data.qfrc_applied[d] + data.qfrc_actuator[d])
            .collect();
        data.qacc = data.qacc_solver.clone();
        gaitkeeper::inverse(&model, &mut data);
        let e = rel_err(&data.qfrc_inverse, &want);
        println!("{name}: inverse(forward) − applied − actuator: {e:.1e}");
        assert!(e < 1e-7, "{name}: {e:.1e}");
    }
}

/// Step derivatives by finite differences (`scripts/derivative_reference.py`): A, B, C, D
/// against MuJoCo's `mjd_transitionFD`, forward and centered, at states along a trajectory:
/// contacts (both cones), equalities, limits, activations, sensors, ball and free joints.
#[test]
fn transition_derivatives_match_mujoco() {
    use gaitkeeper::physics::derivative::transition_fd;
    let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/");
    for name in [
        "go2_floor",
        "actuators_euler",
        "sensors",
        "ball_limits",
        "contact_elliptic",
        "equality",
        "features",
    ] {
        let mjcf = load_mjcf_file(format!("{dir}{name}.xml"), &MjcfOptions::default()).unwrap();
        let mut model = mjcf.model;
        if let gaitkeeper::Solver::Constraint(o) = &mut model.solver {
            o.tolerance = 1e-15;
            o.iterations = 1000;
            o.ls_tolerance = 1e-15;
        }
        let refs: Value = serde_json::from_str(
            &std::fs::read_to_string(format!("{dir}derivative_{name}.json")).unwrap(),
        )
        .unwrap();
        let mut data = Data::new(&model);
        assert_eq!(data.sensordata.len(), refs["ns"].as_u64().unwrap() as usize);
        let mut worst = [0.0f64; 4];
        for s in refs["samples"].as_array().unwrap() {
            data.time = s["time"].as_f64().unwrap();
            data.qpos.copy_from_slice(&vec(&s["qpos"]));
            data.qvel.copy_from_slice(&vec(&s["qvel"]));
            data.act.copy_from_slice(&vec(&s["act"]));
            data.ctrl.copy_from_slice(&vec(&s["ctrl"]));
            data.qacc_warmstart
                .copy_from_slice(&vec(&s["qacc_warmstart"]));
            let t = transition_fd(&model, &data, 1e-6, s["centered"].as_bool().unwrap());
            let mut theirs_c = vec(&s["C"]);
            // MuJoCo's mjd_transitionFD reports a kinetic-energy sensor as not depending on
            // the velocities (its own mj_forward and mj_step say otherwise: −0.16895 for the
            // first DOF at the second state, as here). Those entries are checked against the
            // exact dKE/dqvel = M qvel instead.
            let nv = model.nv();
            let mut d0 = data.clone();
            forward(&model, &mut d0);
            for k in 0..model.sensors.name.len() {
                if model.sensors.kind[k] != gaitkeeper::physics::sensor::SensorKind::KineticEnergy {
                    continue;
                }
                let row = model.sensors.adr[k];
                for j in 0..nv {
                    let m_qvel: f64 = (0..nv).map(|i| d0.qm[j * nv + i] * d0.qvel[i]).sum();
                    let ours = t.c(row, nv + j);
                    // (forward differences are off by ½ eps M_jj)
                    assert!(
                        (ours - m_qvel).abs() < 1e-5,
                        "dKE/dqvel{j}: {ours} vs {m_qvel}"
                    );
                    theirs_c[row * t.n + nv + j] = ours;
                }
            }
            for (k, (ours, theirs)) in [
                (&t.a, vec(&s["A"])),
                (&t.b, vec(&s["B"])),
                (&t.c, theirs_c),
                (&t.d, vec(&s["D"])),
            ]
            .into_iter()
            .enumerate()
            {
                worst[k] = worst[k].max(rel_err(ours, &theirs));
            }
        }
        println!(
            "{name}: A {:.1e}  B {:.1e}  C {:.1e}  D {:.1e}",
            worst[0], worst[1], worst[2], worst[3]
        );
        assert!(worst.iter().all(|&w| w < 1e-6), "{name} differs: {worst:?}");
    }
}

/// Tilted planes: a 20° ramp, a vertical wall and a plane on a mocap body, besides the level
/// floor, with a box, sphere, cylinder, capsule and ellipsoid on them.
#[test]
fn tilted_planes_match_mujoco() {
    check_contact("planes", 1e-8);
}

/// Rays (rangefinders) against the planes scene: MuJoCo's `mj_ray` distances from five
/// points (straight down onto the ramp, sideways into the wall, onto the tray, the floor).
#[test]
fn rays_hit_tilted_planes_as_mujoco() {
    let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/");
    let model = load_mjcf_file(format!("{dir}planes.xml"), &MjcfOptions::default())
        .unwrap()
        .model;
    let mut data = Data::new(&model);
    forward(&model, &mut data);
    let rays: [([f64; 3], [f64; 3], f64); 5] = [
        ([0.3, 0.1, 2.0], [0.0, 0.0, -1.0], 1.8091910702798606),
        ([-0.5, -0.8, 1.0], [-1.0, 0.0, -0.2], 0.7138627319029901),
        ([2.1, 0.2, 1.0], [0.0, 0.1, -1.0], 0.7552319875838036),
        ([0.9, -2.0, 0.5], [0.0, 0.0, -1.0], 0.5),
        ([-0.6, 0.5, 0.2], [-1.0, 0.1, 0.0], 0.6029925372672533),
    ];
    for (p, v, want) in rays {
        let n = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
        let v = v.map(|x| x / n);
        let hit = gaitkeeper::physics::ray::cast(&model, &data, p, v, None).unwrap();
        assert!(
            (hit.dist - want).abs() < 1e-12,
            "{p:?}: {} vs {want}",
            hit.dist
        );
    }
}

/// The CG solver held to 5 iterations (so its path, not only its answer, shows): the Go2
/// on the floor, elliptic cones with impratio 100. (Far from converged, each step amplifies
/// rounding: the two agree to 2e-12 for 100 steps, then drift apart around step 140 with
/// the same iterations and contacts at every step. As for the capped Newton test, 100 steps
/// are compared.) One robot is one constraint island; MuJoCo solves separate islands on
/// their own, which this solver does not yet, so unconverged solves of scenes with several
/// separate objects take other paths.
#[test]
fn cg_solver_matches_mujoco() {
    check_contact_until("cg_go2_floor", 1e-10, 100);
}

/// The PGS solver held to 20 sweeps: the Go2 on the floor, elliptic cones with impratio
/// 100 (the same shuffle and momentum as MuJoCo, so the same unconverged forces).
#[test]
fn pgs_solver_matches_mujoco() {
    check_contact("pgs_go2_floor", 1e-10);
    check_contact("pgs_elliptic", 1e-10);
    check_contact("pgs_pyramidal", 1e-10);
}

/// Cameras from MJCF (on the world and on moving bodies; pos, xyaxes, euler) sit where
/// MuJoCo puts them, and every depth pixel is what MuJoCo's own `mj_ray` finds through that
/// pixel's centre (scripts/camera_reference.py). Against MuJoCo's OpenGL rendering, the
/// camera looking straight down agrees where the render is exact (flat faces; it draws
/// curved shapes as triangles); tilted cameras' renders differ by a few percent (an offset
/// in MuJoCo's GL projection we have not pinned down), so they are compared by rays.
#[test]
fn cameras_match_mujoco() {
    use gaitkeeper::physics::camera::{camera_pose, depth_image};
    let (model, _) = fixture_model("cameras");
    let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/");
    let refs: Value =
        serde_json::from_str(&std::fs::read_to_string(format!("{dir}cameras.json")).unwrap())
            .unwrap();
    let (w, h) = (
        refs["width"].as_u64().unwrap() as usize,
        refs["height"].as_u64().unwrap() as usize,
    );
    assert_eq!(model.cameras.len(), 3);
    let mut data = Data::new(&model);
    let (mut worst_pose, mut worst_ray, mut rendered, mut render_off) = (0.0f64, 0.0f64, 0, 0);
    for s in refs["states"].as_array().unwrap() {
        data.qpos.copy_from_slice(&vec(&s["qpos"]));
        forward(&model, &mut data);
        for c in 0..model.cameras.len() {
            let (pos, quat) = camera_pose(&model, &data, c);
            worst_pose = worst_pose.max(rel_err(&pos, &vec(&s["cam_xpos"][c])));
            let m = gaitkeeper::collision::narrowphase::quat_to_mat(quat);
            worst_pose = worst_pose.max(rel_err(&m, &vec(&s["cam_xmat"][c])));
            let img = depth_image(&model, &data, c, w, h);
            for (y, row) in s["ray_depth"][c].as_array().unwrap().iter().enumerate() {
                for (x, theirs) in vec(row).into_iter().enumerate() {
                    let ours = img.at(x, y) as f64;
                    if theirs < 0.0 {
                        assert!(
                            ours.is_infinite(),
                            "camera {c} ({x}, {y}): {ours} vs nothing"
                        );
                    } else {
                        worst_ray = worst_ray.max((ours - theirs).abs() / theirs);
                    }
                }
            }
            // The rendered depth of the camera looking straight down.
            if c == 0
                && let Some(depth) = s.get("depth")
            {
                for (y, row) in depth[c].as_array().unwrap().iter().enumerate() {
                    for (x, theirs) in vec(row).into_iter().enumerate() {
                        rendered += 1;
                        if (img.at(x, y) as f64 - theirs).abs() > 1e-3 * theirs {
                            render_off += 1;
                        }
                    }
                }
            }
        }
    }
    eprintln!(
        "camera poses {worst_pose:.0e}; depth vs mj_ray {worst_ray:.0e}; vs MuJoCo's render \
         (looking down) {} of {rendered} pixels within 0.1%",
        rendered - render_off
    );
    assert!(worst_pose < 1e-12, "camera poses differ by {worst_pose:e}");
    // f32 depth: about 1e-7 relative.
    assert!(
        worst_ray < 1e-6,
        "depth differs from mj_ray by {worst_ray:e}"
    );
    assert!(
        render_off * 10 < rendered,
        "{render_off} of {rendered} rendered pixels differ"
    );
}

/// Jacobians (`scripts/jacobian_reference.py`): MuJoCo's `mj_jac`, `mj_jacBody`,
/// `mj_jacBodyCom`, `mj_jacSubtreeCom`, `mj_jacPointAxis`, `mj_jacDot`, `mj_angmomMat`,
/// `mj_jacSite`, `mj_jacGeom`, `mj_mulJacVec` and `mj_mulJacTVec`, at states along a
/// trajectory: every joint kind, sites, mocap bodies, contacts.
#[test]
fn jacobians_match_mujoco() {
    use gaitkeeper::physics::jacobian::*;
    let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/");
    for name in ["features", "go2_floor", "ball_limits", "sensors", "mocap"] {
        let model = load_mjcf_file(format!("{dir}{name}.xml"), &MjcfOptions::default())
            .unwrap()
            .model;
        let refs: Value = serde_json::from_str(
            &std::fs::read_to_string(format!("{dir}jacobian_{name}.json")).unwrap(),
        )
        .unwrap();
        assert_eq!(model.nv(), refs["nv"].as_u64().unwrap() as usize);
        assert_eq!(model.nbody(), refs["nbody"].as_u64().unwrap() as usize);
        let mut data = Data::new(&model);
        let mut worst = std::collections::BTreeMap::<&str, f64>::new();
        let mut note = |what: &'static str, ours: &[f64], theirs: &Value| {
            let e = rel_err(ours, &vec(theirs));
            let w = worst.entry(what).or_insert(0.0);
            *w = w.max(e);
        };
        let v3 = |v: &Value| {
            let x = vec(v);
            [x[0], x[1], x[2]]
        };
        for s in refs["samples"].as_array().unwrap() {
            data.qpos.copy_from_slice(&vec(&s["qpos"]));
            data.qvel.copy_from_slice(&vec(&s["qvel"]));
            data.ctrl.copy_from_slice(&vec(&s["ctrl"]));
            data.act.copy_from_slice(&vec(&s["act"]));
            let (mp, mq) = (vec(&s["mocap_pos"]), vec(&s["mocap_quat"]));
            for k in 0..data.mocap_pos.len() {
                data.mocap_pos[k] = [mp[3 * k], mp[3 * k + 1], mp[3 * k + 2]];
                data.mocap_quat[k] = [mq[4 * k], mq[4 * k + 1], mq[4 * k + 2], mq[4 * k + 3]];
            }
            forward(&model, &mut data);
            for (b, r) in s["bodies"].as_array().unwrap().iter().enumerate() {
                let (point, axis) = (v3(&r["point"]), v3(&r["axis"]));
                let pair =
                    |what: [&'static str; 2],
                     j: Jacobian,
                     theirs: &Value,
                     note: &mut dyn FnMut(&'static str, &[f64], &Value)| {
                        note(what[0], &j.0, &theirs[0]);
                        note(what[1], &j.1, &theirs[1]);
                    };
                pair(
                    ["jac p", "jac r"],
                    jac_point(&model, &data, point, b),
                    &r["jac"],
                    &mut note,
                );
                pair(
                    ["body p", "body r"],
                    jac_body(&model, &data, b),
                    &r["body"],
                    &mut note,
                );
                pair(
                    ["body_com p", "body_com r"],
                    jac_body_com(&model, &data, b),
                    &r["body_com"],
                    &mut note,
                );
                pair(
                    ["point_axis p", "point_axis axis"],
                    jac_point_axis(&model, &data, point, axis, b),
                    &r["point_axis"],
                    &mut note,
                );
                pair(
                    ["dot p", "dot r"],
                    jac_dot(&model, &data, point, b),
                    &r["dot"],
                    &mut note,
                );
                note(
                    "subtree_com",
                    &jac_subtree_com(&model, &data, b),
                    &r["subtree_com"],
                );
                note("angmom", &angmom_mat(&model, &data, b), &r["angmom"]);
            }
            for (k, r) in s["sites"].as_array().unwrap().iter().enumerate() {
                let j = jac_site(&model, &data, k);
                note("site p", &j.0, &r[0]);
                note("site r", &j.1, &r[1]);
            }
            // Our geoms are MuJoCo's colliding ones: found by body and position.
            let gx = vec(&s["geom_xpos"]);
            let theirs = s["geoms"].as_array().unwrap();
            for g in 0..model.geoms.body.len() {
                let (p, _) = gaitkeeper::collision::geom_pose(&model, &data, g);
                let k = (0..theirs.len())
                    .min_by(|&a, &b| {
                        let d =
                            |i: usize| (0..3).map(|c| (gx[3 * i + c] - p[c]).powi(2)).sum::<f64>();
                        d(a).total_cmp(&d(b))
                    })
                    .unwrap();
                let j = jac_geom(&model, &data, g);
                note("geom p", &j.0, &theirs[k][0]);
                note("geom r", &j.1, &theirs[k][1]);
            }
            if data.efc.len() == s["jv"].as_array().unwrap().len() {
                note(
                    "mul_jac_vec",
                    &mul_jac_vec(&model, &data, &vec(&s["v"])),
                    &s["jv"],
                );
                note(
                    "mul_jac_t_vec",
                    &mul_jac_t_vec(&model, &data, &vec(&s["f"])),
                    &s["jtf"],
                );
            } else {
                panic!(
                    "{name}: {} rows, MuJoCo {}",
                    data.efc.len(),
                    s["jv"].as_array().unwrap().len()
                );
            }
        }
        println!(
            "{name}: {:?}",
            worst
                .iter()
                .map(|(k, v)| format!("{k} {v:.1e}"))
                .collect::<Vec<_>>()
        );
        for (what, e) in worst {
            assert!(e < 1e-12, "{name}: {what} differs by {e:.1e}");
        }
    }
}

/// Support functions (`scripts/support_reference.py`): MuJoCo's `mj_fullM`, `mj_mulM`,
/// `mj_applyFT`, `mj_objectVelocity`, `mj_objectAcceleration` (contacts included),
/// `mj_insideSite` (every site shape), `mj_getTotalmass` and `mj_setTotalmass`.
#[test]
fn support_functions_match_mujoco() {
    use gaitkeeper::physics::sensor::Frame;
    use gaitkeeper::physics::support::*;
    let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/");
    for name in ["support", "go2_floor", "features", "ball_limits"] {
        let mut model = load_mjcf_file(format!("{dir}{name}.xml"), &MjcfOptions::default())
            .unwrap()
            .model;
        let refs: Value = serde_json::from_str(
            &std::fs::read_to_string(format!("{dir}support_{name}.json")).unwrap(),
        )
        .unwrap();
        assert_eq!(model.nv(), refs["nv"].as_u64().unwrap() as usize);
        assert_eq!(model.nbody(), refs["nbody"].as_u64().unwrap() as usize);
        let mut data = Data::new(&model);
        let mut worst = std::collections::BTreeMap::<String, f64>::new();
        let mut note = |what: String, ours: &[f64], theirs: &[f64]| {
            let w = worst.entry(what).or_insert(0.0);
            *w = w.max(rel_err(ours, theirs));
        };
        let v3 = |v: &Value| {
            let x = vec(v);
            [x[0], x[1], x[2]]
        };
        let mut mismatched = 0;
        for s in refs["samples"].as_array().unwrap() {
            data.qpos.copy_from_slice(&vec(&s["qpos"]));
            data.qvel.copy_from_slice(&vec(&s["qvel"]));
            data.ctrl.copy_from_slice(&vec(&s["ctrl"]));
            data.act.copy_from_slice(&vec(&s["act"]));
            data.qacc_warmstart
                .copy_from_slice(&vec(&s["qacc_warmstart"]));
            forward(&model, &mut data);
            assert_eq!(
                data.efc.len(),
                s["nefc"].as_u64().unwrap() as usize,
                "{name}: rows"
            );
            note(
                "full_m".into(),
                &full_mass_matrix(&model, &data),
                &vec(&s["full_m"]),
            );
            note(
                "mul_m".into(),
                &mul_mass(&model, &data, &vec(&s["v"])),
                &vec(&s["mv"]),
            );
            for (b, p) in s["pushes"].as_array().unwrap().iter().enumerate() {
                let mut q = vec![0.0; model.nv()];
                let (f, t, x) = (v3(&p["force"]), v3(&p["torque"]), v3(&p["point"]));
                apply_ft(&model, &data, f, t, x, b, &mut q);
                note("apply_ft".into(), &q, &vec(&p["qfrc"]));
            }
            for (key, m) in s["motion"].as_object().unwrap() {
                let (kind, local) = key.split_once(' ').unwrap();
                let local = local == "1";
                let (vel, acc) = (m["vel"].as_array().unwrap(), m["acc"].as_array().unwrap());
                for k in 0..vel.len() {
                    // MuJoCo gives a massless body an arbitrary inertial frame (its pose
                    // in its parent, applied again): no physics, not reproduced.
                    if kind == "inertial" && model.bodies.mass[k] == 0.0 {
                        continue;
                    }
                    let f = match kind {
                        "body" => Frame::Body(k),
                        "inertial" => Frame::Inertial(k),
                        _ => Frame::Site(k),
                    };
                    let v = object_velocity(&model, &data, f, local);
                    let a = object_acceleration(&model, &data, f, local);
                    note(format!("velocity {key}"), &v, &vec(&vel[k]));
                    note(format!("acceleration {key}"), &a, &vec(&acc[k]));
                }
            }
            for (site, r) in s["inside"].as_array().unwrap().iter().enumerate() {
                let pts = r["points"].as_array().unwrap();
                let theirs = r["inside"].as_array().unwrap();
                for (p, t) in pts.iter().zip(theirs) {
                    let ours = inside_site(&model, &data, v3(p), site);
                    mismatched += (ours != t.as_bool().unwrap()) as usize;
                }
            }
        }
        let shown: Vec<String> = worst.iter().map(|(k, v)| format!("{k} {v:.1e}")).collect();
        println!("{name}: {shown:?}, inside_site mismatches {mismatched}");
        for (what, e) in &worst {
            assert!(*e < 1e-10, "{name}: {what} differs by {e:.1e}");
        }
        assert_eq!(mismatched, 0, "{name}: inside_site");

        let total = refs["total_mass"].as_f64().unwrap();
        assert!(
            (total_mass(&model) - total).abs() < 1e-12 * total,
            "{name}: total mass"
        );
        set_total_mass(&mut model, 2.5 * total);
        let inertia: Vec<f64> = model.bodies.inertia.iter().flatten().copied().collect();
        assert!(rel_err(&model.bodies.mass, &vec(&refs["scaled_mass"])) < 1e-14);
        assert!(rel_err(&inertia, &vec(&refs["scaled_inertia"])) < 1e-14);
    }
}
