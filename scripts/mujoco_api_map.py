"""Every function in MuJoCo's public API (mujoco.h), and where it is in gaitkeeper.

    curl -sLO https://raw.githubusercontent.com/google-deepmind/mujoco/4.1.0/include/mujoco/mujoco.h
    python3 -I scripts/mujoco_api_map.py mujoco.h > docs/book/src/appendix-mujoco-api.md

Statuses: D = done (gaitkeeper has it), P = planned (its API is behind the `planned`
feature, book chapter 13), R = not needed in Rust (the language or a crate does it; the
note says what to use). Update MAP as features land, and regenerate.
"""

import re
import sys

# Exact entries. A value is (status, where or note).
MAP = {
    # Parse and compile
    "mj_loadXML": ("D", "`io::mjcf::load_mjcf_file`"),
    "mj_parseXML": ("P", "`io::spec::Spec::from_mjcf_file`"),
    "mj_parseXMLString": ("P", "`io::spec::Spec::from_mjcf`"),
    "mj_parse": ("P", "`io::spec::Spec::from_mjcf`"),
    "mj_encode": ("P", "`io::spec::Spec::to_mjcf`"),
    "mj_compile": ("P", "`io::spec::Spec::compile`"),
    "mj_copyBack": ("P", "`io::spec::Spec` (from a model)"),
    "mj_recompile": ("P", "`io::spec::Spec::recompile`"),
    "mj_loadTexture": ("P", "`Model::add_texture`"),
    "mj_embedAssets": ("P", "`io::assets::Assets`"),
    "mj_saveLastXML": ("P", "`io::save::save_mjcf`"),
    "mj_freeLastXML": ("R", "dropped automatically"),
    "mj_saveXMLString": ("P", "`io::save::save_mjcf`"),
    "mj_saveXML": ("P", "`io::save::save_mjcf`"),
    "mju_getXMLDependencies": ("P", "`io::spec::Spec`"),
    # Main simulation
    "mj_step": ("D", "`step`"),
    "mj_step1": ("P", "`physics::support::step1`"),
    "mj_step2": ("P", "`physics::support::step2`"),
    "mj_forward": ("D", "`forward`"),
    "mj_inverse": ("D", "`inverse`"),
    "mj_forwardSkip": ("P", "`physics::support::forward_skip`"),
    "mj_inverseSkip": ("P", "`physics::support::inverse_skip`"),
    # Initialization
    "mj_defaultLROpt": ("P", "`physics::support::set_length_range`"),
    "mj_defaultSolRefImp": ("D", "`model::SOLREF`, `model::SOLIMP`"),
    "mj_defaultOption": ("D", "`Model::new`, `ConstraintOptions::default`"),
    "mj_defaultVisual": ("P", "`ui::scene::SceneOptions::default`"),
    "mj_copyModel": ("R", "`Model::clone`"),
    "mj_saveModel": ("P", "`io::save::save_binary`"),
    "mj_loadModel": ("P", "`io::save::load_binary`"),
    "mj_loadModelBuffer": ("P", "`io::save::load_binary`"),
    "mj_deleteModel": ("R", "dropped automatically"),
    "mj_sizeModel": ("R", "`std::mem::size_of_val` and the arrays' lengths"),
    "mj_makeData": ("D", "`Data::new`"),
    "mj_copyData": ("R", "`Data::clone`"),
    "mjv_copyData": ("R", "`Data::clone`"),
    "mj_resetCtrl": ("D", "`Data::new` (servos hold the start pose)"),
    "mj_resetData": ("D", "`Data::new`"),
    "mj_resetDataDebug": ("R", "debug fill; use `Data::new`"),
    "mj_resetDataKeyframe": ("P", "`physics::custom::reset_to_keyframe`"),
    "mj_markStack": ("R", "no arena: `Data` is allocated once"),
    "mj_freeStack": ("R", "no arena"),
    "mj_stackAllocByte": ("R", "no arena"),
    "mj_stackAllocNum": ("R", "no arena"),
    "mj_stackAllocInt": ("R", "no arena"),
    "mj_deleteData": ("R", "dropped automatically"),
    "mj_resetCallbacks": ("P", "`physics::plugin::Plugin` (callbacks are plugins)"),
    "mj_setConst": ("P", "`physics::support::set_const`"),
    "mj_setLengthRange": ("P", "`physics::support::set_length_range`"),
    "mj_makeSpec": ("P", "`io::spec::Spec::new`"),
    "mj_copySpec": ("P", "`io::spec::Spec::clone`"),
    "mj_deleteSpec": ("R", "dropped automatically"),
    "mjs_activatePlugin": ("P", "`physics::plugin::PluginRegistry`"),
    "mjs_setDeepCopy": ("R", "`Spec::clone` is always deep"),
    # Components
    "mj_fwdKinematics": ("D", "`kinematics::fwd_position`"),
    "mj_fwdPosition": ("D", "`kinematics::fwd_position` + collision (inside `forward`)"),
    "mj_fwdVelocity": ("D", "`kinematics::fwd_velocity`"),
    "mj_fwdActuation": ("D", "`dynamics::actuator_forces`"),
    "mj_fwdAcceleration": ("D", "inside `forward`"),
    "mj_fwdConstraint": ("D", "`constraint::solve`"),
    "mj_Euler": ("D", "`step` with `Integrator::Euler`"),
    "mj_RungeKutta": ("D", "`step` with `Integrator::RK4`"),
    "mj_implicit": ("D", "`step` with `Integrator::Implicit`/`ImplicitFast`"),
    "mj_invPosition": ("D", "inside `inverse`"),
    "mj_invVelocity": ("D", "inside `inverse`"),
    "mj_invConstraint": ("D", "inside `inverse`"),
    "mj_compareFwdInv": ("P", "`physics::support::compare_fwd_inv`"),
    # Sub components
    "mj_sensorPos": ("D", "`sensor::compute_sensors`"),
    "mj_sensorVel": ("D", "`sensor::compute_sensors`"),
    "mj_sensorAcc": ("D", "`sensor::compute_sensors`"),
    "mj_energyPos": ("D", "`energy`, `sensor::potential_energy`"),
    "mj_energyVel": ("D", "`energy`"),
    "mj_checkPos": ("P", "`physics::diagnostics` (`Flags::autoreset`)"),
    "mj_checkVel": ("P", "`physics::diagnostics` (`Flags::autoreset`)"),
    "mj_checkAcc": ("P", "`physics::diagnostics` (`Flags::autoreset`)"),
    "mj_kinematics": ("D", "`kinematics::fwd_position`"),
    "mj_comPos": ("D", "`kinematics::fwd_position`"),
    "mj_camlight": ("P", "`CameraMode`, `physics::light` (fixed cameras: done)"),
    "mj_flex": ("P", "`physics::flex`"),
    "mj_tendon": ("D", "`tendon::tendon_kinematics`"),
    "mj_transmission": ("D", "`actuator::moment`"),
    "mj_crb": ("D", "`dynamics::mass_matrix`"),
    "mj_makeM": ("D", "`dynamics::mass_matrix`"),
    "mj_factorM": ("D", "`dynamics::factor_mass_matrix`"),
    "mj_solveM": ("D", "`dynamics::solve_mass_matrix`"),
    "mj_solveM2": ("D", "`dynamics::solve_mass_matrix`"),
    "mj_comVel": ("D", "`kinematics::fwd_velocity`"),
    "mj_passive": ("D", "`dynamics::passive_forces`"),
    "mj_subtreeVel": ("D", "inside the subtree sensors"),
    "mj_rne": ("D", "`dynamics::bias_forces`"),
    "mj_rnePostConstraint": ("D", "inside acceleration and force sensors"),
    "mj_maxContact": ("R", "contacts are a growable `Vec`"),
    "mj_collision": ("D", "`dynamics::find_contacts`"),
    "mj_makeConstraint": ("D", "`constraint::make_rows`"),
    "mj_island": ("P", "per-island Newton/CG (PGS: done, `physics::pgs`)"),
    "mj_projectConstraint": ("D", "inside `constraint::solve`"),
    "mj_referenceConstraint": ("D", "inside `constraint::make_rows`"),
    "mj_constraintUpdate": ("D", "inside `constraint::solve`"),
    # Support
    "mj_stateSize": ("P", "`physics::state::state_size`"),
    "mj_getState": ("P", "`physics::state::get_state`"),
    "mj_extractState": ("P", "`physics::state::get_state`"),
    "mj_setState": ("P", "`physics::state::set_state`"),
    "mj_copyState": ("P", "`physics::state::copy_state`"),
    "mj_readCtrl": ("P", "`physics::history::read_ctrl`"),
    "mj_readSensor": ("P", "`physics::history::read_sensor`"),
    "mj_initCtrlHistory": ("P", "`Model::set_actuator_delay`"),
    "mj_initSensorHistory": ("P", "`Model::set_sensor_delay`"),
    "mj_setKeyframe": ("P", "`physics::custom::set_keyframe`"),
    "mj_addContact": ("P", "`physics::support::add_contact`"),
    "mj_isPyramidal": ("D", "`ConstraintOptions::cone`"),
    "mj_isSparse": ("D", "chosen automatically (dense up to 60 DOFs)"),
    "mj_isDual": ("D", "`ConstraintOptions::method == Method::PGS`"),
    "mj_mulJacVec": ("P", "`physics::jacobian::mul_jac_vec`"),
    "mj_mulJacTVec": ("P", "`physics::jacobian::mul_jac_t_vec`"),
    "mj_jac": ("P", "`physics::jacobian::jac_point`"),
    "mj_jacBody": ("P", "`physics::jacobian::jac_body`"),
    "mj_jacBodyCom": ("P", "`physics::jacobian::jac_body_com`"),
    "mj_jacSubtreeCom": ("P", "`physics::jacobian::jac_subtree_com`"),
    "mj_jacGeom": ("P", "`physics::jacobian::jac_geom`"),
    "mj_jacSite": ("P", "`physics::jacobian::jac_site`"),
    "mj_jacPointAxis": ("P", "`physics::jacobian::jac_point_axis`"),
    "mj_jacDot": ("P", "`physics::jacobian::jac_dot`"),
    "mj_angmomMat": ("P", "`physics::jacobian::angmom_mat`"),
    "mj_name2id": ("D", "`Model::body_id`, `joint_id`, `site_id`, `sensor_id`, `tendon_id`, `camera_id`, ..."),
    "mj_id2name": ("D", "`model.bodies.name[i]`, `model.joints.name[i]`, ..."),
    "mj_actuatorInputName": ("P", "`ActuatorKind::DcMotor`, `Pid` (their inputs)"),
    "mj_fullM": ("P", "`physics::support::full_mass_matrix`"),
    "mj_mulM": ("P", "`physics::support::mul_mass`"),
    "mj_mulM2": ("P", "`physics::support::mul_mass`"),
    "mj_addM": ("P", "`physics::support::full_mass_matrix`"),
    "mj_applyFT": ("P", "`physics::support::apply_ft`"),
    "mj_objectVelocity": ("P", "`physics::support::object_velocity`"),
    "mj_objectAcceleration": ("P", "`physics::support::object_acceleration`"),
    "mj_geomDistance": ("P", "`physics::support::geom_distance`"),
    "mj_insideSite": ("P", "`physics::support::inside_site`"),
    "mj_contactForce": ("D", "`constraint::contact_wrench`"),
    "mj_differentiatePos": ("D", "`derivative::differentiate_pos`"),
    "mj_integratePos": ("D", "`dynamics::integrate_pos`"),
    "mj_normalizeQuat": ("D", "inside `step`"),
    "mj_local2Global": ("D", "`sensor::frame_pose`"),
    "mj_getTotalmass": ("P", "`physics::support::total_mass`"),
    "mj_setTotalmass": ("P", "`physics::support::set_total_mass`"),
    "mj_getPluginConfig": ("P", "`physics::plugin::PluginRegistry`"),
    "mj_loadPluginLibrary": ("R", "plugins are Rust values, not shared libraries"),
    "mj_loadAllPluginLibraries": ("R", "plugins are Rust values, not shared libraries"),
    "mj_version": ("R", "`env!(\"CARGO_PKG_VERSION\")`"),
    "mj_versionString": ("R", "`env!(\"CARGO_PKG_VERSION\")`"),
    # Ray casting
    "mj_ray": ("D", "`ray::cast`, `ray::Scene`"),
    "mj_multiRay": ("P", "`physics::support::multi_ray`"),
    "mj_rayHfield": ("D", "`ray::ray_hfield`"),
    "mj_rayMesh": ("D", "`ray::ray_mesh`"),
    "mju_rayGeom": ("D", "`ray::ray_shape`"),
    "mj_rayFlex": ("P", "`physics::flex`"),
    "mju_raySkin": ("P", "`Model::add_skin`"),
    # Interaction (viewer)
    "mjv_defaultPerturb": ("P", "`physics::perturb::Perturb`"),
    "mjv_initPerturb": ("P", "`physics::perturb::Perturb`"),
    "mjv_movePerturb": ("D", "studio Ctrl+drag; API: `physics::perturb`"),
    "mjv_applyPerturbPose": ("P", "`physics::perturb::apply_perturb_pose`"),
    "mjv_applyPerturbForce": ("P", "`physics::perturb::apply_perturb_force`"),
    "mjv_select": ("P", "`ui::scene::select` (studio: double-click, done)"),
    # Visualization
    "mjv_defaultOption": ("P", "`ui::scene::SceneOptions::default`"),
    "mjv_defaultScene": ("P", "`ui::scene::build_scene`"),
    "mjv_makeScene": ("P", "`ui::scene::build_scene`"),
    "mjv_freeScene": ("R", "dropped automatically"),
    "mjv_updateScene": ("P", "`ui::scene::build_scene`"),
    "mjv_addGeoms": ("P", "`ui::scene::build_scene`"),
    "mjv_makeLights": ("P", "`ui::scene::build_scene` with lights"),
    "mjv_updateSkin": ("P", "`ui::scene::build_scene` with skins"),
    "mjv_initGeom": ("P", "`ui::scene::SceneGeom`"),
    "mjv_connector": ("P", "`ui::scene::SceneGeom`"),
    "mjv_copyModel": ("R", "`Model::clone`"),
    "mjv_cameraFrame": ("D", "`camera::camera_pose`"),
    "mjv_cameraFrustum": ("D", "`model.cameras.fovy`; planned: `Intrinsics`"),
    "mjv_updateCamera": ("D", "`camera::camera_pose`"),
    "mjv_defaultFigure": ("R", "studio plots (egui_plot)"),
    # Derivatives
    "mjd_transitionFD": ("D", "`derivative::transition_fd`"),
    "mjd_inverseFD": ("P", "`derivative::inverse_fd`"),
    "mjd_subQuat": ("P", "`derivative::sub_quat_derivative`"),
    "mjd_quatIntegrate": ("P", "`derivative::quat_integrate_derivative`"),
    # Miscellaneous
    "mju_muscleGain": ("D", "`actuator::muscle_gain`"),
    "mju_muscleBias": ("D", "`actuator::muscle_bias`"),
    "mju_muscleDynamics": ("D", "`actuator::muscle_dynamics`"),
    "mju_encodePyramid": ("D", "inside `constraint` (pyramidal cones)"),
    "mju_decodePyramid": ("D", "inside `constraint::contact_wrench`"),
    "mju_springDamper": ("D", "inside `step` (implicit springs and dampers)"),
    "mju_Halton": ("P", "`math::halton`"),
    "mju_standardNormal": ("D", "`train::envs::Rng`"),
    "mju_sigmoid": ("D", "inside `actuator` (muscles)"),
    # Decompositions
    "mju_cholFactor": ("D", "`dynamics::factor_mass_matrix` (and the solver's own)"),
    "mju_cholSolve": ("D", "`dynamics::solve_mass_matrix`"),
    "mju_cholUpdate": ("D", "inside the Newton solver (rank-1 updates)"),
    "mju_eig3": ("D", "`math::sym_eigen`"),
    "mju_boxQP": ("P", "`math::box_qp`"),
    "mju_boxQPmalloc": ("R", "`math::box_qp` allocates"),
    "mju_QP": ("P", "`math::box_qp`"),
    # SDF
    "mjc_getSDF": ("P", "`physics::plugin::Sdf`"),
    "mjc_distance": ("P", "`physics::plugin::Sdf::distance`"),
    "mjc_gradient": ("P", "`physics::plugin::Sdf::gradient`"),
    # Threads
    "mju_threadpool": ("R", "rayon (`CpuBatch`, `transition_fd`, `depth_image`)"),
    # Attachment
    "mjs_attach": ("P", "`io::spec::Spec::attach` (MJCF `<attach>`: done)"),
}

# Whole sections, for functions not in MAP.
SECTIONS = {
    "Virtual file system": ("P", "`io::assets::Assets`"),
    "Asset cache": ("P", "`io::assets` (meshes cached across loads)"),
    "Initialization": ("R", ""),
    "Printing": ("R", "`{:#?}` on `Model` and `Data`"),
    "Interaction": ("R", "studio camera controls (egui)"),
    "Visualization": ("P", "`ui::scene`"),
    "OpenGL rendering": ("R", "wgpu: `ui::camera::ColorCamera`, the studio"),
    "UI framework": ("R", "egui: the studio"),
    "Error and memory": ("R", "`Result`, `Mjcf::warnings`; planned `physics::diagnostics`"),
    "Vector math": ("R", "`math` (add, sub, dot, cross, ...) and iterators"),
    "Sparse math": ("R", "inside the solvers"),
    "Quaternions": ("R", "`math` (quat_mul, quat_rotate, ...)"),
    "Poses": ("R", "`math`"),
    "Decompositions / Solvers": ("R", "band solvers: not needed (sparse LᵀDL instead)"),
    "Miscellaneous": ("R", "Rust's `f64` methods and std"),
    "Plugins": ("P", "`physics::plugin::PluginRegistry`"),
    "Resources": ("P", "`io::assets::Assets`"),
    "Tree elements": ("P", "`io::spec::Spec::add_body`, `Spec::add`"),
    "Set actuator parameters": ("P", "`io::spec::Spec::set_actuator`"),
    "Assets": ("P", "`io::spec::Spec::add`"),
    "Find and get utilities": ("P", "`io::spec::Spec::find`, `parent`, `children`, `elements`"),
    "Attribute setters": ("P", "`io::spec::Spec::set`"),
    "Attribute getters": ("P", "`io::spec::Spec::get`"),
    "Spec utilities": ("P", "`io::spec::Spec` (`set_class`, `fuse_static`, `discard_visual`, `dedup_assets`, `body_to_frame`)"),
    "Element initialization": ("R", "`Default` and `Spec::add`"),
    "Element casting": ("R", "`io::spec::Element::kind`"),
}

LABEL = {"D": "done", "P": "planned", "R": "Rust way"}


def main():
    text = open(sys.argv[1]).read()
    sec, rows = "?", []
    for line in text.split("\n"):
        m = re.match(r"//-+\s*([A-Za-z][^-]*?)\s*-+\s*$", line)
        if m:
            sec = m.group(1)
            continue
        m = re.match(r"MJAPI\s+[^(]*?\b(mj[a-zA-Z]*_[A-Za-z0-9_]+)\s*\(", line)
        if m:
            f = m.group(1)
            st, note = MAP.get(f) or SECTIONS.get(sec) or ("?", "")
            if f.startswith("mjr_"):
                st, note = SECTIONS["OpenGL rendering"]
            rows.append((sec, f, st, note))
    count = {k: sum(1 for r in rows if r[2] == k) for k in LABEL}
    unknown = [r[1] for r in rows if r[2] == "?"]
    if unknown:
        sys.exit(f"unmapped: {unknown}")
    out = []
    out.append("# Appendix: the MuJoCo API in gaitkeeper\n")
    out.append(
        "Every function of MuJoCo 4.1's public C API (`mujoco.h`), and where it is in\n"
        "gaitkeeper. **done**: gaitkeeper has it. **planned**: its API exists behind the\n"
        "`planned` feature (chapter 13), not implemented yet. **Rust way**: not needed as a\n"
        "function in Rust; the note says what does the job.\n"
    )
    out.append(
        f"Of {len(rows)} functions: {count['D']} done, {count['P']} planned, "
        f"{count['R']} done the Rust way. Generated by `scripts/mujoco_api_map.py`.\n"
    )
    out.append(
        "Beyond functions, MuJoCo's model has kinds of things; their status is in chapter 13\n"
        "(sensors, actuators, transmissions, equality constraints, integrator, flags).\n"
    )
    cur = None
    for sec, f, st, note in rows:
        if sec != cur:
            cur = sec
            out.append(f"\n## {sec}\n\n| MuJoCo | Status | gaitkeeper |\n|---|---|---|")
        out.append(f"| `{f}` | {LABEL[st]} | {note} |")
    print("\n".join(out))


if __name__ == "__main__":
    main()
