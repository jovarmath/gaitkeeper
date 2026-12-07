"""Everything a MuJoCo model can hold, and where it is in gaitkeeper.

Two lists, both taken from MuJoCo itself:

- the MJCF schema, every element and attribute (`mujoco.mj_printSchema`);
- `mjModel`, every field of the compiled model (`mjmodel.h`, shipped in the package).

Each MJCF attribute is checked against what gaitkeeper's parser was measured to read
(`scripts/data/mjcf_reads.tsv`, made by `scripts/mjcf_reads.py`); each mjModel field
against FIELDS below. What is not there is classified by the rules below: the phase of
the plan (book chapter 13) it belongs to, or why it is not needed.

    uv run --no-project --with mujoco python -I scripts/mujoco_model_map.py \
        scripts/data/mjcf_reads.tsv > docs/book/src/appendix-mujoco-model.md

Statuses: "done"; "A".."E" = planned, in that phase of chapter 13; "no" = not needed
(the note says why). Rules are tried in order; the first match wins. An attribute or
field no rule covers stops the script, so nothing is left out by accident.
"""

import os
import re
import sys

import mujoco

# ---------------------------------------------------------------------------------------
# MJCF

# Read by the parser, but only to warn that they are ignored.
DRAW = "drawing: lights, textures, materials, skins (`physics::light`, `physics::appearance`)"
PLUG = "plugins (`physics::plugin`)"
SOFT = "soft bodies (`Model::add_flex`, `Model::add_cable`)"
HIST = "control and sensor delays (`physics::history`)"
NEWACT = "actuator kinds dcmotor, pid, orientation (`ActuatorKind`)"
NEWSENS = "sensor kinds contact, tactile, distance, camprojection, ... (`SensorKind`)"
SURF = "surface velocity (conveyor belts, treads)"
ADH = "contact adhesion on geoms and pairs"
TARM = "tendon armature (`Model::set_tendon_armature`)"
CAMMODE = "tracking cameras (`CameraMode`)"
CAMPROJ = "camera projection, intrinsics, outputs (`Projection`, `Intrinsics`)"
MULTI = "actuators with several controls, activations or force outputs"
STAT = "`<statistic>`: overrides of the solver's scale (computed from the model today)"
SIMPLIFY = "compiler simplifications (`io::spec::Spec::discard_visual`, `fuse_static`)"
PAIRFRIC = "separate friction `solreffriction` on pairs"
HULL = "hull vertex limit (`maxhullvert`; the full hull is used)"
PLASTIC = "plasticity (`springyield`, `mjSTATE_PLASTIC`)"
POLY = "polynomial springs and dampers, `stiffness=\"k k2 k3\"` (such a file fails to load today)"
USER = "per-object user data (`user`, `nuser_*`)"
GROUP = "groups (drawing filters, `actuatorgroupdisable`)"
CUSTOM = "custom numeric, text and tuple (`physics::custom`)"
SLEEP = "sleeping bodies and kinematic trees (`physics::sleep`)"

# Read by the parser, but only to warn that they are ignored.
IGNORED = [
    (r"mesh$", r"maxhullvert$", "B", HULL),
    (r"pair$", r"solreffriction$", "B", PAIRFRIC),
    (r"camera$", r"mode$", "B", CAMMODE),
    (r"sensor/", r"^(delay|interval|nsample)$", "B", HIST),
    (r"tendon/(spatial|fixed)$|default/tendon$", r"armature$", "B", TARM),
]

# Elements gaitkeeper does not support at all: a tag they share with a supported element
# (a `name` read on some other `<plugin>`) does not make their attributes done.
UNSUPPORTED = r"extension|plugin|flex|skin|texture|light|^custom|sensor/(camprojection|insidesite|distance|normal|fromto|contact|tactile|user)$|(actuator|default)/(orientation|pid|dcmotor)$"

# (element path, attribute, status, note). Paths drop the leading `mujoco/`.
RULES = [
    # Whole elements
    (r"^visual", r".", "C", "drawing options, for the scene (`ui::scene`)"),
    (r"^size$", r"^nuser_", "A", USER),
    (r"^size$", r"^nuserdata$", "A", "`<size nuserdata>` (`Model::set_userdata_size`)"),
    (r"^size$", r".", "no", "memory sizes: gaitkeeper allocates what the model needs"),
    (r"^statistic$", r"^(meaninertia|meanmass)$", "A", STAT),
    (r"^statistic$", r".", "C", "the default view, for the scene"),
    (r"extension|plugin", r".", "D", PLUG),
    (r"flexcomp|^deformable/flex|equality/flex", r".", "D", SOFT),
    (r"skin|texture|light|material", r".", "B", DRAW),
    (r"^custom", r".", "A", CUSTOM),
    (r"sensor/(camprojection|insidesite|distance|normal|fromto|contact|tactile|user)$", r".", "B", NEWSENS),
    (r"actuator/(orientation|pid|dcmotor)$|default/(orientation|pid|dcmotor)$", r".", "B", NEWACT),
    # Options
    (r"^option/flag$", r"^eulerdamp$", "done", "read"),
    (r"^option/flag$", r"^nativeccd$", "no", "gaitkeeper always uses its own GJK/EPA (MuJoCo's default)"),
    (r"^option/flag$", r"^multiccd$", "B", "`multiccd`: several contacts per convex pair (accepted silently, no effect)"),
    (r"^option/flag$", r".", "A", "every `<flag>` (`physics::options::Flags`; warned today)"),
    (r"^option$", r"^(fricmix|solmix|o_)", "A", "contact override and mixing (`physics::options`)"),
    (r"^option$", r"^sleep_tolerance$", "D", SLEEP),
    (r"^option$", r"^sdf_", "D", "SDF shapes"),
    (r"^option$", r"^ccd_", "B", "GJK/EPA iteration limit and tolerance (fixed today)"),
    (r"^option$", r"^jacobian$", "no", "dense or sparse is chosen by size"),
    (r"^option$", r"^actuatorgroupdisable$", "A", "actuator groups switched off"),
    # Compiler
    (r"^compiler/lengthrange$", r".", "B", "actuator length ranges found by simulation (today: the joint's or tendon's range, warned)"),
    (r"^compiler$", r"^settotalmass$", "A", "`settotalmass` (`physics::support::set_total_mass`)"),
    (r"^compiler$", r"^texturedir$", "B", DRAW),
    (r"^compiler$", r"^coordinate$", "no", "legacy: MuJoCo 4 accepts only `local`"),
    (r"^compiler$", r"^usethread$", "no", "threading is gaitkeeper's own choice"),
    (r"^compiler$", r"^alignfree$", "B", "free joints aligned with the inertia frame"),
    (r"^compiler$", r"^(discardvisual|fusestatic)$", "C", SIMPLIFY),
    (r"^compiler$", r"^save", "C", "saving (`io::save`)"),
    (r"^compiler$", r".", "C", "compiler option (`io::spec::Spec::set_compiler`)"),
    # Attributes that recur on many elements
    (r".", r"^user$", "A", USER),
    (r".", r"^group$", "A", GROUP),
    (r".", r"^content_type$", "C", "assets from memory (`io::assets`)"),
    (r"sensor/", r"^interp$", "B", HIST),
    (r"sensor/", r"^noise$", "A", "sensor `noise`, stored only (MuJoCo does not add it either; `sim_to_real` does)"),
    (r"actuator/|default/", r"^(delay|interp|nsample)$", "B", HIST),
    (r"actuator/|default/", r"^(cranklength|cranksite|slidersite)$", "B", "slider-crank transmission"),
    (r"actuator/|default/", r"^jointinparent$", "B", "joint-in-parent transmission"),
    (r"actuator/|default/", r"^(input|actdim)$", "B", MULTI),
    (r"actuator/|default/", r"^(ffrange|velrange)$", "B", "feed-forward and velocity ranges"),
    (r"actuator/|default/", r"^forcelimited$", "B", "explicit `forcelimited` (today: limited when a range is given)"),
    (r"actuator/|default/", r"^refsite$", "B", "`refsite` on the velocity, damper, cylinder and intvelocity shortcuts"),
    (r"actuator/|default/", r"^lengthrange$", "B", "an explicit length range on non-muscles"),
    (r"actuator/|default/", r"^body$", "B", "body transmission on `general`"),
    (r"actuator/|default/", r"^dampratio$", "B", "damping ratio on `intvelocity`"),
    (r"actuator/|default/", r"^area$", "B", "piston `area` (today: `diameter`)"),
    (r"actuator/muscle$", r"^joint$", "B", "muscle on a joint"),
    (r"rangefinder$", r"^camera$", "B", "rangefinder rays through a camera's pixels"),
    (r".", r"^springyield$", "B", PLASTIC),
    (r"key$", r"^plastic$", "B", PLASTIC),
    (r"key$", r"^(time|act)$", "A", "keyframe `time` and `act`"),
    (r"geom$|pair$", r"^adhesion$", "B", ADH),
    (r"geom$", r"^surfacevel$", "B", SURF),
    (r"geom$", r"^castshadow$", "B", DRAW),
    (r"geom$", r"^shellinertia$", "C", "compiler: inertia of a hollow primitive"),
    (r"tendon", r"^actuatorfrc(limited|range)$", "B", "actuator force limits on tendons"),
    (r"tendon", r"^(width|rgba|material)$", "B", DRAW),
    (r"spatial/geom$", r"^turns$", "B", "winding a tendon round a geom several times"),
    (r"site$", r"^fromto$", "B", "sites placed by `fromto`"),
    (r"site$", r"^(mesh|material|rgba)$", "B", DRAW),
    (r"camera$", r"^target$", "B", CAMMODE),
    (r"camera$", r".", "B", CAMPROJ),
    (r"freejoint$", r"^align$", "B", "free joints aligned with the inertia frame"),
    (r"mesh$", r"^(normal|texcoord|facetexcoord|smoothnormal|material)$", "B", DRAW),
    (r"mesh$", r"^params$", "B", "builtin meshes (warned today)"),
    (r"attach$", r"^frame$", "C", "attaching into a frame"),
    (r"(pair|exclude)$", r"^name$", "A", "names of pairs and excludes"),
    (r"^body$", r"^fuse$", "C", SIMPLIFY),
    (r"^body$", r"^sleep$", "D", SLEEP),
    (r"^body$", r"^simple$", "no", "a speed hint; gaitkeeper finds its fast paths itself"),
]

# ---------------------------------------------------------------------------------------
# mjModel

DONE_FIELDS = {
    "qpos0": "`Model::qpos0`",
    "qpos_spring": "`Joints::springref`",
    "body_parentid": "`Bodies::parent`",
    "body_mocapid": "`Bodies::mocap`",
    "body_jntnum": "`Bodies::jnt_num`", "body_jntadr": "`Bodies::jnt_adr`",
    "body_dofnum": "`Bodies::dof_num`", "body_dofadr": "`Bodies::dof_adr`",
    "body_pos": "`Bodies::pos`", "body_quat": "`Bodies::quat`",
    "body_ipos": "`Bodies::ipos`", "body_iquat": "`Bodies::iquat`",
    "body_mass": "`Bodies::mass`", "body_inertia": "`Bodies::inertia`",
    "body_subtreemass": "computed where needed (subtree sensors)",
    "body_invweight0": "`constraint::invweight0`",
    "body_gravcomp": "`Bodies::gravcomp`",
    "jnt_type": "`Joints::kind`", "jnt_qposadr": "`Joints::qpos_adr`",
    "jnt_dofadr": "`Joints::dof_adr`", "jnt_bodyid": "`Joints::body`",
    "jnt_actuatorid": "actuator damping and armature, added to the joint",
    "jnt_limited": "`Joints::range` (`Option`)", "jnt_range": "`Joints::range`",
    "jnt_actfrclimited": "`Joints::actfrcrange` (`Option`)",
    "jnt_actfrcrange": "`Joints::actfrcrange`", "jnt_actgravcomp": "`Joints::actgravcomp`",
    "jnt_solref": "`Joints::limit_solref`", "jnt_solimp": "`Joints::limit_solimp`",
    "jnt_pos": "`Joints::pos`", "jnt_axis": "`Joints::axis`",
    "jnt_stiffness": "`Joints::stiffness`", "jnt_margin": "`Joints::limit_margin`",
    "dof_bodyid": "`Model::dof_body`", "dof_parentid": "`Model::dof_parent`",
    "dof_solref": "`Joints::friction_solref`", "dof_solimp": "`Joints::friction_solimp`",
    "dof_frictionloss": "`Joints::frictionloss`", "dof_armature": "`Model::dof_armature`",
    "dof_damping": "`Model::dof_damping`", "dof_invweight0": "`constraint::invweight0`",
    "geom_type": "`Geoms::shape`", "geom_contype": "`Surface::contype`",
    "geom_conaffinity": "`Surface::conaffinity`", "geom_condim": "`Surface::condim`",
    "geom_bodyid": "`Geoms::body`", "geom_dataid": "the mesh or heightfield in `GeomShape`",
    "geom_priority": "`Surface::priority`", "geom_solref": "`Surface::solref`",
    "geom_solimp": "`Surface::solimp`", "geom_size": "`GeomShape`",
    "geom_pos": "`Geoms::pos`", "geom_quat": "`Geoms::quat`",
    "geom_friction": "`Surface::friction`", "geom_margin": "`Surface::margin`",
    "geom_gap": "`Surface::gap`", "geom_fluid": "`physics::fluid` (per-geom shape)",
    "geom_rgba": "`Geoms::rgba`",
    "site_type": "`Sites` (shape for drawing)", "site_bodyid": "`Sites`",
    "site_size": "`Sites`", "site_pos": "`Sites`", "site_quat": "`Sites`",
    "site_rgba": "`Sites`",
    "pair_dim": "`ContactPair::condim`", "pair_geom1": "`ContactPair::pair`",
    "pair_geom2": "`ContactPair::pair`", "pair_solref": "`ContactPair::solref`",
    "pair_solimp": "`ContactPair::solimp`", "pair_margin": "`ContactPair::margin`",
    "pair_gap": "`ContactPair::gap`", "pair_friction": "`ContactPair::friction`",
    "exclude_signature": "`Model::contact_exclude`",
    "eq_type": "`Equalities::kind`", "eq_obj1id": "`Equalities::obj1`",
    "eq_obj2id": "`Equalities::obj2`", "eq_objtype": "`Equalities::sites`, `kind`",
    "eq_active0": "`Equalities::active`", "eq_solref": "`Equalities::solref`",
    "eq_solimp": "`Equalities::solimp`", "eq_data": "`Equalities::data`",
    "tendon_type": "`Tendons`", "tendon_limited": "`Tendons`", "tendon_range": "`Tendons`",
    "tendon_margin": "`Tendons`", "tendon_stiffness": "`Tendons`",
    "tendon_damping": "`Tendons`", "tendon_frictionloss": "`Tendons`",
    "tendon_lengthspring": "`Tendons`", "tendon_solref_lim": "`Tendons`",
    "tendon_solimp_lim": "`Tendons`", "tendon_solref_fri": "`Tendons`",
    "tendon_solimp_fri": "`Tendons`", "tendon_actuatorid": "actuator damping, added to the tendon",
    "tendon_length0": "`Data::ten_length0`", "tendon_invweight0": "`Data::ten_invweight0`",
    "wrap_type": "`Tendons` path elements", "wrap_objid": "`Tendons` path elements",
    "wrap_prm": "`Tendons` path elements",
    "actuator_trntype": "`Actuators::{joint, tendon, site, body}`",
    "actuator_trnid": "`Actuators::{joint, tendon, site, body}`",
    "actuator_dyntype": "`Actuators::dynamics`", "actuator_dynprm": "`Actuators::dynamics`",
    "actuator_gaintype": "`Actuators::kind`, `muscle`", "actuator_gainprm": "`Actuators::gain`",
    "actuator_biastype": "`Actuators::kind`", "actuator_biasprm": "`Actuators::bias`",
    "actuator_actlimited": "`Actuators::actrange` (`Option`)",
    "actuator_actrange": "`Actuators::actrange`", "actuator_actearly": "`Actuators::actearly`",
    "actuator_actadr": "activations in actuator order", "actuator_actnum": "one activation or none",
    "actuator_damping": "added to the joint", "actuator_armature": "added to the joint",
    "actuator_forcelimited": "`Actuators::forcerange` (`Option`)",
    "actuator_forcerange": "`Actuators::forcerange`",
    "actuator_ctrllimited": "`Actuators::ctrlrange` (`Option`)",
    "actuator_ctrlrange": "`Actuators::ctrlrange`",
    "actuator_gear": "`Actuators::gear`, `SiteTrn::gear`",
    "actuator_acc0": "computed (`physics::actuator`)",
    "actuator_length0": "computed (`physics::actuator`)",
    "actuator_lengthrange": "`Muscle::lengthrange`",
    "sensor_type": "`SensorKind`", "sensor_objtype": "`SensorKind`",
    "sensor_objid": "`SensorKind`", "sensor_reftype": "`SensorKind` (frame sensors)",
    "sensor_refid": "`SensorKind` (frame sensors)", "sensor_dim": "`Sensors`",
    "sensor_adr": "`Sensors`", "sensor_cutoff": "`Sensors`",
    "sensor_datatype": "fixed by the kind", "sensor_needstage": "fixed by the kind",
    "key_qpos": "`Mjcf::keyframes`", "key_qvel": "`Mjcf::keyframes`",
    "key_ctrl": "`Mjcf::keyframes`", "key_mpos": "`Mjcf::keyframes`",
    "key_mquat": "`Mjcf::keyframes`",
    "cam_bodyid": "`Cameras`", "cam_pos": "`Cameras`", "cam_quat": "`Cameras`",
    "cam_fovy": "`Cameras`",
    "hfield_size": "`collision::hfield`", "hfield_nrow": "`collision::hfield`",
    "hfield_ncol": "`collision::hfield`", "hfield_data": "`collision::hfield`",
    "opt": "`Model` fields and `ConstraintOptions` (each `<option>` attribute is in the MJCF table)",
}

FIELD_RULES = [
    (r"^(flex|flexedge_|efm0_)", "D", SOFT),
    (r"plugin", "D", PLUG),
    (r"_user$", "A", USER),
    (r"_group$", "A", GROUP),
    (r"^flg_gravcomp$", "no", "derived"),
    (r"^flg_surfacevel$", "B", SURF),
    (r"^flg_adhesion$", "B", ADH),
    (r"^stat$", "A", STAT),
    (r"^vis$", "C", "drawing options, for the scene (`ui::scene`)"),
    (r"^(buffer|names|names_map|paths)$|^name_|pathadr$", "no", "names are `String`s; MuJoCo's flat buffers are `Vec`s"),
    (r"^n(?!umeric_)", "no", "a count: the length of gaitkeeper's `Vec`s"),
    (r"^oct_|_oct", "D", "octrees, for SDF collisions"),
    (r"^bvh_|_bvh", "no", "acceleration structure: gaitkeeper's broadphase and mesh BVH are its own"),
    (r"_sameframe$|^body_simple$|^dof_simplenum$", "no", "a speed hint; gaitkeeper finds its fast paths itself"),
    (r"^(light_|tex_|mat_|skin_)|_matid$|_texid$|_castshadow$|^tendon_width$|^tendon_rgba$", "B", DRAW),
    (r"^mesh_(normal|texcoord|facetexcoord)", "B", DRAW),
    (r"^mesh_", "done", "`collision::mesh` (its own layout: convex hulls, triangles, BVH)"),
    (r"^hfield_", "no", "an index into MuJoCo's flat arrays"),
    (r"^(numeric|text|tuple)_", "A", CUSTOM),
    (r"^key_(time|act)$", "A", "keyframe `time` and `act`"),
    (r"plastic|springyield", "B", PLASTIC),
    (r"poly$", "B", POLY),
    (r"^tree_", "D", SLEEP),
    (r"^(body|dof)_treeid$", "D", SLEEP),
    (r"^(body_rootid|body_weldid|dof_jntid|body_geomnum|body_geomadr|body_margin|body_contype|body_conaffinity|geom_aabb|geom_rbound|pair_signature|tendon_adr|tendon_num|tendon_treenum|tendon_treeid)$",
     "no", "derived, or an index into MuJoCo's flat arrays: computed where needed"),
    (r"^dof_length$", "A", "each DOF's length scale (computed by MuJoCo's compiler)"),
    (r"^(geom|pair)_adhesion$", "B", ADH),
    (r"^geom_surfacevel$", "B", SURF),
    (r"^site_dataid$", "B", DRAW),
    (r"^pair_solreffriction$", "B", PAIRFRIC),
    (r"^tendon_actfrc", "B", "actuator force limits on tendons"),
    (r"^tendon_armature$", "B", TARM),
    (r"^actuator_(ctrladr|ctrlnum|ctrlspec|outadr|outnum)$", "B", MULTI),
    (r"^actuator_cranklength$", "B", "slider-crank transmission"),
    (r"history|_delay$|^sensor_interval$", "B", HIST),
    (r"^sensor_intprm$", "B", NEWSENS),
    (r"^sensor_noise$", "A", "sensor `noise`, stored only (MuJoCo does not add it either; `sim_to_real` does)"),
    (r"^cam_(mode|targetbodyid|poscom0|pos0|mat0)$", "B", CAMMODE),
    (r"^cam_", "B", CAMPROJ),
]

PHASES = {
    "A": "A: the rest of the API",
    "B": "B: every model feature",
    "C": "C: compiler, editing, saving, scene",
    "D": "D: new physics",
    "E": "E: beyond MuJoCo",
}


def first(rules, *keys):
    for r in rules:
        *pats, st, note = r
        if all(re.search(p, k) for p, k in zip(pats, keys)):
            return st, note
    return None


def schema():
    """[(path, [attributes])] from MuJoCo's own schema printout."""
    out, stack = [], []
    for line in mujoco.mj_printSchema(False, True).splitlines():
        if not line.strip():
            continue
        m = re.match(r"^(\s*)(\S+) \((.)\)\s*(.*)$", line)
        if m:
            depth = len(m.group(1)) // 3
            stack = stack[:depth] + [m.group(2).replace("(world)body", "body")]
            out.append(["/".join(stack[1:]), m.group(4).split()])
        else:
            out[-1][1] += line.split()
    return [(p, a) for p, a in out if p]


def mjcf_rows(reads):
    rows = []
    for path, attrs in schema():
        tag = path.split("/")[-1]
        got = reads.get(tag, set())
        for a in attrs:
            if a in got and not re.search(UNSUPPORTED, path):
                ign = first(IGNORED, path, a)
                st, note = (ign[0], ign[1] + " (read, and ignored with a warning)") if ign else ("done", "")
            else:
                r = first(RULES, path, a)
                if r is None:
                    sys.exit(f"MJCF {path} {a}: no rule")
                st, note = r
            rows.append((path, a, st, note))
    return rows


def model_fields():
    hdr = os.path.join(os.path.dirname(mujoco.__file__), "include", "mujoco", "mjmodel.h")
    src = open(hdr).read()
    body = src[src.index("typedef struct mjModel_ {") : src.index("} mjModel;")]
    out = []
    for line in body.splitlines()[1:]:
        m = re.match(r"\s*([A-Za-z_]+)\s*\*?\s*([a-z_0-9]+)\s*;\s*(?://\s*(.*))?", line)
        if m:
            out.append((m.group(2), re.sub(r"\s*\(.*\)\s*$", "", m.group(3) or "").strip()))
    return out


def field_rows():
    rows = []
    for name, doc in model_fields():
        if name in DONE_FIELDS:
            st, note = "done", DONE_FIELDS[name]
        else:
            r = first(FIELD_RULES, name)
            if r is None:
                sys.exit(f"mjModel {name}: no rule")
            st, note = r
        rows.append((name, doc, st, note))
    return rows


def label(st):
    return {"done": "done", "no": "not needed"}.get(st, f"planned ({st})")


def counts(rows):
    c = {}
    for r in rows:
        c[r[2]] = c.get(r[2], 0) + 1
    order = ["done", "A", "B", "C", "D", "E", "no"]
    return " | ".join(str(c.get(k, 0)) for k in order), sum(c.values())


def main():
    reads = {}
    for line in open(sys.argv[1]):
        tag, attr = line.rstrip("\n").split("\t")
        reads.setdefault(tag, set()).add(attr)
    mrows, frows = mjcf_rows(reads), field_rows()
    ign = sum(1 for p, a, st, n in mrows if st != "done" and a in reads.get(p.split("/")[-1], ()))

    o = []
    o.append("# Appendix: MuJoCo's model in gaitkeeper\n")
    o.append(
        "Everything a MuJoCo 4.1 model can hold, checked one by one: every element and\n"
        "attribute of MJCF (MuJoCo's own schema, `mj_printSchema`), and every field of\n"
        "`mjModel`, the compiled model (`mjmodel.h`). With the function map (the previous\n"
        "appendix) this is the checklist for a complete port. Generated by\n"
        "`scripts/mujoco_model_map.py`.\n"
    )
    o.append(
        "**done**: gaitkeeper has it. **planned (A–E)**: in that phase of the plan (chapter\n"
        "13). **not needed**: the note says why.\n"
    )
    o.append(
        "How \"done\" was decided. For MJCF it was measured, not read off the code: the parser\n"
        "was built with every attribute lookup recorded (`scripts/mjcf_reads.py`) and run on\n"
        "every test fixture and every Menagerie model, so an attribute counts as done only\n"
        f"if the parser asked for it. {ign} attributes the parser reads only to warn that they\n"
        "are ignored count as planned. For `mjModel` each field was matched by hand to where\n"
        "gaitkeeper keeps it (often under another name, or computed when needed).\n"
    )
    o.append("| | done | A | B | C | D | E | not needed | total |")
    o.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    elems = [r for r in mrows if not r[0].startswith("default/")]
    for name, rows in [("MJCF attributes", elems), ("`mjModel` fields", frows)]:
        c, n = counts(rows)
        o.append(f"| {name} | {c} | {n} |")
    o.append("")
    o.append(
        "(MJCF counts leave out `<default>`, which repeats the attributes of the elements it\n"
        "sets. A tag used in two places, such as `<joint>` in a body and in `<equality>`, is\n"
        "measured once for both.)\n"
    )

    o.append("## Every gap, by phase\n")
    o.append(
        "What is missing, grouped: the attributes and fields above that are not done, by what\n"
        "they need. Chapter 13 has the plan for each phase.\n"
    )
    gaps = {}
    for p, a, st, note in elems:
        if st not in ("done", "no"):
            note = note.replace(" (read, and ignored with a warning)", "")
            g = gaps.setdefault((st, note), [set(), set()])
            g[0].add(f"{p.split('/')[-1]} {a}")
    for name, doc, st, note in frows:
        if st not in ("done", "no"):
            gaps.setdefault((st, note), [set(), set()])[1].add(name)
    for ph in "ABCDE":
        items = sorted((note, g) for (st, note), g in gaps.items() if st == ph)
        if not items:
            continue
        o.append(f"\n**{PHASES[ph]}**\n")
        o.append("| Gap | MJCF attributes | `mjModel` fields |\n|---|---:|---:|")
        for note, (attrs, fields) in items:
            o.append(f"| {note} | {len(attrs)} | {len(fields)} |")
    o.append("")

    o.append("## MJCF, element by element\n")
    o.append(
        "Each element with how many of its attributes the parser reads, and the rest with\n"
        "their phase. `default/...` rows are the same attributes set in a default class.\n"
    )
    o.append("| Element | Read | Not read yet, and its plan |")
    o.append("|---|---|---|")
    by = {}
    for p, a, st, note in mrows:
        by.setdefault(p, []).append((a, st, note))
    for p, items in by.items():
        done = sum(1 for _, st, _ in items if st == "done")
        groups = {}
        for a, st, note in items:
            if st != "done":
                groups.setdefault((st, note), []).append(a)
        rest = "; ".join(
            f"{', '.join(f'`{a}`' for a in attrs)}: {'not needed' if st == 'no' else st}, {note}"
            for (st, note), attrs in groups.items()
        )
        o.append(f"| `{p}` | {done} of {len(items)} | {rest or 'all'} |")
    o.append("")

    o.append("## `mjModel`, field by field\n")
    o.append(
        "Grouped as in `mjmodel.h`. Counts and addresses into MuJoCo's flat arrays have no\n"
        "counterpart: gaitkeeper keeps a `Vec` per kind of object.\n"
    )
    cur = None
    for name, doc, st, note in frows:
        pre = name.split("_")[0] if "_" in name and not name.startswith("n") else name
        grp = {
            "flexedge": "flex", "efm0": "flex", "qpos0": "model", "qpos": "model",
            "opt": "model", "vis": "model", "stat": "model", "buffer": "model",
            "names": "names", "paths": "names", "name": "names",
        }.get(pre, pre)
        if name.startswith("n") and name not in ("names", "names_map"):
            grp = "sizes"
        if name.startswith("flg_"):
            grp = "model"
        if grp != cur:
            cur = grp
            o.append(f"\n### {grp}\n\n| Field | MuJoCo | Status | gaitkeeper or plan |\n|---|---|---|---|")
        o.append(f"| `{name}` | {doc} | {label(st)} | {note} |")
    print("\n".join(o))


if __name__ == "__main__":
    main()
