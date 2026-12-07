"""Reference numbers from MuJoCo itself, for tests/mujoco_match.rs.

For random states of a model, MuJoCo computes the mass matrix, bias forces (gravity,
Coriolis, centrifugal), passive forces (damping) and actuator forces; then it simulates a
short trajectory. Contact, joint limits and friction loss are switched off: those are
where this library deliberately differs (soft contact), everything else should match.

    uv run --no-project --with mujoco python scripts/mujoco_reference.py MODEL.xml OUT.json
    # contacts and joint limits on (states taken along a simulated trajectory)
    uv run --no-project --with mujoco python scripts/mujoco_reference.py MODEL.xml OUT.json --contact
    # a model with meshes: drop them (they only matter for drawing), save what was used
    uv run --no-project --with mujoco python scripts/mujoco_reference.py \
        go2.xml tests/fixtures/go2.json --strip-meshes tests/fixtures/go2.xml
"""

import argparse
import json
import xml.etree.ElementTree as ET

import mujoco
import numpy as np


def strip_meshes(path: str) -> str:
    tree = ET.parse(path)
    for parent in tree.iter():
        for child in list(parent):
            if child.tag == "mesh" or (child.tag == "geom" and "mesh" in child.attrib):
                parent.remove(child)
    root = tree.getroot()
    for c in root.findall("compiler"):
        c.attrib.pop("meshdir", None)
    return ET.tostring(root, encoding="unicode")


def random_state(m: mujoco.MjModel, rng: np.random.Generator):
    qpos = np.zeros(m.nq)
    for j in range(m.njnt):
        a, t = m.jnt_qposadr[j], m.jnt_type[j]
        if t == mujoco.mjtJoint.mjJNT_FREE:
            qpos[a : a + 3] = rng.uniform(-1, 1, 3) + [0, 0, 1]
            q = rng.normal(size=4)
            qpos[a + 3 : a + 7] = q / np.linalg.norm(q)
        elif t == mujoco.mjtJoint.mjJNT_BALL:
            q = rng.normal(size=4)
            qpos[a : a + 4] = q / np.linalg.norm(q)
        elif m.jnt_limited[j]:
            qpos[a] = rng.uniform(*m.jnt_range[j])
        else:
            qpos[a] = rng.uniform(-1, 1)
    qvel = rng.normal(size=m.nv)
    lo, hi = m.actuator_ctrlrange.T if m.nu else (np.zeros(0), np.zeros(0))
    ctrl = rng.uniform(lo, hi) if m.nu else np.zeros(0)
    return qpos, qvel, ctrl


def mesh_polygons(m):
    """Each mesh's polygons as MuJoCo stores them. Which corner a polygon starts at comes
    from qhull's internal order and shifts face-clipping contacts by float32 rounding
    (~1e-8), so the test can also run with exactly these."""
    out = {}
    for i in range(m.nmesh):
        va, nv = m.mesh_vertadr[i], m.mesh_vertnum[i]
        pa, pn = m.mesh_polyadr[i], m.mesh_polynum[i]
        adr, num = m.mesh_polyvertadr[pa : pa + pn], m.mesh_polyvertnum[pa : pa + pn]
        madr, mnum = m.mesh_polymapadr[va : va + nv], m.mesh_polymapnum[va : va + nv]
        out[mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_MESH, i)] = dict(
            polygons=[m.mesh_polyvert[a : a + n].tolist() for a, n in zip(adr, num)],
            normals=m.mesh_polynormal[pa : pa + pn].tolist(),
            polymap=[m.mesh_polymap[a : a + n].tolist() for a, n in zip(madr, mnum)],
        )
    return out


def contact_reference(m, rng, args):
    """Simulate from the model's own pose with random velocities and held controls, and
    record MuJoCo's constraint forces at states along the way. Everything is on: contacts,
    joint limits, joint friction (frictionloss)."""
    # Solve the constraint problem to machine precision (it has one exact answer), unless
    # the model's own (possibly unconverged) solver is under test.
    if not args.keep_solver:
        m.opt.solver = mujoco.mjtSolver.mjSOL_NEWTON
        m.opt.iterations = 1000
        m.opt.tolerance = 1e-15
        m.opt.ls_tolerance = 1e-15
    d = mujoco.MjData(m)
    d.qvel = rng.normal(size=m.nv) * 0.5
    if m.nu:
        lo, hi = m.actuator_ctrlrange.T
        d.ctrl = rng.uniform(lo, hi) * args.ctrl_scale
    start = dict(
        qpos=d.qpos.tolist(), qvel=d.qvel.tolist(), ctrl=d.ctrl.tolist(), act=d.act.tolist()
    )
    samples, checkpoints = [], []
    sample_at = {0, 20, 60, 120, 200, 300, 400}
    check_at = {1, 10, 50, 100, 200, 300, 400}
    for k in range(0, 401):
        if k in sample_at:
            mujoco.mj_forward(m, d)
            samples.append(
                dict(
                    step=k,
                    qpos=d.qpos.tolist(),
                    qvel=d.qvel.tolist(),
                    ctrl=d.ctrl.tolist(),
                    act=d.act.tolist(),
                    ncon=int(d.ncon),
                    nefc=int(d.nefc),
                    efc_type=d.efc_type.tolist(),
                    efc_pos=d.efc_pos.tolist(),
                    efc_D=d.efc_D.tolist(),
                    efc_aref=d.efc_aref.tolist(),
                    efc_force=d.efc_force.tolist(),
                    qfrc_constraint=d.qfrc_constraint.tolist(),
                    qfrc_passive=d.qfrc_passive.tolist(),
                    qfrc_actuator=d.qfrc_actuator.tolist(),
                    ten_length=d.ten_length.tolist(),
                    ten_velocity=d.ten_velocity.tolist(),
                    ten_wrapnum=d.ten_wrapnum.tolist(),
                    time=float(d.time),
                    sensordata=d.sensordata.tolist(),
                )
            )
        if k in check_at:
            checkpoints.append(
                dict(step=k, qpos=d.qpos.tolist(), qvel=d.qvel.tolist(), act=d.act.tolist())
            )
        mujoco.mj_step(m, d)
    out = dict(
        mujoco_version=mujoco.__version__,
        nq=m.nq,
        nv=m.nv,
        nu=m.nu,
        timestep=m.opt.timestep,
        keep_solver=args.keep_solver,
        samples=samples,
        trajectory=dict(**start, checkpoints=checkpoints),
    )
    if m.nmesh:
        out["meshes"] = mesh_polygons(m)
    with open(args.out, "w") as f:
        json.dump(out, f)
    ncons = [s["ncon"] for s in samples]
    print(f"{args.out}: nv={m.nv}, contacts per sample {ncons}, {max(check_at)} steps")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("model")
    p.add_argument("out")
    p.add_argument("--strip-meshes", metavar="XML_OUT")
    p.add_argument("--samples", type=int, default=5)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--contact", action="store_true", help="keep contacts and joint limits")
    p.add_argument("--ctrl-scale", type=float, default=1.0, help="--contact: scale the controls")
    p.add_argument("--keep-integrator", action="store_true", help="use the model's integrator")
    p.add_argument(
        "--keep-solver",
        action="store_true",
        help="--contact: the model's own iterations and tolerance (the trajectory is then "
        "checked, not each state's forces, which depend on the warm start)",
    )
    args = p.parse_args()

    if args.strip_meshes:
        xml = strip_meshes(args.model)
        with open(args.strip_meshes, "w") as f:
            f.write(xml + "\n")
        m = mujoco.MjModel.from_xml_string(xml)
    else:
        m = mujoco.MjModel.from_xml_path(args.model)
    if not args.keep_integrator:
        m.opt.integrator = mujoco.mjtIntegrator.mjINT_EULER  # with implicit joint damping
    rng = np.random.default_rng(args.seed)
    if args.contact:
        contact_reference(m, rng, args)
        return
    m.opt.disableflags |= (
        mujoco.mjtDisableBit.mjDSBL_CONTACT
        | mujoco.mjtDisableBit.mjDSBL_LIMIT
        | mujoco.mjtDisableBit.mjDSBL_FRICTIONLOSS
    )
    d = mujoco.MjData(m)

    samples = []
    for _ in range(args.samples):
        d.qpos, d.qvel, d.ctrl = random_state(m, rng)
        mujoco.mj_forward(m, d)
        full = np.zeros((m.nv, m.nv))
        mujoco.mj_fullM(m, d, full)
        samples.append(
            dict(
                qpos=d.qpos.tolist(),
                qvel=d.qvel.tolist(),
                ctrl=d.ctrl.tolist(),
                mass_matrix=full.ravel().tolist(),
                bias=d.qfrc_bias.tolist(),
                passive=d.qfrc_passive.tolist(),
                actuator=d.qfrc_actuator.tolist(),
            )
        )

    # A trajectory from the first sample, with its controls held.
    qpos, qvel, ctrl = (np.array(samples[0][k]) for k in ("qpos", "qvel", "ctrl"))
    d.qpos, d.qvel, d.ctrl = qpos, qvel, ctrl
    checkpoints, steps = [], [1, 10, 50, 200]
    for k in range(1, steps[-1] + 1):
        mujoco.mj_step(m, d)
        if k in steps:
            checkpoints.append(dict(step=k, qpos=d.qpos.tolist(), qvel=d.qvel.tolist()))

    out = dict(
        mujoco_version=mujoco.__version__,
        nq=m.nq,
        nv=m.nv,
        nu=m.nu,
        timestep=m.opt.timestep,
        samples=samples,
        trajectory=dict(qpos=qpos.tolist(), qvel=qvel.tolist(), ctrl=ctrl.tolist(), checkpoints=checkpoints),
    )
    with open(args.out, "w") as f:
        json.dump(out, f)
    print(f"{args.out}: nq={m.nq} nv={m.nv} nu={m.nu}, {len(samples)} states, {steps[-1]} steps")


if __name__ == "__main__":
    main()
