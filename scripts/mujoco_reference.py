"""Reference numbers from MuJoCo itself, for tests/mujoco_match.rs.

For random states of a model, MuJoCo computes the mass matrix, bias forces (gravity,
Coriolis, centrifugal), passive forces (damping) and actuator forces; then it simulates a
short trajectory. Contact, joint limits and friction loss are switched off: those are
where this library deliberately differs (soft contact), everything else should match.

    uv run --no-project --with mujoco python scripts/mujoco_reference.py MODEL.xml OUT.json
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


def main():
    p = argparse.ArgumentParser()
    p.add_argument("model")
    p.add_argument("out")
    p.add_argument("--strip-meshes", metavar="XML_OUT")
    p.add_argument("--samples", type=int, default=5)
    p.add_argument("--seed", type=int, default=1)
    args = p.parse_args()

    if args.strip_meshes:
        xml = strip_meshes(args.model)
        with open(args.strip_meshes, "w") as f:
            f.write(xml + "\n")
        m = mujoco.MjModel.from_xml_string(xml)
    else:
        m = mujoco.MjModel.from_xml_path(args.model)
    m.opt.disableflags |= (
        mujoco.mjtDisableBit.mjDSBL_CONTACT
        | mujoco.mjtDisableBit.mjDSBL_LIMIT
        | mujoco.mjtDisableBit.mjDSBL_FRICTIONLOSS
    )
    m.opt.integrator = mujoco.mjtIntegrator.mjINT_EULER  # with implicit joint damping
    d = mujoco.MjData(m)
    rng = np.random.default_rng(args.seed)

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
