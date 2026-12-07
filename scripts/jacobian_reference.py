"""MuJoCo's Jacobians (mj_jac*, mj_jacDot, mj_angmomMat, mj_mulJacVec) at states along a
simulated trajectory, for `jacobians_match_mujoco` in tests/mujoco_match.rs.

    uv run --no-project --with mujoco --with numpy python -I scripts/jacobian_reference.py \
        tests/fixtures/go2_floor.xml tests/fixtures/jacobian_go2_floor.json
"""

import json
import sys

import mujoco
import numpy as np


def jac(fn, m, d, *args, rows=2):
    out = [np.zeros((3, m.nv)) for _ in range(rows)]
    fn(m, d, *out, *args)
    return [o.ravel().tolist() for o in out]


def main():
    m = mujoco.MjModel.from_xml_path(sys.argv[1])
    d = mujoco.MjData(m)
    rng = np.random.default_rng(11)
    if m.nkey:
        mujoco.mj_resetDataKeyframe(m, d, 0)
    samples = []
    for i in range(200):
        if m.nu:
            lo, hi = m.actuator_ctrlrange[:, 0], m.actuator_ctrlrange[:, 1]
            lim = m.actuator_ctrllimited.astype(bool)
            c = rng.uniform(-1, 1, m.nu)
            d.ctrl[:] = np.where(lim, lo + (c + 1) / 2 * (hi - lo), c)
        mujoco.mj_step(m, d)
        if (i + 1) % 50 != 0:
            continue
        mujoco.mj_forward(m, d)
        bodies = []
        for b in range(m.nbody):
            point = d.xpos[b] + rng.normal(0, 0.1, 3)
            axis = rng.normal(0, 1, 3)
            axis /= np.linalg.norm(axis)
            jacp_axis = jac(mujoco.mj_jacPointAxis, m, d, point, axis, b)
            sub = np.zeros((3, m.nv))
            mujoco.mj_jacSubtreeCom(m, d, sub, b)
            ang = np.zeros((3, m.nv))
            mujoco.mj_angmomMat(m, d, ang, b)
            bodies.append({
                "point": point.tolist(), "axis": axis.tolist(),
                "jac": jac(mujoco.mj_jac, m, d, point, b),
                "body": jac(mujoco.mj_jacBody, m, d, b),
                "body_com": jac(mujoco.mj_jacBodyCom, m, d, b),
                "subtree_com": sub.ravel().tolist(),
                "point_axis": jacp_axis,
                "dot": jac(mujoco.mj_jacDot, m, d, point, b),
                "angmom": ang.ravel().tolist(),
            })
        v = rng.normal(0, 1, m.nv)
        f = rng.normal(0, 1, d.nefc)
        jv, jtf = np.zeros(d.nefc), np.zeros(m.nv)
        mujoco.mj_mulJacVec(m, d, jv, v)
        mujoco.mj_mulJacTVec(m, d, jtf, f)
        samples.append({
            "qpos": d.qpos.tolist(), "qvel": d.qvel.tolist(), "ctrl": d.ctrl.tolist(),
            "act": d.act.tolist(),
            "mocap_pos": d.mocap_pos.ravel().tolist(),
            "mocap_quat": d.mocap_quat.ravel().tolist(),
            "bodies": bodies,
            "sites": [jac(mujoco.mj_jacSite, m, d, s) for s in range(m.nsite)],
            "geoms": [jac(mujoco.mj_jacGeom, m, d, g) for g in range(m.ngeom)],
            "geom_xpos": d.geom_xpos.ravel().tolist(),
            "v": v.tolist(), "jv": jv.tolist(), "f": f.tolist(), "jtf": jtf.tolist(),
        })
    with open(sys.argv[2], "w") as fh:
        json.dump({"nv": m.nv, "nbody": m.nbody, "samples": samples}, fh)
    print(f"{sys.argv[2]}: nv={m.nv}, nbody={m.nbody}, sites={m.nsite}, geoms={m.ngeom}, "
          f"rows {[len(s['jv']) for s in samples]}")


main()
