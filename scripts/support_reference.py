"""MuJoCo's support functions (mj_fullM, mj_mulM, mj_applyFT, mj_objectVelocity,
mj_objectAcceleration, mj_insideSite, mj_getTotalmass, mj_setTotalmass) at states along a
simulated trajectory, for `support_functions_match_mujoco` in tests/mujoco_match.rs.

    uv run --no-project --with mujoco --with numpy python -I scripts/support_reference.py \
        tests/fixtures/support.xml tests/fixtures/support_support.json
"""

import json
import sys

import mujoco
import numpy as np

FRAMES = {"body": mujoco.mjtObj.mjOBJ_XBODY, "inertial": mujoco.mjtObj.mjOBJ_BODY,
          "site": mujoco.mjtObj.mjOBJ_SITE}


def main():
    m = mujoco.MjModel.from_xml_path(sys.argv[1])
    d = mujoco.MjData(m)
    rng = np.random.default_rng(5)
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
        mujoco.mj_rnePostConstraint(m, d)
        full = np.zeros((m.nv, m.nv))
        mujoco.mj_fullM(m, d, full)
        v = rng.normal(0, 1, m.nv)
        mv = np.zeros(m.nv)
        mujoco.mj_mulM(m, d, mv, v)
        pushes = []
        for b in range(m.nbody):
            force, torque = rng.normal(0, 1, 3), rng.normal(0, 1, 3)
            point = d.xpos[b] + rng.normal(0, 0.1, 3)
            q = np.zeros(m.nv)
            mujoco.mj_applyFT(m, d, force, torque, point, b, q)
            pushes.append({"force": force.tolist(), "torque": torque.tolist(),
                           "point": point.tolist(), "qfrc": q.tolist()})
        motion = {}
        for name, t in FRAMES.items():
            n = m.nsite if name == "site" else m.nbody
            for local in (0, 1):
                vel, acc = [], []
                for k in range(n):
                    r = np.zeros(6)
                    mujoco.mj_objectVelocity(m, d, t, k, r, local)
                    vel.append(r.tolist())
                    mujoco.mj_objectAcceleration(m, d, t, k, r, local)
                    acc.append(r.tolist())
                motion[f"{name} {local}"] = {"vel": vel, "acc": acc}
        inside = []
        for s in range(m.nsite):
            pts = d.site_xpos[s] + rng.uniform(-1.3, 1.3, (40, 3)) * m.site_size[s].max()
            inside.append({"points": pts.tolist(),
                           "inside": [bool(mujoco.mj_insideSite(m, d, s, p)) for p in pts]})
        samples.append({
            "qpos": d.qpos.tolist(), "qvel": d.qvel.tolist(), "ctrl": d.ctrl.tolist(),
            "act": d.act.tolist(), "qacc": d.qacc.tolist(), "nefc": int(d.nefc),
            "qacc_warmstart": d.qacc_warmstart.tolist(), "full_m": full.ravel().tolist(), "v": v.tolist(),
            "mv": mv.tolist(), "pushes": pushes, "motion": motion, "inside": inside,
        })
    total = mujoco.mj_getTotalmass(m)
    mujoco.mj_setTotalmass(m, 2.5 * total)
    with open(sys.argv[2], "w") as fh:
        json.dump({"nv": m.nv, "nbody": m.nbody, "total_mass": total,
                   "scaled_mass": m.body_mass.tolist(),
                   "scaled_inertia": m.body_inertia.ravel().tolist(),
                   "samples": samples}, fh)
    hits = sum(sum(s["inside"]) for x in samples for s in x["inside"])
    print(f"{sys.argv[2]}: nv={m.nv}, nbody={m.nbody}, sites={m.nsite}, "
          f"inside {hits} of {len(samples) * m.nsite * 40}, contacts {d.ncon}")


main()
