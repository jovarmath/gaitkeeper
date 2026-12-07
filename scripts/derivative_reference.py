"""MuJoCo's finite-difference step derivatives (mjd_transitionFD: A, B, C, D) at a few
states along a trajectory, for `transition_derivatives_match_mujoco` in
tests/mujoco_match.rs. The solver runs to tolerance 1e-15 (so the derivatives are clean).

    uv run --no-project --with mujoco --with numpy python -I scripts/derivative_reference.py \
        tests/fixtures/go2_floor.xml tests/fixtures/derivative_go2_floor.json
"""

import json
import sys

import mujoco
import numpy as np


def main():
    m = mujoco.MjModel.from_xml_path(sys.argv[1])
    m.opt.tolerance = 1e-15
    m.opt.ls_tolerance = 1e-15
    m.opt.iterations = 1000
    d = mujoco.MjData(m)
    rng = np.random.default_rng(3)
    if m.nkey:
        mujoco.mj_resetDataKeyframe(m, d, 0)
    n, ns = 2 * m.nv + m.na, m.nsensordata
    samples = []
    for i in range(150):
        if m.nu:
            lo, hi = m.actuator_ctrlrange[:, 0], m.actuator_ctrlrange[:, 1]
            lim = m.actuator_ctrllimited.astype(bool)
            c = rng.uniform(-1, 1, m.nu)
            d.ctrl[:] = np.where(lim, lo + (c + 1) / 2 * (hi - lo), c)
        mujoco.mj_step(m, d)
        if (i + 1) % 50 == 0:
            A, B = np.zeros((n, n)), np.zeros((n, m.nu))
            C, D = np.zeros((ns, n)), np.zeros((ns, m.nu))
            for centered in (False, True):
                mujoco.mjd_transitionFD(m, d, 1e-6, centered, A, B, C, D)
                samples.append({
                    "centered": centered, "time": d.time,
                    "qpos": d.qpos.tolist(), "qvel": d.qvel.tolist(), "act": d.act.tolist(),
                    "ctrl": d.ctrl.tolist(), "qacc_warmstart": d.qacc_warmstart.tolist(),
                    "A": A.ravel().tolist(), "B": B.ravel().tolist(),
                    "C": C.ravel().tolist(), "D": D.ravel().tolist(),
                })
    with open(sys.argv[2], "w") as f:
        json.dump({"nv": m.nv, "na": m.na, "nu": m.nu, "ns": ns, "samples": samples}, f)
    print(f"{sys.argv[2]}: n={n}, nu={m.nu}, ns={ns}, |A|max={np.abs(A).max():.3g}")


main()
