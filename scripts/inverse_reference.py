"""MuJoCo's inverse dynamics (mj_inverse) at states along a simulated trajectory, for
`inverse_dynamics_matches_mujoco` in tests/mujoco_match.rs.

The model runs with random controls; every 25 steps the state is recorded with an
acceleration near the one it had (so contacts are being pushed, sliding or letting go), and
MuJoCo's qfrc_inverse for it.

    uv run --no-project --with mujoco --with numpy python -I scripts/inverse_reference.py \
        tests/fixtures/contact.xml tests/fixtures/inverse_contact.json
"""

import json
import sys

import mujoco
import numpy as np


def main():
    m = mujoco.MjModel.from_xml_path(sys.argv[1])
    d = mujoco.MjData(m)
    rng = np.random.default_rng(7)
    if m.nkey:
        mujoco.mj_resetDataKeyframe(m, d, 0)
    samples = []
    for i in range(400):
        if m.nu:
            lo, hi = m.actuator_ctrlrange[:, 0], m.actuator_ctrlrange[:, 1]
            lim = m.actuator_ctrllimited.astype(bool)
            c = rng.uniform(-1, 1, m.nu)
            d.ctrl[:] = np.where(lim, lo + (c + 1) / 2 * (hi - lo), c)
        mujoco.mj_step(m, d)
        if (i + 1) % 25 == 0:
            inv = mujoco.MjData(m)
            inv.qpos[:] = d.qpos
            inv.qvel[:] = d.qvel
            inv.mocap_pos[:] = d.mocap_pos
            inv.mocap_quat[:] = d.mocap_quat
            mujoco.mj_forward(m, inv)
            qacc = inv.qacc + rng.normal(0, 0.5, m.nv)
            inv.qacc[:] = qacc
            mujoco.mj_inverse(m, inv)
            samples.append({
                "qpos": d.qpos.tolist(), "qvel": d.qvel.tolist(), "qacc": qacc.tolist(),
                "qfrc_inverse": inv.qfrc_inverse.tolist(),
                "qfrc_constraint": inv.qfrc_constraint.tolist(),
                "nefc": int(inv.nefc), "ncon": int(inv.ncon),
            })
    with open(sys.argv[2], "w") as f:
        json.dump({"nv": m.nv, "samples": samples}, f)
    print(f"{sys.argv[2]}: nv={m.nv}, constraint rows per sample "
          f"{[s['nefc'] for s in samples]}")


main()
