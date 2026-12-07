"""MuJoCo's trajectory for tests/fixtures/mocap.xml with its mocap bodies moved along set
paths (the same `paths` as in tests/mujoco_match.rs), for `mocap_bodies_match_mujoco`.

    uv run --no-project --with mujoco --with numpy python -I scripts/mocap_reference.py \
        tests/fixtures/mocap.xml tests/fixtures/mocap.json
"""

import json
import math
import sys

import mujoco
import numpy as np


def paths(t):
    """Pusher: sweeps +x at 0.4 m/s, turning about z. Hand: a vertical circle, tilting."""
    pusher = ([-0.4 + 0.4 * t, 0.0, 0.1], [math.cos(0.25 * t), 0, 0, math.sin(0.25 * t)])
    hand = (
        [0.2 * math.sin(3 * t), 1.0, 1.0 + 0.1 * math.cos(3 * t)],
        [0.9, 0.2 * math.sin(2 * t), 0.3, 0.0],  # not normalized: MuJoCo normalizes
    )
    return pusher, hand


def main():
    m = mujoco.MjModel.from_xml_path(sys.argv[1])
    d = mujoco.MjData(m)
    out = {"nv": m.nv, "nmocap": m.nmocap, "mocap0": d.mocap_pos.tolist(), "steps": []}
    # The keyframe, as loaded.
    mujoco.mj_resetDataKeyframe(m, d, 0)
    out["key_mocap_pos"] = d.mocap_pos.tolist()
    out["key_qpos"] = d.qpos.tolist()
    mujoco.mj_resetData(m, d)
    for i in range(1000):
        for k, (p, q) in enumerate(paths(d.time)):
            d.mocap_pos[k] = p
            d.mocap_quat[k] = q
        mujoco.mj_step(m, d)
        if (i + 1) % 50 == 0:
            out["steps"].append(
                {"step": i + 1, "qpos": d.qpos.tolist(), "ncon": int(d.ncon),
                 "xpos": d.xpos.tolist()}
            )
    with open(sys.argv[2], "w") as f:
        json.dump(out, f)
    last = out["steps"][-1]
    print(f"nv={m.nv} nmocap={m.nmocap}; crate x {last['qpos'][0]:.3f}, ncon {last['ncon']}")


main()
