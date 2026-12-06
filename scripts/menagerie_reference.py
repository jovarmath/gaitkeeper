"""MuJoCo's answers for every MuJoCo Menagerie scene, for `examples/menagerie.rs`.

For each `<robot>/scene*.xml` (or, without one, each top-level `<robot>/*.xml`): start
from the first keyframe (or qpos0), hold its controls, and record the acceleration at the
start and the state after 1, 10, 100 and 500 steps, plus MuJoCo's time per step. Run with
the model's own options, except the solver tolerance (1e-15, as our tests).

    git clone --depth 1 https://github.com/google-deepmind/mujoco_menagerie assets/menagerie_full
    uv run --no-project --with mujoco --with numpy python -I scripts/menagerie_reference.py \\
        assets/menagerie_full target/menagerie
"""

import glob
import json
import os
import sys
import time

import mujoco
import numpy as np

CHECKPOINTS = [1, 10, 100, 500]


def scenes(root):
    for robot in sorted(os.listdir(root)):
        d = os.path.join(root, robot)
        if not os.path.isdir(d) or robot.startswith("."):
            continue
        files = sorted(glob.glob(os.path.join(d, "scene*.xml")))
        if not files:
            files = sorted(glob.glob(os.path.join(d, "*.xml")))
        for f in files:
            yield robot, f


def start_state(m, d):
    mujoco.mj_resetData(m, d)
    if m.nkey > 0:
        mujoco.mj_resetDataKeyframe(m, d, 0)


def reference(m):
    d = mujoco.MjData(m)
    start_state(m, d)
    start = dict(
        qpos=d.qpos.tolist(),
        qvel=d.qvel.tolist(),
        ctrl=d.ctrl.tolist(),
        act=d.act.tolist(),
    )
    mujoco.mj_forward(m, d)
    first = dict(
        qacc=d.qacc.tolist(),
        nefc=int(d.nefc),
        ncon=int(d.ncon),
        # Each term, so a mismatch can be traced to one part of the physics.
        qM_diag=[d.M[m.M_rowadr[i] + m.M_rownnz[i] - 1] for i in range(m.nv)],
        qfrc_bias=d.qfrc_bias.tolist(),
        qfrc_passive=d.qfrc_passive.tolist(),
        qfrc_actuator=d.qfrc_actuator.tolist(),
        qfrc_constraint=d.qfrc_constraint.tolist(),
        efc_type=d.efc_type.tolist(),
    )
    checkpoints = []
    for k in range(1, CHECKPOINTS[-1] + 1):
        mujoco.mj_step(m, d)
        if k in CHECKPOINTS:
            checkpoints.append(dict(step=k, qpos=d.qpos.tolist(), qvel=d.qvel.tolist()))
    return start, first, checkpoints


def timing(path, steps=1000):
    """Time per step with the model's own options (default tolerance): best of 5 runs,
    minus Python's call overhead (measured on an empty model), as scripts/mujoco_bench.py."""

    def best(m, d, reset):
        t_best = float("inf")
        for _ in range(5):
            reset(m, d)
            t0 = time.perf_counter()
            for _ in range(steps):
                mujoco.mj_step(m, d)
            t_best = min(t_best, time.perf_counter() - t0)
        return t_best

    m = mujoco.MjModel.from_xml_path(path)
    d = mujoco.MjData(m)
    e = mujoco.MjModel.from_xml_string("<mujoco/>")
    over = best(e, mujoco.MjData(e), mujoco.mj_resetData)
    return max(0.0, best(m, d, start_state) - over) / steps * 1e6


def main():
    root, out = sys.argv[1], sys.argv[2]
    os.makedirs(out, exist_ok=True)
    for robot, path in scenes(root):
        name = f"{robot}__{os.path.splitext(os.path.basename(path))[0]}"
        rec = dict(robot=robot, path=os.path.relpath(path, root))
        try:
            m = mujoco.MjModel.from_xml_path(path)
        except Exception as e:  # not a model on its own (e.g. an included part)
            print(f"{name}: MuJoCo cannot load it alone ({str(e).splitlines()[0][:80]})")
            continue
        rec.update(nq=m.nq, nv=m.nv, nu=m.nu, nbody=m.nbody)
        m.opt.tolerance = 1e-15
        m.opt.iterations = max(m.opt.iterations, 1000)
        try:
            rec["start"], rec["first"], rec["checkpoints"] = reference(m)
            rec["us_per_step"] = timing(path)
        except Exception as e:
            rec["error"] = str(e)
        with open(os.path.join(out, name + ".json"), "w") as f:
            json.dump(rec, f)
        print(f"{name}: nv={m.nv} {rec.get('us_per_step', 0):.1f} us/step")


if __name__ == "__main__":
    main()
