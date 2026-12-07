"""Time MuJoCo on the benchmark scenes, single thread, its default options.

    uv run --no-project --with mujoco python -I scripts/mujoco_bench.py SCENE.xml... [--steps N]

Each scene runs from its initial state; the time is the best of 5 runs. Prints per scene:
µs per step, mean contacts and constraint rows, mean solver iterations (summed over
MuJoCo's islands). `cargo run --release --example vs_mujoco -- SCENE.xml...` prints the
same. `--no-island` solves all contacts together, as gaitkeeper does: the comparison of
iteration counts is like for like only then.
"""
import sys, time
import mujoco
import numpy as np

args = sys.argv[1:]
steps = 2000
if "--steps" in args:
    i = args.index("--steps")
    steps = int(args[i + 1])
    del args[i:i + 2]
no_island = "--no-island" in args
args = [a for a in args if a != "--no-island"]
for path in args:
    m = mujoco.MjModel.from_xml_path(path)
    if no_island:
        m.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_ISLAND
    d = mujoco.MjData(m)
    ncon = nefc = nit = 0
    total = float("inf")
    for _ in range(5):  # best of 5 runs of the same trajectory
        mujoco.mj_resetData(m, d)
        t = time.perf_counter()
        for _ in range(steps):
            mujoco.mj_step(m, d)
        total = min(total, time.perf_counter() - t)
    # Statistics in a second, untimed run.
    mujoco.mj_resetData(m, d)
    for _ in range(steps):
        mujoco.mj_step(m, d)
        ncon += d.ncon
        nefc += d.nefc
        nit += d.solver_niter[:max(d.nisland, 1)].sum()
    # Python call overhead, measured on an empty model.
    e = mujoco.MjModel.from_xml_string("<mujoco/>"); ed = mujoco.MjData(e)
    over = float("inf")
    for _ in range(5):
        t = time.perf_counter()
        for _ in range(steps):
            mujoco.mj_step(e, ed)
        over = min(over, time.perf_counter() - t)
    us = (total - over) / steps * 1e6
    name = path.rsplit("/", 1)[-1]
    print(f"{name:<18} nv={m.nv:<4} {us:8.1f} µs/step  contacts {ncon/steps:6.1f}  rows {nefc/steps:7.1f}"
          f"  iterations {nit/steps:5.2f}  final qpos[2] {d.qpos[2]:.3f}")
