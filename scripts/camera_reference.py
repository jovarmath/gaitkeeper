"""MuJoCo's camera poses (cam_xpos, cam_xmat) and depth images for tests/fixtures/cameras.xml,
at a few random states, for tests/mujoco_match.rs: `ray_depth` from MuJoCo's own mj_ray
through each pixel centre (exact geometry, depth along the optical axis, -1 for nothing),
and `depth` from MuJoCo's OpenGL renderer if there is an off-screen OpenGL (MUJOCO_GL=egl
or osmesa).

    uv run --with mujoco --with numpy python scripts/camera_reference.py \\
        tests/fixtures/cameras.xml tests/fixtures/cameras.json
"""
import json
import sys

import mujoco
import numpy as np

W, H = 32, 24

m = mujoco.MjModel.from_xml_path(sys.argv[1])
d = mujoco.MjData(m)
rng = np.random.default_rng(3)
try:
    renderer = mujoco.Renderer(m, H, W)
    renderer.enable_depth_rendering()
except Exception as e:  # no off-screen OpenGL
    print("no depth rendering:", e)
    renderer = None
states = []
for k in range(3):
    mujoco.mj_resetData(m, d)
    d.qpos[: m.nq] += rng.normal(size=m.nq) * 0.4
    mujoco.mj_normalizeQuat(m, d.qpos)
    mujoco.mj_forward(m, d)
    s = dict(qpos=d.qpos.tolist(), cam_xpos=d.cam_xpos.tolist(), cam_xmat=d.cam_xmat.tolist())
    s["ray_depth"] = []
    geomid = np.zeros(1, np.int32)
    for c in range(m.ncam):
        R = d.cam_xmat[c].reshape(3, 3)
        ty = np.tan(np.radians(m.cam_fovy[c]) / 2)
        tx = ty * W / H
        img = []
        for y in range(H):
            row = []
            for x in range(W):
                u = (2 * (x + 0.5) / W - 1) * tx
                v = (1 - 2 * (y + 0.5) / H) * ty
                vec = R @ np.array([u, v, -1.0])
                # The camera's own body is not seen (as our cameras and rangefinders).
                exclude = int(m.cam_bodyid[c]) or -1  # a world camera excludes nothing
                row.append(mujoco.mj_ray(m, d, d.cam_xpos[c], vec, None, 1, exclude, geomid))
            img.append(row)
        s["ray_depth"].append(img)
    if renderer is not None:
        s["depth"] = []
        for c in range(m.ncam):
            renderer.update_scene(d, camera=c)
            s["depth"].append(renderer.render().astype(float).tolist())
    states.append(s)
json.dump(dict(mujoco_version=mujoco.__version__, width=W, height=H, states=states), open(sys.argv[2], "w"))
print(sys.argv[2], "cameras", m.ncam, "depth" if renderer else "poses only")
