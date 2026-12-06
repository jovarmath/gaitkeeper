"""Write the MJCF scenes `examples/vs_mujoco.rs` and `scripts/mujoco_bench.py` time.

    python3 scripts/bench_scenes.py benches/scenes
"""
import math, random, sys
from pathlib import Path

out = Path(sys.argv[1])
random.seed(7)

def humanoid(name, x, y, z, yaw):
    """A 27-DOF capsule humanoid (free joint + 21 hinges), in the usual MuJoCo style."""
    p = name
    return f"""
    <body name="{p}torso" pos="{x} {y} {z}" euler="0 0 {yaw}" childclass="body">
      <freejoint/>
      <geom name="{p}torso" type="capsule" fromto="0 -.07 0 0 .07 0" size=".07"/>
      <geom name="{p}head" type="sphere" pos="0 0 .19" size=".09"/>
      <geom name="{p}uwaist" type="capsule" fromto="-.01 -.06 -.12 -.01 .06 -.12" size=".06"/>
      <body name="{p}lwaist" pos="-.01 0 -.26">
        <geom type="capsule" fromto="0 -.06 0 0 .06 0" size=".06"/>
        <joint name="{p}abd_z" axis="0 0 1" range="-45 45" class="big"/>
        <joint name="{p}abd_y" axis="0 1 0" range="-75 30" class="big"/>
        <body name="{p}pelvis" pos="0 0 -.165">
          <joint name="{p}abd_x" axis="1 0 0" range="-35 35" class="big"/>
          <geom type="capsule" fromto="-.02 -.07 0 -.02 .07 0" size=".09"/>
          {leg(p, "r", -1)}
          {leg(p, "l", 1)}
        </body>
      </body>
      {arm(p, "r", -1)}
      {arm(p, "l", 1)}
    </body>"""

def leg(p, s, k):
    return f"""<body name="{p}{s}thigh" pos="0 {.1*k} -.04">
            <joint name="{p}{s}hip_x" axis="1 0 0" range="-25 5"/>
            <joint name="{p}{s}hip_z" axis="0 0 1" range="-60 35"/>
            <joint name="{p}{s}hip_y" axis="0 1 0" range="-110 20" class="big"/>
            <geom type="capsule" fromto="0 0 0 0 {.01*k} -.34" size=".06"/>
            <body name="{p}{s}shin" pos="0 {.01*k} -.403">
              <joint name="{p}{s}knee" axis="0 -1 0" range="-160 2"/>
              <geom type="capsule" fromto="0 0 0 0 0 -.3" size=".049"/>
              <body name="{p}{s}foot" pos="0 0 -.39">
                <joint name="{p}{s}ankle_y" axis="0 1 0" range="-50 50"/>
                <joint name="{p}{s}ankle_x" axis="1 0 .5" range="-50 50"/>
                <geom type="box" pos=".03 0 .02" size=".09 .04 .025"/>
              </body>
            </body>
          </body>"""

def arm(p, s, k):
    return f"""<body name="{p}{s}upper_arm" pos="0 {.17*k} .06">
        <joint name="{p}{s}shoulder1" axis="2 {k} 1" range="-85 60"/>
        <joint name="{p}{s}shoulder2" axis="0 {-k} 1" range="-85 60"/>
        <geom type="capsule" fromto="0 0 0 .16 {.16*k} -.16" size=".04"/>
        <body name="{p}{s}lower_arm" pos=".18 {.18*k} -.18">
          <joint name="{p}{s}elbow" axis="0 {-k} 1" range="-90 50"/>
          <geom type="capsule" fromto=".01 {.01*k} .01 .17 {.17*k} .17" size=".031"/>
          <geom type="sphere" pos=".18 {.18*k} .18" size=".04"/>
        </body>
      </body>"""

def scene(name, body, nmotor_prefixes=(), extra_opt=""):
    motors = ""
    for p in nmotor_prefixes:
        for j in ["abd_z", "abd_y", "abd_x"] + [f"{s}{j}" for s in "rl" for j in
                  ["hip_x", "hip_z", "hip_y", "knee", "ankle_y", "ankle_x", "shoulder1", "shoulder2", "elbow"]]:
            motors += f'    <motor joint="{p}{j}" gear="40" ctrlrange="-1 1"/>\n'
    act = f"  <actuator>\n{motors}  </actuator>\n" if motors else ""
    return f"""<!-- Benchmark scene "{name}" (scripts/bench_scenes.py). -->
<mujoco model="{name}">
  <option timestep="0.005"{extra_opt}/>
  <default>
    <default class="body">
      <geom contype="1" conaffinity="1" condim="3" friction=".7" density="1000"/>
      <joint type="hinge" damping=".2" stiffness="1" armature=".01" limited="true" solimplimit="0 .99 .01"/>
      <default class="big">
        <joint damping="5" stiffness="10"/>
      </default>
    </default>
  </default>
  <worldbody>
    <geom name="floor" type="plane" size="10 10 .1" condim="3"/>
{body}
  </worldbody>
{act}</mujoco>
"""

(out / "humanoid.xml").write_text(scene("humanoid", humanoid("", 0, 0, 1.3, 0), [""]))
crowd = "".join(humanoid(f"h{i}_", (i % 4) * 0.45 - 0.7, (i // 4) * 0.6 - 0.3, 1.3 + 0.25 * i,
                         random.uniform(0, 360)) for i in range(8))
(out / "humanoids8.xml").write_text(scene("humanoids8", crowd, [f"h{i}_" for i in range(8)]))

# A pile of 64 mixed shapes in a box.
shapes = []
for i in range(64):
    t = ["box", "sphere", "capsule", "cylinder", "ellipsoid", "box", "capsule", "sphere"][i % 8]
    size = {"box": ".05 .04 .03", "sphere": ".045", "capsule": ".03 .05", "cylinder": ".04 .03",
            "ellipsoid": ".05 .04 .03"}[t]
    x, y, z = random.uniform(-.25, .25), random.uniform(-.25, .25), 0.1 + 0.06 * i
    e = " ".join(f"{random.uniform(0, 180):.1f}" for _ in range(3))
    shapes.append(f"""    <body pos="{x:.3f} {y:.3f} {z:.3f}" euler="{e}" childclass="body">
      <freejoint/>
      <geom type="{t}" size="{size}"/>
    </body>""")
walls = "".join(f'    <geom type="box" pos="{x} {y} .2" size="{sx} {sy} .2"/>\n' for x, y, sx, sy in
                [(.33, 0, .02, .35), (-.33, 0, .02, .35), (0, .33, .35, .02), (0, -.33, .35, .02)])
(out / "pile.xml").write_text(scene("pile", walls + "\n".join(shapes)))
