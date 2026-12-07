# Lidar, SLAM and navigation

Gazebo is where most mobile-robot software is tested: a robot with a lidar drives through
a world, and SLAM and navigation stacks run on what its sensors report, while the
simulator knows the truth. `gaitkeeper::nav` has the parts of Gazebo that work is built
on, in Gazebo's and ROS's conventions:

| Gazebo / ROS | gaitkeeper |
|---|---|
| `gpu_lidar` / `ray` sensor | `nav::lidar` (2D and 3D, intensity, rolling scans) |
| `<noise type="gaussian">` | `nav::noise::Noise` (same fields) |
| `imu` sensor | `nav::drive::ImuSensor` |
| `camera`, `depthcamera`, `rgbd_camera`, `segmentation_camera` | `nav::camera` (all four from the same rays, plus normals) |
| `navsat` sensor, `<spherical_coordinates>` | `nav::gnss` (plus satellites that buildings hide) |
| `DiffDrive` system, `cmd_vel` | `nav::drive::DiffDrive` |
| odometry from wheel joints | `nav::drive::WheelOdometry` |
| a legged robot's `cmd_vel` controller (CHAMP, Spot's and Unitree's walking modes) | `nav::legged::TrotGait` |
| legged odometry (leg kinematics and gyro) | `nav::legged::LegOdometry` |
| office and house worlds | `nav::office` (random, with doors, loops and furniture) |
| pose publisher (ground truth) | `nav::ground_truth` |
| `map_server` maps, `nav_msgs/OccupancyGrid` | `nav::map::OccupancyGrid` |
| actors (people walking trajectories) | `nav::actors::Person` (legs that step) |
| navigation benchmarks (BARN, Arena-Rosnav, SocNavBench) | `nav::scenario::NavMonitor` |
| `evo` (ATE, RPE), TUM and KITTI files | `nav::trajectory` |
| occupancy mapping (GMapping's and Cartographer's grids) | `nav::mapping` |
| PCD, KITTI `.bin` clouds | `nav::export` |

`cargo run --release --example nav_maze` puts it all together. A robot drives an A*
path through a random maze, recording lidar scans, IMU readings, GNSS fixes, camera
frames (`--camera`) and trajectories. It then scores the drive and the odometry, with
people walking the maze if asked (`--people 3`). It runs about 35 times faster than real
time with a 2D lidar, and 12 times with a 16-beam 3D one (6.6 ms per 28,800-ray scan on
12 cores).

`cargo run --release --example quad_office` does the same with a four-legged robot (see
"A four-legged robot" below).

## A world from a map

A world can come from a map. Occupied cells become walls, merged into as few boxes as
possible:

```rust
use gaitkeeper::prelude::*;
use gaitkeeper::nav::map::OccupancyGrid;

let map = OccupancyGrid::from_ascii(
    "##########\n\
     #........#\n\
     #..##....#\n\
     #..##..#.#\n\
     #.......##\n\
     ##########",
    0.25,        // m per cell
    [0.0, 0.0],  // where the lower-left corner is
);
let mut model = Model::new(0.002);
model.ground = Some(Default::default());
map.build_walls(&mut model, 0.5); // 0.5 m tall
# let _ = model;
```

Maps also come from images: `OccupancyGrid::load_ros("map.yaml")` reads Nav2's
`map_server` files, PGM or PNG. `OccupancyGrid::maze(cols, rows, corridor, wall,
resolution, seed)` generates a random maze, a fresh test course for every seed. Any world,
MJCF ones included, can be sliced into its ground-truth map:

```rust,ignore
let truth = OccupancyGrid::from_world(&model, &data, origin, size, resolution, z, &[robot.base]);
truth.save_ros("truth"); // truth.pgm + truth.yaml, for Nav2 or to compare with
```

`plan` gives A*'s cell-by-cell path. `shortcut` straightens it by joining each point to the
furthest one it can see (`line_of_sight`), which is shorter and easier to drive.

## A robot, driven as ROS drives it

`add_diff_drive` builds a TurtleBot-sized robot: two driven wheels, frictionless casters,
and sites for a lidar and an IMU. `DiffDrive` takes the velocity command (ROS's `cmd_vel`)
and limits it to the robot's speeds and accelerations, as Gazebo's `DiffDrive` does:

```rust
use gaitkeeper::prelude::*;
use gaitkeeper::nav::drive::{DiffDrive, DiffDriveDesc, WheelOdometry, add_diff_drive};
use gaitkeeper::nav::ground_truth;

let mut model = Model::new(0.002);
model.ground = Some(Default::default());
let desc = DiffDriveDesc::default();
let robot = add_diff_drive(&mut model, "bot", [0.0, 0.0], 0.0, &desc);
let mut data = Data::new(&model);

let mut drive = DiffDrive::new(&robot, &desc);
// Odometry that believes the wheels are 1% bigger than they are: it will drift.
let mut odom = WheelOdometry::new(&robot, desc.wheel_radius * 1.01, desc.wheel_separation);
drive.set_command(0.3, 0.5); // 0.3 m/s forward, turning left at 0.5 rad/s
for _ in 0..1000 {
    drive.apply(&model, &mut data);
    step(&model, &mut data);
    odom.update(&model, &data);
}
let truth = ground_truth(&model, &mut data, robot.base);
println!("odometry {:?}, truth ({:.3}, {:.3})", odom.pose, truth.pos[0], truth.pos[1]);
```

Odometry drifts as a real robot's does. Its errors come from slip (soft contacts creep),
from the encoder resolution (`ticks_per_turn`), and from a wheel radius or separation that
is not quite right. The robot driving straight matches the same robot in MuJoCo to half a
millimetre over a metre.

## Sensors

Each sensor is a value with its own noise and rate. Call `update` after every step, and
it returns a reading when one is due. Readings are of the robot at `data.time`, which is
also when `ground_truth` reads it, so truth and measurement line up exactly.

```rust
use gaitkeeper::prelude::*;
use gaitkeeper::nav::drive::{DiffDriveDesc, Imu, ImuSensor, add_diff_drive};
use gaitkeeper::nav::lidar::{Lidar, LidarSensor};

let mut model = Model::new(0.002);
model.ground = Some(Default::default());
let robot = add_diff_drive(&mut model, "bot", [0.0, 0.0], 0.0, &DiffDriveDesc::default());
let mut data = Data::new(&model);

let mut lidar = LidarSensor::new(Lidar::planar(robot.lidar_site, 360, 8.0), 1);
let mut imu = ImuSensor::new(Imu::mems(robot.imu_site), 1);
for _ in 0..200 {
    step(&model, &mut data);
    if let Some(scan) = lidar.update(&model, &mut data) {
        let (angle_min, angle_increment, ranges) = scan.laser_scan(0); // a LaserScan
        # let _ = (angle_min, angle_increment, ranges);
    }
    if let Some(reading) = imu.update(&model, &mut data) {
        // At rest: about +9.8 m/s² up (accelerometers feel the floor pushing).
        # let _ = reading;
    }
}
```

**Lidar.** `Lidar` sets the beams over azimuth and elevation, the range limits, the noise
and the rate. `Lidar::planar` is a 360° 2D scanner like an RPLidar, and `Lidar::vlp16`
is a 16-beam 3D lidar like a Velodyne VLP-16. Ranges follow ROS (REP 117): `+∞` means no
return within range, `−∞` means closer than the minimum. A scan comes in four forms:

- `ranges`: the raw numbers;
- `points()`: points in the sensor frame, each with its intensity, ring, time and the
  body it hit, which works as a segmentation label;
- `points_world()`: the true, deskewed world cloud;
- `laser_scan(row)`: a ROS `LaserScan`.

**Intensity and dropouts.** Each return carries an intensity: the surface's
reflectivity times the cosine of the angle it is hit at (a Lambertian surface, as
calibrated lidars report it). A geom's reflectivity is its colour's brightness unless
`Lidar::reflectivity` sets it, and the ground uses `ground_reflectivity`. With `rated`
set to the datasheet's figure (`Lidar::os1_64` is rated 120 m at 80%), a return weaker
than the rated one is lost. Dark, far and grazing surfaces then vanish from scans, as
they do on a real lidar. Sensors whose rows are unevenly spaced take an elevation table:
`Lidar::vlp16(site).with_elevations(table)`.

**Rolling scans.** Gazebo measures a whole scan at one instant. A real spinning lidar
takes a whole revolution, so a robot that moves during the scan bends the walls in it,
and a SLAM system has to undo that (deskewing). With `rolling: true` (the VLP-16 default),
each column is measured at its own time as the simulation steps. Every point then carries
its time, and the scan records the sensor's true pose at each column, so deskewing can be
tested against the exact answer.

**Noise** is Gazebo's: `Noise { mean, stddev, bias_mean, bias_stddev,
dynamic_bias_stddev, dynamic_bias_correlation_time, precision }`, the same fields as SDF's
`<noise>`. The bias is drawn once per sensor with a random sign. The dynamic bias wanders
as a Gauss–Markov process, and `precision` quantizes readings. A seed makes it repeatable.

## Cameras

`nav::camera` gives a camera sensor's RGB, depth, segmentation and surface normals,
traced from the same rays so they line up pixel for pixel. It uses OpenCV's lens models:
a pinhole with Brown–Conrady distortion (Gazebo's `<distortion>`, ROS's `plumb_bob`) or
a Kannala–Brandt fisheye, which can see beyond 180°. It adds Gazebo's per-pixel noise and
runs at its frame rate. The light comes from a sun with shadows, an ambient sky and a
checkered ground. Everything is headless, so it runs on a server. On 12 CPU cores
640 × 480 takes 33 ms; on the GPU see below.

```rust,ignore
let mut cam = CameraSensor::new(Camera::rgbd(robot.lidar_site), 1); // RealSense-like
if let Some(img) = cam.update(&model, &mut data) {
    img.write_png("rgb/000.png")?;
    img.write_depth_png("depth/000.png", 1000.0)?;   // 16-bit mm, as ROS and TUM RGB-D
    img.write_segmentation_png("seg/000.png")?;      // a colour per geom
    let cloud = img.points(&cam.camera.lens);        // depth back to 3D
}
```

`Camera::k()` is ROS's `CameraInfo.k`. `Camera::from_model` uses a model's own camera
(MuJoCo's, looking along −z); otherwise a camera follows Gazebo and looks along its
site's x. Depth follows ROS: metres along the optical axis, with `+∞` beyond range and
`−∞` too near.

## On the GPU

With feature `gpu`, lidars and cameras can cast their rays on the GPU (wgpu: Vulkan,
Metal or DX12). Give every sensor the same caster:

```rust,ignore
let gpu = gaitkeeper::nav::rays::Caster::gpu()?;
lidar.caster = gpu.clone();
camera.caster = gpu;
```

The GPU sees exactly the scene the CPU does: every shape kind, meshes, and heightfields
walked cell by cell. It works in single precision. Over 20,000 random rays through every
kind of shape it agrees with the CPU to 3 × 10⁻⁶ of the distance, and only 0.06 % of rays
(grazing edges) differ. It pays off when there are many shapes or many pixels.

Times measured on an RTX 2060 against 12 CPU cores:

| | maze (23 shapes): CPU / GPU | with 1,000 shapes: CPU / GPU |
|---|---|---|
| VLP-16 scan (28,800 rays) | 3.0 / 2.7 ms | 24 / 6.0 ms |
| OS1-64 scan (65,536 rays) | 6.9 / 8.3 ms | 55 / 21 ms |
| camera 640 × 480 | 33 / 53 ms | 341 / 56 ms |
| camera 1280 × 960 | 149 / 209 ms | 1440 / 216 ms |

The GPU's time hardly grows with the number of shapes, because it is spent moving rays
and hits to and from the card. The CPU's grows in proportion. For small scenes, stay on
the CPU.

## GNSS

`nav::gnss` is Gazebo's NavSat sensor. A `Geodetic` origin (latitude, longitude,
elevation and heading, as SDF's `<spherical_coordinates>`) places the world on the WGS-84
ellipsoid. The receiver then reports latitude, longitude, altitude and an east-north-up
velocity, with noise in metres:

```rust
use gaitkeeper::prelude::*;
use gaitkeeper::nav::drive::{DiffDriveDesc, add_diff_drive};
use gaitkeeper::nav::gnss::{Fix, Geodetic, NavSat, NavSatSensor};

let mut model = Model::new(0.002);
model.ground = Some(Default::default());
let robot = add_diff_drive(&mut model, "bot", [0.0, 0.0], 0.0, &DiffDriveDesc::default());
let mut data = Data::new(&model);
let origin = Geodetic::new(47.3769, 8.5417, 408.0, 0.0); // x east, y north
let mut gps = NavSatSensor::new(NavSat::consumer(robot.imu_site, origin, 1), 1);
step(&model, &mut data);
let fix = gps.update(&model, &mut data).unwrap();
assert_eq!(fix.fix, Fix::Fix);
let where_it_thinks = origin.to_local(fix.latitude, fix.longitude, fix.altitude);
# let _ = where_it_thinks;
```

Gazebo's receiver always has a perfect sky; this one does not. It tracks a constellation
of satellites (`nav::gnss::sky`), and any satellite whose line of sight the world blocks is
lost. Its errors scale with the dilution of precision (DOP) of the satellites still in
view, and with fewer than four there is no fix. Under a roof the fix is gone. Beside a
30 m wall, half the sky is hidden and the horizontal error grows threefold, as in a city
street. `NavSat::consumer` errors wander slowly (most GNSS error is slow) and
`NavSat::rtk` is accurate to centimetres. Multipath (signals bouncing off buildings) is
not modelled.

## People

`nav::actors::Person` is Gazebo's actor: a person walking waypoints at walking speed,
round a loop or back and forth. Each has a torso, a head, and two legs that swing as
they walk. A lidar at shin height sees two legs stepping, as leg detectors expect, and
cameras and depth sensors see the whole person. Their motion depends on time alone, so
every run is the same. People are mocap bodies: they shove the robot if it is in their
way and do not avoid it, just as Gazebo's actors do.

`nav::actors::Yielding` makes them stop for a robot in their way. Each person keeps a
clock of their own that stands still while something is less than a metre ahead on their
line, so they keep to their routes and are only late. Runs are still repeatable. A legged
robot needs this: shoved by a person who cannot be pushed back, it falls.

```rust,ignore
let walker = Person::add(&mut model, "walker", PersonDesc::new(vec![[0.0, 0.0], [4.0, 0.0]]));
// every step:
walker.apply(&mut data);
step(&model, &mut data);
```

## Scoring a drive

`nav::scenario::NavMonitor` watches a robot drive to a goal and reports the measures that
navigation benchmarks report:

- success, time and path length;
- SPL (success weighted by path length);
- collisions with anything but the floor, and the time spent in contact;
- clearance, the nearest obstacle measured by a ring of level rays;
- the closest approach to a person, and the time spent in their personal space;
- angular roughness, a measure of smoothness.

```rust,ignore
let mut watch = NavMonitor::new(&model, robot.base, goal, 0.05, 0.12).with_people(&people);
while !watch.update(&model, &mut data) && data.time < 120.0 { /* drive, step */ }
let r = watch.result();
println!("SPL {:.2}, {} collisions, clearance {:.2} m", r.spl, r.collisions, r.min_clearance);
```

## Scoring SLAM

SLAM output is scored against the truth the way the community scores it. These match
what the `evo` tool computes:

```rust
use gaitkeeper::nav::trajectory::{Align, Trajectory, ate, rpe};
# fn run(est: &Trajectory, truth: &Trajectory) {
let a = ate(est, truth, Align::Rigid, 0.01);    // aligned first: SLAM's map frame is its own
let (trans, rot) = rpe(est, truth, 1.0, 0.01);  // drift per second
println!("ATE {:.3} m, RPE {:.3} m/s, {:.2}°/s", a.rmse, trans.rmse, rot.rmse.to_degrees());
# }
```

**Maps.** `nav::mapping::OccupancyMapper` is the mapping half of a 2D SLAM system: rays
from scans, accumulated as log odds. It keeps them in height slices (10 cm by default),
as Nav2's voxel layer and OctoMap's projection do, and a cell of the 2D map is occupied
where any slice is. A 3D lidar's beam that passes over a low cabinet to the wall behind
clears the slices above the cabinet, not the cabinet. `with_band(low, high, slice)` sets
which heights count as obstacles: the floor below is only cleared, and what is above
counts as neither. `insert_scan` places each scan at the sensor's true
pose, giving the map a perfect SLAM would build. `insert_scan_at` places it at an
estimated pose, giving the map that estimate would build. In the maze, scans at the true
poses map the walls with precision 1.00. The same scans at wheel odometry's poses, which
drift by 0.13 m, give 0.75, with doubled and smeared walls. That gap is what a SLAM
system's scan matching and loop closure have to close.

`Align::Similarity` also fits a scale, for monocular SLAM. Trajectories read and write
the TUM format (`time x y z qx qy qz qw`) and write KITTI's, so `evo` and the benchmarks'
own tools can score them too. Maps are scored with `nav::map::score(&map, &truth,
tolerance)`, which gives precision, recall and IoU of the occupied cells, and coverage
(how much of the free space was explored).

## A four-legged robot

`nav::legged` walks a Unitree-style quadruped (joints named `FL_hip_joint`,
`FL_thigh_joint`, `FL_calf_joint` and so on, as on Go1, Go2 and A1) where a velocity
command says. Like ROS's `cmd_vel` on Spot or a Go2, the command is a speed forward, a
speed sideways and a turn rate, and the robot can turn on the spot.

- `Quadruped::go2(xy, yaw, world)` builds the Go2 from MuJoCo Menagerie's model (12 kg,
  collision shapes, MuJoCo's contacts) and calls `world` to add the rest. It adds sites
  for a lidar on its back and a camera at its nose. `Quadruped::find` does the same for
  any robot named that way.
- `TrotGait` is an omnidirectional trot. Diagonal legs step together, and each stance foot
  moves under its hip exactly against the commanded body motion there. It uses inverse
  kinematics from the robot's own leg geometry, and PD control plus a weight feedforward
  on the motors. An integral on the measured twist makes up for feet that slip. It
  holds the command to within about 5%: 0.4 m/s ahead goes 1.86 m in 5 s against 1.92
  asked. Its limits are 0.6 m/s ahead, 0.3 m/s sideways and 1.2 rad/s turning.
- `LegOdometry` estimates velocity from the stance feet moving under the base (joint
  encoders and kinematics), heading from the integrated gyro, and height from the feet. It
  drifts as on a real robot, with foot slip, the gait's bounce, gyro noise and bias, and
  `leg_scale`, a calibration error in leg length.

```rust,ignore
let (model, robot) = Quadruped::go2([1.0, 1.0], 0.0, |m| { Office::build(m, &OfficeDesc::default()); })?;
let mut gait = TrotGait::new(&robot);
let mut odom = LegOdometry::new(&model, &data, &robot);
// every step:
gait.set_command(0.4, 0.0, 0.3);          // cmd_vel: 0.4 m/s ahead, turning left
gait.apply(&model, &mut data);
step(&model, &mut data);
odom.update(&model, &data, gyro, data.xquat[robot.base], gait.stance());
```

`nav::office` builds worlds for it: rooms on a grid, joined by doors along a random
spanning tree plus extra doors that make loops, which SLAM's loop closure needs. They are
furnished with what makes indoor navigation hard: cabinets, pillars, bins, tables the
robot walks under (a lidar on its back sees only their legs), and low clutter on the
floor that only a 3D lidar's lower beams see. `Office::truth_map` slices the world at the
robot's foot, body and sensor heights.

`cargo run --release --example quad_office` sends the Go2 round every room of a 3 × 3
office and back home. It carries a VLP-16 (or a planar lidar with `--2d`), an IMU, a
camera (`--camera`) and leg odometry; with `--people N`, people walk and yield. A simple
follower steers on the true pose, replanning round nearby people; your localization and
planner go in its place. On seed 1 it walks 50 m in 128 s, 3 times faster than real
time:

| | |
|---|---|
| goals | 9 of 9, SPL 1.00, no collisions |
| leg odometry | ATE 0.23 m (0.8% of the walk), RPE 0.024 m and 0.09° per second |
| map at true poses | precision 1.00, recall 0.78 |
| map at odometry poses | precision 0.66, recall 0.63 |

With 8 people it reaches 8 of the 9 goals (one leg times out in the crowd), with SPL 0.68,
5 brushes with people and 57 s inside someone's personal space. Those are the numbers a
better planner should improve. Besides `nav_maze`'s files, it writes `joints.csv` (joint
angles and which feet are down, for your own leg odometry).

**Watching it.** `quad_office_viz` runs the same tour in a window:

```text
cargo run --release --example quad_office_viz --features studio -- --people 3
```

- **Middle:** the robot in 3D, with the last lidar scan's points coloured by height, the
  planned path and goal, the true track (blue), the leg odometry's track (orange), and a
  see-through box where the odometry believes the robot is.
- **Right:** the occupancy map as it is built, and the nose camera (RGB, depth or
  segmentation). The map can be the truth, the map from scans at the true poses (what a
  perfect SLAM builds) or the map at the odometry's poses (no SLAM: watch it smear). The
  truth's walls show faintly beneath.
- **Left:** pause and speed; "steer on leg odometry", which drives on the drifting
  estimate as a robot with no SLAM would; a new office (seed, rooms, people, a 2D
  lidar); layers; and live scores for the odometry, the maps and the drive.

Click the map to send the robot anywhere. `--still NAME --at SECONDS` opens no window: it
runs to that time and saves the 3D view, the maps and the camera's picture as PNGs.

## Recording for other tools

`nav::export` writes clouds as binary PCD (`x y z intensity ring time`, as a Velodyne
driver does), KITTI's velodyne `.bin` (with intensity as reflectance) and PLY. Maps are written as `map_server` PGM + YAML, and
trajectories as TUM. The example writes a whole dataset:

```text
cargo run --release --example nav_maze -- out/ --3d --seed 7
out/map.yaml, out/map.pgm      ground-truth map
out/truth.tum, out/odom.tum    trajectories
out/scans/000000.pcd ...       every scan
out/imu.csv                    every IMU reading
out/gnss.csv                   every GNSS fix
out/mapped_truth.*, mapped_odom.*   maps from the scans at true and odometry poses
out/rgb, depth, seg/           camera frames (--camera)
```

## What Gazebo has that this does not (yet)

- **ROS 2 topics.** Gazebo's `ros_gz_bridge` publishes live; here data is returned
  from calls and written to files. A bridge (`rclrs`, or writing MCAP bags that
  `ros2 bag play` replays) is the natural next step.
- **Multi-echo returns** and retro-reflectors: one Lambertian return per beam.
- **Acceleration structures.** Every ray tests every shape (bounding spheres skip most),
  so the CPU slows in proportion to the number of shapes. Large worlds want the GPU, or
  a BVH, which is not built yet.
- **Camera effects**: reflections, transparency, textures, motion blur and lens flare.
  Surfaces are matte and coloured by their geom.
- **Skinned, animated people.** Here they are capsules with swinging legs, and they
  walk through other people and do not avoid the robot.
- **SDF worlds.** Worlds come from MJCF, URDF, code or maps.
- **The robot's other links.** Beams pass through the body the lidar is mounted on
  (`Lidar::exclude` chooses which) but can hit the robot's other links, as on a real
  robot. Choose a minimum range or mounting height that clears them.
- **Heightfields** are left out of `from_world` maps: they are floors, not walls.
