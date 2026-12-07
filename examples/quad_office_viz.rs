//! Watch SLAM and navigation on a four-legged robot: the `quad_office` tour, live, in a
//! window. In the middle, the Go2 trotting through the office in 3D with its lidar's
//! points, its path, and its true and leg-odometry tracks. On the right, the map as it is
//! built from the scans (at the true poses, or at the odometry's to see what drift does
//! to it), and what the nose camera sees. On the left: controls, layers and live scores.
//!
//! - Click the map to send the robot there; drag to pan, scroll to zoom.
//! - In 3D: drag to orbit, right-drag (or shift-drag) to pan, scroll to zoom.
//! - Space pauses. "Steer on leg odometry" drives on the drifting estimate instead of the
//!   truth: what a robot with no SLAM does.
//!
//! ```text
//! cargo run --release --example quad_office_viz --features studio -- [--people N]
//!     [--seed N] [--rooms N] [--2d] [--still NAME [--at SECONDS]]
//! ```
//!
//! `--still NAME` opens no window: it runs the tour to `--at` seconds (default 30) as fast
//! as it can, then saves the 3D view (`NAME-3d.png`), the maps (`NAME-map.png` at the true
//! poses, `NAME-map-odom.png` at the odometry's, tracks drawn on both) and the camera's
//! picture (`NAME-camera.png`).

#[cfg(feature = "studio")]
#[path = "quad_office/tour.rs"]
mod tour;

#[cfg(not(feature = "studio"))]
fn main() {
    eprintln!(
        "quad_office_viz opens a window: \
         cargo run --release --example quad_office_viz --features studio"
    );
}

#[cfg(feature = "studio")]
fn main() -> Result<(), String> {
    app::run()
}

#[cfg(feature = "studio")]
mod app {
    use crate::tour::{Options, Tour};
    use eframe::egui;
    use egui::{Color32, Pos2, Rect, Sense, Stroke, Vec2, pos2, vec2};
    use gaitkeeper::math::{Quat, quat_from_axis_angle, quat_rotate};
    use gaitkeeper::nav::camera::{CameraImage, label_colour};
    use gaitkeeper::nav::drive::Pose2;
    use gaitkeeper::nav::map::{OCCUPIED, OccupancyGrid, UNKNOWN, score};
    use gaitkeeper::nav::mapping::OccupancyMapper;
    use gaitkeeper::physics::model::GeomShape;
    use gaitkeeper::ui::studio::look::{self, Meshes, Part, z_to};
    use gaitkeeper::ui::studio::render::{Draw, Instance, Renderer};
    use gaitkeeper::{Model, WORLD};
    use std::sync::{Arc, Mutex};
    use std::time::{Duration, Instant};

    // ------------------------------------------------------------------------------------
    // What the window asks of the simulation, and what the simulation shows it.

    struct Control {
        paused: bool,
        /// Simulated seconds per second on the clock (0: as fast as it goes).
        speed: f64,
        steer_on_odometry: bool,
        goal: Option<[f64; 2]>,
        restart: Option<Options>,
        quit: bool,
    }

    /// A map as an image: RGBA rows from the top (north) down.
    #[derive(Clone, Default)]
    struct MapImage {
        version: u64,
        size: [usize; 2],
        rgba: Vec<u8>,
        origin: [f64; 2],
        resolution: f64,
    }

    #[derive(Clone, Default)]
    struct CamImages {
        version: u64,
        size: [usize; 2],
        rgb: Vec<u8>,
        depth: Vec<u8>,
        seg: Vec<u8>,
    }

    #[derive(Clone, Default)]
    struct Scores {
        reached: usize,
        legs: usize,
        collisions: usize,
        spl: f64,
        walked: f64,
        min_clearance: f64,
        closest_person: f64,
        personal_space: f64,
    }

    #[derive(Clone, Default)]
    struct Frame {
        /// A new world to draw (after a restart), and its number.
        model: Option<Model>,
        world: u64,
        office_size: [f64; 2],
        time: f64,
        realtime: f64,
        xpos: Vec<[f64; 3]>,
        xquat: Vec<[f64; 4]>,
        base: usize,
        truth: Option<Pose2>,
        odom: Option<(Pose2, f64)>,
        odom_quat: Quat,
        truth_track: Vec<[f64; 2]>,
        odom_track: Vec<[f64; 2]>,
        path: Vec<[f64; 2]>,
        goal: Option<[f64; 2]>,
        spots: Vec<[f64; 2]>,
        people: Vec<([f64; 2], f64, bool)>,
        /// The last scan's points, placed by the true pose and by the odometry's.
        scan_true: Vec<[f32; 3]>,
        scan_odom: Vec<[f32; 3]>,
        /// Ground truth, map at true poses, map at odometry poses.
        maps: [Arc<MapImage>; 3],
        map_scores: [Option<(f64, f64)>; 2],
        camera: Arc<CamImages>,
        scores: Scores,
        cmd: [f64; 3],
        stance: [bool; 4],
        fell: bool,
        done: bool,
        error_now: f64,
        ate: f64,
        message: Option<String>,
    }

    struct Shared {
        control: Control,
        frame: Frame,
    }

    // ------------------------------------------------------------------------------------
    // The simulation, on its own thread.

    fn map_image(
        grid: Option<&OccupancyGrid>,
        mapper: Option<&OccupancyMapper>,
        version: u64,
    ) -> MapImage {
        let (w, h, origin, res) = match (grid, mapper) {
            (Some(g), _) => (g.width, g.height, g.origin, g.resolution),
            (None, Some(m)) => (m.width, m.height, m.origin, m.resolution),
            _ => unreachable!(),
        };
        let mut rgba = vec![0u8; 4 * w * h];
        for j in 0..h {
            for i in 0..w {
                let k = 4 * ((h - 1 - j) * w + i);
                let c = match (grid, mapper) {
                    (Some(g), _) => match g.get(i, j) {
                        OCCUPIED => [45, 45, 55, 255],
                        UNKNOWN => [0, 0, 0, 0],
                        _ => [236, 236, 230, 255],
                    },
                    (None, Some(m)) => {
                        let x = origin[0] + (i as f64 + 0.5) * res;
                        let y = origin[1] + (j as f64 + 0.5) * res;
                        let p = m.probability(x, y);
                        if (p - 0.5).abs() < 1e-6 {
                            [0, 0, 0, 0]
                        } else {
                            let v = (255.0 * (1.0 - p)) as u8;
                            [v, v, (v as f64 * 0.97 + 6.0) as u8, 255]
                        }
                    }
                    _ => unreachable!(),
                };
                rgba[k..k + 4].copy_from_slice(&c);
            }
        }
        MapImage {
            version,
            size: [w, h],
            rgba,
            origin,
            resolution: res,
        }
    }

    fn camera_images(img: &CameraImage, version: u64) -> CamImages {
        let n = img.width * img.height;
        let mut depth = vec![0u8; 3 * n];
        let mut seg = vec![0u8; 3 * n];
        for p in 0..n {
            let d = img.depth[p];
            let v = if d.is_finite() {
                (255.0 * (1.0 - (d / 8.0).clamp(0.0, 1.0))) as u8
            } else {
                0
            };
            // Near: warm; far: cool.
            depth[3 * p..3 * p + 3].copy_from_slice(&[v, (0.6 * v as f32) as u8, 255 - v]);
            let l = if img.depth[p].is_finite() && img.geom[p] == u32::MAX {
                [110, 110, 110] // the floor
            } else {
                label_colour(img.geom[p])
            };
            seg[3 * p..3 * p + 3].copy_from_slice(&l);
        }
        CamImages {
            version,
            size: [img.width, img.height],
            rgb: img.rgb.clone(),
            depth,
            seg,
        }
    }

    /// The tour and what is kept to show it: tracks, the last scan and picture, maps.
    struct Sim {
        tour: Tour,
        world: u64,
        version: u64,
        new_world: bool,
        truth_track: Vec<[f64; 2]>,
        odom_track: Vec<[f64; 2]>,
        last_track: f64,
        err2: f64,
        n_err: usize,
        last_scan: Option<gaitkeeper::nav::lidar::Scan>,
        camera: Arc<CamImages>,
        maps: [Arc<MapImage>; 3],
        map_scores: [Option<(f64, f64)>; 2],
        message: Option<String>,
        realtime: f64,
    }

    impl Sim {
        fn new(opts: &Options) -> Self {
            let mut tour = Tour::new(opts);
            tour.stand_up();
            Self {
                tour,
                world: 1,
                version: 1,
                new_world: true,
                truth_track: Vec::new(),
                odom_track: Vec::new(),
                last_track: f64::NEG_INFINITY,
                err2: 0.0,
                n_err: 0,
                last_scan: None,
                camera: Arc::default(),
                maps: Default::default(),
                map_scores: [None, None],
                message: None,
                realtime: 0.0,
            }
        }

        fn restart(&mut self, opts: &Options) {
            let world = self.world + 1;
            *self = Self::new(opts);
            self.world = world;
        }

        fn go_to(&mut self, g: [f64; 2]) {
            self.message = Some(if self.tour.go_to(g) {
                format!("walking to ({:.1}, {:.1})", g[0], g[1])
            } else {
                format!("({:.1}, {:.1}) cannot be reached", g[0], g[1])
            });
        }

        /// One physics step, keeping the tracks and what the sensors gave.
        fn step(&mut self) {
            let tour = &mut self.tour;
            let r = tour.step();
            if let Some(s) = r.scan {
                self.last_scan = Some(s);
            }
            if let Some(img) = r.image {
                self.camera = Arc::new(camera_images(&img, self.camera.version + 1));
            }
            if r.imu.is_some() && tour.data.time - self.last_track >= 0.1 {
                self.last_track = tour.data.time;
                let t = tour.true_pose();
                let o = tour.odom_pose();
                self.truth_track.push([t.x, t.y]);
                self.odom_track.push([o.x, o.y]);
                self.err2 += (t.x - o.x).powi(2) + (t.y - o.y).powi(2);
                self.n_err += 1;
            }
        }

        /// Redraw the maps as images.
        fn refresh_maps(&mut self) {
            self.version += 1;
            let (t, v) = (&self.tour, self.version);
            if self.maps[0].size[0] == 0 {
                self.maps[0] = Arc::new(map_image(Some(&t.truth_map), None, v));
            }
            self.maps[1] = Arc::new(map_image(None, Some(&t.map_true), v));
            self.maps[2] = Arc::new(map_image(None, Some(&t.map_odom), v));
        }

        /// Score both maps against the truth.
        fn score_maps(&mut self) {
            let t = &self.tour;
            for (k, m) in [&t.map_true, &t.map_odom].into_iter().enumerate() {
                let s = score(&m.to_grid(), &t.truth_map, 1);
                self.map_scores[k] = Some((s.precision, s.recall));
            }
        }

        /// What to show now.
        fn frame(&mut self) -> Frame {
            let tour = &mut self.tour;
            let truth = tour.true_pose();
            let odom = tour.odom_pose();
            let (scan_true, scan_odom) = match &self.last_scan {
                Some(s) => {
                    // At most 12 000 points, for drawing.
                    let world_pts = s.points_world();
                    let local = s.points();
                    let every = (local.len() / 12_000).max(1);
                    let (p, q) = tour.scan_pose_odom;
                    let a: Vec<[f32; 3]> = world_pts
                        .iter()
                        .step_by(every)
                        .map(|v| v.map(|x| x as f32))
                        .collect();
                    let b: Vec<[f32; 3]> = local
                        .iter()
                        .step_by(every)
                        .map(|pt| {
                            let w = quat_rotate(q, pt.xyz);
                            [
                                (p[0] + w[0]) as f32,
                                (p[1] + w[1]) as f32,
                                (p[2] + w[2]) as f32,
                            ]
                        })
                        .collect();
                    (a, b)
                }
                None => (Vec::new(), Vec::new()),
            };
            let results = &tour.results;
            let scores = Scores {
                reached: results.iter().filter(|r| r.reached).count(),
                legs: results.len(),
                collisions: results.iter().map(|r| r.collisions).sum(),
                spl: results.iter().map(|r| r.spl).sum::<f64>() / results.len().max(1) as f64,
                walked: results.iter().map(|r| r.path_length).sum(),
                min_clearance: results
                    .iter()
                    .map(|r| r.min_clearance)
                    .fold(f64::INFINITY, f64::min),
                closest_person: results
                    .iter()
                    .map(|r| r.min_person_distance)
                    .fold(f64::INFINITY, f64::min),
                personal_space: results.iter().map(|r| r.personal_space_time).sum(),
            };
            let frame = Frame {
                model: self.new_world.then(|| tour.model.clone()),
                world: self.world,
                office_size: tour.office.size,
                time: tour.data.time,
                realtime: self.realtime,
                xpos: tour.data.xpos.clone(),
                xquat: tour.data.xquat.clone(),
                base: tour.robot.base,
                truth: Some(truth),
                odom: Some((odom, tour.odom.pos[2])),
                odom_quat: quat_from_axis_angle([0.0, 0.0, 1.0], tour.odom.yaw),
                truth_track: self.truth_track.clone(),
                odom_track: self.odom_track.clone(),
                path: if tour.done() {
                    Vec::new()
                } else {
                    tour.path.clone()
                },
                goal: tour.goal(),
                spots: tour.spots.clone(),
                people: tour.people_now(),
                scan_true,
                scan_odom,
                maps: self.maps.clone(),
                map_scores: self.map_scores,
                camera: self.camera.clone(),
                scores,
                cmd: tour.gait.twist,
                stance: tour.gait.stance(),
                fell: tour.fell,
                done: tour.done(),
                error_now: (truth.x - odom.x).hypot(truth.y - odom.y),
                ate: (self.err2 / self.n_err.max(1) as f64).sqrt(),
                message: self.message.clone(),
            };
            self.new_world = false;
            frame
        }
    }

    /// The simulation's thread: run at the speed asked, show what happens.
    fn simulate(shared: Arc<Mutex<Shared>>, opts: Options) {
        let mut sim = Sim::new(&opts);
        let mut last_map = Instant::now() - Duration::from_secs(9);
        let (mut last_score, mut last_publish) = (Instant::now(), Instant::now());
        // Real time: simulated time `sim0` was at clock time `wall0`.
        let (mut sim0, mut wall0, mut speed) = (sim.tour.data.time, Instant::now(), 1.0);
        let mut rate = (sim.tour.data.time, Instant::now());
        loop {
            // Orders from the window.
            let (paused, steer) = {
                let mut s = shared.lock().unwrap();
                let c = &mut s.control;
                if c.quit {
                    return;
                }
                if let Some(opts) = c.restart.take() {
                    sim.restart(&opts);
                    (sim0, wall0) = (sim.tour.data.time, Instant::now());
                    last_map = Instant::now() - Duration::from_secs(9);
                }
                if let Some(g) = c.goal.take() {
                    sim.go_to(g);
                }
                if c.speed != speed {
                    speed = c.speed;
                    (sim0, wall0) = (sim.tour.data.time, Instant::now());
                }
                (c.paused, c.steer_on_odometry)
            };
            sim.tour.steer_on_odometry = steer;

            // Step for up to 25 ms, keeping to `speed` × real time.
            if paused {
                std::thread::sleep(Duration::from_millis(15));
                (sim0, wall0) = (sim.tour.data.time, Instant::now());
            } else {
                let slice = Instant::now();
                while slice.elapsed() < Duration::from_millis(25) {
                    if speed > 0.0 {
                        let due = sim0 + speed * wall0.elapsed().as_secs_f64();
                        if sim.tour.data.time >= due {
                            break;
                        }
                        if due - sim.tour.data.time > 0.5 {
                            // Too far behind to catch up: slow time down instead.
                            (sim0, wall0) = (sim.tour.data.time, Instant::now());
                        }
                    }
                    sim.step();
                }
                if speed > 0.0 {
                    std::thread::sleep(Duration::from_millis(2));
                }
            }

            // Maps twice a second, their scores every 2 s, the view 40 times a second.
            if last_map.elapsed() > Duration::from_millis(500) {
                last_map = Instant::now();
                sim.refresh_maps();
            }
            if last_score.elapsed() > Duration::from_secs(2) {
                last_score = Instant::now();
                sim.score_maps();
            }
            if last_publish.elapsed() < Duration::from_millis(25) && !sim.new_world {
                continue;
            }
            last_publish = Instant::now();
            if rate.1.elapsed() > Duration::from_millis(500) {
                sim.realtime = (sim.tour.data.time - rate.0) / rate.1.elapsed().as_secs_f64();
                rate = (sim.tour.data.time, Instant::now());
            }
            let frame = sim.frame();
            let mut s = shared.lock().unwrap();
            // Keep a new world the window has not taken yet.
            let keep = s.frame.model.take();
            s.frame = frame;
            if s.frame.model.is_none() {
                s.frame.model = keep;
            }
        }
    }

    // ------------------------------------------------------------------------------------
    // The window.

    #[derive(PartialEq, Clone, Copy)]
    enum MapLayer {
        Truth,
        AtTruePoses,
        AtOdometry,
    }

    #[derive(PartialEq, Clone, Copy)]
    enum CamView {
        Rgb,
        Depth,
        Segmentation,
    }

    struct Viz {
        shared: Arc<Mutex<Shared>>,
        sim: Option<std::thread::JoinHandle<()>>,
        opts: Options,
        // 3D.
        renderer: Renderer,
        scene: Scene,
        world: u64,
        texture: Option<egui::TextureId>,
        cam: look::Camera,
        follow: bool,
        // Map view: centre (world, m) and scale (pixels per metre).
        map_centre: [f64; 2],
        map_scale: f32,
        map_fit: bool,
        map_layer: MapLayer,
        map_textures: [Option<(u64, egui::TextureHandle)>; 3],
        cam_view: CamView,
        cam_texture: Option<(u64, CamView, egui::TextureHandle)>,
        // Layers.
        show_points: bool,
        show_tracks: bool,
        show_path: bool,
        show_ghost: bool,
        show_truth_outline: bool,
        speed: f64,
    }

    pub fn run() -> Result<(), String> {
        let args: Vec<String> = std::env::args().skip(1).collect();
        let mut opts = Options::from_args(&args);
        opts.camera = true;
        opts.camera_rate = 5.0;
        if let Some(i) = args.iter().position(|a| a == "--still") {
            let name = args.get(i + 1).cloned().unwrap_or("quad_office".into());
            let at = args
                .iter()
                .position(|a| a == "--at")
                .and_then(|k| args.get(k + 1)?.parse().ok())
                .unwrap_or(30.0);
            return still(&opts, &name, at);
        }
        let options = eframe::NativeOptions {
            viewport: egui::ViewportBuilder::default()
                .with_title("gaitkeeper — Go2 SLAM and navigation in an office")
                .with_inner_size([1600.0, 900.0]),
            renderer: eframe::Renderer::Wgpu,
            ..Default::default()
        };
        eframe::run_native(
            "quad_office_viz",
            options,
            Box::new(move |cc| {
                let rs = cc
                    .wgpu_render_state
                    .as_ref()
                    .ok_or("the window has no wgpu device")?;
                Ok(Box::new(Viz::new(opts, &rs.device)))
            }),
        )
        .map_err(|e| format!("cannot open the window: {e}"))
    }

    /// Which overlays to draw in 3D.
    struct Layers {
        points: bool,
        tracks: bool,
        path: bool,
        ghost: bool,
    }

    /// The world's shapes, uploaded to the renderer, and the overlays drawn on them.
    #[derive(Default)]
    struct Scene {
        meshes: Meshes,
        cube: Option<usize>,
        parts: Vec<Part>,
    }

    impl Scene {
        /// Take a new world. Its floor (an MJCF plane) is grown to cover the office.
        fn load(
            &mut self,
            model: &Model,
            office: [f64; 2],
            renderer: &mut Renderer,
            device: &eframe::wgpu::Device,
        ) {
            let mut model = model.clone();
            for g in 0..model.geoms.body.len() {
                if model.geoms.body[g] == WORLD
                    && let GeomShape::Plane { half } = &mut model.geoms.shape[g]
                {
                    let r = 0.5 * office[0].max(office[1]) + 3.0;
                    *half = [r, r];
                    model.geoms.pos[g] = [0.5 * office[0], 0.5 * office[1], 0.0];
                }
            }
            self.parts = look::parts(&model, &mut self.meshes, renderer, device);
            self.meshes.warnings.clear();
        }

        /// What to draw for frame `f`: the world, then the overlays.
        fn draws(
            &mut self,
            renderer: &mut Renderer,
            device: &eframe::wgpu::Device,
            f: &Frame,
            layers: &Layers,
        ) -> Vec<Draw> {
            let mut draws = look::draws(&self.parts, &f.xpos, &f.xquat, false, None);
            let sphere = self.meshes.sphere(renderer, device);
            let cylinder = self.meshes.cylinder(renderer, device);
            let one = [1.0, 0.0, 0.0, 0.0];
            let rod = |a: [f64; 3], b: [f64; 3], r: f32, color: [f32; 4]| {
                let d = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
                let len = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
                (len > 1e-6).then(|| Draw {
                    mesh: cylinder,
                    inst: Instance::new(
                        std::array::from_fn(|k| 0.5 * (a[k] + b[k])),
                        z_to(d.map(|x| x / len)),
                        [r, r, 0.5 * len as f32],
                        color,
                    ),
                })
            };
            let line = |pts: &[[f64; 2]], z: f64, r: f32, color: [f32; 4], out: &mut Vec<Draw>| {
                for w in pts.windows(2) {
                    if let Some(d) = rod([w[0][0], w[0][1], z], [w[1][0], w[1][1], z], r, color) {
                        out.push(d);
                    }
                }
            };
            if layers.tracks {
                line(
                    &f.truth_track,
                    0.015,
                    0.012,
                    [0.2, 0.45, 0.95, 1.0],
                    &mut draws,
                );
                line(
                    &f.odom_track,
                    0.02,
                    0.012,
                    [0.95, 0.55, 0.1, 1.0],
                    &mut draws,
                );
            }
            if layers.path && !f.path.is_empty() {
                line(&f.path, 0.025, 0.018, [0.2, 0.8, 0.35, 1.0], &mut draws);
                if let Some(g) = f.goal {
                    draws.push(Draw {
                        mesh: cylinder,
                        inst: Instance::new(
                            [g[0], g[1], 0.3],
                            one,
                            [0.06, 0.06, 0.3],
                            [0.2, 0.8, 0.35, 0.8],
                        ),
                    });
                }
            }
            if layers.points {
                for p in &f.scan_true {
                    let c = height_colour(p[2]);
                    draws.push(Draw {
                        mesh: sphere,
                        inst: Instance::new(p.map(|x| x as f64), one, [0.018; 3], c),
                    });
                }
            }
            if layers.ghost
                && let Some((o, z)) = f.odom
            {
                // A see-through box where the odometry believes the base is.
                let cube = *self.cube.get_or_insert_with(|| {
                    renderer.add_mesh(device, &gaitkeeper::ui::studio::shapes::cube())
                });
                draws.push(Draw {
                    mesh: cube,
                    inst: Instance::new(
                        [o.x, o.y, z],
                        f.odom_quat,
                        [0.19, 0.06, 0.06],
                        [0.95, 0.55, 0.1, 0.45],
                    ),
                });
            }

            draws
        }
    }

    /// Run to `at` seconds with no window and save what the window would show.
    fn still(opts: &Options, name: &str, at: f64) -> Result<(), String> {
        let mut sim = Sim::new(opts);
        while sim.tour.data.time < at && !sim.tour.done() {
            sim.step();
        }
        sim.refresh_maps();
        sim.score_maps();
        let f = sim.frame();

        // 3D, from behind the robot.
        use eframe::wgpu;
        let instance = wgpu::Instance::default();
        let adapter = pollster::block_on(instance.request_adapter(&Default::default()))
            .map_err(|e| format!("no GPU adapter: {e}"))?;
        let (device, queue) = pollster::block_on(adapter.request_device(&Default::default()))
            .map_err(|e| format!("no GPU device: {e}"))?;
        let mut renderer = Renderer::new(&device);
        let mut scene = Scene::default();
        scene.load(
            f.model.as_ref().unwrap(),
            f.office_size,
            &mut renderer,
            &device,
        );
        let layers = Layers {
            points: true,
            tracks: true,
            path: true,
            ghost: true,
        };
        let draws = scene.draws(&mut renderer, &device, &f, &layers);
        let t = f.truth.unwrap();
        let cam = look::Camera {
            target: [t.x as f32, t.y as f32, 0.3],
            dist: 4.5,
            azimuth: (t.yaw + std::f64::consts::PI) as f32,
            elevation: 0.55,
            ..Default::default()
        };
        renderer.render(&device, &queue, &cam.view(None, true), &draws, [1280, 800]);
        let (w, h, px) = renderer
            .read_pixels(&device, &queue)
            .ok_or("cannot read the picture back")?;
        let rgb: Vec<u8> = px.chunks(4).flat_map(|c| [c[0], c[1], c[2]]).collect();
        let save = |suffix: &str, width: usize, height: usize, rgb: Vec<u8>| {
            let path = format!("{name}-{suffix}.png");
            gaitkeeper::ui::camera::RgbImage { width, height, rgb }.save_png(&path)?;
            println!("saved {path}");
            Ok::<(), String>(())
        };
        save("3d", w as usize, h as usize, rgb)?;

        // The maps, over a faint truth, with the tracks and the scan drawn on.
        for (k, suffix, scan) in [(1, "map", &f.scan_true), (2, "map-odom", &f.scan_odom)] {
            let (truth, map) = (&f.maps[0], &f.maps[k]);
            let [mw, mh] = map.size;
            let mut rgb = vec![70u8; 3 * mw * mh];
            for p in 0..mw * mh {
                for (img, alpha) in [(truth, 0.25), (map, 1.0)] {
                    let a = alpha * img.rgba[4 * p + 3] as f64 / 255.0;
                    for c in 0..3 {
                        let v = &mut rgb[3 * p + c];
                        *v = (*v as f64 * (1.0 - a) + img.rgba[4 * p + c] as f64 * a) as u8;
                    }
                }
            }
            let mut dot = |x: f64, y: f64, c: [u8; 3]| {
                let i = ((x - map.origin[0]) / map.resolution) as i64;
                let j = ((y - map.origin[1]) / map.resolution) as i64;
                if i >= 0 && j >= 0 && (i as usize) < mw && (j as usize) < mh {
                    let p = 3 * ((mh - 1 - j as usize) * mw + i as usize);
                    rgb[p..p + 3].copy_from_slice(&c);
                }
            };
            for p in scan.iter().filter(|p| p[2] > 0.03 && p[2] < 0.6) {
                dot(p[0] as f64, p[1] as f64, [230, 40, 60]);
            }
            for (track, c) in [
                (&f.truth_track, [60, 120, 245]),
                (&f.odom_track, [245, 140, 30]),
            ] {
                for w in track.windows(2) {
                    for s in 0..8 {
                        let u = s as f64 / 8.0;
                        dot(
                            w[0][0] + u * (w[1][0] - w[0][0]),
                            w[0][1] + u * (w[1][1] - w[0][1]),
                            c,
                        );
                    }
                }
            }
            save(suffix, mw, mh, rgb)?;
        }
        if f.camera.size[0] > 0 {
            save(
                "camera",
                f.camera.size[0],
                f.camera.size[1],
                f.camera.rgb.clone(),
            )?;
        }
        let s = &f.scores;
        println!(
            "t = {:.1} s: {} goals reached, {} collisions; odometry off by {:.2} m (ATE {:.2} m)",
            f.time, s.reached, s.collisions, f.error_now, f.ate
        );
        for (k, name) in ["at true poses", "at odometry"].iter().enumerate() {
            if let Some((p, r)) = f.map_scores[k] {
                println!("map {name}: precision {p:.2}, recall {r:.2}");
            }
        }
        Ok(())
    }

    impl Viz {
        fn new(opts: Options, device: &eframe::wgpu::Device) -> Self {
            let shared = Arc::new(Mutex::new(Shared {
                control: Control {
                    paused: false,
                    speed: 1.0,
                    steer_on_odometry: false,
                    goal: None,
                    restart: None,
                    quit: false,
                },
                frame: Frame::default(),
            }));
            let s2 = shared.clone();
            let o2 = opts.clone();
            let sim = std::thread::spawn(move || simulate(s2, o2));
            let base = look::Camera {
                dist: 4.0,
                elevation: 0.55,
                ..Default::default()
            };
            Self {
                shared,
                sim: Some(sim),
                opts,
                renderer: Renderer::new(device),
                scene: Scene::default(),
                world: 0,
                texture: None,
                cam: base,
                follow: true,
                map_centre: [0.0; 2],
                map_scale: 40.0,
                map_fit: true,
                map_layer: MapLayer::AtTruePoses,
                map_textures: [None, None, None],
                cam_view: CamView::Rgb,
                cam_texture: None,
                show_points: true,
                show_tracks: true,
                show_path: true,
                show_ghost: true,
                show_truth_outline: true,
                speed: 1.0,
            }
        }

        fn control(&self, f: impl FnOnce(&mut Control)) {
            f(&mut self.shared.lock().unwrap().control);
        }

        // ---- Left: controls, layers, scores ----
        fn panel(&mut self, ui: &mut egui::Ui, f: &Frame, paused: bool, steer_odom: bool) {
            ui.heading("Go2 in an office");
            ui.label(format!(
                "t = {:.1} s  ·  {:.1}× real time",
                f.time, f.realtime
            ));
            let status = if f.fell {
                "fell over".to_string()
            } else if f.done {
                "tour done: click the map to send it somewhere".to_string()
            } else {
                format!("leg {} of the tour", f.scores.legs + 1)
            };
            ui.label(status);
            if let Some(m) = &f.message {
                ui.weak(m);
            }
            ui.separator();
            ui.horizontal(|ui| {
                if ui
                    .button(if paused { "▶ play" } else { "⏸ pause" })
                    .clicked()
                {
                    self.control(|c| c.paused = !paused);
                }
                egui::ComboBox::from_id_salt("speed")
                    .selected_text(if self.speed == 0.0 {
                        "max".to_string()
                    } else {
                        format!("{}×", self.speed)
                    })
                    .show_ui(ui, |ui| {
                        for s in [0.25, 0.5, 1.0, 2.0, 4.0, 0.0] {
                            let label = if s == 0.0 {
                                "max".into()
                            } else {
                                format!("{s}×")
                            };
                            ui.selectable_value(&mut self.speed, s, label);
                        }
                    });
            });
            let speed = self.speed;
            self.control(|c| c.speed = speed);
            let mut odo = steer_odom;
            if ui
                .checkbox(&mut odo, "steer on leg odometry (no SLAM)")
                .on_hover_text(
                    "The follower uses the drifting leg-odometry pose instead of the truth, \
                     as a robot without SLAM would: watch the tracks part.",
                )
                .changed()
            {
                self.control(|c| c.steer_on_odometry = odo);
            }

            ui.separator();
            ui.label("World");
            ui.horizontal(|ui| {
                ui.label("seed");
                ui.add(egui::DragValue::new(&mut self.opts.seed));
                ui.label("rooms");
                ui.add(egui::DragValue::new(&mut self.opts.rooms).range(1..=6));
            });
            ui.horizontal(|ui| {
                ui.label("people");
                ui.add(egui::DragValue::new(&mut self.opts.people).range(0..=20));
                ui.checkbox(&mut self.opts.planar, "2D lidar");
            });
            ui.horizontal(|ui| {
                if ui.button("rebuild").clicked() {
                    let o = self.opts.clone();
                    self.control(|c| c.restart = Some(o));
                    self.map_fit = true;
                }
                if ui.button("new office").clicked() {
                    self.opts.seed += 1;
                    let o = self.opts.clone();
                    self.control(|c| c.restart = Some(o));
                    self.map_fit = true;
                }
            });

            ui.separator();
            ui.label("Show");
            ui.checkbox(&mut self.show_points, "lidar points");
            ui.checkbox(
                &mut self.show_tracks,
                "tracks: truth (blue), odometry (orange)",
            );
            ui.checkbox(&mut self.show_path, "planned path (green)");
            ui.checkbox(&mut self.show_ghost, "where odometry thinks it is (3D)");
            ui.checkbox(&mut self.follow, "3D camera follows the robot");
            ui.horizontal(|ui| {
                ui.label("map");
                ui.radio_value(&mut self.map_layer, MapLayer::Truth, "truth");
                ui.radio_value(&mut self.map_layer, MapLayer::AtTruePoses, "SLAM'd");
                ui.radio_value(&mut self.map_layer, MapLayer::AtOdometry, "odometry");
            })
            .response
            .on_hover_text(
                "truth: the office as built.\nSLAM'd: scans placed at the true poses (a \
                 perfect SLAM).\nodometry: scans placed at the leg odometry's poses (no SLAM).",
            );
            ui.checkbox(&mut self.show_truth_outline, "truth's walls over the map");

            ui.separator();
            ui.label("Robot");
            ui.monospace(format!(
                "cmd_vel  vx {:+.2}  vy {:+.2}  wz {:+.2}",
                f.cmd[0], f.cmd[1], f.cmd[2]
            ));
            let feet: String = ["FL", "FR", "RL", "RR"]
                .iter()
                .zip(f.stance)
                .map(|(n, d)| {
                    if d {
                        format!("{n}● ")
                    } else {
                        format!("{n}○ ")
                    }
                })
                .collect();
            ui.monospace(format!("feet     {feet}"));

            ui.separator();
            ui.label("Leg odometry against the truth");
            ui.monospace(format!("error now   {:.3} m", f.error_now));
            ui.monospace(format!("ATE so far  {:.3} m", f.ate));
            ui.label("Maps against the truth (precision / recall)");
            for (k, name) in ["at true poses", "at odometry  "].iter().enumerate() {
                match f.map_scores[k] {
                    Some((p, r)) => ui.monospace(format!("{name}  {p:.2} / {r:.2}")),
                    None => ui.monospace(format!("{name}  …")),
                };
            }

            ui.separator();
            ui.label("Navigation (goals finished)");
            let s = &f.scores;
            ui.monospace(format!(
                "reached {} of {}  ·  SPL {:.2}",
                s.reached, s.legs, s.spl
            ));
            ui.monospace(format!(
                "walked {:.1} m  ·  collisions {}",
                s.walked, s.collisions
            ));
            if s.min_clearance.is_finite() {
                ui.monospace(format!("closest obstacle {:.2} m", s.min_clearance));
            }
            if s.closest_person.is_finite() {
                ui.monospace(format!(
                    "closest person {:.2} m  ·  {:.1} s in their space",
                    s.closest_person, s.personal_space
                ));
            }
            ui.separator();
            ui.weak("Click the map to send the robot. Space: pause.");
        }

        // ---- Middle: 3D ----
        fn view3d(&mut self, ui: &mut egui::Ui, frame: &mut eframe::Frame, f: &Frame) {
            let Some(rs) = frame.wgpu_render_state() else {
                ui.label("no GPU");
                return;
            };
            let rect = ui.available_rect_before_wrap();
            let resp = ui.allocate_rect(rect, Sense::click_and_drag());
            let size = rect.size();
            if resp.dragged() {
                let d = resp.drag_delta();
                let shift = ui.input(|i| i.modifiers.shift);
                if resp.dragged_by(egui::PointerButton::Secondary)
                    || resp.dragged_by(egui::PointerButton::Middle)
                    || shift
                {
                    self.cam.pan(d.x, d.y, size.y);
                    self.follow = false;
                } else {
                    self.cam.orbit(d.x, d.y);
                }
            }
            if resp.hovered() {
                let scroll = ui.input(|i| i.smooth_scroll_delta().y);
                if scroll != 0.0 {
                    self.cam.zoom((-scroll * 0.0015).exp());
                }
            }
            if self.follow && f.base < f.xpos.len() {
                let p = f.xpos[f.base];
                let t = &mut self.cam.target;
                // Glide after it.
                for k in 0..3 {
                    let goal = if k == 2 { 0.3 } else { p[k] as f32 };
                    t[k] += 0.15 * (goal - t[k]);
                }
            }

            let layers = Layers {
                points: self.show_points,
                tracks: self.show_tracks,
                path: self.show_path,
                ghost: self.show_ghost,
            };
            let draws = self.scene.draws(&mut self.renderer, &rs.device, f, &layers);
            let ppp = ui.ctx().pixels_per_point();
            let px = [(size.x * ppp).round() as u32, (size.y * ppp).round() as u32];
            let view = self.cam.view(None, true);
            let recreated = self
                .renderer
                .render(&rs.device, &rs.queue, &view, &draws, px);
            if let Some(tex) = self.renderer.view() {
                let mut r = rs.renderer.write();
                match self.texture {
                    Some(id) if recreated => r.update_egui_texture_from_wgpu_texture(
                        &rs.device,
                        tex,
                        eframe::wgpu::FilterMode::Linear,
                        id,
                    ),
                    Some(_) => {}
                    None => {
                        self.texture = Some(r.register_native_texture(
                            &rs.device,
                            tex,
                            eframe::wgpu::FilterMode::Linear,
                        ))
                    }
                }
            }
            if let Some(id) = self.texture {
                let uv = Rect::from_min_max(pos2(0.0, 0.0), pos2(1.0, 1.0));
                ui.painter().image(id, rect, uv, Color32::WHITE);
            }
        }

        // ---- Right: the map and the camera ----
        fn map_view(&mut self, ui: &mut egui::Ui, f: &Frame) {
            let width = ui.available_width();
            let (resp, painter) = ui.allocate_painter(vec2(width, width), Sense::click_and_drag());
            let rect = resp.rect;
            if self.map_fit && f.office_size[0] > 0.0 {
                self.map_centre = [0.5 * f.office_size[0], 0.5 * f.office_size[1]];
                let span = f.office_size[0].max(f.office_size[1]) + 1.0;
                self.map_scale = rect.width() / span as f32;
                self.map_fit = false;
            }
            if resp.dragged() {
                let d = resp.drag_delta();
                self.map_centre[0] -= (d.x / self.map_scale) as f64;
                self.map_centre[1] += (d.y / self.map_scale) as f64;
            }
            if resp.hovered() {
                let scroll = ui.input(|i| i.smooth_scroll_delta().y);
                if scroll != 0.0 {
                    self.map_scale = (self.map_scale * (scroll * 0.0015).exp()).clamp(5.0, 400.0);
                }
            }
            let (c, s) = (self.map_centre, self.map_scale);
            let to_screen = |x: f64, y: f64| -> Pos2 {
                rect.center() + vec2(((x - c[0]) as f32) * s, -((y - c[1]) as f32) * s)
            };
            let to_world = |p: Pos2| -> [f64; 2] {
                let d = p - rect.center();
                [c[0] + (d.x / s) as f64, c[1] - (d.y / s) as f64]
            };
            if resp.clicked()
                && let Some(p) = resp.interact_pointer_pos()
            {
                let g = to_world(p);
                self.control(|c| c.goal = Some(g));
            }
            painter.rect_filled(rect, 0.0, Color32::from_rgb(70, 74, 82));

            // The chosen map, and the truth's walls over it.
            let k = match self.map_layer {
                MapLayer::Truth => 0,
                MapLayer::AtTruePoses => 1,
                MapLayer::AtOdometry => 2,
            };
            let mut layers = vec![k];
            if self.show_truth_outline && k != 0 {
                layers.insert(0, 0);
            }
            for (n, &k) in layers.iter().enumerate() {
                let img = &f.maps[k];
                if img.size[0] == 0 {
                    continue;
                }
                let stale = !matches!(&self.map_textures[k], Some((v, _)) if *v == img.version);
                if stale {
                    let ci = egui::ColorImage::from_rgba_unmultiplied(img.size, &img.rgba);
                    let opt = egui::TextureOptions::NEAREST;
                    match &mut self.map_textures[k] {
                        Some((v, t)) => {
                            t.set(ci, opt);
                            *v = img.version;
                        }
                        None => {
                            let t = ui.ctx().load_texture(format!("map{k}"), ci, opt);
                            self.map_textures[k] = Some((img.version, t));
                        }
                    }
                }
                if let Some((_, t)) = &self.map_textures[k] {
                    let w = img.size[0] as f64 * img.resolution;
                    let h = img.size[1] as f64 * img.resolution;
                    let r = Rect::from_two_pos(
                        to_screen(img.origin[0], img.origin[1] + h),
                        to_screen(img.origin[0] + w, img.origin[1]),
                    );
                    // The truth under a map is faint: its walls show where the map is wrong.
                    let tint = if n == 0 && layers.len() > 1 {
                        Color32::from_white_alpha(60)
                    } else {
                        Color32::WHITE
                    };
                    let uv = Rect::from_min_max(pos2(0.0, 0.0), pos2(1.0, 1.0));
                    painter.image(t.id(), r, uv, tint);
                }
            }

            // Rooms' spots and the goal.
            for (k, p) in f.spots.iter().enumerate() {
                let q = to_screen(p[0], p[1]);
                painter.circle_stroke(q, 6.0, Stroke::new(1.5, Color32::from_rgb(120, 170, 120)));
                painter.text(
                    q + vec2(8.0, -8.0),
                    egui::Align2::LEFT_BOTTOM,
                    format!("{}", k + 1),
                    egui::FontId::proportional(11.0),
                    Color32::from_rgb(120, 170, 120),
                );
            }
            if self.show_path && f.path.len() > 1 {
                let pts: Vec<Pos2> = f.path.iter().map(|p| to_screen(p[0], p[1])).collect();
                painter.add(egui::Shape::line(
                    pts,
                    Stroke::new(2.0, Color32::from_rgb(60, 200, 90)),
                ));
            }
            if let Some(g) = f.goal {
                painter.circle_filled(to_screen(g[0], g[1]), 6.0, Color32::from_rgb(60, 200, 90));
            }
            if self.show_tracks {
                for (track, colour) in [
                    (&f.truth_track, Color32::from_rgb(60, 120, 245)),
                    (&f.odom_track, Color32::from_rgb(245, 140, 30)),
                ] {
                    if track.len() > 1 {
                        let pts: Vec<Pos2> = track.iter().map(|p| to_screen(p[0], p[1])).collect();
                        painter.add(egui::Shape::line(pts, Stroke::new(2.0, colour)));
                    }
                }
            }
            // The scan, where the chosen map would put it: in band only (what maps).
            if self.show_points {
                let pts = if k == 2 { &f.scan_odom } else { &f.scan_true };
                for p in pts.iter().filter(|p| p[2] > 0.03 && p[2] < 0.6) {
                    let q = to_screen(p[0] as f64, p[1] as f64);
                    if rect.contains(q) {
                        painter.rect_filled(
                            Rect::from_center_size(q, Vec2::splat(2.0)),
                            0.0,
                            Color32::from_rgb(230, 40, 60),
                        );
                    }
                }
            }
            // People.
            for &(p, heading, waiting) in &f.people {
                let q = to_screen(p[0], p[1]);
                let colour = if waiting {
                    Color32::from_rgb(240, 200, 40)
                } else {
                    Color32::from_rgb(200, 80, 200)
                };
                painter.circle_filled(q, 0.2 * s, colour);
                let tip = to_screen(p[0] + 0.3 * heading.cos(), p[1] + 0.3 * heading.sin());
                painter.line_segment([q, tip], Stroke::new(2.0, Color32::BLACK));
            }
            // The robot: truth solid, odometry's belief outlined.
            let body = |pose: Pose2| -> Vec<Pos2> {
                let (sn, cs) = pose.yaw.sin_cos();
                [
                    [0.35, 0.15],
                    [-0.35, 0.15],
                    [-0.35, -0.15],
                    [0.35, -0.15],
                    [0.48, 0.0],
                ]
                .iter()
                .map(|[x, y]| to_screen(pose.x + cs * x - sn * y, pose.y + sn * x + cs * y))
                .collect()
            };
            if let Some((o, _)) = f.odom {
                let mut pts = body(o);
                pts.swap(4, 0);
                painter.add(egui::Shape::closed_line(
                    pts,
                    Stroke::new(2.0, Color32::from_rgb(245, 140, 30)),
                ));
            }
            if let Some(t) = f.truth {
                let mut pts = body(t);
                pts.swap(4, 0);
                painter.add(egui::Shape::convex_polygon(
                    pts,
                    Color32::from_rgb(60, 120, 245),
                    Stroke::new(1.0, Color32::WHITE),
                ));
            }
            // A scale bar.
            let one = s;
            let at = rect.left_bottom() + vec2(12.0, -12.0);
            painter.line_segment([at, at + vec2(one, 0.0)], Stroke::new(2.0, Color32::WHITE));
            painter.text(
                at + vec2(one + 6.0, 0.0),
                egui::Align2::LEFT_CENTER,
                "1 m",
                egui::FontId::proportional(11.0),
                Color32::WHITE,
            );
        }

        fn camera_view(&mut self, ui: &mut egui::Ui, f: &Frame) {
            ui.horizontal(|ui| {
                ui.label("nose camera");
                ui.radio_value(&mut self.cam_view, CamView::Rgb, "RGB");
                ui.radio_value(&mut self.cam_view, CamView::Depth, "depth");
                ui.radio_value(&mut self.cam_view, CamView::Segmentation, "segmentation");
            });
            let img = &f.camera;
            if img.size[0] == 0 {
                ui.weak("(waiting for a picture)");
                return;
            }
            let stale = !matches!(&self.cam_texture, Some((v, k, _)) if *v == img.version && *k == self.cam_view);
            if stale {
                let bytes = match self.cam_view {
                    CamView::Rgb => &img.rgb,
                    CamView::Depth => &img.depth,
                    CamView::Segmentation => &img.seg,
                };
                let ci = egui::ColorImage::from_rgb(img.size, bytes);
                let opt = egui::TextureOptions::LINEAR;
                match &mut self.cam_texture {
                    Some((v, k, t)) => {
                        t.set(ci, opt);
                        (*v, *k) = (img.version, self.cam_view);
                    }
                    None => {
                        let t = ui.ctx().load_texture("camera", ci, opt);
                        self.cam_texture = Some((img.version, self.cam_view, t));
                    }
                }
            }
            if let Some((_, _, t)) = &self.cam_texture {
                let w = ui.available_width();
                let h = w * img.size[1] as f32 / img.size[0] as f32;
                ui.image((t.id(), vec2(w, h)));
            }
        }
    }

    /// Lidar points by height: blue low, red high.
    fn height_colour(z: f32) -> [f32; 4] {
        let t = (z / 1.2).clamp(0.0, 1.0);
        [
            0.15 + 0.85 * t,
            0.9 - 0.5 * (2.0 * t - 1.0).abs(),
            1.0 - 0.85 * t,
            1.0,
        ]
    }

    impl eframe::App for Viz {
        fn ui(&mut self, ui: &mut egui::Ui, frame: &mut eframe::Frame) {
            ui.ctx().request_repaint();
            let (f, paused, steer) = {
                let mut s = self.shared.lock().unwrap();
                let model = s.frame.model.take();
                let mut f = s.frame.clone();
                f.model = model;
                (f, s.control.paused, s.control.steer_on_odometry)
            };
            // A new world: what to draw for it.
            if let Some(model) = &f.model
                && let Some(rs) = frame.wgpu_render_state()
            {
                self.scene
                    .load(model, f.office_size, &mut self.renderer, &rs.device);
                self.world = f.world;
            }
            if !ui.ctx().egui_wants_keyboard_input()
                && ui.input(|i| i.key_pressed(egui::Key::Space))
            {
                self.control(|c| c.paused = !paused);
            }
            egui::Panel::left("controls")
                .resizable(true)
                .default_size(330.0)
                .show(ui, |ui| {
                    egui::ScrollArea::vertical().show(ui, |ui| self.panel(ui, &f, paused, steer));
                });
            egui::Panel::right("map")
                .resizable(true)
                .default_size(520.0)
                .show(ui, |ui| {
                    self.map_view(ui, &f);
                    ui.separator();
                    self.camera_view(ui, &f);
                });
            egui::CentralPanel::default()
                .frame(egui::Frame::NONE)
                .show(ui, |ui| self.view3d(ui, frame, &f));
        }
    }

    impl Drop for Viz {
        fn drop(&mut self) {
            self.control(|c| c.quit = true);
            if let Some(h) = self.sim.take() {
                let _ = h.join();
            }
        }
    }
}
