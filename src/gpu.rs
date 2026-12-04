//! GPU batch backend (enable with `--features gpu`).
//!
//! How it works:
//! - One GPU thread simulates one environment, for many steps, without talking to the CPU.
//! - The compute shader (WGSL) is *generated from the model*: every loop over bodies and DOFs
//!   is unrolled at generation time, and the mass matrix only has variables for its
//!   non-zero entries. The GPU compiler then keeps everything in registers.
//! - The GPU computes in `f32` (consumer GPUs are ~32× slower at `f64`). The CPU backend
//!   stays `f64` and is the reference the GPU is tested against.

use crate::batch::BatchSim;
use crate::model::{JointKind, Model};
use std::fmt::Write;
use wgpu::util::DeviceExt;

const WORKGROUP: u32 = 64;
/// Steps per GPU dispatch. Very long dispatches can trip OS GPU watchdogs.
const STEPS_PER_DISPATCH: usize = 256;

pub struct GpuBatch {
    model: Model,
    n_envs: usize,
    device: wgpu::Device,
    queue: wgpu::Queue,
    pipeline: wgpu::ComputePipeline,
    bind_group: wgpu::BindGroup,
    qpos: wgpu::Buffer,
    qvel: wgpu::Buffer,
    qfrc: wgpu::Buffer,
    ctrl: wgpu::Buffer,
    params: wgpu::Buffer,
    readback: wgpu::Buffer,
    adapter: wgpu::AdapterInfo,
}

impl GpuBatch {
    /// Pick the fastest available GPU and build the simulation for `model`.
    pub fn new(model: Model, n_envs: usize) -> Result<Self, String> {
        pollster::block_on(Self::new_async(model, n_envs))
    }

    /// Which device is running the simulation (name, backend, GPU or CPU emulation).
    pub fn adapter_info(&self) -> &wgpu::AdapterInfo {
        &self.adapter
    }

    /// The generated shader, for the curious.
    pub fn shader_source(model: &Model) -> String {
        generate_wgsl(model)
    }

    async fn new_async(model: Model, n_envs: usize) -> Result<Self, String> {
        let instance =
            wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle_from_env());
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                ..Default::default()
            })
            .await
            .map_err(|e| format!("no GPU adapter found: {e}"))?;
        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor {
                label: Some("gaitkeeper"),
                ..Default::default()
            })
            .await
            .map_err(|e| format!("could not open GPU device: {e}"))?;

        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("gaitkeeper step"),
            source: wgpu::ShaderSource::Wgsl(generate_wgsl(&model).into()),
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("gaitkeeper step"),
            layout: None,
            module: &module,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });

        // Ball/free joints must start at the identity quaternion, like `Data::new`.
        let init = crate::Data::new(&model);
        let qpos0: Vec<f32> = (0..n_envs)
            .flat_map(|_| init.qpos.iter().map(|&x| x as f32))
            .collect();
        let storage = wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_DST
            | wgpu::BufferUsages::COPY_SRC;
        let make = |label, data: &[f32]| {
            // wgpu does not allow zero-sized buffers.
            let bytes: &[u8] = if data.is_empty() {
                &[0; 4]
            } else {
                bytemuck::cast_slice(data)
            };
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(label),
                contents: bytes,
                usage: storage,
            })
        };
        let qpos = make("qpos", &qpos0);
        let qvel = make("qvel", &vec![0.0; n_envs * model.nv()]);
        let qfrc = make("qfrc_applied", &vec![0.0; n_envs * model.nv()]);
        let ctrl0: Vec<f32> = (0..n_envs)
            .flat_map(|_| init.ctrl.iter().map(|&x| x as f32))
            .collect();
        let ctrl = make("ctrl", &ctrl0);
        let params = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("params"),
            size: 16,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let readback = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("readback"),
            size: qpos.size().max(qvel.size()),
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: qpos.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: qvel.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: qfrc.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: params.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: ctrl.as_entire_binding(),
                },
            ],
        });

        Ok(Self {
            model,
            n_envs,
            device,
            queue,
            pipeline,
            bind_group,
            qpos,
            qvel,
            qfrc,
            ctrl,
            params,
            readback,
            adapter: adapter.get_info(),
        })
    }

    fn upload(&self, buf: &wgpu::Buffer, data: &[f64]) {
        let f: Vec<f32> = data.iter().map(|&x| x as f32).collect();
        if !f.is_empty() {
            self.queue.write_buffer(buf, 0, bytemuck::cast_slice(&f));
        }
    }

    fn download(&self, buf: &wgpu::Buffer, out: &mut [f64]) {
        if out.is_empty() {
            return;
        }
        let bytes = (out.len() * 4) as u64;
        let mut enc = self.device.create_command_encoder(&Default::default());
        enc.copy_buffer_to_buffer(buf, 0, &self.readback, 0, bytes);
        self.queue.submit([enc.finish()]);

        let slice = self.readback.slice(..bytes);
        slice.map_async(wgpu::MapMode::Read, |r| r.expect("GPU readback failed"));
        self.device
            .poll(wgpu::PollType::wait_indefinitely())
            .expect("GPU poll failed");
        {
            let view = slice.get_mapped_range().expect("GPU readback not mapped");
            let f: &[f32] = bytemuck::cast_slice(&view);
            for (o, &x) in out.iter_mut().zip(f) {
                *o = x as f64;
            }
        }
        self.readback.unmap();
    }
}

impl BatchSim for GpuBatch {
    fn model(&self) -> &Model {
        &self.model
    }

    fn n_envs(&self) -> usize {
        self.n_envs
    }

    fn step(&mut self, n: usize) {
        let mut left = n;
        while left > 0 {
            let chunk = left.min(STEPS_PER_DISPATCH);
            let params = [self.n_envs as u32, chunk as u32, 0, 0];
            self.queue
                .write_buffer(&self.params, 0, bytemuck::cast_slice(&params));
            let mut enc = self.device.create_command_encoder(&Default::default());
            {
                let mut pass = enc.begin_compute_pass(&Default::default());
                pass.set_pipeline(&self.pipeline);
                pass.set_bind_group(0, &self.bind_group, &[]);
                pass.dispatch_workgroups((self.n_envs as u32).div_ceil(WORKGROUP), 1, 1);
            }
            self.queue.submit([enc.finish()]);
            left -= chunk;
        }
        // Block until done, so `step` means the same thing on CPU and GPU.
        self.device
            .poll(wgpu::PollType::wait_indefinitely())
            .expect("GPU poll failed");
    }

    fn set_state(&mut self, qpos: &[f64], qvel: &[f64]) {
        assert_eq!(
            qpos.len(),
            self.n_envs * self.model.nq(),
            "qpos must be n_envs * nq"
        );
        assert_eq!(
            qvel.len(),
            self.n_envs * self.model.nv(),
            "qvel must be n_envs * nv"
        );
        self.upload(&self.qpos, qpos);
        self.upload(&self.qvel, qvel);
    }

    fn get_state(&mut self, qpos: &mut [f64], qvel: &mut [f64]) {
        self.download(&self.qpos, qpos);
        self.download(&self.qvel, qvel);
    }

    fn set_qfrc_applied(&mut self, qfrc: &[f64]) {
        assert_eq!(
            qfrc.len(),
            self.n_envs * self.model.nv(),
            "qfrc must be n_envs * nv"
        );
        self.upload(&self.qfrc, qfrc);
    }

    fn set_ctrl(&mut self, ctrl: &[f64]) {
        assert_eq!(
            ctrl.len(),
            self.n_envs * self.model.nu(),
            "ctrl must be n_envs * nu"
        );
        self.upload(&self.ctrl, ctrl);
    }

    fn reset_envs(&mut self, envs: &[usize], qpos: &[f64], qvel: &[f64]) {
        let (nq, nv) = (self.model.nq(), self.model.nv());
        assert_eq!(qpos.len(), envs.len() * nq, "qpos must be envs.len() * nq");
        assert_eq!(qvel.len(), envs.len() * nv, "qvel must be envs.len() * nv");
        // One small write per env; wgpu batches them into a single upload before the next step.
        for (k, &e) in envs.iter().enumerate() {
            let q: Vec<f32> = qpos[k * nq..(k + 1) * nq]
                .iter()
                .map(|&x| x as f32)
                .collect();
            let v: Vec<f32> = qvel[k * nv..(k + 1) * nv]
                .iter()
                .map(|&x| x as f32)
                .collect();
            if nq > 0 {
                self.queue
                    .write_buffer(&self.qpos, (e * nq * 4) as u64, bytemuck::cast_slice(&q));
            }
            if nv > 0 {
                self.queue
                    .write_buffer(&self.qvel, (e * nv * 4) as u64, bytemuck::cast_slice(&v));
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Shader generation
// ---------------------------------------------------------------------------

/// Helpers shared by every generated shader. Same math as `math.rs`, in f32.
/// Inertia is stored compactly (13 floats instead of 36):
/// `rot` = rotational inertia about the world origin, `h` = mass × COM, `m` = mass.
const PRELUDE: &str = r#"
struct Sp { w: vec3f, v: vec3f }
struct Inr { rot: mat3x3f, h: vec3f, m: f32 }
struct Params { n_envs: u32, n_steps: u32 }

@group(0) @binding(0) var<storage, read_write> qpos_buf: array<f32>;
@group(0) @binding(1) var<storage, read_write> qvel_buf: array<f32>;
@group(0) @binding(2) var<storage, read_write> qfrc_buf: array<f32>;
@group(0) @binding(3) var<uniform> params: Params;
@group(0) @binding(4) var<storage, read_write> ctrl_buf: array<f32>;

const SPZERO = Sp(vec3f(0.0), vec3f(0.0));

fn spadd(a: Sp, b: Sp) -> Sp { return Sp(a.w + b.w, a.v + b.v); }
fn spscale(a: Sp, s: f32) -> Sp { return Sp(a.w * s, a.v * s); }
fn spdot(a: Sp, b: Sp) -> f32 { return dot(a.w, b.w) + dot(a.v, b.v); }
fn mot(w: vec3f, p: vec3f) -> Sp { return Sp(w, cross(p, w)); }
fn crossm(a: Sp, b: Sp) -> Sp { return Sp(cross(a.w, b.w), cross(a.w, b.v) + cross(a.v, b.w)); }
fn crossf(a: Sp, f: Sp) -> Sp { return Sp(cross(a.w, f.w) + cross(a.v, f.v), cross(a.w, f.v)); }

fn inr_mul(i: Inr, a: Sp) -> Sp { return Sp(i.rot * a.w + cross(i.h, a.v), i.m * a.v - cross(i.h, a.w)); }
fn inr_add(a: Inr, b: Inr) -> Inr { return Inr(a.rot + b.rot, a.h + b.h, a.m + b.m); }

// Quaternions are vec4f(w, x, y, z).
fn qmul(a: vec4f, b: vec4f) -> vec4f {
    return vec4f(a.x * b.x - dot(a.yzw, b.yzw), a.x * b.yzw + b.x * a.yzw + cross(a.yzw, b.yzw));
}
fn qrot(q: vec4f, v: vec3f) -> vec3f {
    let t = 2.0 * cross(q.yzw, v);
    return v + q.x * t + cross(q.yzw, t);
}
fn qaxang(axis: vec3f, angle: f32) -> vec4f { return vec4f(cos(0.5 * angle), axis * sin(0.5 * angle)); }
fn quat_integrate(q: vec4f, w: vec3f, dt: f32) -> vec4f {
    let r = w * dt;
    let angle = length(r);
    var dq = vec4f(1.0, 0.0, 0.0, 0.0);
    if (angle > 1e-12) { dq = qaxang(r / angle, angle); }
    return normalize(qmul(q, dq));
}

fn body_inertia(m: f32, c: vec3f, q: vec4f, diag: vec3f) -> Inr {
    let r = mat3x3f(qrot(q, vec3f(1.0, 0.0, 0.0)), qrot(q, vec3f(0.0, 1.0, 0.0)), qrot(q, vec3f(0.0, 0.0, 1.0)));
    let ic = r * mat3x3f(diag.x, 0.0, 0.0, 0.0, diag.y, 0.0, 0.0, 0.0, diag.z) * transpose(r);
    // Parallel axis theorem: I_O = I_c + m (|c|² 1 - c cᵀ).
    let outer = mat3x3f(c * c.x, c * c.y, c * c.z);
    let eye = mat3x3f(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0);
    return Inr(ic + (eye * dot(c, c) - outer) * m, c * m, m);
}
"#;

fn num(x: f64) -> String {
    format!("{:?}", x as f32)
}

fn v3(a: [f64; 3]) -> String {
    format!("vec3f({}, {}, {})", num(a[0]), num(a[1]), num(a[2]))
}

/// The DOF `i`, then each DOF above it up to the root.
fn chain(model: &Model, i: usize) -> impl Iterator<Item = usize> + '_ {
    std::iter::successors(Some(i), |&d| model.dof_parent[d])
}

// Indexing by number is the point here: each index becomes a variable name in the shader.
#[allow(clippy::needless_range_loop)]
fn generate_wgsl(model: &Model) -> String {
    let (nb, nv, nq) = (model.nbody(), model.nv(), model.nq());
    let b = &model.bodies;
    let j = &model.joints;
    let parent = |body: usize| b.parent[body].unwrap();
    let unit = [
        "vec3f(1.0, 0.0, 0.0)",
        "vec3f(0.0, 1.0, 0.0)",
        "vec3f(0.0, 0.0, 1.0)",
    ];
    let mut w = String::new();
    macro_rules! line { ($($t:tt)*) => { writeln!(w, $($t)*).unwrap() } }

    // -- Position: body poses, DOF axes s{d}, body inertias in{b} --
    line!("let p0 = vec3f(0.0); let r0 = vec4f(1.0, 0.0, 0.0, 0.0);");
    for body in 1..nb {
        let p = parent(body);
        let q = b.quat[body];
        line!(
            "var p{body} = p{p} + qrot(r{p}, {}); var r{body} = qmul(r{p}, vec4f({}, {}, {}, {}));",
            v3(b.pos[body]),
            num(q[0]),
            num(q[1]),
            num(q[2]),
            num(q[3])
        );
        for jnt in model.body_joints(body) {
            let (qa, da, ax) = (j.qpos_adr[jnt], j.dof_adr[jnt], v3(j.axis[jnt]));
            match j.kind[jnt] {
                JointKind::Free => {
                    line!("p{body} = vec3f(q[{qa}], q[{}], q[{}]);", qa + 1, qa + 2);
                    line!(
                        "r{body} = normalize(vec4f(q[{}], q[{}], q[{}], q[{}]));",
                        qa + 3,
                        qa + 4,
                        qa + 5,
                        qa + 6
                    );
                    for k in 0..3 {
                        line!("let s{} = Sp(vec3f(0.0), {});", da + k, unit[k]);
                        line!(
                            "let s{} = mot(qrot(r{body}, {}), p{body});",
                            da + 3 + k,
                            unit[k]
                        );
                    }
                }
                JointKind::Ball => {
                    line!(
                        "r{body} = qmul(r{body}, normalize(vec4f(q[{qa}], q[{}], q[{}], q[{}])));",
                        qa + 1,
                        qa + 2,
                        qa + 3
                    );
                    for k in 0..3 {
                        line!(
                            "let s{} = mot(qrot(r{body}, {}), p{body});",
                            da + k,
                            unit[k]
                        );
                    }
                }
                JointKind::Hinge => {
                    line!("let s{da} = mot(qrot(r{body}, {ax}), p{body});");
                    line!("r{body} = qmul(r{body}, qaxang({ax}, q[{qa}]));");
                }
                JointKind::Slide => {
                    line!("let s{da} = Sp(vec3f(0.0), qrot(r{body}, {ax}));");
                    line!("p{body} = p{body} + s{da}.v * q[{qa}];");
                }
            }
        }
        let iq = b.iquat[body];
        line!(
            "let in{body} = body_inertia({}, p{body} + qrot(r{body}, {}), qmul(r{body}, vec4f({}, {}, {}, {})), {});",
            num(b.mass[body]),
            v3(b.ipos[body]),
            num(iq[0]),
            num(iq[1]),
            num(iq[2]),
            num(iq[3]),
            v3(b.inertia[body])
        );
    }

    // -- Velocity: body velocities cv{b}, axis rates sd{d} --
    line!("let cv0 = SPZERO;");
    for body in 1..nb {
        line!("var cv{body} = cv{};", parent(body));
        for jnt in model.body_joints(body) {
            let da = j.dof_adr[jnt];
            let mut first = da;
            if j.kind[jnt] == JointKind::Free {
                for d in da..da + 3 {
                    line!("let sd{d} = SPZERO; cv{body} = spadd(cv{body}, spscale(s{d}, v[{d}]));");
                }
                first = da + 3;
            }
            let end = da + j.kind[jnt].nv();
            for d in first..end {
                line!("let sd{d} = crossm(cv{body}, s{d});");
            }
            for d in first..end {
                line!("cv{body} = spadd(cv{body}, spscale(s{d}, v[{d}]));");
            }
        }
    }

    // -- Mass matrix (CRBA): only the non-zero entries m{i}_{j}, j on i's path to the root --
    for body in 1..nb {
        line!("var cr{body} = in{body};");
    }
    for body in (1..nb).rev() {
        if parent(body) != 0 {
            line!("cr{0} = inr_add(cr{0}, cr{body});", parent(body));
        }
    }
    for i in 0..nv {
        line!("let fm{i} = inr_mul(cr{}, s{i});", model.dof_body[i]);
        for jj in chain(model, i) {
            line!("var m{i}_{jj} = spdot(s{jj}, fm{i});");
        }
    }

    // -- Bias forces (RNEA with qacc = 0) --
    let g = model.gravity;
    line!("let ca0 = Sp(vec3f(0.0), {});", v3([-g[0], -g[1], -g[2]]));
    for body in 1..nb {
        line!("var ca{body} = ca{};", parent(body));
        for d in model.body_dofs(body) {
            line!("ca{body} = spadd(ca{body}, spscale(sd{d}, v[{d}]));");
        }
        line!(
            "var f{body} = spadd(inr_mul(in{body}, ca{body}), crossf(cv{body}, inr_mul(in{body}, cv{body})));"
        );
    }
    for body in (1..nb).rev() {
        if parent(body) != 0 {
            line!("f{0} = spadd(f{0}, f{body});", parent(body));
        }
    }
    for d in 0..nv {
        line!("var x{d} = tau[{d}] - spdot(s{d}, f{});", model.dof_body[d]);
    }

    // -- Joint damping, implicit: force -c·v, and c·dt added to the matrix --
    let dt = num(model.timestep);
    for d in 0..nv {
        let c = model.dof_damping[d];
        if c != 0.0 {
            line!(
                "x{d} -= {} * v[{d}]; m{d}_{d} += {};",
                num(c),
                num(c * model.timestep)
            );
        }
    }

    // -- Actuators: same as `dynamics::actuator_forces`; kd is implicit unless saturated --
    let act = &model.actuators;
    for i in 0..model.nu() {
        let jnt = act.joint[i];
        let (qa, da) = (j.qpos_adr[jnt], j.dof_adr[jnt]);
        let (kd, lim) = (act.kd[i], num(act.force_limit[i]));
        line!(
            "{{ let raw = {} * ctrl[{i}] - {} * q[{qa}] - {} * v[{da}]; x{da} += clamp(raw, -{lim}, {lim}); \
             m{da}_{da} += select(0.0, {}, abs(raw) < {lim}); }}",
            num(act.gain[i]),
            num(act.kp[i]),
            num(kd),
            num(kd * model.timestep)
        );
    }

    // -- Ground contact: same model as `dynamics::contact_forces`, with implicit damping --
    if let Some(g) = model.ground {
        let sp = &model.spheres;
        for s in 0..sp.body.len() {
            let body = sp.body[s];
            let Some(last) = model.body_last_dof(body) else {
                continue;
            };
            let h = num(g.height);
            line!("{{ let c0 = p{body} + qrot(r{body}, {});", v3(sp.pos[s]));
            line!("  let depth = {h} - (c0.z - {});", num(sp.radius[s]));
            line!("  if (depth > 0.0) {{");
            line!("    let c = vec3f(c0.x, c0.y, {h});");
            line!("    let vel = cv{body}.v + cross(cv{body}.w, c);");
            line!(
                "    let fnorm = max(0.0, {} * depth - {} * vel.z);",
                num(g.stiffness),
                num(g.damping)
            );
            line!(
                "    let slip = sqrt(dot(vel.xy, vel.xy) + {});",
                num(g.slip_velocity * g.slip_velocity)
            );
            line!(
                "    let force = vec3f(-{} * fnorm * vel.xy / slip, fnorm);",
                num(g.friction)
            );
            line!("    let fs = Sp(cross(c, force), force);");
            line!("    let ct = {dt} * {} * fnorm / slip;", num(g.friction));
            line!(
                "    let cn = select(0.0, {}, fnorm > 0.0);",
                num(g.damping * model.timestep)
            );
            for d in chain(model, last) {
                line!("    let j{d} = s{d}.v + cross(s{d}.w, c); x{d} += spdot(s{d}, fs);");
            }
            for i in chain(model, last) {
                for jj in chain(model, i) {
                    line!(
                        "    m{i}_{jj} += ct * (j{i}.x * j{jj}.x + j{i}.y * j{jj}.y) + cn * j{i}.z * j{jj}.z;"
                    );
                }
            }
            line!("  }}");
            line!("}}");
        }
    }

    // -- Sparse LᵀDL factor and solve: x = (M + dt·C)⁻¹ (tau + passive + contact - bias) --
    for k in (0..nv).rev() {
        for i in chain(model, k).skip(1) {
            let mut s = format!("{{ let a = m{k}_{i} / m{k}_{k};");
            for jj in chain(model, i) {
                write!(s, " m{i}_{jj} -= a * m{k}_{jj};").unwrap();
            }
            line!("{s} m{k}_{i} = a; }}");
        }
    }
    for i in (0..nv).rev() {
        for jj in chain(model, i).skip(1) {
            line!("x{jj} -= m{i}_{jj} * x{i};");
        }
    }
    for i in 0..nv {
        line!("x{i} = x{i} / m{i}_{i};");
    }
    for i in 0..nv {
        for jj in chain(model, i).skip(1) {
            line!("x{i} -= m{i}_{jj} * x{jj};");
        }
    }

    // -- Integrate (semi-implicit Euler) --
    for d in 0..nv {
        line!("v[{d}] += {dt} * x{d};");
    }
    for jnt in 0..model.njoints() {
        let (qa, da) = (j.qpos_adr[jnt], j.dof_adr[jnt]);
        let quat = |qa: usize, da: usize| {
            format!(
                "{{ let n = quat_integrate(vec4f(q[{qa}], q[{}], q[{}], q[{}]), vec3f(v[{da}], v[{}], v[{}]), {dt}); \
                 q[{qa}] = n.x; q[{}] = n.y; q[{}] = n.z; q[{}] = n.w; }}",
                qa + 1,
                qa + 2,
                qa + 3,
                da + 1,
                da + 2,
                qa + 1,
                qa + 2,
                qa + 3
            )
        };
        match j.kind[jnt] {
            JointKind::Hinge | JointKind::Slide => line!("q[{qa}] += {dt} * v[{da}];"),
            JointKind::Ball => line!("{}", quat(qa, da)),
            JointKind::Free => {
                for k in 0..3 {
                    line!("q[{}] += {dt} * v[{}];", qa + k, da + k);
                }
                line!("{}", quat(qa + 3, da + 3));
            }
        }
    }

    let step_body = w;
    format!(
        r#"{PRELUDE}
const NQ: u32 = {nq}u;
const NV: u32 = {nv}u;

@compute @workgroup_size({WORKGROUP})
fn main(@builtin(global_invocation_id) gid: vec3u) {{
    let e = gid.x;
    if (e >= params.n_envs) {{ return; }}
    var q: array<f32, {nq_arr}>;
    var v: array<f32, {nv_arr}>;
    var tau: array<f32, {nv_arr}>;
    var ctrl: array<f32, {nu_arr}>;
    for (var i = 0u; i < {nu}u; i++) {{ ctrl[i] = ctrl_buf[e * {nu}u + i]; }}
    for (var i = 0u; i < NQ; i++) {{ q[i] = qpos_buf[e * NQ + i]; }}
    for (var i = 0u; i < NV; i++) {{ v[i] = qvel_buf[e * NV + i]; tau[i] = qfrc_buf[e * NV + i]; }}

    for (var step = 0u; step < params.n_steps; step++) {{
{step_body}
    }}

    for (var i = 0u; i < NQ; i++) {{ qpos_buf[e * NQ + i] = q[i]; }}
    for (var i = 0u; i < NV; i++) {{ qvel_buf[e * NV + i] = v[i]; }}
}}
"#,
        nq_arr = nq.max(1),
        nv_arr = nv.max(1),
        nu = model.nu(),
        nu_arr = model.nu().max(1),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::CpuBatch;
    use crate::models::{pendulum_chain, quadruped};

    /// Run the same scenario on CPU (f64) and GPU (f32) and compare.
    /// `warmup` steps run on the CPU first; both then start from that state.
    /// Returns the CPU batch so callers can check what state it was in.
    fn compare(model: Model, warmup: usize, steps: usize, tol: f64) -> Option<CpuBatch> {
        compare_with_reset(model, warmup, steps, tol, false)
    }

    /// Like `compare`; with `reset`, also resets two envs halfway and runs `steps` more.
    fn compare_with_reset(
        model: Model,
        warmup: usize,
        steps: usize,
        tol: f64,
        reset: bool,
    ) -> Option<CpuBatch> {
        let n = 8;
        let (nq, nv) = (model.nq(), model.nv());
        let mut gpu = match GpuBatch::new(model.clone(), n) {
            Ok(g) => g,
            Err(e) => {
                eprintln!("skipping GPU test: {e}");
                return None;
            }
        };
        eprintln!("GPU test on: {:?}", gpu.adapter_info());
        let mut cpu = CpuBatch::new(model, n);

        // Different start for every env.
        let mut qpos = vec![0.0; n * nq];
        cpu.get_state(&mut qpos, &mut vec![0.0; n * nv]);
        let qvel: Vec<f64> = (0..n * nv).map(|i| (i as f64 * 0.37).sin()).collect();
        let qfrc: Vec<f64> = (0..n * nv).map(|i| 0.5 * (i as f64 * 0.11).cos()).collect();
        // Servo targets: the starting ctrl plus a different offset per env and actuator.
        let nu = cpu.model().nu();
        let ctrl: Vec<f64> = (0..n * nu)
            .map(|i| cpu.envs[0].ctrl[i % nu] + 0.3 * (i as f64 * 0.53).sin())
            .collect();
        let mut qvel = qvel;
        if warmup > 0 {
            cpu.set_state(&qpos, &qvel);
            cpu.set_qfrc_applied(&qfrc);
            cpu.set_ctrl(&ctrl);
            cpu.step(warmup);
            cpu.get_state(&mut qpos, &mut qvel);
        }
        for b in [&mut cpu as &mut dyn BatchSim, &mut gpu] {
            b.set_state(&qpos, &qvel);
            b.set_qfrc_applied(&qfrc);
            b.set_ctrl(&ctrl);
            b.step(steps);
            // Halfway through, put envs 2 and 5 back at the start pose.
            if reset {
                let init = crate::Data::new(b.model());
                let q0 = [init.qpos.clone(), init.qpos.clone()].concat();
                b.reset_envs(&[2, 5], &q0, &vec![0.0; 2 * nv]);
                b.step(steps);
            }
        }

        let (mut q1, mut v1, mut q2, mut v2) = (
            vec![0.0; n * nq],
            vec![0.0; n * nv],
            vec![0.0; n * nq],
            vec![0.0; n * nv],
        );
        cpu.get_state(&mut q1, &mut v1);
        gpu.get_state(&mut q2, &mut v2);
        let err = q1
            .iter()
            .zip(&q2)
            .chain(v1.iter().zip(&v2))
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f64::max);
        assert!(err < tol, "GPU and CPU disagree by {err}");
        Some(cpu)
    }

    #[test]
    fn gpu_reset_envs_matches_cpu() {
        // Servo-driven quadruped in the air (no chaotic contact), with a mid-run reset.
        let mut model = quadruped(1e-3);
        model.ground = None;
        compare_with_reset(model, 0, 150, 1e-3, true);
    }

    #[test]
    fn gpu_matches_cpu_urdf_cartpole() {
        // From URDF: a welded root and a welded tip link, a slide and a hinge, force motors,
        // and a full (off-diagonal) inertia tensor on the pole.
        use crate::urdf::{Actuation, UrdfOptions, load_urdf};
        let xml = include_str!("../assets/cartpole.urdf").replace(
            r#"ixx="0.00834" ixy="0" ixz="0" iyy="0.00834" iyz="0" izz="0.00001""#,
            r#"ixx="0.00834" ixy="0.001" ixz="0.002" iyy="0.007" iyz="-0.001" izz="0.002""#,
        );
        let opts = UrdfOptions {
            actuation: Actuation::Motor { gain: 10.0 },
            ..Default::default()
        };
        let model = load_urdf(&xml, &opts).unwrap().model;
        assert_eq!((model.nbody(), model.nq(), model.nu()), (5, 2, 2));
        compare(model, 0, 200, 1e-3);
    }

    #[test]
    fn gpu_matches_cpu_double_pendulum() {
        compare(pendulum_chain(2, 1e-3), 0, 300, 1e-3);
    }

    #[test]
    fn gpu_matches_cpu_quadruped_in_the_air() {
        let mut model = quadruped(1e-3);
        model.ground = None;
        compare(model, 0, 300, 1e-3);
    }

    #[test]
    fn gpu_matches_cpu_quadruped_in_contact() {
        // Contact with flailing legs is chaotic: f32 vs f64 differences grow fast over long
        // runs. So start from a state that is already in contact and compare a few steps,
        // which is where a wrong contact term would show up.
        let Some(cpu) = compare(quadruped(1e-3), 200, 5, 1e-4) else {
            return;
        };
        let touching = cpu
            .envs
            .iter()
            .flat_map(|d| &d.sphere_force)
            .filter(|f| f[2] > 0.0)
            .count();
        assert!(
            touching > 0,
            "test is meaningless: no foot touches the ground"
        );
    }
}
