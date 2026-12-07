//! GPU batch backend (enable with `--features gpu`).
//!
//! How it works:
//! - One GPU thread simulates one environment, for many steps, without talking to the CPU.
//! - The compute shader (WGSL) is *generated from the model*: every loop over bodies and DOFs
//!   is unrolled at generation time, and the mass matrix only has variables for its
//!   non-zero entries. The GPU compiler then keeps everything in registers.
//! - The GPU computes in `f32` (consumer GPUs are ~32× slower at `f64`). The CPU backend
//!   stays `f64` and is the reference the GPU is tested against.

use crate::physics::model::{JointKind, Model};
use crate::train::batch::BatchSim;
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
        if !model.tendons.is_empty() {
            return Err("tendons are not supported on the GPU (use the CPU batch)".into());
        }
        let jt = &model.joints;
        if (0..model.njoints()).any(|i| {
            jt.stiffness[i] != 0.0 && !matches!(jt.kind[i], JointKind::Hinge | JointKind::Slide)
        }) {
            return Err("springs in ball and free joints are CPU only".into());
        }
        if model.integrator == crate::physics::model::Integrator::Implicit {
            return Err("implicit is not supported on the GPU (use Euler or ImplicitFast)".into());
        }
        if model.integrator == crate::physics::model::Integrator::RK4 {
            return Err("RK4 is not supported on the GPU (use Euler or ImplicitFast)".into());
        }
        if model.actuators.site.iter().any(Option::is_some) {
            return Err("site actuators are CPU only".into());
        }
        if model.actuators.body.iter().any(Option::is_some) {
            return Err("adhesion actuators are CPU only".into());
        }
        if model.joints.pos.iter().any(|&p| p != [0.0; 3]) {
            return Err("joints off their body's origin are CPU only".into());
        }
        if model.joints.reference.iter().any(|&r| r != 0.0) {
            return Err("joint ref is CPU only".into());
        }
        if !model.euler_damping {
            return Err("eulerdamp off (explicit damping) is CPU only".into());
        }
        if matches!(model.solver, crate::Solver::Constraint(o) if o.noslip_iterations > 0) {
            return Err("noslip is CPU only".into());
        }
        if model.bodies.gravcomp.iter().any(|&c| c != 0.0)
            || model.joints.actfrcrange.iter().any(Option::is_some)
        {
            return Err("gravity compensation and joint actuator force limits are CPU only".into());
        }
        if model.nmocap() > 0 {
            return Err("mocap bodies are CPU only".into());
        }
        if model.actuators.backlash.iter().any(|&b| b > 0.0) {
            return Err("actuator backlash is CPU only".into());
        }
        if model
            .geoms
            .shape
            .iter()
            .any(|g| matches!(g, crate::physics::model::GeomShape::Plane { .. }))
        {
            return Err("tilted planes are CPU only (the level ground works)".into());
        }
        if model.fluid.is_on() {
            return Err("fluid forces are CPU only".into());
        }
        if model.actuators.na() > 0 || model.actuators.muscle.iter().any(Option::is_some) {
            return Err("actuators with dynamics or muscles are CPU only".into());
        }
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
        let world = make("world", &world_layout(&model).data);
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
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: world.as_entire_binding(),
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
// Static world geometry (terrain): boxes, then heightfield headers, then heights.
@group(0) @binding(5) var<storage, read> world_buf: array<f32>;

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

// ---- Contact (same as collision/mod.rs + dynamics::contact_forces) ----
// A hit: contact point on the other surface, normal towards the sphere, depth (<= 0: none).
struct Hit { c: vec3f, n: vec3f, depth: f32 }
const NOHIT = Hit(vec3f(0.0), vec3f(0.0, 0.0, 1.0), -1.0);
// Contact damping as a 6×6 spatial matrix, in blocks (see `kadd`).
struct Kmat { ww: mat3x3f, vw: mat3x3f, vv: mat3x3f }
const KZERO = Kmat(mat3x3f(), mat3x3f(), mat3x3f());

fn hit_plane(center: vec3f, r: f32, h: f32) -> Hit {
    let depth = h - (center.z - r);
    if (depth <= 0.0) { return NOHIT; }
    return Hit(vec3f(center.xy, h), vec3f(0.0, 0.0, 1.0), depth);
}

fn hit_box(center: vec3f, r: f32, bp: vec3f, bq: vec4f, half: vec3f) -> Hit {
    let l = qrot(vec4f(bq.x, -bq.yzw), center - bp);
    if (any(abs(l) > half + vec3f(r))) { return NOHIT; }
    let cl = clamp(l, -half, half);
    let d = l - cl;
    let dist = length(d);
    if (dist > 1e-6) {
        if (dist >= r) { return NOHIT; }
        return Hit(bp + qrot(bq, cl), qrot(bq, d / dist), r - dist);
    }
    // Centre inside: out through the nearest face.
    let pen = half - abs(l);
    var k = 0;
    if (pen.y < pen.x) { k = 1; }
    if (pen.z < pen[k]) { k = 2; }
    let sgn = select(-1.0, 1.0, l[k] >= 0.0);
    var n = vec3f(0.0);
    n[k] = sgn;
    var p = l;
    p[k] = sgn * half[k];
    return Hit(bp + qrot(bq, p), qrot(bq, n), r + pen[k]);
}

fn hit_static_box(center: vec3f, r: f32, g: u32) -> Hit {
    let o = g * 12u;
    let w = &world_buf;
    return hit_box(center, r, vec3f((*w)[o], (*w)[o + 1u], (*w)[o + 2u]),
        vec4f((*w)[o + 3u], (*w)[o + 4u], (*w)[o + 5u], (*w)[o + 6u]),
        vec3f((*w)[o + 7u], (*w)[o + 8u], (*w)[o + 9u]));
}

fn hit_heightfield(center: vec3f, r: f32, header: u32) -> Hit {
    let w = &world_buf;
    let origin = vec3f((*w)[header], (*w)[header + 1u], (*w)[header + 2u]);
    let cell = (*w)[header + 3u];
    let nx = u32((*w)[header + 4u]);
    let ny = u32((*w)[header + 5u]);
    let base = u32((*w)[header + 6u]);
    let f = (center.xy - origin.xy) / cell;
    if (f.x < 0.0 || f.y < 0.0 || f.x > f32(nx - 1u) || f.y > f32(ny - 1u)) { return NOHIT; }
    let ix = min(u32(floor(f.x)), nx - 2u);
    let iy = min(u32(floor(f.y)), ny - 2u);
    let t = f - vec2f(f32(ix), f32(iy));
    let i00 = base + iy * nx + ix;
    let h00 = (*w)[i00]; let h10 = (*w)[i00 + 1u];
    let h01 = (*w)[i00 + nx]; let h11 = (*w)[i00 + nx + 1u];
    let h = mix(mix(h00, h10, t.x), mix(h01, h11, t.x), t.y) + origin.z;
    let dx = ((h10 - h00) * (1.0 - t.y) + (h11 - h01) * t.y) / cell;
    let dy = ((h01 - h00) * (1.0 - t.x) + (h11 - h10) * t.x) / cell;
    let n = normalize(vec3f(-dx, -dy, 1.0));
    let gap = (center.z - h) * n.z;
    let depth = r - gap;
    if (depth <= 0.0) { return NOHIT; }
    return Hit(center - n * gap, n, depth);
}

fn hit_sphere(ci: vec3f, ri: f32, cj: vec3f, rj: f32) -> Hit {
    let d = ci - cj;
    let dist = length(d);
    let depth = ri + rj - dist;
    if (depth <= 0.0) { return NOHIT; }
    var n = vec3f(0.0, 0.0, 1.0);
    if (dist > 1e-6) { n = d / dist; }
    return Hit(cj + n * rj, n, depth);
}

fn ptvel(cv: Sp, c: vec3f) -> vec3f { return cv.v + cross(cv.w, c); }
// (dt-scaled) contact damping D applied to a vector: ct across the normal, cn along it.
fn dmul(v: vec3f, n: vec3f, ct: f32, cn: f32) -> vec3f { let vn = dot(v, n); return (v - n * vn) * ct + n * (cn * vn); }
fn spforce(c: vec3f, f: vec3f) -> Sp { return Sp(cross(c, f), f); }

// Add D = ct (I − n nᵀ) + cn n nᵀ seen through the point Jacobian at c: K += Φᵀ D Φ with
// Φ = [−[c]× | I], so that s_iᵀ K s_j = J_i(c)ᵀ D J_j(c).
fn kadd(k: Kmat, c: vec3f, n: vec3f, ct: f32, cn: f32) -> Kmat {
    let eye = mat3x3f(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0);
    let d = eye * ct + mat3x3f(n * n.x, n * n.y, n * n.z) * (cn - ct);
    let x = mat3x3f(vec3f(0.0, c.z, -c.y), vec3f(-c.z, 0.0, c.x), vec3f(c.y, -c.x, 0.0)); // x w = c × w
    let dx = d * x;
    return Kmat(k.ww + transpose(x) * dx, k.vw + dx, k.vv + d);
}
fn kquad(k: Kmat, a: Sp, b: Sp) -> f32 {
    return dot(a.v, k.vv * b.v) - dot(a.v, k.vw * b.w) - dot(b.v, k.vw * a.w) + dot(a.w, k.ww * b.w);
}

// Contact force for a hit with relative velocity `vel`; accumulates the spatial force and
// the (dt-scaled) damping matrix of the sphere's body. Returns the force and its damping.
struct Touch { f: vec3f, ct: f32, cn: f32 }
fn touch(h: Hit, vel: vec3f, fs: ptr<function, Sp>, k: ptr<function, Kmat>) -> Touch {
    let vn = dot(vel, h.n);
    let fnorm = max(0.0, CK * h.depth - CD * vn);
    let vt = vel - h.n * vn;
    let slip = sqrt(dot(vt, vt) + CSLIP2);
    let force = h.n * fnorm - vt * (CMU * fnorm / slip);
    let ct = DT * CMU * fnorm / slip;
    let cn = select(0.0, DT * CD, fnorm > 0.0);
    *fs = spadd(*fs, spforce(h.c, force));
    *k = kadd(*k, h.c, h.n, ct, cn);
    return Touch(force, ct, cn);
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

/// Static world geometry packed for the shader: 12 floats per box (position, rotation,
/// half sizes), then 8 per heightfield header (origin, cell, nx, ny, start of its heights),
/// then all heights.
struct WorldLayout {
    data: Vec<f32>,
    n_boxes: usize,
    /// Index of each heightfield's header in `data`.
    heightfields: Vec<usize>,
}

fn world_layout(model: &Model) -> WorldLayout {
    use crate::physics::model::GeomShape;
    let gm = &model.geoms;
    let statics: Vec<usize> = (0..gm.body.len())
        .filter(|&g| gm.body[g] == crate::WORLD && gm.used_by[g].penalty())
        .collect();
    let mut data = Vec::new();
    let mut n_boxes = 0;
    for &g in &statics {
        if let GeomShape::Box { half } = gm.shape[g] {
            let (p, q) = (gm.pos[g], gm.quat[g]);
            data.extend(
                [
                    p[0], p[1], p[2], q[0], q[1], q[2], q[3], half[0], half[1], half[2], 0.0, 0.0,
                ]
                .map(|x| x as f32),
            );
            n_boxes += 1;
        }
    }
    let fields: Vec<usize> = statics
        .iter()
        .copied()
        .filter(|&g| matches!(gm.shape[g], GeomShape::Heightfield { .. }))
        .collect();
    let mut heightfields = Vec::new();
    let mut next = data.len() + 8 * fields.len();
    for &g in &fields {
        let GeomShape::Heightfield {
            nx,
            ny,
            cell,
            ref heights,
        } = gm.shape[g]
        else {
            unreachable!()
        };
        heightfields.push(data.len());
        let o = gm.pos[g];
        data.extend(
            [
                o[0],
                o[1],
                o[2],
                cell,
                nx as f64,
                ny as f64,
                next as f64,
                0.0,
            ]
            .map(|x| x as f32),
        );
        next += heights.len();
    }
    for &g in &fields {
        if let GeomShape::Heightfield { ref heights, .. } = gm.shape[g] {
            data.extend(heights.iter().map(|&h| h as f32));
        }
    }
    if data.is_empty() {
        data.push(0.0); // buffers can't be empty
    }
    WorldLayout {
        data,
        n_boxes,
        heightfields,
    }
}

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
        if model.dof_armature[i] != 0.0 {
            line!("m{i}_{i} += {};", num(model.dof_armature[i]));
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

    // -- Joint limits: same as `dynamics::passive_forces` (stiffness ∝ the joint's inertia) --
    let wl = crate::physics::dynamics::limit_rate(model);
    for jnt in 0..model.njoints() {
        let (Some([lo, hi]), JointKind::Hinge | JointKind::Slide) = (j.range[jnt], j.kind[jnt])
        else {
            continue;
        };
        let (qa, d) = (j.qpos_adr[jnt], j.dof_adr[jnt]);
        line!(
            "{{ let mjj = m{d}_{d}; let qj = q[{qa}]; var past = 0.0; var dir = 0.0; \
             if (qj < {lo}) {{ past = {lo} - qj; dir = 1.0; }} else if (qj > {hi}) {{ past = qj - {hi}; dir = -1.0; }} \
             let fl = max(0.0, mjj * {w2} * past - mjj * {w1} * v[{d}] * dir); \
             if (fl > 0.0) {{ x{d} += dir * fl; m{d}_{d} += mjj * {w1} * DT; }} }}",
            lo = num(lo),
            hi = num(hi),
            w2 = num(wl * wl),
            w1 = num(2.0 * wl),
        );
    }

    // -- Joint springs (hinge and slide; others are refused in `new_async`) --
    for jnt in 0..model.njoints() {
        let k = j.stiffness[jnt];
        if k != 0.0 {
            let (qa, d) = (j.qpos_adr[jnt], j.dof_adr[jnt]);
            line!(
                "x{d} -= {} * (q[{qa}] - {});",
                num(k),
                num(j.springref[jnt])
            );
        }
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

    // -- Actuators: same as `actuator::actuation` (affine gain and bias, ctrl and force
    // ranges); with ImplicitFast their velocity term is implicit unless saturated --
    let act = &model.actuators;
    for i in 0..model.nu() {
        let jnt = act.joint[i];
        let (qa, da) = (j.qpos_adr[jnt], j.dof_adr[jnt]);
        let (g, gn, b) = (act.gear[i], act.gain[i], act.bias[i]);
        let u = match act.ctrlrange[i] {
            Some([lo, hi]) => format!("clamp(ctrl[{i}], {}, {})", num(lo), num(hi)),
            None => format!("ctrl[{i}]"),
        };
        let [flo, fhi] = act.forcerange[i].unwrap_or([-1e30, 1e30]);
        let implicit = model.integrator == crate::physics::model::Integrator::ImplicitFast;
        line!(
            "{{ let u = {u}; let l = {g} * q[{qa}]; let lv = {g} * v[{da}]; \
             let raw = ({g0} + {g1} * l + {g2} * lv) * u + {b0} + {b1} * l + {b2} * lv; \
             x{da} += {g} * clamp(raw, {flo}, {fhi}); \
             m{da}_{da} += select(0.0, {mdt} * ({b2} + {g2} * u), {imp} && raw > {flo} && raw < {fhi}); }}",
            g = num(g),
            g0 = num(gn[0]),
            g1 = num(gn[1]),
            g2 = num(gn[2]),
            b0 = num(b[0]),
            b1 = num(b[1]),
            b2 = num(b[2]),
            flo = num(flo),
            fhi = num(fhi),
            mdt = num(-g * g * model.timestep),
            imp = implicit,
        );
    }

    // -- Contact: same model as `dynamics::contact_forces`, with implicit damping --
    // Per sphere: collect all its contacts into one spatial force `fs` and one damping
    // matrix `kc`, then project them on the DOFs moving its body once.
    let sp = &model.spheres;
    let gm = &model.geoms;
    let world = world_layout(model);
    // Contacts between two moving bodies ("sites") also need `dynamics::couple_contacts`
    // after the solve, so each one keeps its point, normal and damping in cc/cn/cct/ccn{k}.
    let moving = |b: usize| model.body_last_dof(b).is_some();
    let moving_geom = |a: usize, g: usize| {
        let bb = gm.body[g];
        matches!(gm.shape[g], crate::physics::model::GeomShape::Box { .. })
            && gm.used_by[g].penalty()
            && bb != crate::WORLD
            && crate::collision::pair_allowed(model, a, bb)
    };
    let pairs = crate::collision::sphere_pairs(model);
    let mut sites = Vec::new();
    for s in 0..sp.body.len() {
        let a = sp.body[s];
        for g in (0..gm.body.len()).filter(|&g| moving_geom(a, g)) {
            if moving(a) && moving(gm.body[g]) {
                sites.push((a, gm.body[g]));
            }
        }
    }
    for &(i, jx) in &pairs {
        if moving(sp.body[i]) && moving(sp.body[jx]) {
            sites.push((sp.body[i], sp.body[jx]));
        }
    }
    for k in 0..sites.len() {
        line!(
            "var cc{k} = vec3f(0.0); var cn{k} = vec3f(0.0, 0.0, 1.0); var cct{k} = 0.0; var ccn{k} = 0.0;"
        );
    }
    let mut site = 0;
    for s in 0..sp.body.len() {
        let a = sp.body[s];
        let last_a = model.body_last_dof(a);
        line!(
            "{{ let c0 = p{a} + qrot(r{a}, {}); let rad = {};",
            v3(sp.pos[s]),
            num(sp.radius[s])
        );
        line!("  var fs = SPZERO; var kc = KZERO; var touched = false;");
        if last_a.is_some() {
            let static_hit = |expr: &str| {
                format!(
                    "  {{ let h = {expr}; if (h.depth > 0.0) {{ _ = touch(h, ptvel(cv{a}, h.c), &fs, &kc); touched = true; }} }}"
                )
            };
            if let Some(g) = model.ground {
                line!(
                    "{}",
                    static_hit(&format!("hit_plane(c0, rad, {})", num(g.height)))
                );
            }
            if world.n_boxes > 0 {
                line!("  for (var g = 0u; g < {}u; g++) {{", world.n_boxes);
                line!("{}", static_hit("hit_static_box(c0, rad, g)"));
                line!("  }}");
            }
            for &header in &world.heightfields {
                line!(
                    "{}",
                    static_hit(&format!("hit_heightfield(c0, rad, {header}u)"))
                );
            }
        }
        // Moving geoms (objects): both bodies feel the force.
        for g in (0..gm.body.len()).filter(|&g| moving_geom(a, g)) {
            let bb = gm.body[g];
            let crate::physics::model::GeomShape::Box { half } = gm.shape[g] else {
                unreachable!()
            };
            let q = gm.quat[g];
            line!(
                "  {{ let h = hit_box(c0, rad, p{bb} + qrot(r{bb}, {}), qmul(r{bb}, vec4f({}, {}, {}, {})), {});",
                v3(gm.pos[g]),
                num(q[0]),
                num(q[1]),
                num(q[2]),
                num(q[3]),
                v3(half)
            );
            line!("    if (h.depth > 0.0) {{");
            line!(
                "      let t = touch(h, ptvel(cv{a}, h.c) - ptvel(cv{bb}, h.c), &fs, &kc); touched = true;"
            );
            if moving(a) && moving(bb) {
                line!("      cc{site} = h.c; cn{site} = h.n; cct{site} = t.ct; ccn{site} = t.cn;");
                site += 1;
            }
            if let Some(last_b) = model.body_last_dof(bb) {
                // The touched body gets the opposite force, and the same damping.
                line!(
                    "      let fb = spforce(h.c, -t.f); let kb = kadd(KZERO, h.c, h.n, t.ct, t.cn);"
                );
                for d in chain(model, last_b) {
                    line!("      x{d} += spdot(s{d}, fb);");
                }
                for i in chain(model, last_b) {
                    for jj in chain(model, i) {
                        line!("      m{i}_{jj} += kquad(kb, s{i}, s{jj});");
                    }
                }
            }
            line!("    }}");
            line!("  }}");
        }
        if let Some(last) = last_a {
            line!("  if (touched) {{");
            for d in chain(model, last) {
                line!("    x{d} += spdot(s{d}, fs);");
            }
            for i in chain(model, last) {
                for jj in chain(model, i) {
                    line!("    m{i}_{jj} += kquad(kc, s{i}, s{jj});");
                }
            }
            line!("  }}");
        }
        line!("}}");
    }

    // -- Sphere against sphere: + on the first sphere's body, − on the other's --
    for &(i, jx) in &pairs {
        let (a, b) = (sp.body[i], sp.body[jx]);
        line!(
            "{{ let h = hit_sphere(p{a} + qrot(r{a}, {}), {}, p{b} + qrot(r{b}, {}), {});",
            v3(sp.pos[i]),
            num(sp.radius[i]),
            v3(sp.pos[jx]),
            num(sp.radius[jx])
        );
        line!("  if (h.depth > 0.0) {{");
        line!("    var fs = SPZERO; var kc = KZERO;");
        line!("    let t = touch(h, ptvel(cv{a}, h.c) - ptvel(cv{b}, h.c), &fs, &kc);");
        if moving(a) && moving(b) {
            line!("    cc{site} = h.c; cn{site} = h.n; cct{site} = t.ct; ccn{site} = t.cn;");
            site += 1;
        }
        if let Some(last) = model.body_last_dof(a) {
            for d in chain(model, last) {
                line!("    x{d} += spdot(s{d}, fs);");
            }
            for i in chain(model, last) {
                for jj in chain(model, i) {
                    line!("    m{i}_{jj} += kquad(kc, s{i}, s{jj});");
                }
            }
        }
        if let Some(last_b) = model.body_last_dof(b) {
            line!("    let fb = spforce(h.c, -t.f); let kb = kadd(KZERO, h.c, h.n, t.ct, t.cn);");
            for d in chain(model, last_b) {
                line!("    x{d} += spdot(s{d}, fb);");
            }
            for i in chain(model, last_b) {
                for jj in chain(model, i) {
                    line!("    m{i}_{jj} += kquad(kb, s{i}, s{jj});");
                }
            }
        }
        line!("  }}");
        line!("}}");
    }

    debug_assert_eq!(site, sites.len());
    // -- Sparse LᵀDL factor and solve: x = (M + dt·C)⁻¹ (tau + passive + contact - bias) --
    if !sites.is_empty() {
        for d in 0..nv {
            line!("let rhs{d} = x{d};");
        }
    }
    for k in (0..nv).rev() {
        for i in chain(model, k).skip(1) {
            let mut s = format!("{{ let a = m{k}_{i} / m{k}_{k};");
            for jj in chain(model, i) {
                write!(s, " m{i}_{jj} -= a * m{k}_{jj};").unwrap();
            }
            line!("{s} m{k}_{i} = a; }}");
        }
    }
    // Substitutions with the factor, solving for the variables named `{x}0, {x}1, ...`.
    let substitute = |w: &mut String, x: &str| {
        for i in (0..nv).rev() {
            for jj in chain(model, i).skip(1) {
                writeln!(w, "{x}{jj} -= m{i}_{jj} * {x}{i};").unwrap();
            }
        }
        for i in 0..nv {
            writeln!(w, "{x}{i} = {x}{i} / m{i}_{i};").unwrap();
        }
        for i in 0..nv {
            for jj in chain(model, i).skip(1) {
                writeln!(w, "{x}{i} -= m{i}_{jj} * {x}{jj};").unwrap();
            }
        }
    };
    substitute(&mut w, "x");
    // -- Coupling passes for contacts between two moving bodies (`couple_contacts`) --
    let passes = if sites.is_empty() {
        0
    } else {
        crate::physics::dynamics::COUPLING_PASSES
    };
    for _ in 0..passes {
        line!("{{");
        for d in 0..nv {
            line!("var y{d} = rhs{d};");
        }
        for (k, &(a, b)) in sites.iter().enumerate() {
            let point_acc = |body: usize| {
                let terms: Vec<String> = chain(model, model.body_last_dof(body).unwrap())
                    .map(|d| format!("ptvel(s{d}, cc{k}) * x{d}"))
                    .collect();
                terms.join(" + ")
            };
            line!(
                "{{ let ga = dmul({}, cn{k}, cct{k}, ccn{k}); let gb = dmul({}, cn{k}, cct{k}, ccn{k});",
                point_acc(b),
                point_acc(a)
            );
            for (body, g) in [(a, "ga"), (b, "gb")] {
                for d in chain(model, model.body_last_dof(body).unwrap()) {
                    line!("  y{d} += dot(ptvel(s{d}, cc{k}), {g});");
                }
            }
            line!("}}");
        }
        substitute(&mut w, "y");
        for d in 0..nv {
            line!("x{d} = y{d};");
        }
        line!("}}");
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
const DT: f32 = {dt};
const CK: f32 = {ck};
const CD: f32 = {cd};
const CMU: f32 = {cmu};
const CSLIP2: f32 = {cslip2};

@compute @workgroup_size({WORKGROUP})
fn main(@builtin(global_invocation_id) gid: vec3u) {{
    let e = gid.x;
    if (e >= params.n_envs) {{ return; }}
    _ = world_buf[0];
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
        dt = num(model.timestep),
        ck = num(model.contact_params().stiffness),
        cd = num(model.contact_params().damping),
        cmu = num(model.contact_params().friction),
        cslip2 = num(model.contact_params().slip_velocity.powi(2)),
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
        use crate::io::urdf::{Actuation, UrdfOptions, load_urdf};
        let xml = include_str!("../../assets/cartpole.urdf").replace(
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

    /// Terrain, objects and joint limits, all in contact at once.
    fn contact_scene() -> Model {
        use crate::{BodyDesc, GroundContact, JointKind, WORLD};
        let mut m = Model::new(5e-4);
        m.ground = Some(GroundContact::default());
        let id = [1.0, 0.0, 0.0, 0.0];
        let ball = |m: &mut Model, name: &str, pos: [f64; 3]| {
            let b = m.add_body(
                name,
                WORLD,
                BodyDesc {
                    mass: 1.0,
                    inertia: [4e-3; 3],
                    ..Default::default()
                },
            );
            m.add_joint(b, JointKind::Free, [0.0, 0.0, 1.0]);
            let qa = m.joints.qpos_adr[m.njoints() - 1];
            m.qpos0[qa..qa + 3].copy_from_slice(&pos);
            m.add_sphere(b, [0.0; 3], 0.1);
            b
        };
        // A ball on a platform (static box).
        m.add_geom_box(WORLD, [0.0, 0.0, 0.2], id, [0.4, 0.4, 0.2]);
        ball(&mut m, "on_box", [0.0, 0.0, 0.5]);
        // A ball on a hill (heightfield sloping down along x).
        let heights = (0..5)
            .flat_map(|_| (0..9).map(|i| 0.4 - 0.05 * i as f64))
            .collect();
        m.add_heightfield([2.0, -1.0, 0.0], 0.25, 9, 5, heights);
        ball(&mut m, "on_hill", [2.5, -0.5, 0.45]);
        // A wide crate resting on the ground, with a ball sitting on top of it.
        let crate_b = m.add_body(
            "crate",
            WORLD,
            BodyDesc {
                mass: 2.0,
                inertia: [0.01; 3],
                ..Default::default()
            },
        );
        m.add_joint(crate_b, JointKind::Free, [0.0, 0.0, 1.0]);
        let qa = m.joints.qpos_adr[m.njoints() - 1];
        m.qpos0[qa..qa + 3].copy_from_slice(&[-2.0, 0.0, 0.15]);
        m.add_box_points(crate_b, [0.0; 3], id, [0.4, 0.4, 0.15], 0.01);
        m.add_geom_box(crate_b, [0.0; 3], id, [0.4, 0.4, 0.15]);
        ball(&mut m, "rider", [-2.0, 0.0, 0.4]);
        // A pendulum with a tight joint range, so it sits on a limit.
        let arm = m.add_body(
            "arm",
            WORLD,
            BodyDesc {
                pos: [0.0, 3.0, 1.5],
                mass: 1.0,
                ipos: [0.0, 0.0, -0.4],
                inertia: [0.05, 0.05, 1e-3],
                ..Default::default()
            },
        );
        let hinge = m.add_joint(arm, JointKind::Hinge, [1.0, 0.0, 0.0]);
        m.set_joint_range(hinge, 0.2, 0.5);
        m.set_joint_armature(hinge, 0.05); // rotor inertia, as in MJCF models
        // Narrow tubes of static walls keep stacked balls stacked whatever the kicks.
        let tube = |m: &mut Model, x: f64, y: f64| {
            let (inner, t, h) = (0.105, 0.025, 0.4);
            for (dx, dy, half) in [
                (inner + t, 0.0, [t, inner + 2.0 * t, h]),
                (-inner - t, 0.0, [t, inner + 2.0 * t, h]),
                (0.0, inner + t, [inner, t, h]),
                (0.0, -inner - t, [inner, t, h]),
            ] {
                m.add_geom_box(WORLD, [x + dx, y + dy, h], id, half);
            }
        };
        // A ball on a ball (sphere on a moving sphere).
        tube(&mut m, 4.0, 0.0);
        ball(&mut m, "bottom", [4.0, 0.0, 0.1]);
        ball(&mut m, "on_ball", [4.0, 0.0, 0.31]);
        // A ball on a fixed post's sphere.
        tube(&mut m, -2.0, 3.0);
        let post = m.add_body(
            "post",
            WORLD,
            BodyDesc {
                pos: [-2.0, 3.0, 0.3],
                ..Default::default()
            },
        );
        m.add_sphere(post, [0.0; 3], 0.1);
        ball(&mut m, "on_post", [-2.0, 3.0, 0.51]);
        m
    }

    #[test]
    fn gpu_matches_cpu_terrain_objects_and_limits() {
        let model = contact_scene();
        // Warm up 400 steps on the CPU (things settle into contact), then compare one step.
        // f32 rounding gives ~5e-5 here (balls stacked on balls amplify it fast, hence one
        // step). Real bugs are far bigger: with no sphere–sphere contact on the GPU the error
        // is 5e-2, without the coupling passes 6e-3, a flipped heightfield normal 1.0, a
        // missing damping term 0.08.
        let Some(mut cpu) = compare(model.clone(), 400, 1, 3e-4) else {
            return;
        };
        // The comparison only means something if every kind of contact was active.
        // (Each env starts a little differently; any of them may show each kind.)
        let all: Vec<crate::Data> = cpu
            .envs
            .iter()
            .map(|e| {
                let mut d = e.clone();
                crate::forward(&model, &mut d);
                d
            })
            .collect();
        let touches = |pred: &dyn Fn(&crate::collision::Contact) -> bool| {
            all.iter()
                .any(|d| d.contacts.iter().any(|c| pred(&c.contact)))
        };
        let d = &all[0];
        let crate_b = model.body_id("crate").unwrap();
        use crate::collision::Collider;
        assert!(
            touches(&|c| c.pair[0] == Collider::Geom(0)),
            "ball on the platform"
        );
        assert!(
            touches(&|c| c.pair[0] == Collider::Geom(1)),
            "ball on the heightfield"
        );
        assert!(touches(&|c| c.body[0] == crate_b), "ball on the crate");
        assert!(
            touches(&|c| c.body == [crate::WORLD, crate_b]),
            "crate on the ground"
        );
        let ball_on_ball = |c: &crate::collision::Contact, b: usize| {
            matches!(c.pair[0], Collider::Sphere(_)) && c.involves(b)
        };
        let (bottom, post) = (
            model.body_id("bottom").unwrap(),
            model.body_id("post").unwrap(),
        );
        assert!(touches(&|c| ball_on_ball(c, bottom)), "ball on a ball");
        assert!(touches(&|c| ball_on_ball(c, post)), "ball on the post");
        let q = d.qpos[model.joints.qpos_adr[model.joint_id("arm").unwrap()]];
        assert!(
            !(0.2..=0.5).contains(&q),
            "pendulum should press on a limit of [0.2, 0.5]: {q}"
        );
        cpu.step(0);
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

/// **Coming soon** (feature `planned`): how contacts work on the GPU.
#[cfg(feature = "planned")]
#[derive(Debug, Clone, PartialEq)]
pub enum GpuContact {
    /// Springs and dampers between spheres and the ground or boxes (what `new` runs now).
    Penalty,
    /// MuJoCo's constraint solver on the GPU: every shape pair, friction cones, limits and
    /// equalities, as the CPU's `Solver::Constraint`.
    Constraint(crate::physics::constraint::ConstraintOptions),
}

#[cfg(feature = "planned")]
impl GpuBatch {
    /// **Coming soon.** As `new`, choosing how contacts work.
    ///
    /// Plan for `GpuContact::Constraint`: one workgroup per environment; collision on the
    /// GPU for primitive shapes (spheres, capsules, boxes, planes, heightfields; meshes
    /// later), constraint rows built in shared memory, and the dual solved by PGS with a
    /// fixed iteration budget (no data-dependent control flow, so thousands of
    /// environments stay in lockstep), or by Newton for small robots where the Hessian
    /// fits in a workgroup. Checked against the CPU solver per step, and judged by what
    /// matters for training: policies trained on it walk in the CPU simulator.
    pub fn with_contact(model: Model, n_envs: usize, contact: GpuContact) -> Result<Self, String> {
        let _ = (model, n_envs, contact);
        crate::planned::not_yet("GpuBatch::with_contact")
    }
}
