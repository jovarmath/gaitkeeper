//! Ray casting on the GPU (wgpu compute: Vulkan, Metal, DX12), for lidars and cameras with
//! many rays. The scene is the same as the CPU's (`physics::ray::Scene`): the ground,
//! collision spheres, and every geom: primitives, meshes (their triangles) and heightfields
//! (walked cell by cell along the ray). One thread per ray tests every shape, with bounding
//! spheres to skip most; that suits scenes of up to a few hundred shapes.
//!
//! In single precision: hits agree with the CPU's to about 1e-6 of the distance. Rays that
//! enter a heightfield's top slab through its vertical sides (from outside its footprint)
//! are not seen there: they meet the terrain surface or its base instead.

use crate::math::{Vec3, add, scale};
use crate::physics::data::Data;
use crate::physics::model::{GeomShape, Model};
use crate::physics::ray::{RayShape, Scene, SurfaceHit, What};
use wgpu::util::DeviceExt;

#[repr(C)]
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
struct Prim {
    pos: [f32; 3],
    kind: u32,
    m0: [f32; 3],
    body: u32,
    m1: [f32; 3],
    geom: u32,
    m2: [f32; 3],
    first: u32,
    size: [f32; 3],
    count: u32,
    /// Heightfields: MuJoCo's size; others: bounding radius in `w` (< 0: none).
    extra: [f32; 4],
}

const PLANE: u32 = 0;
const SPHERE: u32 = 1;
const CAPSULE: u32 = 2;
const ELLIPSOID: u32 = 3;
const CYLINDER: u32 = 4;
const BOX: u32 = 5;
const MESH: u32 = 6;
const HFIELD: u32 = 7;

const SHADER: &str = r#"
struct Prim { pos: vec3f, kind: u32, m0: vec3f, body: u32, m1: vec3f, geom: u32,
              m2: vec3f, first: u32, size: vec3f, count: u32, extra: vec4f, }
struct Params { n_rays: u32, n_prims: u32, pad0: u32, pad1: u32, }
struct HitOut { nd: vec4f, prim: vec4u, }

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> prims: array<Prim>;
@group(0) @binding(2) var<storage, read> tris: array<vec4f>;
@group(0) @binding(3) var<storage, read> hdata: array<f32>;
@group(0) @binding(4) var<storage, read> rays: array<vec4f>;
@group(0) @binding(5) var<storage, read_write> hits: array<HitOut>;

const MISS: vec4f = vec4f(0.0, 0.0, 0.0, -1.0);

// Smallest root >= 0 of a x^2 + 2 b x + c = 0, or -1; and both roots.
fn quad(a: f32, b: f32, c: f32) -> vec3f {
    let det = b * b - a * c;
    if (det < 0.0 || a < 1e-30) { return vec3f(-1.0, -1.0, -1.0); }
    let s = sqrt(det);
    let x0 = (-b - s) / a;
    let x1 = (-b + s) / a;
    var best = -1.0;
    if (x0 >= 0.0) { best = x0; } else if (x1 >= 0.0) { best = x1; }
    return vec3f(best, x0, x1);
}

// Closest of two (t, normal) candidates.
fn closer(a: vec4f, b: vec4f) -> vec4f {
    if (b.w >= 0.0 && (a.w < 0.0 || b.w < a.w)) { return b; }
    return a;
}

fn sphere(lp: vec3f, lv: vec3f, r: f32) -> vec4f {
    let t = quad(dot(lv, lv), dot(lv, lp), dot(lp, lp) - r * r).x;
    if (t < 0.0) { return MISS; }
    return vec4f(lp + t * lv, t);
}

fn plane(lp: vec3f, lv: vec3f, half: vec2f) -> vec4f {
    if (lv.z >= 0.0) { return MISS; }
    let t = -lp.z / lv.z;
    if (t < 0.0) { return MISS; }
    let p = lp.xy + t * lv.xy;
    if ((half.x > 0.0 && abs(p.x) > half.x) || (half.y > 0.0 && abs(p.y) > half.y)) { return MISS; }
    return vec4f(0.0, 0.0, 1.0, t);
}

// Box centred at c (local), half sizes h: entry or (from inside) exit, with the normal.
fn box_hit(lp: vec3f, lv: vec3f, c: vec3f, h: vec3f) -> vec4f {
    let p = lp - c;
    var tn = -1e30;
    var tf = 1e30;
    var an = 0;
    var af = 0;
    for (var i = 0; i < 3; i++) {
        if (abs(lv[i]) < 1e-30) {
            if (abs(p[i]) > h[i]) { return MISS; }
        } else {
            var t0 = (-h[i] - p[i]) / lv[i];
            var t1 = (h[i] - p[i]) / lv[i];
            if (t0 > t1) { let s = t0; t0 = t1; t1 = s; }
            if (t0 > tn) { tn = t0; an = i; }
            if (t1 < tf) { tf = t1; af = i; }
        }
    }
    if (tn > tf || tf < 0.0) { return MISS; }
    var t = tn;
    var ax = an;
    if (tn < 0.0) { t = tf; ax = af; }
    var n = vec3f(0.0);
    n[ax] = sign(p[ax] + t * lv[ax]);
    return vec4f(n, t);
}

// Slab entry and exit of the box (t0 clamped at 0), or (-1, -1).
fn box_span(lp: vec3f, lv: vec3f, c: vec3f, h: vec3f) -> vec2f {
    let p = lp - c;
    var tn = 0.0;
    var tf = 1e30;
    for (var i = 0; i < 3; i++) {
        if (abs(lv[i]) < 1e-30) {
            if (abs(p[i]) > h[i]) { return vec2f(-1.0); }
        } else {
            var t0 = (-h[i] - p[i]) / lv[i];
            var t1 = (h[i] - p[i]) / lv[i];
            if (t0 > t1) { let s = t0; t0 = t1; t1 = s; }
            tn = max(tn, t0);
            tf = min(tf, t1);
        }
    }
    if (tn > tf) { return vec2f(-1.0); }
    return vec2f(tn, tf);
}

fn capsule(lp: vec3f, lv: vec3f, r: f32, h: f32) -> vec4f {
    var best = MISS;
    let t = quad(lv.x * lv.x + lv.y * lv.y, lv.x * lp.x + lv.y * lp.y, lp.x * lp.x + lp.y * lp.y - r * r).x;
    if (t >= 0.0 && abs(lp.z + t * lv.z) <= h) {
        let q = lp + t * lv;
        best = vec4f(q.x, q.y, 0.0, t);
    }
    let a = dot(lv, lv);
    for (var k = 0; k < 2; k++) {
        let side = select(-1.0, 1.0, k == 0);
        let d = vec3f(lp.xy, lp.z - side * h);
        let roots = quad(a, dot(lv, d), dot(d, d) - r * r);
        for (var j = 1; j < 3; j++) {
            let x = roots[j];
            let z = lp.z + x * lv.z;
            if (x >= 0.0 && ((side > 0.0 && z >= h) || (side < 0.0 && z <= -h))) {
                let q = lp + x * lv;
                best = closer(best, vec4f(q.xy, q.z - side * h, x));
            }
        }
    }
    return best;
}

fn ellipsoid(lp: vec3f, lv: vec3f, s: vec3f) -> vec4f {
    let w = 1.0 / (s * s);
    let t = quad(dot(w * lv, lv), dot(w * lv, lp), dot(w * lp, lp) - 1.0).x;
    if (t < 0.0) { return MISS; }
    return vec4f(w * (lp + t * lv), t);
}

fn cylinder(lp: vec3f, lv: vec3f, r: f32, h: f32) -> vec4f {
    var best = MISS;
    if (abs(lv.z) > 1e-30) {
        for (var k = 0; k < 2; k++) {
            let side = select(-1.0, 1.0, k == 0);
            let t = (side * h - lp.z) / lv.z;
            let q = lp.xy + t * lv.xy;
            if (t >= 0.0 && dot(q, q) <= r * r) { best = closer(best, vec4f(0.0, 0.0, side, t)); }
        }
    }
    let t = quad(lv.x * lv.x + lv.y * lv.y, lv.x * lp.x + lv.y * lp.y, lp.x * lp.x + lp.y * lp.y - r * r).x;
    if (t >= 0.0 && abs(lp.z + t * lv.z) <= h) {
        let q = lp + t * lv;
        best = closer(best, vec4f(q.x, q.y, 0.0, t));
    }
    return best;
}

// Moller-Trumbore, both faces; the normal is the triangle's.
fn triangle(lp: vec3f, lv: vec3f, a: vec3f, b: vec3f, c: vec3f) -> vec4f {
    let e1 = b - a;
    let e2 = c - a;
    let pv = cross(lv, e2);
    let det = dot(e1, pv);
    if (abs(det) < 1e-30) { return MISS; }
    let inv = 1.0 / det;
    let tv = lp - a;
    let u = dot(tv, pv) * inv;
    if (u < -1e-7 || u > 1.0 + 1e-7) { return MISS; }
    let qv = cross(tv, e1);
    let v = dot(lv, qv) * inv;
    if (v < -1e-7 || u + v > 1.0 + 1e-7) { return MISS; }
    let t = dot(e2, qv) * inv;
    if (t < 0.0) { return MISS; }
    return vec4f(cross(e1, e2), t);
}

fn mesh(lp: vec3f, lv: vec3f, p: Prim) -> vec4f {
    if (box_span(lp, lv, vec3f(0.0), p.size).x < 0.0) { return MISS; }
    var best = MISS;
    for (var k = 0u; k < p.count; k++) {
        let i = 3u * (p.first + k);
        best = closer(best, triangle(lp, lv, tris[i].xyz, tris[i + 1u].xyz, tris[i + 2u].xyz));
    }
    return best;
}

fn hvert(p: Prim, r: i32, c: i32, dx: f32, dy: f32) -> vec3f {
    let ncol = i32(p.size.y);
    return vec3f(dx * f32(c) - p.extra.x, dy * f32(r) - p.extra.y,
                 hdata[p.first + u32(r * ncol + c)] * p.extra.z);
}

fn hfield(lp: vec3f, lv: vec3f, p: Prim) -> vec4f {
    let nrow = i32(p.size.x);
    let ncol = i32(p.size.y);
    let sx = p.extra.x;
    let sy = p.extra.y;
    let top = p.extra.z;
    let base = p.extra.w;
    var best = box_hit(lp, lv, vec3f(0.0, 0.0, -0.5 * base), vec3f(sx, sy, 0.5 * base));
    let span = box_span(lp, lv, vec3f(0.0, 0.0, 0.5 * top), vec3f(sx, sy, 0.5 * top));
    if (span.x < 0.0) { return best; }
    let dx = 2.0 * sx / f32(ncol - 1);
    let dy = 2.0 * sy / f32(nrow - 1);
    let q = lp + span.x * lv;
    var c = clamp(i32(floor((q.x + sx) / dx)), 0, ncol - 2);
    var r = clamp(i32(floor((q.y + sy) / dy)), 0, nrow - 2);
    let stx = select(-1, 1, lv.x > 0.0);
    let sty = select(-1, 1, lv.y > 0.0);
    var tx = 1e30;
    var ty = 1e30;
    var ddx = 1e30;
    var ddy = 1e30;
    if (abs(lv.x) > 1e-30) {
        let edge = f32(c + select(0, 1, stx > 0)) * dx - sx;
        tx = (edge - lp.x) / lv.x;
        ddx = dx / abs(lv.x);
    }
    if (abs(lv.y) > 1e-30) {
        let edge = f32(r + select(0, 1, sty > 0)) * dy - sy;
        ty = (edge - lp.y) / lv.y;
        ddy = dy / abs(lv.y);
    }
    for (var n = 0; n < nrow + ncol + 2; n++) {
        let a = hvert(p, r, c, dx, dy);
        let b = hvert(p, r, c + 1, dx, dy);
        let cc = hvert(p, r + 1, c + 1, dx, dy);
        let d = hvert(p, r + 1, c, dx, dy);
        var h = closer(triangle(lp, lv, a, b, cc), triangle(lp, lv, a, cc, d));
        if (h.w >= 0.0) {
            if (h.xyz.z < 0.0) { h = vec4f(-h.xyz, h.w); }
            best = closer(best, h);
            break;
        }
        if (min(tx, ty) > span.y) { break; }
        if (tx < ty) {
            c += stx; tx += ddx;
            if (c < 0 || c > ncol - 2) { break; }
        } else {
            r += sty; ty += ddy;
            if (r < 0 || r > nrow - 2) { break; }
        }
    }
    // The four sides of the top slab, below the terrain's edge profile (as MuJoCo).
    for (var f = 0; f < 4; f++) {
        let ax = f / 2;               // 0: x faces, 1: y faces
        let side = select(-1.0, 1.0, f % 2 == 1);
        let hs = select(sy, sx, ax == 0);
        if (abs(lv[ax]) < 1e-30) { continue; }
        let t = (side * hs - lp[ax]) / lv[ax];
        if (t < 0.0 || (best.w >= 0.0 && t >= best.w)) { continue; }
        let q = lp + t * lv;
        let other = select(q.x, q.y, ax == 0);
        let ho = select(sx, sy, ax == 0);
        if (abs(other) > ho || q.z < 0.0 || q.z > top) { continue; }
        var y = 0.0;
        var y0 = 0.0;
        var z0 = 0.0;
        var z1 = 0.0;
        if (ax == 0) {
            y = (q.y + sy) / dy;
            y0 = max(0.0, min(f32(nrow - 2), floor(y)));
            let col = select(0, ncol - 1, side > 0.0);
            z0 = hdata[p.first + u32(i32(y0) * ncol + col)];
            z1 = hdata[p.first + u32((i32(y0) + 1) * ncol + col)];
        } else {
            y = (q.x + sx) / dx;
            y0 = max(0.0, min(f32(ncol - 2), floor(y)));
            let row = select(0, (nrow - 1) * ncol, side > 0.0);
            z0 = hdata[p.first + u32(i32(y0) + row)];
            z1 = hdata[p.first + u32(i32(y0) + 1 + row)];
        }
        if (q.z / top < z0 * (y0 + 1.0 - y) + z1 * (y - y0)) {
            var n = vec3f(0.0);
            n[ax] = side;
            best = vec4f(n, t);
        }
    }
    return best;
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3u) {
    let i = id.x + id.y * 4194240u; // 65535 workgroups of 64 per row
    if (i >= params.n_rays) { return; }
    let o = rays[2u * i].xyz;
    let v = rays[2u * i + 1u].xyz;
    let vv = dot(v, v);
    var best = MISS;
    var bp = 0xffffffffu;
    for (var k = 0u; k < params.n_prims; k++) {
        let p = prims[k];
        let d = p.pos - o;
        // Skip shapes whose bounding sphere the ray's line misses, or that lie behind it.
        if (p.kind != 7u && p.extra.w >= 0.0 && vv > 0.0) {
            let t = dot(d, v) / vv;
            let r = p.extra.w * (1.0 + 1e-5) + 1e-6;
            let cl = d - t * v;
            if (dot(cl, cl) > r * r || (t < 0.0 && dot(d, d) > r * r)) { continue; }
        }
        // Into the shape's frame: local = M^T (o - pos).
        let w = o - p.pos;
        let lp = w.x * p.m0 + w.y * p.m1 + w.z * p.m2;
        let lv = v.x * p.m0 + v.y * p.m1 + v.z * p.m2;
        var h = MISS;
        switch p.kind {
            case 0u: { h = plane(lp, lv, p.size.xy); }
            case 1u: { h = sphere(lp, lv, p.size.x); }
            case 2u: { h = capsule(lp, lv, p.size.x, p.size.y); }
            case 3u: { h = ellipsoid(lp, lv, p.size); }
            case 4u: { h = cylinder(lp, lv, p.size.x, p.size.y); }
            case 5u: { h = box_hit(lp, lv, vec3f(0.0), p.size); }
            case 6u: { h = mesh(lp, lv, p); }
            default: { h = hfield(lp, lv, p); }
        }
        if (h.w >= 0.0 && (best.w < 0.0 || h.w < best.w)) {
            // The normal back to the world.
            let n = vec3f(dot(p.m0, h.xyz), dot(p.m1, h.xyz), dot(p.m2, h.xyz));
            best = vec4f(n, h.w);
            bp = k;
        }
    }
    var n = best.xyz;
    let len = length(n);
    if (len > 0.0) { n = n / len; } else { n = vec3f(0.0, 0.0, 1.0); }
    if (dot(n, v) > 0.0) { n = -n; }
    hits[i] = HitOut(vec4f(n, best.w), vec4u(bp, 0u, 0u, 0u));
}
"#;

/// A GPU ray caster (see the module docs).
pub struct GpuRays {
    device: wgpu::Device,
    queue: wgpu::Queue,
    pipeline: wgpu::ComputePipeline,
    params: wgpu::Buffer,
    prims: wgpu::Buffer,
    tris: wgpu::Buffer,
    hdata: wgpu::Buffer,
    rays: wgpu::Buffer,
    hits: wgpu::Buffer,
    readback: wgpu::Buffer,
    /// Which model's static data (triangles, elevations) is uploaded: geom count and sizes.
    static_key: Option<(usize, usize, usize)>,
    /// Offsets of each geom's triangles or elevations.
    offsets: Vec<u32>,
    meta: Vec<(usize, Option<usize>)>,
    adapter: wgpu::AdapterInfo,
}

impl std::fmt::Debug for GpuRays {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "GpuRays({})", self.adapter.name)
    }
}

const STORAGE: wgpu::BufferUsages = wgpu::BufferUsages::STORAGE.union(wgpu::BufferUsages::COPY_DST);

impl GpuRays {
    /// Open the first high-performance GPU.
    pub fn new() -> Result<Self, String> {
        pollster::block_on(Self::new_async())
    }

    async fn new_async() -> Result<Self, String> {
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
                label: Some("gaitkeeper rays"),
                ..Default::default()
            })
            .await
            .map_err(|e| format!("could not open GPU device: {e}"))?;
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("gaitkeeper rays"),
            source: wgpu::ShaderSource::Wgsl(SHADER.into()),
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("gaitkeeper rays"),
            layout: None,
            module: &module,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });
        let buf = |label, size: u64, usage| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size,
                usage,
                mapped_at_creation: false,
            })
        };
        let params = buf(
            "params",
            16,
            wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        );
        let prims = buf("prims", 96, STORAGE);
        let tris = buf("tris", 16, STORAGE);
        let hdata = buf("hdata", 16, STORAGE);
        let rays = buf("rays", 32, STORAGE);
        let hits = buf("hits", 32, STORAGE | wgpu::BufferUsages::COPY_SRC);
        let readback = buf(
            "readback",
            32,
            wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        );
        Ok(Self {
            adapter: adapter.get_info(),
            device,
            queue,
            pipeline,
            params,
            prims,
            tris,
            hdata,
            rays,
            hits,
            readback,
            static_key: None,
            offsets: Vec::new(),
            meta: Vec::new(),
        })
    }

    /// The GPU in use.
    pub fn adapter_info(&self) -> &wgpu::AdapterInfo {
        &self.adapter
    }

    /// Triangles of meshes and elevations of heightfields: uploaded once per model.
    fn upload_static(&mut self, model: &Model) {
        let g = &model.geoms;
        let ntri: usize = g
            .shape
            .iter()
            .map(|s| {
                if let GeomShape::Mesh(m) = s {
                    m.face.len()
                } else {
                    0
                }
            })
            .sum();
        let nh: usize = g
            .shape
            .iter()
            .map(|s| {
                if let GeomShape::HField(h) = s {
                    h.data.len()
                } else {
                    0
                }
            })
            .sum();
        let key = (g.shape.len(), ntri, nh);
        if self.static_key == Some(key) {
            return;
        }
        let (mut tris, mut hdata, mut offsets) =
            (Vec::<[f32; 4]>::new(), Vec::<f32>::new(), Vec::new());
        for s in &g.shape {
            match s {
                GeomShape::Mesh(m) => {
                    offsets.push((tris.len() / 3) as u32);
                    for f in &m.face {
                        for &i in f {
                            let v = m.vert[i];
                            tris.push([v[0], v[1], v[2], 0.0]);
                        }
                    }
                }
                GeomShape::HField(h) => {
                    offsets.push(hdata.len() as u32);
                    hdata.extend_from_slice(&h.data);
                }
                _ => offsets.push(0),
            }
        }
        if tris.is_empty() {
            tris.push([0.0; 4]);
        }
        if hdata.is_empty() {
            hdata.push(0.0);
        }
        let make = |label, bytes: &[u8]| {
            self.device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some(label),
                    contents: bytes,
                    usage: STORAGE,
                })
        };
        self.tris = make("tris", bytemuck::cast_slice(&tris));
        self.hdata = make("hdata", bytemuck::cast_slice(&hdata));
        self.offsets = offsets;
        self.static_key = Some(key);
    }

    /// The shapes at `data`'s poses, as the CPU's scene has them.
    fn prims(&mut self, model: &Model, data: &Data, exclude: &[usize]) -> Vec<Prim> {
        let scene = Scene::excluding(model, data, exclude);
        self.meta.clear();
        let f = |v: [f64; 3]| v.map(|x| x as f32);
        scene
            .items
            .iter()
            .map(|it| {
                let m = it.mat;
                let mut p = Prim {
                    pos: f(it.pos),
                    kind: 0,
                    m0: f([m[0], m[1], m[2]]),
                    body: it.body as u32,
                    m1: f([m[3], m[4], m[5]]),
                    geom: it.geom.map_or(u32::MAX, |g| g as u32),
                    m2: f([m[6], m[7], m[8]]),
                    first: 0,
                    size: [0.0; 3],
                    count: 0,
                    extra: [
                        0.0,
                        0.0,
                        0.0,
                        if it.rbound.is_finite() {
                            it.rbound as f32
                        } else {
                            -1.0
                        },
                    ],
                };
                match it.what {
                    What::Shape(s) => {
                        (p.kind, p.size) = match s {
                            RayShape::Plane { half } => {
                                (PLANE, [half[0] as f32, half[1] as f32, 0.0])
                            }
                            RayShape::Sphere(r) => (SPHERE, [r as f32, 0.0, 0.0]),
                            RayShape::Capsule(r, h) => (CAPSULE, [r as f32, h as f32, 0.0]),
                            RayShape::Ellipsoid(s) => (ELLIPSOID, f(s)),
                            RayShape::Cylinder(r, h) => (CYLINDER, [r as f32, h as f32, 0.0]),
                            RayShape::Box(s) => (BOX, f(s)),
                        };
                    }
                    What::Mesh(g) => {
                        let GeomShape::Mesh(mesh) = &model.geoms.shape[g] else {
                            unreachable!()
                        };
                        let a = mesh.aamm;
                        p.kind = MESH;
                        p.size = [0, 1, 2].map(|k| a[k].abs().max(a[3 + k].abs()) as f32);
                        p.first = self.offsets[g];
                        p.count = mesh.face.len() as u32;
                        p.extra[3] =
                            (p.size[0].powi(2) + p.size[1].powi(2) + p.size[2].powi(2)).sqrt();
                    }
                    What::HField(g) => {
                        let GeomShape::HField(h) = &model.geoms.shape[g] else {
                            unreachable!()
                        };
                        p.kind = HFIELD;
                        p.size = [h.nrow as f32, h.ncol as f32, 0.0];
                        p.first = self.offsets[g];
                        p.extra = h.size.map(|x| x as f32);
                    }
                }
                self.meta.push((it.body, it.geom));
                p
            })
            .collect()
    }

    /// The first hit of each ray `(origin, direction)`, ignoring the bodies in `exclude`.
    pub fn cast(
        &mut self,
        model: &Model,
        data: &Data,
        exclude: &[usize],
        rays: &[(Vec3, Vec3)],
    ) -> Vec<Option<SurfaceHit>> {
        if rays.is_empty() {
            return Vec::new();
        }
        self.upload_static(model);
        let mut prims = self.prims(model, data, exclude);
        let n_prims = prims.len() as u32;
        if prims.is_empty() {
            prims.push(bytemuck::Zeroable::zeroed());
        }
        let n = rays.len();
        // Room for this many rays.
        if self.rays.size() < (n * 32) as u64 {
            let size = (n * 32).next_power_of_two() as u64;
            let buf = |label, usage| {
                self.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some(label),
                    size,
                    usage,
                    mapped_at_creation: false,
                })
            };
            self.rays = buf("rays", STORAGE);
            self.hits = buf("hits", STORAGE | wgpu::BufferUsages::COPY_SRC);
            self.readback = buf(
                "readback",
                wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            );
        }
        if self.prims.size() < (prims.len() * 96) as u64 {
            self.prims = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("prims"),
                size: (prims.len() * 96).next_power_of_two() as u64,
                usage: STORAGE,
                mapped_at_creation: false,
            });
        }
        use rayon::prelude::*;
        let ray_data: Vec<[[f32; 4]; 2]> = rays
            .par_iter()
            .map(|&(o, d)| {
                [
                    [o[0] as f32, o[1] as f32, o[2] as f32, 0.0],
                    [d[0] as f32, d[1] as f32, d[2] as f32, 0.0],
                ]
            })
            .collect();
        let q = &self.queue;
        q.write_buffer(
            &self.params,
            0,
            bytemuck::cast_slice(&[n as u32, n_prims, 0, 0]),
        );
        q.write_buffer(&self.prims, 0, bytemuck::cast_slice(&prims));
        q.write_buffer(&self.rays, 0, bytemuck::cast_slice(&ray_data));
        let bind = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &self.pipeline.get_bind_group_layout(0),
            entries: &[
                (0, &self.params),
                (1, &self.prims),
                (2, &self.tris),
                (3, &self.hdata),
                (4, &self.rays),
                (5, &self.hits),
            ]
            .map(|(binding, b)| wgpu::BindGroupEntry {
                binding,
                resource: b.as_entire_binding(),
            }),
        });
        let bytes = (n * 32) as u64;
        let mut enc = self.device.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &bind, &[]);
            // Two dimensions past 65535 workgroups.
            let groups = (n as u32).div_ceil(64);
            pass.dispatch_workgroups(groups.min(65535), groups.div_ceil(65535), 1);
        }
        enc.copy_buffer_to_buffer(&self.hits, 0, &self.readback, 0, bytes);
        q.submit([enc.finish()]);
        let slice = self.readback.slice(..bytes);
        slice.map_async(wgpu::MapMode::Read, |r| r.expect("GPU readback failed"));
        self.device
            .poll(wgpu::PollType::wait_indefinitely())
            .expect("GPU poll failed");
        let out = {
            let view = slice.get_mapped_range().expect("GPU readback not mapped");
            let w: &[u32] = bytemuck::cast_slice(&view);
            let meta = &self.meta;
            (0..n)
                .into_par_iter()
                .map(|i| {
                    let h = &w[8 * i..8 * i + 8];
                    let dist = f32::from_bits(h[3]);
                    let k = h[4];
                    if dist < 0.0 || k == u32::MAX {
                        return None;
                    }
                    let (body, geom) = meta[k as usize];
                    let (o, d) = rays[i];
                    let dist = dist as f64;
                    Some(SurfaceHit {
                        dist,
                        body,
                        geom,
                        point: add(o, scale(d, dist)),
                        normal: [0, 1, 2].map(|j| f32::from_bits(h[j]) as f64),
                    })
                })
                .collect()
        };
        self.readback.unmap();
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::collision::hfield::HField;
    use crate::collision::mesh::ConvexMesh;
    use crate::math::quat_from_axis_angle;
    use crate::physics::model::UsedBy;
    use crate::{WORLD, forward};

    /// Every kind of shape, turned every which way.
    fn zoo() -> Model {
        let mut m = Model::new(0.002);
        m.ground = Some(Default::default());
        let q = |k: f64| {
            let n = (1.0 + k * k + 0.25f64).sqrt();
            quat_from_axis_angle([1.0 / n, k / n, 0.5 / n], 0.3 + k)
        };
        let shapes = [
            GeomShape::Box {
                half: [0.3, 0.2, 0.4],
            },
            GeomShape::Sphere { radius: 0.35 },
            GeomShape::Capsule {
                radius: 0.2,
                half_length: 0.3,
            },
            GeomShape::Cylinder {
                radius: 0.25,
                half_length: 0.35,
            },
            GeomShape::Ellipsoid {
                radii: [0.2, 0.35, 0.3],
            },
            GeomShape::Plane { half: [0.4, 0.3] },
        ];
        for (k, s) in shapes.into_iter().enumerate() {
            let (x, y) = ((k % 3) as f64 * 1.5 - 1.5, (k / 3) as f64 * 1.5 - 0.75);
            m.add_geom(WORLD, [x, y, 0.8], q(k as f64), s, UsedBy::Constraint);
        }
        // A tetrahedron-ish mesh and a bumpy heightfield.
        let v = [
            0.0, 0.0, 0.0, 0.6, 0.0, 0.0, 0.0, 0.5, 0.0, 0.1, 0.1, 0.5, 0.4, 0.4, 0.3,
        ];
        let mesh = ConvexMesh::compile("rock", &v, &[], &Default::default()).unwrap();
        m.add_mesh(WORLD, [0.0, 2.2, 0.5], q(7.0), mesh, 0.01);
        let (nr, nc) = (21, 25);
        let data: Vec<f32> = (0..nr * nc)
            .map(|i| {
                let (r, c) = ((i / nc) as f32, (i % nc) as f32);
                (0.4 * r).sin() * (0.3 * c).cos() + 0.1 * ((r * c) % 3.0)
            })
            .collect();
        let hf = HField::new("bumps", nr, nc, [1.5, 1.2, 0.4, 0.1], data).unwrap();
        m.add_hfield(
            WORLD,
            [0.0, -2.8, 0.0],
            quat_from_axis_angle([0.0, 0.0, 1.0], 0.4),
            hf,
        );
        m
    }

    #[test]
    fn gpu_rays_agree_with_the_cpu() {
        let Ok(mut gpu) = GpuRays::new() else {
            eprintln!("no GPU: skipped");
            return;
        };
        let m = zoo();
        let mut d = Data::new(&m);
        forward(&m, &mut d);
        let mut rng = crate::train::envs::Rng::new(9);
        let rays: Vec<(Vec3, Vec3)> = (0..20_000)
            .map(|_| {
                let o = [
                    rng.range(-3.0, 3.0),
                    rng.range(-4.5, 3.5),
                    rng.range(0.05, 2.5),
                ];
                let t = [
                    rng.range(-2.0, 2.0),
                    rng.range(-4.0, 3.0),
                    rng.range(-0.5, 1.5),
                ];
                (o, [t[0] - o[0], t[1] - o[1], t[2] - o[2]])
            })
            .collect();
        let scene = Scene::new(&m, &d, None);
        let cpu: Vec<_> = rays
            .iter()
            .map(|&(o, v)| scene.cast_surface(&m, o, v))
            .collect();
        let got = gpu.cast(&m, &d, &[], &rays);
        let (mut differ, mut worst, mut hits) = (0, 0.0f64, [0usize; 9]);
        for (i, (a, b)) in cpu.iter().zip(&got).enumerate() {
            match (a, b) {
                (Some(a), Some(b)) if a.geom == b.geom && a.body == b.body => {
                    // Distance error across the surface (along the ray it grows as the ray
                    // grazes), relative to the distance: single precision's.
                    let len = crate::math::dot(rays[i].1, rays[i].1).sqrt();
                    let cos = crate::math::dot(a.normal, rays[i].1).abs() / len;
                    worst = worst.max((a.dist - b.dist).abs() * cos / a.dist.max(0.05));
                    hits[a.geom.unwrap_or(8)] += 1;
                    // Normals: exact shapes agree; the heightfield's CPU normal is from
                    // neighbouring rays.
                    let tol = if a.geom == Some(7) { 0.2 } else { 1e-3 };
                    let dn = (0..3)
                        .map(|k| (a.normal[k] - b.normal[k]).abs())
                        .fold(0.0, f64::max);
                    if dn > tol {
                        differ += 1;
                    }
                }
                (None, None) => {}
                _ => differ += 1,
            }
        }
        eprintln!("hits per geom (8: ground) {hits:?}; {differ} differ; worst {worst:.2e}");
        // Every kind was hit, and (but for grazing rays in single precision) all agree.
        assert!(hits.iter().all(|&h| h > 20), "{hits:?}");
        assert!(differ < rays.len() / 500, "{differ}");
        assert!(worst < 1e-5, "{worst}");
    }

    #[test]
    fn lidar_scans_and_camera_pictures_match_on_the_gpu() {
        use crate::nav::camera::{Camera, CameraSensor};
        use crate::nav::lidar::{Lidar, LidarSensor};
        use crate::nav::rays::Caster;
        use crate::physics::sensor::SiteShape;
        let Ok(gpu) = Caster::gpu() else {
            eprintln!("no GPU: skipped");
            return;
        };
        let mut m = zoo();
        let site = m.add_site(
            "eye",
            WORLD,
            [-3.0, -0.5, 1.2],
            quat_from_axis_angle([0.0, 1.0, 0.0], 0.15),
            SiteShape::Sphere,
            [0.01; 3],
        );
        let mut d = Data::new(&m);
        // Lidar: every range within 1e-5 of the distance, and the same returns.
        let mut l = Lidar::os1_64(site);
        l.noise = crate::nav::noise::Noise::NONE;
        let (mut a, mut b) = (LidarSensor::new(l.clone(), 0), LidarSensor::new(l, 0));
        b.caster = gpu.clone();
        let (sa, sb) = (a.scan_now(&m, &mut d), b.scan_now(&m, &mut d));
        let mut differ = 0;
        for (x, y) in sa.ranges.iter().zip(&sb.ranges) {
            let ok = x == y || (x - y).abs() <= 1e-5 * x.abs().max(1.0);
            differ += !ok as usize;
        }
        assert!(
            differ < sa.ranges.len() / 1000,
            "{differ} of {}",
            sa.ranges.len()
        );
        let di = sa
            .intensities
            .iter()
            .zip(&sb.intensities)
            .filter(|(x, y)| (*x - *y).abs() > 1e-3)
            .count();
        assert!(di < sa.ranges.len() / 200, "{di}");
        // Camera: the same picture, but for a few pixels on edges.
        let cam = Camera::new(site, 320, 240, 90.0);
        let (mut a, mut b) = (CameraSensor::new(cam.clone(), 0), CameraSensor::new(cam, 0));
        b.caster = gpu;
        let (ia, ib) = (a.capture(&m, &mut d), b.capture(&m, &mut d));
        let off = ia
            .rgb
            .iter()
            .zip(&ib.rgb)
            .filter(|(x, y)| (**x as i32 - **y as i32).abs() > 2)
            .count();
        assert!(off < ia.rgb.len() / 200, "{off} of {}", ia.rgb.len());
        let geoms = ia.geom.iter().zip(&ib.geom).filter(|(x, y)| x != y).count();
        assert!(geoms < 100, "{geoms}");
    }
}
