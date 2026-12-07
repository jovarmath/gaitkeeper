//! The 3D view, drawn with wgpu into a texture that the app shows inside its window: a sky,
//! a checkered floor, every shape as an instance of a shared mesh, soft sun shadows, 4×
//! multisampling. Independent of egui (it only needs a wgpu device), so it also renders
//! off screen (see `Renderer::read_pixels`).

use eframe::wgpu;
use eframe::wgpu::util::DeviceExt;

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub struct Vertex {
    pub pos: [f32; 3],
    pub nrm: [f32; 3],
    /// Multiplied by the instance's colour (sRGB).
    pub col: [f32; 4],
}

#[derive(Default, Clone)]
pub struct MeshData {
    pub verts: Vec<Vertex>,
    pub idx: Vec<u32>,
}

/// One drawn copy of a mesh.
#[repr(C)]
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
pub struct Instance {
    /// Model matrix, by columns.
    pub model: [[f32; 4]; 4],
    /// Normal matrix (columns in `xyz`); `normal[0][3]` lights it up (selection).
    pub normal: [[f32; 4]; 3],
    /// sRGB colour and opacity.
    pub color: [f32; 4],
}

impl Instance {
    /// At `pos`, turned by `quat` (w, x, y, z), scaled along its own axes by `scale`.
    pub fn new(pos: [f64; 3], quat: [f64; 4], scale: [f32; 3], color: [f32; 4]) -> Self {
        let r = rotation(quat);
        let mut model = [[0.0; 4]; 4];
        let mut normal = [[0.0; 4]; 3];
        for c in 0..3 {
            for k in 0..3 {
                model[c][k] = r[c][k] * scale[c];
                normal[c][k] = r[c][k] / scale[c].abs().max(1e-12);
            }
        }
        model[3] = [pos[0] as f32, pos[1] as f32, pos[2] as f32, 1.0];
        Self {
            model,
            normal,
            color,
        }
    }

    pub fn highlight(mut self, amount: f32) -> Self {
        self.normal[0][3] = amount;
        self
    }
}

/// Rotation matrix of a unit quaternion, by columns.
pub fn rotation(q: [f64; 4]) -> [[f32; 3]; 3] {
    let n = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3])
        .sqrt()
        .max(1e-12);
    let [w, x, y, z] = q.map(|c| c / n);
    let m = [
        [
            1.0 - 2.0 * (y * y + z * z),
            2.0 * (x * y + w * z),
            2.0 * (x * z - w * y),
        ],
        [
            2.0 * (x * y - w * z),
            1.0 - 2.0 * (x * x + z * z),
            2.0 * (y * z + w * x),
        ],
        [
            2.0 * (x * z + w * y),
            2.0 * (y * z - w * x),
            1.0 - 2.0 * (x * x + y * y),
        ],
    ];
    m.map(|c| c.map(|v| v as f32))
}

/// A mesh to draw and its instance.
#[derive(Clone, Copy)]
pub struct Draw {
    pub mesh: usize,
    pub inst: Instance,
}

/// Where the camera is and what to show.
pub struct View {
    pub eye: [f32; 3],
    pub target: [f32; 3],
    /// Up on the screen (the world's +z for the orbit camera).
    pub up: [f32; 3],
    /// Vertical field of view, radians.
    pub fovy: f32,
    /// Height of the checkered floor, if there is one.
    pub floor: Option<f32>,
    pub shadows: bool,
}

type M4 = [[f32; 4]; 4]; // by columns

fn mul(a: &M4, b: &M4) -> M4 {
    let mut r = [[0.0; 4]; 4];
    for c in 0..4 {
        for row in 0..4 {
            r[c][row] = (0..4).map(|k| a[k][row] * b[c][k]).sum();
        }
    }
    r
}

fn sub3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
fn dot3(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
fn cross3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}
fn norm3(a: [f32; 3]) -> [f32; 3] {
    let l = dot3(a, a).sqrt().max(1e-20);
    [a[0] / l, a[1] / l, a[2] / l]
}

/// Right-handed view matrix looking from `eye` at `at`.
pub fn look_at(eye: [f32; 3], at: [f32; 3], up: [f32; 3]) -> M4 {
    let f = norm3(sub3(at, eye));
    let s = norm3(cross3(f, up));
    let u = cross3(s, f);
    [
        [s[0], u[0], -f[0], 0.0],
        [s[1], u[1], -f[1], 0.0],
        [s[2], u[2], -f[2], 0.0],
        [-dot3(s, eye), -dot3(u, eye), dot3(f, eye), 1.0],
    ]
}

/// Perspective projection to wgpu's clip space (depth 0..1).
pub fn perspective(fovy: f32, aspect: f32, near: f32, far: f32) -> M4 {
    let f = 1.0 / (0.5 * fovy).tan();
    [
        [f / aspect, 0.0, 0.0, 0.0],
        [0.0, f, 0.0, 0.0],
        [0.0, 0.0, far / (near - far), -1.0],
        [0.0, 0.0, near * far / (near - far), 0.0],
    ]
}

fn ortho(r: f32, near: f32, far: f32) -> M4 {
    [
        [1.0 / r, 0.0, 0.0, 0.0],
        [0.0, 1.0 / r, 0.0, 0.0],
        [0.0, 0.0, 1.0 / (near - far), 0.0],
        [0.0, 0.0, near / (near - far), 1.0],
    ]
}

/// Inverse of a 4×4 matrix (cofactors).
fn inverse(m: &M4) -> M4 {
    let a: [f32; 16] = std::array::from_fn(|i| m[i / 4][i % 4]);
    let mut inv = [0.0f32; 16];
    inv[0] = a[5] * a[10] * a[15] - a[5] * a[11] * a[14] - a[9] * a[6] * a[15]
        + a[9] * a[7] * a[14]
        + a[13] * a[6] * a[11]
        - a[13] * a[7] * a[10];
    inv[4] = -a[4] * a[10] * a[15] + a[4] * a[11] * a[14] + a[8] * a[6] * a[15]
        - a[8] * a[7] * a[14]
        - a[12] * a[6] * a[11]
        + a[12] * a[7] * a[10];
    inv[8] = a[4] * a[9] * a[15] - a[4] * a[11] * a[13] - a[8] * a[5] * a[15]
        + a[8] * a[7] * a[13]
        + a[12] * a[5] * a[11]
        - a[12] * a[7] * a[9];
    inv[12] = -a[4] * a[9] * a[14] + a[4] * a[10] * a[13] + a[8] * a[5] * a[14]
        - a[8] * a[6] * a[13]
        - a[12] * a[5] * a[10]
        + a[12] * a[6] * a[9];
    inv[1] = -a[1] * a[10] * a[15] + a[1] * a[11] * a[14] + a[9] * a[2] * a[15]
        - a[9] * a[3] * a[14]
        - a[13] * a[2] * a[11]
        + a[13] * a[3] * a[10];
    inv[5] = a[0] * a[10] * a[15] - a[0] * a[11] * a[14] - a[8] * a[2] * a[15]
        + a[8] * a[3] * a[14]
        + a[12] * a[2] * a[11]
        - a[12] * a[3] * a[10];
    inv[9] = -a[0] * a[9] * a[15] + a[0] * a[11] * a[13] + a[8] * a[1] * a[15]
        - a[8] * a[3] * a[13]
        - a[12] * a[1] * a[11]
        + a[12] * a[3] * a[9];
    inv[13] = a[0] * a[9] * a[14] - a[0] * a[10] * a[13] - a[8] * a[1] * a[14]
        + a[8] * a[2] * a[13]
        + a[12] * a[1] * a[10]
        - a[12] * a[2] * a[9];
    inv[2] = a[1] * a[6] * a[15] - a[1] * a[7] * a[14] - a[5] * a[2] * a[15]
        + a[5] * a[3] * a[14]
        + a[13] * a[2] * a[7]
        - a[13] * a[3] * a[6];
    inv[6] = -a[0] * a[6] * a[15] + a[0] * a[7] * a[14] + a[4] * a[2] * a[15]
        - a[4] * a[3] * a[14]
        - a[12] * a[2] * a[7]
        + a[12] * a[3] * a[6];
    inv[10] = a[0] * a[5] * a[15] - a[0] * a[7] * a[13] - a[4] * a[1] * a[15]
        + a[4] * a[3] * a[13]
        + a[12] * a[1] * a[7]
        - a[12] * a[3] * a[5];
    inv[14] = -a[0] * a[5] * a[14] + a[0] * a[6] * a[13] + a[4] * a[1] * a[14]
        - a[4] * a[2] * a[13]
        - a[12] * a[1] * a[6]
        + a[12] * a[2] * a[5];
    inv[3] = -a[1] * a[6] * a[11] + a[1] * a[7] * a[10] + a[5] * a[2] * a[11]
        - a[5] * a[3] * a[10]
        - a[9] * a[2] * a[7]
        + a[9] * a[3] * a[6];
    inv[7] = a[0] * a[6] * a[11] - a[0] * a[7] * a[10] - a[4] * a[2] * a[11]
        + a[4] * a[3] * a[10]
        + a[8] * a[2] * a[7]
        - a[8] * a[3] * a[6];
    inv[11] = -a[0] * a[5] * a[11] + a[0] * a[7] * a[9] + a[4] * a[1] * a[11]
        - a[4] * a[3] * a[9]
        - a[8] * a[1] * a[7]
        + a[8] * a[3] * a[5];
    inv[15] = a[0] * a[5] * a[10] - a[0] * a[6] * a[9] - a[4] * a[1] * a[10]
        + a[4] * a[2] * a[9]
        + a[8] * a[1] * a[6]
        - a[8] * a[2] * a[5];
    let det = a[0] * inv[0] + a[1] * inv[4] + a[2] * inv[8] + a[3] * inv[12];
    let d = if det.abs() > 1e-30 { 1.0 / det } else { 0.0 };
    std::array::from_fn(|c| std::array::from_fn(|r| inv[4 * c + r] * d))
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Globals {
    view_proj: M4,
    light_vp: M4,
    inv_view_proj: M4,
    eye: [f32; 4],
    /// Direction the sunlight travels; w: shadows on.
    sun: [f32; 4],
    /// x: floor height, y: shadow map texel size.
    floor: [f32; 4],
    sky_top: [f32; 4],
    /// rgb; w: distance at which everything has faded into it.
    horizon: [f32; 4],
}

const SHADER: &str = r#"
struct Globals {
    view_proj: mat4x4<f32>,
    light_vp: mat4x4<f32>,
    inv_view_proj: mat4x4<f32>,
    eye: vec4<f32>,
    sun: vec4<f32>,
    floor: vec4<f32>,
    sky_top: vec4<f32>,
    horizon: vec4<f32>,
};
@group(0) @binding(0) var<uniform> g: Globals;
@group(0) @binding(1) var shadow_map: texture_depth_2d;
@group(0) @binding(2) var shadow_cmp: sampler_comparison;

struct VIn {
    @location(0) pos: vec3<f32>,
    @location(1) nrm: vec3<f32>,
    @location(2) col: vec4<f32>,
    @location(3) m0: vec4<f32>,
    @location(4) m1: vec4<f32>,
    @location(5) m2: vec4<f32>,
    @location(6) m3: vec4<f32>,
    @location(7) n0: vec4<f32>,
    @location(8) n1: vec4<f32>,
    @location(9) n2: vec4<f32>,
    @location(10) icol: vec4<f32>,
};
struct VOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) world: vec3<f32>,
    @location(1) nrm: vec3<f32>,
    @location(2) col: vec4<f32>,
    @location(3) emit: f32,
};

@vertex fn vs_mesh(v: VIn) -> VOut {
    let m = mat4x4<f32>(v.m0, v.m1, v.m2, v.m3);
    let w = m * vec4<f32>(v.pos, 1.0);
    let nm = mat3x3<f32>(v.n0.xyz, v.n1.xyz, v.n2.xyz);
    var o: VOut;
    o.clip = g.view_proj * w;
    o.world = w.xyz;
    o.nrm = nm * v.nrm;
    o.col = v.col * v.icol;
    o.emit = v.n0.w;
    return o;
}

@vertex fn vs_shadow(v: VIn) -> @builtin(position) vec4<f32> {
    let m = mat4x4<f32>(v.m0, v.m1, v.m2, v.m3);
    return g.light_vp * (m * vec4<f32>(v.pos, 1.0));
}

fn lit(world: vec3<f32>, n: vec3<f32>) -> f32 {
    if (g.sun.w < 0.5) { return 1.0; }
    let p = g.light_vp * vec4<f32>(world + n * 0.01, 1.0);
    let uv = vec2<f32>(p.x * 0.5 + 0.5, 0.5 - p.y * 0.5);
    if (uv.x < 0.0 || uv.x > 1.0 || uv.y < 0.0 || uv.y > 1.0 || p.z > 1.0) { return 1.0; }
    var s = 0.0;
    for (var i = -1; i <= 1; i++) {
        for (var j = -1; j <= 1; j++) {
            let o = vec2<f32>(f32(i), f32(j)) * g.floor.y;
            s += textureSampleCompareLevel(shadow_map, shadow_cmp, uv + o, p.z - 0.0015);
        }
    }
    return s / 9.0;
}

fn shade(world: vec3<f32>, n_in: vec3<f32>, base: vec3<f32>, emit: f32) -> vec3<f32> {
    var n = normalize(n_in);
    let v = normalize(g.eye.xyz - world);
    if (dot(n, v) < 0.0) { n = -n; }
    let l = -g.sun.xyz;
    let sh = lit(world, n);
    let diff = max(dot(n, l), 0.0) * sh;
    let sky = mix(vec3<f32>(0.10, 0.10, 0.10), vec3<f32>(0.30, 0.33, 0.38), n.z * 0.5 + 0.5);
    let h = normalize(l + v);
    let spec = pow(max(dot(n, h), 0.0), 40.0) * 0.15 * sh;
    let head = 0.10 * max(dot(n, v), 0.0);
    return base * (sky + diff * vec3<f32>(1.0, 0.96, 0.9) + head)
        + vec3<f32>(spec) + emit * vec3<f32>(0.30, 0.24, 0.02);
}

fn fog(c: vec3<f32>, world: vec3<f32>) -> vec3<f32> {
    let d = length(world - g.eye.xyz);
    let f = clamp((d - 0.4 * g.horizon.w) / (0.6 * g.horizon.w), 0.0, 1.0);
    return mix(c, g.horizon.rgb, f * f);
}

@fragment fn fs_mesh(i: VOut) -> @location(0) vec4<f32> {
    let base = pow(max(i.col.rgb, vec3<f32>(0.0)), vec3<f32>(2.2));
    return vec4<f32>(fog(shade(i.world, i.nrm, base, i.emit), i.world), i.col.a);
}

struct SkyOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) ndc: vec2<f32>,
};

@vertex fn vs_sky(@builtin(vertex_index) i: u32) -> SkyOut {
    let p = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u)) * 2.0 - 1.0;
    var o: SkyOut;
    o.clip = vec4<f32>(p, 0.0, 1.0);
    o.ndc = p;
    return o;
}

@fragment fn fs_sky(i: SkyOut) -> @location(0) vec4<f32> {
    let a = g.inv_view_proj * vec4<f32>(i.ndc, 0.0, 1.0);
    let b = g.inv_view_proj * vec4<f32>(i.ndc, 0.5, 1.0);
    let d = normalize(b.xyz / b.w - a.xyz / a.w);
    let up = mix(g.horizon.rgb, g.sky_top.rgb, pow(clamp(d.z, 0.0, 1.0), 0.5));
    let down = g.horizon.rgb * mix(1.0, 0.6, clamp(-d.z * 3.0, 0.0, 1.0));
    return vec4<f32>(select(down, up, d.z >= 0.0), 1.0);
}

struct FloorOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) world: vec3<f32>,
};

@vertex fn vs_floor(@builtin(vertex_index) i: u32) -> FloorOut {
    var c = array<vec2<f32>, 6>(
        vec2<f32>(-1.0, -1.0), vec2<f32>(1.0, -1.0), vec2<f32>(1.0, 1.0),
        vec2<f32>(-1.0, -1.0), vec2<f32>(1.0, 1.0), vec2<f32>(-1.0, 1.0));
    let w = vec3<f32>(g.eye.xy + c[i] * g.horizon.w * 1.5, g.floor.x);
    var o: FloorOut;
    o.clip = g.view_proj * vec4<f32>(w, 1.0);
    o.world = w;
    return o;
}

@fragment fn fs_floor(i: FloorOut) -> @location(0) vec4<f32> {
    // A 0.5 m checkerboard, box-filtered so it does not shimmer in the distance.
    let p = i.world.xy / 0.5;
    let w = max(fwidth(p), vec2<f32>(1e-4));
    let a = 2.0 * (abs(fract((p - 0.5 * w) * 0.5) - 0.5) - abs(fract((p + 0.5 * w) * 0.5) - 0.5)) / w;
    let chk = 0.5 - 0.5 * a.x * a.y;
    let base = mix(vec3<f32>(0.16, 0.18, 0.21), vec3<f32>(0.25, 0.28, 0.32), chk);
    let c = shade(i.world, vec3<f32>(0.0, 0.0, 1.0), base, 0.0);
    return vec4<f32>(fog(c, i.world), 1.0);
}
"#;

const SAMPLES: u32 = 4;
const SHADOW_SIZE: u32 = 2048;
pub const FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8UnormSrgb;
const DEPTH: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;

struct GpuMesh {
    vbuf: wgpu::Buffer,
    ibuf: wgpu::Buffer,
    count: u32,
}

struct Targets {
    size: [u32; 2],
    msaa: wgpu::TextureView,
    depth: wgpu::TextureView,
    resolve: wgpu::Texture,
    /// sRGB view: rendered into.
    view: wgpu::TextureView,
    /// The same pixels read as plain `Rgba8Unorm`, which is what egui shows.
    plain: wgpu::TextureView,
}

pub struct Renderer {
    meshes: Vec<GpuMesh>,
    opaque: wgpu::RenderPipeline,
    blend: wgpu::RenderPipeline,
    sky: wgpu::RenderPipeline,
    floor: wgpu::RenderPipeline,
    shadow: wgpu::RenderPipeline,
    globals: wgpu::Buffer,
    main_group: wgpu::BindGroup,
    shadow_group: wgpu::BindGroup,
    shadow_view: wgpu::TextureView,
    instances: wgpu::Buffer,
    capacity: usize,
    targets: Option<Targets>,
}

fn layouts() -> [Option<wgpu::VertexBufferLayout<'static>>; 2] {
    const V: [wgpu::VertexAttribute; 3] =
        wgpu::vertex_attr_array![0 => Float32x3, 1 => Float32x3, 2 => Float32x4];
    const I: [wgpu::VertexAttribute; 8] = wgpu::vertex_attr_array![
        3 => Float32x4, 4 => Float32x4, 5 => Float32x4, 6 => Float32x4,
        7 => Float32x4, 8 => Float32x4, 9 => Float32x4, 10 => Float32x4
    ];
    [
        Some(wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<Vertex>() as u64,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &V,
        }),
        Some(wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<Instance>() as u64,
            step_mode: wgpu::VertexStepMode::Instance,
            attributes: &I,
        }),
    ]
}

impl Renderer {
    pub fn new(device: &wgpu::Device) -> Self {
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("studio"),
            source: wgpu::ShaderSource::Wgsl(SHADER.into()),
        });
        let uniform_entry = wgpu::BindGroupLayoutEntry {
            binding: 0,
            visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let main_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("main"),
            entries: &[
                uniform_entry,
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Depth,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Comparison),
                    count: None,
                },
            ],
        });
        let shadow_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("shadow"),
            entries: &[uniform_entry],
        });
        let globals = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("globals"),
            size: std::mem::size_of::<Globals>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let shadow_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("shadow map"),
            size: wgpu::Extent3d {
                width: SHADOW_SIZE,
                height: SHADOW_SIZE,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: DEPTH,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let shadow_view = shadow_tex.create_view(&Default::default());
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("shadow"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            compare: Some(wgpu::CompareFunction::LessEqual),
            ..Default::default()
        });
        let main_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("main"),
            layout: &main_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: globals.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&shadow_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Sampler(&sampler),
                },
            ],
        });
        let shadow_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("shadow"),
            layout: &shadow_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: globals.as_entire_binding(),
            }],
        });
        let main_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("main"),
            bind_group_layouts: &[Some(&main_layout)],
            ..Default::default()
        });
        let shadow_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("shadow"),
            bind_group_layouts: &[Some(&shadow_layout)],
            ..Default::default()
        });

        let buffers = layouts();
        let pipeline = |label: &str,
                        vs: &str,
                        fs: Option<&str>,
                        bufs: &[Option<wgpu::VertexBufferLayout>],
                        depth_write: bool,
                        compare: wgpu::CompareFunction,
                        blend: Option<wgpu::BlendState>| {
            let targets = [Some(wgpu::ColorTargetState {
                format: FORMAT,
                blend,
                write_mask: wgpu::ColorWrites::ALL,
            })];
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(&main_pl),
                vertex: wgpu::VertexState {
                    module: &module,
                    entry_point: Some(vs),
                    compilation_options: Default::default(),
                    buffers: bufs,
                },
                primitive: wgpu::PrimitiveState::default(),
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: DEPTH,
                    depth_write_enabled: Some(depth_write),
                    depth_compare: Some(compare),
                    stencil: Default::default(),
                    bias: Default::default(),
                }),
                multisample: wgpu::MultisampleState {
                    count: SAMPLES,
                    ..Default::default()
                },
                fragment: fs.map(|fs| wgpu::FragmentState {
                    module: &module,
                    entry_point: Some(fs),
                    compilation_options: Default::default(),
                    targets: &targets,
                }),
                multiview_mask: None,
                cache: None,
            })
        };
        use wgpu::CompareFunction::{Always, Less};
        let opaque = pipeline(
            "opaque",
            "vs_mesh",
            Some("fs_mesh"),
            &buffers,
            true,
            Less,
            None,
        );
        let blend = pipeline(
            "blend",
            "vs_mesh",
            Some("fs_mesh"),
            &buffers,
            false,
            Less,
            Some(wgpu::BlendState::ALPHA_BLENDING),
        );
        let sky = pipeline("sky", "vs_sky", Some("fs_sky"), &[], false, Always, None);
        let floor = pipeline("floor", "vs_floor", Some("fs_floor"), &[], true, Less, None);
        let shadow = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("shadow"),
            layout: Some(&shadow_pl),
            vertex: wgpu::VertexState {
                module: &module,
                entry_point: Some("vs_shadow"),
                compilation_options: Default::default(),
                buffers: &buffers,
            },
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: Some(wgpu::DepthStencilState {
                format: DEPTH,
                depth_write_enabled: Some(true),
                depth_compare: Some(Less),
                stencil: Default::default(),
                bias: wgpu::DepthBiasState {
                    constant: 2,
                    slope_scale: 2.0,
                    clamp: 0.0,
                },
            }),
            multisample: Default::default(),
            fragment: None,
            multiview_mask: None,
            cache: None,
        });
        let capacity = 1024;
        let instances = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("instances"),
            size: (capacity * std::mem::size_of::<Instance>()) as u64,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        Self {
            meshes: Vec::new(),
            opaque,
            blend,
            sky,
            floor,
            shadow,
            globals,
            main_group,
            shadow_group,
            shadow_view,
            instances,
            capacity,
            targets: None,
        }
    }

    /// Upload a mesh; returns its id for `Draw::mesh`.
    pub fn add_mesh(&mut self, device: &wgpu::Device, m: &MeshData) -> usize {
        let (verts, idx) = if m.idx.is_empty() {
            // Nothing to draw: a degenerate triangle keeps the buffers non-empty.
            (vec![Vertex::default(); 3], vec![0, 1, 2])
        } else {
            (m.verts.clone(), m.idx.clone())
        };
        let vbuf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("mesh vertices"),
            contents: bytemuck::cast_slice(&verts),
            usage: wgpu::BufferUsages::VERTEX,
        });
        let ibuf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("mesh indices"),
            contents: bytemuck::cast_slice(&idx),
            usage: wgpu::BufferUsages::INDEX,
        });
        self.meshes.push(GpuMesh {
            vbuf,
            ibuf,
            count: idx.len() as u32,
        });
        self.meshes.len() - 1
    }

    /// The finished picture (after `render`), as egui wants it (`Rgba8Unorm`).
    pub fn view(&self) -> Option<&wgpu::TextureView> {
        self.targets.as_ref().map(|t| &t.plain)
    }

    /// The view and projection matrices for `view` at this aspect ratio.
    pub fn matrices(view: &View, aspect: f32) -> (M4, M4) {
        let dist = dot3(sub3(view.target, view.eye), sub3(view.target, view.eye)).sqrt();
        let near = (dist * 0.01).clamp(0.005, 0.1);
        let far = (dist * 50.0).max(100.0);
        (
            look_at(view.eye, view.target, view.up),
            perspective(view.fovy, aspect, near, far),
        )
    }

    /// Draw a frame into the texture of size `size` (physical pixels). Returns true if the
    /// texture was (re)created, so whoever shows it must take the new one.
    pub fn render(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        view: &View,
        draws: &[Draw],
        size: [u32; 2],
    ) -> bool {
        let size = [size[0].max(1), size[1].max(1)];
        let recreated = self.targets.as_ref().is_none_or(|t| t.size != size);
        if recreated {
            self.targets = Some(make_targets(device, size));
        }

        // ---- Uniforms ----
        let aspect = size[0] as f32 / size[1] as f32;
        let (v, p) = Self::matrices(view, aspect);
        let view_proj = mul(&p, &v);
        let dist = dot3(sub3(view.target, view.eye), sub3(view.target, view.eye)).sqrt();
        let sun = norm3([-0.35, -0.25, -1.0]);
        // The shadow map covers a square around what the camera looks at.
        let r = (dist * 1.2).clamp(2.0, 40.0);
        let c = view.target;
        let from = [
            c[0] - sun[0] * 3.0 * r,
            c[1] - sun[1] * 3.0 * r,
            c[2] - sun[2] * 3.0 * r,
        ];
        let light_vp = mul(&ortho(r, 0.0, 6.0 * r), &look_at(from, c, [0.0, 1.0, 0.0]));
        let fade = (dist * 25.0).clamp(30.0, 400.0);
        let g = Globals {
            view_proj,
            light_vp,
            inv_view_proj: inverse(&view_proj),
            eye: [view.eye[0], view.eye[1], view.eye[2], 1.0],
            sun: [sun[0], sun[1], sun[2], if view.shadows { 1.0 } else { 0.0 }],
            floor: [
                view.floor.unwrap_or(0.0),
                1.0 / SHADOW_SIZE as f32,
                0.0,
                0.0,
            ],
            sky_top: [0.16, 0.27, 0.45, 1.0],
            horizon: [0.52, 0.58, 0.66, fade],
        };
        queue.write_buffer(&self.globals, 0, bytemuck::bytes_of(&g));

        // ---- Instances: opaque grouped by mesh, then see-through ones far to near ----
        let mut opaque: Vec<&Draw> = draws.iter().filter(|d| d.inst.color[3] >= 0.99).collect();
        opaque.sort_by_key(|d| d.mesh);
        let mut clear: Vec<&Draw> = draws.iter().filter(|d| d.inst.color[3] < 0.99).collect();
        let depth = |d: &Draw| {
            let t = d.inst.model[3];
            let e = view.eye;
            (t[0] - e[0]).powi(2) + (t[1] - e[1]).powi(2) + (t[2] - e[2]).powi(2)
        };
        clear.sort_by(|a, b| depth(b).total_cmp(&depth(a)));
        let all: Vec<Instance> = opaque.iter().chain(&clear).map(|d| d.inst).collect();
        if all.len() > self.capacity {
            self.capacity = all.len().next_power_of_two();
            self.instances = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("instances"),
                size: (self.capacity * std::mem::size_of::<Instance>()) as u64,
                usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
        }
        if !all.is_empty() {
            queue.write_buffer(&self.instances, 0, bytemuck::cast_slice(&all));
        }
        // Runs of the same mesh among the opaque ones.
        let mut runs: Vec<(usize, u32, u32)> = Vec::new();
        for (k, d) in opaque.iter().enumerate() {
            match runs.last_mut() {
                Some((m, _, end)) if *m == d.mesh => *end = k as u32 + 1,
                _ => runs.push((d.mesh, k as u32, k as u32 + 1)),
            }
        }

        let mut enc = device.create_command_encoder(&Default::default());
        if view.shadows {
            let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("shadow"),
                color_attachments: &[],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &self.shadow_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                ..Default::default()
            });
            pass.set_pipeline(&self.shadow);
            pass.set_bind_group(0, &self.shadow_group, &[]);
            pass.set_vertex_buffer(1, self.instances.slice(..));
            for &(m, a, b) in &runs {
                let mesh = &self.meshes[m];
                pass.set_vertex_buffer(0, mesh.vbuf.slice(..));
                pass.set_index_buffer(mesh.ibuf.slice(..), wgpu::IndexFormat::Uint32);
                pass.draw_indexed(0..mesh.count, 0, a..b);
            }
        }
        {
            let t = self.targets.as_ref().unwrap();
            let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("main"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &t.msaa,
                    resolve_target: Some(&t.view),
                    depth_slice: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Discard,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &t.depth,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Discard,
                    }),
                    stencil_ops: None,
                }),
                ..Default::default()
            });
            pass.set_bind_group(0, &self.main_group, &[]);
            pass.set_pipeline(&self.sky);
            pass.draw(0..3, 0..1);
            if view.floor.is_some() {
                pass.set_pipeline(&self.floor);
                pass.draw(0..6, 0..1);
            }
            pass.set_pipeline(&self.opaque);
            pass.set_vertex_buffer(1, self.instances.slice(..));
            for &(m, a, b) in &runs {
                let mesh = &self.meshes[m];
                pass.set_vertex_buffer(0, mesh.vbuf.slice(..));
                pass.set_index_buffer(mesh.ibuf.slice(..), wgpu::IndexFormat::Uint32);
                pass.draw_indexed(0..mesh.count, 0, a..b);
            }
            pass.set_pipeline(&self.blend);
            for (k, d) in clear.iter().enumerate() {
                let mesh = &self.meshes[d.mesh];
                let i = (opaque.len() + k) as u32;
                pass.set_vertex_buffer(0, mesh.vbuf.slice(..));
                pass.set_index_buffer(mesh.ibuf.slice(..), wgpu::IndexFormat::Uint32);
                pass.draw_indexed(0..mesh.count, 0, i..i + 1);
            }
        }
        queue.submit([enc.finish()]);
        recreated
    }

    /// The last frame as RGBA bytes, rows top to bottom (for screenshots and tests).
    pub fn read_pixels(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) -> Option<(u32, u32, Vec<u8>)> {
        let t = self.targets.as_ref()?;
        let [w, h] = t.size;
        let row = (4 * w).div_ceil(256) * 256;
        let buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("readback"),
            size: (row * h) as u64,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut enc = device.create_command_encoder(&Default::default());
        enc.copy_texture_to_buffer(
            t.resolve.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &buf,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(row),
                    rows_per_image: Some(h),
                },
            },
            wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
        );
        queue.submit([enc.finish()]);
        let slice = buf.slice(..);
        slice.map_async(wgpu::MapMode::Read, |_| {});
        device.poll(wgpu::PollType::wait_indefinitely()).ok()?;
        let data = slice.get_mapped_range().ok()?;
        let mut out = Vec::with_capacity((4 * w * h) as usize);
        for y in 0..h as usize {
            let start = y * row as usize;
            out.extend_from_slice(&data[start..start + 4 * w as usize]);
        }
        Some((w, h, out))
    }
}

fn make_targets(device: &wgpu::Device, size: [u32; 2]) -> Targets {
    let tex = |label, format, samples, usage, view_formats: &[wgpu::TextureFormat]| {
        device.create_texture(&wgpu::TextureDescriptor {
            label: Some(label),
            size: wgpu::Extent3d {
                width: size[0],
                height: size[1],
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: samples,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage,
            view_formats,
        })
    };
    use wgpu::TextureUsages as U;
    let plain = wgpu::TextureFormat::Rgba8Unorm;
    let msaa = tex("msaa", FORMAT, SAMPLES, U::RENDER_ATTACHMENT, &[]);
    let depth = tex("depth", DEPTH, SAMPLES, U::RENDER_ATTACHMENT, &[]);
    let resolve = tex(
        "picture",
        FORMAT,
        1,
        U::RENDER_ATTACHMENT | U::TEXTURE_BINDING | U::COPY_SRC,
        &[plain],
    );
    Targets {
        size,
        msaa: msaa.create_view(&Default::default()),
        depth: depth.create_view(&Default::default()),
        view: resolve.create_view(&Default::default()),
        plain: resolve.create_view(&wgpu::TextureViewDescriptor {
            format: Some(plain),
            ..Default::default()
        }),
        resolve,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn inverse_undoes_a_projection() {
        let m = mul(
            &perspective(0.8, 1.5, 0.05, 100.0),
            &look_at([3.0, -2.0, 1.5], [0.0, 0.0, 0.3], [0.0, 0.0, 1.0]),
        );
        let i = mul(&inverse(&m), &m);
        for (c, col) in i.iter().enumerate() {
            for (r, x) in col.iter().enumerate() {
                assert!((x - if c == r { 1.0 } else { 0.0 }).abs() < 1e-4, "{i:?}");
            }
        }
    }

    #[test]
    fn instance_matrix_rotates_then_scales() {
        // 90° about z: the local x axis (scaled by 2) points along world y.
        let h = std::f64::consts::FRAC_1_SQRT_2;
        let i = Instance::new([1.0, 0.0, 0.0], [h, 0.0, 0.0, h], [2.0, 1.0, 1.0], [1.0; 4]);
        let x = i.model[0];
        assert!((x[0]).abs() < 1e-6 && (x[1] - 2.0).abs() < 1e-6);
        assert_eq!(i.model[3], [1.0, 0.0, 0.0, 1.0]);
        // Normals scale the other way.
        assert!((i.normal[0][1] - 0.5).abs() < 1e-6);
    }
}
