//! Colour pictures from the model's cameras (`physics::camera`), drawn off screen by the
//! studio's renderer: the same shapes, colours, sky, floor and shadows as the app shows.
//! Needs a GPU (Vulkan, Metal or DX12) but no window. For depth and segmentation without a
//! GPU, see `physics::camera::depth_image`.
//!
//! ```no_run
//! use gaitkeeper::{Data, forward, ui::camera::ColorCamera};
//! # let model = gaitkeeper::models::quadruped(1e-3);
//! # let cam = 0;
//! let mut data = Data::new(&model);
//! forward(&model, &mut data);
//! let mut camera = ColorCamera::new(&model)?;
//! let img = camera.render(&model, &data, cam, 160, 120);
//! assert_eq!(img.rgb.len(), 160 * 120 * 3);
//! img.save_png("view.png")?;
//! # Ok::<(), String>(())
//! ```

use crate::physics::camera::camera_pose;
use crate::ui::studio::look::{self, Meshes, Part};
use crate::ui::studio::render::{Renderer, View};
use crate::{Data, Model, math::quat_rotate};
use eframe::wgpu;

/// An RGB picture, rows top to bottom.
#[derive(Debug, Clone, PartialEq)]
pub struct RgbImage {
    pub width: usize,
    pub height: usize,
    /// 3 bytes (red, green, blue) per pixel.
    pub rgb: Vec<u8>,
}

impl RgbImage {
    /// The colour at column `x`, row `y` (0 = top).
    pub fn at(&self, x: usize, y: usize) -> [u8; 3] {
        let k = 3 * (y * self.width + x);
        [self.rgb[k], self.rgb[k + 1], self.rgb[k + 2]]
    }

    pub fn save_png(&self, path: &str) -> Result<(), String> {
        let file = std::fs::File::create(path).map_err(|e| format!("{path}: {e}"))?;
        let mut enc = png::Encoder::new(
            std::io::BufWriter::new(file),
            self.width as u32,
            self.height as u32,
        );
        enc.set_color(png::ColorType::Rgb);
        enc.set_depth(png::BitDepth::Eight);
        enc.write_header()
            .and_then(|mut w| w.write_image_data(&self.rgb))
            .map_err(|e| format!("{path}: {e}"))
    }
}

/// Renders the cameras of one model (keep it: it holds the GPU and the model's meshes).
pub struct ColorCamera {
    device: wgpu::Device,
    queue: wgpu::Queue,
    renderer: Renderer,
    meshes: Meshes,
    parts: Vec<Part>,
    /// Shadows (on by default; off is a little faster).
    pub shadows: bool,
}

impl ColorCamera {
    /// Set up the GPU and the meshes of `model`'s shapes.
    pub fn new(model: &Model) -> Result<Self, String> {
        let instance = wgpu::Instance::default();
        let adapter = pollster::block_on(instance.request_adapter(&Default::default()))
            .map_err(|e| format!("no GPU adapter: {e}"))?;
        let (device, queue) = pollster::block_on(adapter.request_device(&Default::default()))
            .map_err(|e| format!("no GPU device: {e}"))?;
        let mut renderer = Renderer::new(&device);
        let mut meshes = Meshes::default();
        let parts = look::parts(model, &mut meshes, &mut renderer, &device);
        Ok(Self {
            device,
            queue,
            renderer,
            meshes,
            parts,
            shadows: true,
        })
    }

    /// Warnings about shapes that could not be drawn (e.g. unreadable mesh files).
    pub fn warnings(&mut self) -> Vec<String> {
        std::mem::take(&mut self.meshes.warnings)
    }

    /// What camera `cam` sees at `data`'s positions (after `forward` or `step`), `width ×
    /// height` pixels (square). The camera's own body is drawn too (MuJoCo's way), so put
    /// cameras outside their body's shapes.
    pub fn render(
        &mut self,
        model: &Model,
        data: &Data,
        cam: usize,
        width: usize,
        height: usize,
    ) -> RgbImage {
        let (pos, quat) = camera_pose(model, data, cam);
        let f = quat_rotate(quat, [0.0, 0.0, -1.0]);
        let up = quat_rotate(quat, [0.0, 1.0, 0.0]);
        let p32 = |v: [f64; 3]| v.map(|x| x as f32);
        let view = View {
            eye: p32(pos),
            target: p32([pos[0] + f[0], pos[1] + f[1], pos[2] + f[2]]),
            up: p32(up),
            fovy: (model.cameras.fovy[cam] as f32).to_radians(),
            floor: model.ground.map(|g| g.height as f32),
            shadows: self.shadows,
        };
        let draws = look::draws(&self.parts, &data.xpos, &data.xquat, false, None);
        let size = [width.max(1) as u32, height.max(1) as u32];
        self.renderer
            .render(&self.device, &self.queue, &view, &draws, size);
        let (w, h, rgba) = self
            .renderer
            .read_pixels(&self.device, &self.queue)
            .expect("the picture was just drawn");
        let rgb = rgba
            .as_chunks::<4>()
            .0
            .iter()
            .flat_map(|p| [p[0], p[1], p[2]])
            .collect();
        RgbImage {
            width: w as usize,
            height: h as usize,
            rgb,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::io::mjcf::{MjcfOptions, load_mjcf};
    use crate::physics::camera::depth_image;

    #[test]
    fn colour_and_depth_agree_on_where_a_red_box_is() {
        let xml = r#"<mujoco><worldbody>
            <geom type="plane" size="0 0 0.1"/>
            <camera name="top" pos="0 0 3" fovy="60"/>
            <body pos="0.6 0.3 0.2"><freejoint/>
              <geom type="box" size="0.25 0.2 0.2" rgba="0.9 0.1 0.1 1"/></body>
        </worldbody></mujoco>"#;
        let model = load_mjcf(xml, None, &MjcfOptions::default()).unwrap().model;
        let mut data = Data::new(&model);
        crate::forward(&model, &mut data);
        let mut cam = match ColorCamera::new(&model) {
            Ok(c) => c,
            Err(e) => {
                eprintln!("skipped: {e}");
                return;
            }
        };
        let (w, h) = (64, 48);
        let img = cam.render(&model, &data, 0, w, h);
        assert_eq!((img.width, img.height, img.rgb.len()), (w, h, w * h * 3));
        let seg = depth_image(&model, &data, 0, w, h);
        let red = |p: [u8; 3]| p[0] as i32 > p[1] as i32 + 60 && p[0] as i32 > p[2] as i32 + 60;
        let (mut agree, mut box_px) = (0, 0);
        for y in 0..h {
            for x in 0..w {
                let on_box = seg.body[y * w + x] == 1;
                box_px += on_box as usize;
                agree += (on_box == red(img.at(x, y))) as usize;
            }
        }
        // All but the anti-aliased edge pixels.
        // The 0.5 × 0.4 m top at 2.6 m: 16 px/m, about 51 pixels, plus a side face.
        assert!(box_px > 40, "{box_px} box pixels");
        assert!(
            agree * 100 >= 97 * w * h,
            "{agree} of {} pixels agree",
            w * h
        );
    }
}
