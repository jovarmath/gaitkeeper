//! MuJoCo's heightfields (`<hfield>`): an elevation grid for the constraint solver,
//! collided exactly as MuJoCo does it (each grid cell is two triangular prisms reaching
//! down to the base, each tested with GJK/EPA), and hit by rays.
//!
//! The grid spans `[-size[0], size[0]] × [-size[1], size[1]]` around the geom origin, in
//! the geom frame (it may be rotated and placed on any body). Sample `(r, c)` is at
//! `x = -size[0] + 2·size[0]·c/(ncol-1)`, `y = -size[1] + 2·size[1]·r/(nrow-1)`, height
//! `data[r·ncol + c] · size[2]`; data is scaled to [0, 1] like MuJoCo does. Below the
//! surface the solid reaches down to `-size[3]`.
//!
//! ```
//! use gaitkeeper::collision::hfield::HField;
//! // A 3×3 grid, 2 m × 2 m, with a 0.5 m bump in the middle.
//! let h = HField::new("bump", 3, 3, [1.0, 1.0, 0.5, 0.1],
//!     vec![0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0]).unwrap();
//! assert_eq!(h.sample(1, 1), 0.5);
//! ```

use crate::math::Vec3;
use std::path::Path;

/// A heightfield asset (see the module docs).
#[derive(Debug, Clone, PartialEq)]
pub struct HField {
    pub name: String,
    pub nrow: usize,
    pub ncol: usize,
    /// Half extent along x and y, height of the top, depth of the base (MuJoCo's `size`).
    pub size: [f64; 4],
    /// Elevations in [0, 1], row by row (row 0 at y = `−size[1]`).
    pub data: Vec<f32>,
}

impl HField {
    /// A heightfield from `nrow × ncol` raw elevations (row 0 at y = `−size[1]`); they are
    /// scaled to [0, 1] in single precision, as MuJoCo does.
    pub fn new(
        name: &str,
        nrow: usize,
        ncol: usize,
        size: [f64; 4],
        mut data: Vec<f32>,
    ) -> Result<Self, String> {
        if nrow < 2 || ncol < 2 {
            return Err(format!(
                "hfield '{name}': needs at least 2 rows and 2 columns"
            ));
        }
        if data.len() != nrow * ncol {
            return Err(format!(
                "hfield '{name}': elevation data must have nrow·ncol values"
            ));
        }
        if size.iter().any(|&s| s.is_nan() || s <= 0.0) {
            return Err(format!("hfield '{name}': all 4 sizes must be positive"));
        }
        let (mut emin, mut emax) = (1e10f32, -1e10f32);
        for &e in &data {
            emin = emin.min(e);
            emax = emax.max(e);
        }
        if emin > emax {
            return Err(format!("hfield '{name}': invalid elevation data"));
        }
        for e in &mut data {
            *e -= emin;
            if (emax - emin) as f64 > 1e-14 {
                *e /= emax - emin;
            }
        }
        Ok(HField {
            name: name.to_string(),
            nrow,
            ncol,
            size,
            data,
        })
    }

    /// Read MuJoCo's binary heightfield file: `nrow`, `ncol` (int32), then `nrow·ncol`
    /// float32 elevations, little-endian.
    pub fn load_custom(path: &Path) -> Result<(usize, usize, Vec<f32>), String> {
        let b = std::fs::read(path).map_err(|e| format!("cannot read {}: {e}", path.display()))?;
        if b.len() < 8 {
            return Err(format!("{}: missing header", path.display()));
        }
        let int = |o: usize| i32::from_le_bytes([b[o], b[o + 1], b[o + 2], b[o + 3]]);
        let (nrow, ncol) = (int(0), int(4));
        if nrow < 2 || ncol < 2 {
            return Err(format!(
                "{}: needs at least 2 rows and columns",
                path.display()
            ));
        }
        let n = nrow as usize * ncol as usize;
        if b.len() != 8 + 4 * n {
            return Err(format!("{}: unexpected file size", path.display()));
        }
        let data = (0..n)
            .map(|i| {
                let o = 8 + 4 * i;
                f32::from_le_bytes([b[o], b[o + 1], b[o + 2], b[o + 3]])
            })
            .collect();
        Ok((nrow as usize, ncol as usize, data))
    }

    /// Read a PNG as elevations, as MuJoCo: 8-bit grey (from colour images, the red channel,
    /// as lodepng converts; 16-bit samples keep their high byte), the image's first row as
    /// the last heightfield row.
    pub fn load_png(path: &Path) -> Result<(usize, usize, Vec<f32>), String> {
        let err = |e: &dyn std::fmt::Display| format!("{}: {e}", path.display());
        let file = std::fs::File::open(path).map_err(|e| err(&e))?;
        let mut dec = png::Decoder::new(std::io::BufReader::new(file));
        dec.set_transformations(png::Transformations::EXPAND | png::Transformations::STRIP_16);
        let mut reader = dec.read_info().map_err(|e| err(&e))?;
        let mut buf = vec![
            0;
            reader
                .output_buffer_size()
                .ok_or_else(|| err(&"too large"))?
        ];
        let info = reader.next_frame(&mut buf).map_err(|e| err(&e))?;
        let (ncol, nrow) = (info.width as usize, info.height as usize);
        if nrow < 2 || ncol < 2 {
            return Err(err(&"needs at least 2 rows and columns"));
        }
        let channels = info.color_type.samples();
        let mut data = Vec::with_capacity(nrow * ncol);
        for r in 0..nrow {
            let row = &buf[(nrow - 1 - r) * info.line_size..];
            data.extend((0..ncol).map(|c| row[c * channels] as f32));
        }
        Ok((nrow, ncol, data))
    }

    /// Height of sample `(r, c)` above the geom origin.
    pub fn sample(&self, r: usize, c: usize) -> f64 {
        self.data[r * self.ncol + c] as f64 * self.size[2]
    }

    /// Prism `id` (2 per cell: `(r·(ncol−1) + c)·2 + tri`) in the geom frame: three base
    /// corners at `−size[3]`, then the three top corners, counter-clockwise from above
    /// (MuJoCo's `mjc_initHFieldPrism`).
    pub fn prism(&self, id: usize) -> [Vec3; 6] {
        let (nr, nc) = (self.nrow - 1, self.ncol - 1);
        let (cell, tri) = (id / 2, id % 2);
        let (r, c) = (cell / nc, cell % nc);
        let dx = (2.0 * self.size[0]) / nc as f64;
        let dy = (2.0 * self.size[1]) / nr as f64;
        let gc = [c, c + tri, c + 1];
        let gr = [r + 1 - tri, r, r + 1];
        let mut p = [[0.0; 3]; 6];
        for k in 0..3 {
            let x = dx * gc[k] as f64 - self.size[0];
            let y = dy * gr[k] as f64 - self.size[1];
            let z = self.data[gr[k] * (nc + 1) + gc[k]] as f64 * self.size[2];
            p[k] = [x, y, -self.size[3]];
            p[3 + k] = [x, y, z];
        }
        p
    }

    /// Which of cell `(r, c)`'s two prisms reach up to `zmin` (bit 0: first, bit 1:
    /// second; MuJoCo's `mjc_hfieldCellMask`).
    pub(crate) fn cell_mask(&self, r: usize, c: usize, zmin: f64) -> u8 {
        let h = |r: usize, c: usize| self.sample(r, c);
        let (h00, h10, h01, h11) = (h(r, c), h(r + 1, c), h(r, c + 1), h(r + 1, c + 1));
        let mut mask = 0;
        if !(h10 < zmin && h00 < zmin && h11 < zmin) {
            mask |= 1;
        }
        if !(h00 < zmin && h01 < zmin && h11 < zmin) {
            mask |= 2;
        }
        mask
    }

    /// Cells `[rmin, rmax) × [cmin, cmax)` under a box `aamm` (min x, y, z, max x, y, z)
    /// in the geom frame, or `None` if it misses the heightfield.
    pub(crate) fn subgrid(&self, aamm: [f64; 6]) -> Option<[usize; 4]> {
        let s = self.size;
        let (nr, nc) = ((self.nrow - 1) as f64, (self.ncol - 1) as f64);
        if aamm[0] > s[0]
            || aamm[3] < -s[0]
            || aamm[1] > s[1]
            || aamm[4] < -s[1]
            || aamm[2] > s[2]
            || aamm[5] < -s[3]
        {
            return None;
        }
        let mut cmin = 0f64.max(((aamm[0] + s[0]) / (2.0 * s[0]) * nc).floor()) as usize;
        let mut cmax = nc.min(((aamm[3] + s[0]) / (2.0 * s[0]) * nc).ceil()) as usize;
        let mut rmin = 0f64.max(((aamm[1] + s[1]) / (2.0 * s[1]) * nr).floor()) as usize;
        let mut rmax = nr.min(((aamm[4] + s[1]) / (2.0 * s[1]) * nr).ceil()) as usize;
        if cmin == cmax {
            cmin = cmin.saturating_sub(1);
            if (cmax as f64) < nc {
                cmax += 1;
            }
        }
        if rmin == rmax {
            rmin = rmin.saturating_sub(1);
            if (rmax as f64) < nr {
                rmax += 1;
            }
        }
        Some([rmin, rmax, cmin, cmax])
    }

    /// Radius of a sphere around the geom origin holding the whole heightfield.
    pub fn rbound(&self) -> f64 {
        let s = self.size;
        let z = s[2].max(s[3]);
        (s[0] * s[0] + s[1] * s[1] + z * z).sqrt()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn data_is_normalized_and_prisms_tile_the_grid() {
        let h = HField::new(
            "h",
            2,
            3,
            [1.0, 0.5, 2.0, 0.1],
            vec![1.0, 2.0, 3.0, 3.0, 5.0, 1.0],
        )
        .unwrap();
        assert_eq!(h.data, vec![0.0, 0.25, 0.5, 0.5, 1.0, 0.0]);
        // Cell (0, 0), first prism: corners (c, r) = (0, 1), (0, 0), (1, 1).
        let p = h.prism(0);
        assert_eq!(p[3], [-1.0, 0.5, 1.0]);
        assert_eq!(p[4], [-1.0, -0.5, 0.0]);
        assert_eq!(p[5], [0.0, 0.5, 2.0]);
        assert_eq!(p[0][2], -0.1);
        // Second prism of cell (0, 1): (c, r) = (1, 0), (2, 0), (2, 1).
        let q = h.prism(3);
        assert_eq!(q[3], [0.0, -0.5, 0.5]);
        assert_eq!(q[4], [1.0, -0.5, 1.0]);
        assert_eq!(q[5], [1.0, 0.5, 0.0]);
    }

    #[test]
    fn a_mesh_block_rests_on_a_sloped_heightfield() {
        use crate::{BodyDesc, Data, JointKind, Model, Solver, WORLD, step};
        let mut m = Model::new(0.002);
        m.solver = Solver::Constraint(Default::default());
        // Rising along x: z = 0.2·(x + 1) over x ∈ [-1, 1], in 5 cm cells (one contact per
        // prism: cells should be smaller than what rests on them, as in MuJoCo).
        let data = (0..41 * 41).map(|i| (i % 41) as f32).collect();
        let slope = HField::new("slope", 41, 41, [1.0, 1.0, 0.4, 0.1], data).unwrap();
        m.add_hfield(WORLD, [0.0; 3], [1.0, 0.0, 0.0, 0.0], slope);
        let mut v = Vec::new();
        for k in 0..8 {
            for b in 0..3 {
                v.push(if k >> b & 1 == 1 { 0.05 } else { -0.05 });
            }
        }
        let cube =
            crate::collision::mesh::ConvexMesh::compile("cube", &v, &[], &Default::default())
                .unwrap();
        let b = m.add_body(
            "block",
            WORLD,
            BodyDesc {
                mass: 0.5,
                inertia: [0.0008; 3],
                ..Default::default()
            },
        );
        m.add_joint(b, JointKind::Free, [0.0, 0.0, 1.0]);
        m.add_mesh(b, [0.0; 3], [1.0, 0.0, 0.0, 0.0], cube, 0.01);
        m.qpos0[..3].copy_from_slice(&[0.012, 0.013, 0.4]);
        let mut d = Data::new(&m);
        for _ in 0..1500 {
            step(&m, &mut d);
        }
        // Friction 1 holds it on a 0.2 slope: resting flat on the surface (sunk in a few
        // millimetres, as soft contacts do), not sliding.
        let p = d.xpos[b];
        let want = 0.2 * (p[0] + 1.0) + 0.05 / (0.2f64.atan()).cos();
        assert!((p[2] - want).abs() < 5e-3, "z = {} (want {want})", p[2]);
        assert!(d.qvel.iter().all(|x| x.abs() < 1e-2), "{:?}", d.qvel);
        // A ray straight down beside it hits the slope.
        let hit =
            crate::physics::ray::cast(&m, &d, [0.5, 0.0, 1.0], [0.0, 0.0, -1.0], None).unwrap();
        assert!((hit.dist - 0.7).abs() < 1e-9, "{}", hit.dist);
    }

    #[test]
    fn binary_file_round_trip() {
        let path = std::env::temp_dir().join(format!("gk_hfield_{}.bin", std::process::id()));
        let mut b = Vec::new();
        b.extend(2i32.to_le_bytes());
        b.extend(2i32.to_le_bytes());
        for x in [0.0f32, 1.0, 2.0, 4.0] {
            b.extend(x.to_le_bytes());
        }
        std::fs::write(&path, b).unwrap();
        let (nr, nc, d) = HField::load_custom(&path).unwrap();
        std::fs::remove_file(&path).ok();
        assert_eq!((nr, nc), (2, 2));
        let h = HField::new("f", nr, nc, [1.0; 4], d).unwrap();
        assert_eq!(h.data, vec![0.0, 0.25, 0.5, 1.0]);
    }
}
