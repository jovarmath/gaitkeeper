//! Point clouds to files other tools read: PCD (PCL, ROS, Open3D, CloudCompare), KITTI's
//! velodyne `.bin` (LiDAR odometry and SLAM benchmarks), and PLY (MeshLab, Blender).
//!
//! ```no_run
//! # use gaitkeeper::nav::lidar::Scan;
//! # fn f(scan: &Scan) -> std::io::Result<()> {
//! use gaitkeeper::nav::export::{write_kitti_bin, write_pcd, write_ply};
//! write_pcd("scan_000.pcd", &scan.points())?;        // sensor frame: intensity, ring, time
//! write_kitti_bin("000000.bin", &scan.points())?;
//! write_ply("world.ply", &scan.points_world())?;     // the deskewed truth
//! # Ok(()) }
//! ```

use crate::math::Vec3;
use crate::nav::lidar::Point;
use std::io::Write;

/// A binary PCD file with fields `x y z intensity ring time` (as a Velodyne driver's
/// `PointXYZIRT`).
pub fn write_pcd(path: impl AsRef<std::path::Path>, points: &[Point]) -> std::io::Result<()> {
    let mut f = std::io::BufWriter::new(std::fs::File::create(path)?);
    write!(
        f,
        "# .PCD v0.7 - Point Cloud Data file format\nVERSION 0.7\nFIELDS x y z intensity ring time\n\
         SIZE 4 4 4 4 2 4\nTYPE F F F F U F\nCOUNT 1 1 1 1 1 1\nWIDTH {n}\nHEIGHT 1\n\
         VIEWPOINT 0 0 0 1 0 0 0\nPOINTS {n}\nDATA binary\n",
        n = points.len()
    )?;
    for p in points {
        for x in p.xyz {
            f.write_all(&(x as f32).to_le_bytes())?;
        }
        f.write_all(&p.intensity.to_le_bytes())?;
        f.write_all(&p.ring.to_le_bytes())?;
        f.write_all(&p.time.to_le_bytes())?;
    }
    f.flush()
}

/// KITTI's velodyne format: `x y z reflectance` as little-endian `f32`, no header
/// (reflectance: the point's intensity).
pub fn write_kitti_bin(path: impl AsRef<std::path::Path>, points: &[Point]) -> std::io::Result<()> {
    let mut f = std::io::BufWriter::new(std::fs::File::create(path)?);
    for p in points {
        for x in p.xyz {
            f.write_all(&(x as f32).to_le_bytes())?;
        }
        f.write_all(&p.intensity.to_le_bytes())?;
    }
    f.flush()
}

/// An ASCII PLY file of bare points.
pub fn write_ply(path: impl AsRef<std::path::Path>, points: &[Vec3]) -> std::io::Result<()> {
    let mut f = std::io::BufWriter::new(std::fs::File::create(path)?);
    write!(
        f,
        "ply\nformat ascii 1.0\nelement vertex {}\nproperty float x\nproperty float y\n\
         property float z\nend_header\n",
        points.len()
    )?;
    for p in points {
        writeln!(f, "{} {} {}", p[0] as f32, p[1] as f32, p[2] as f32)?;
    }
    f.flush()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn files_hold_the_points() {
        let dir = std::env::temp_dir().join(format!("gk_export_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let pts = [
            Point {
                xyz: [1.0, 2.0, 3.0],
                ring: 7,
                time: 0.05,
                body: 0,
                intensity: 0.5,
            },
            Point {
                xyz: [-1.5, 0.0, 0.25],
                ring: 0,
                time: 0.0,
                body: 0,
                intensity: 0.25,
            },
        ];
        write_pcd(dir.join("a.pcd"), &pts).unwrap();
        let b = std::fs::read(dir.join("a.pcd")).unwrap();
        let head = b.windows(12).position(|w| w == b"DATA binary\n").unwrap() + 12;
        assert_eq!(b.len() - head, 2 * 22);
        let f = |o: usize| f32::from_le_bytes(b[head + o..head + o + 4].try_into().unwrap());
        assert_eq!((f(0), f(4), f(8)), (1.0, 2.0, 3.0));
        assert_eq!(f(12), 0.5);
        assert_eq!(u16::from_le_bytes([b[head + 16], b[head + 17]]), 7);
        assert_eq!(f(18), 0.05);

        write_kitti_bin(dir.join("a.bin"), &pts).unwrap();
        let k = std::fs::read(dir.join("a.bin")).unwrap();
        assert_eq!(k.len(), 32);
        assert_eq!(f32::from_le_bytes(k[16..20].try_into().unwrap()), -1.5);
        assert_eq!(f32::from_le_bytes(k[28..32].try_into().unwrap()), 0.25);

        write_ply(dir.join("a.ply"), &[[1.0, 2.0, 3.0]]).unwrap();
        let p = std::fs::read_to_string(dir.join("a.ply")).unwrap();
        assert!(p.contains("element vertex 1") && p.ends_with("1 2 3\n"));
        std::fs::remove_dir_all(dir).ok();
    }
}
