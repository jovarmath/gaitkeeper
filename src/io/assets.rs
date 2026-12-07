//! **Coming soon** (feature `planned`): files from memory (MuJoCo's virtual file system,
//! `mjVFS`, and its asset cache). Load an MJCF whose meshes, heightfields and textures are
//! bytes you already have (from an archive, a network, an embedded build) rather than
//! files on disk; loaded meshes are cached across loads of the same model.

use crate::io::mjcf::{Mjcf, MjcfOptions};

/// Files by path.
#[derive(Debug, Clone, Default)]
pub struct Assets {
    files: std::collections::HashMap<String, Vec<u8>>,
}

#[allow(unused_variables)]
impl Assets {
    /// **Coming soon.**
    pub fn add(&mut self, path: &str, bytes: Vec<u8>) {
        let _ = &self.files;
        crate::planned::not_yet("Assets::add")
    }
    /// **Coming soon.** Every file under a directory, by path relative to it.
    pub fn add_dir(&mut self, dir: &std::path::Path) -> Result<(), String> {
        crate::planned::not_yet("Assets::add_dir")
    }
    /// **Coming soon.**
    pub fn remove(&mut self, path: &str) -> bool {
        crate::planned::not_yet("Assets::remove")
    }
    /// **Coming soon.**
    pub fn contains(&self, path: &str) -> bool {
        crate::planned::not_yet("Assets::contains")
    }
}

/// **Coming soon.** Load MJCF whose referenced files come from `assets` (then disk).
pub fn load_mjcf_with_assets(
    xml: &str,
    assets: &Assets,
    opts: &MjcfOptions,
) -> Result<Mjcf, String> {
    let _ = (xml, assets, opts);
    crate::planned::not_yet("load_mjcf_with_assets")
}
