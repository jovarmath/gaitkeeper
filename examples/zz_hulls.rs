fn main() {
    for p in std::env::args().skip(1) {
        let Ok(mj) =
            gaitkeeper::io::mjcf::load_mjcf_file(&p, &gaitkeeper::io::mjcf::MjcfOptions::default())
        else {
            continue;
        };
        let mut seen = std::collections::BTreeMap::new();
        for s in &mj.model.geoms.shape {
            if let gaitkeeper::physics::model::GeomShape::Mesh(m) = s {
                let mut h = m.hull.clone();
                h.sort();
                seen.insert(m.name.clone(), h);
            }
        }
        for (n, h) in seen {
            println!(
                "{p}\t{n}\t{}",
                h.iter()
                    .map(|x| x.to_string())
                    .collect::<Vec<_>>()
                    .join(",")
            );
        }
    }
}
