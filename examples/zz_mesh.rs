// Dump raw vertices of a mesh file (as the loader reads them) to <out>.
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let (v, _) = gaitkeeper::collision::mesh::load_file(std::path::Path::new(&a[1])).unwrap();
    let s: String = v
        .chunks(3)
        .map(|c| format!("{:.9e} {:.9e} {:.9e}\n", c[0], c[1], c[2]))
        .collect();
    std::fs::write(&a[2], s).unwrap();
}
