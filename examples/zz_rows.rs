fn main() {
    let a: Vec<String> = std::env::args().collect();
    let mj =
        gaitkeeper::io::mjcf::load_mjcf_file(&a[1], &gaitkeeper::io::mjcf::MjcfOptions::default())
            .unwrap();
    let m = mj.model;
    let mut d = gaitkeeper::Data::new(&m);
    gaitkeeper::forward(&m, &mut d);
    for c in &d.contacts {
        let c = &c.contact;
        println!("GK dist {:.10e} pos {:?} n {:?}", -c.depth, c.pos, c.normal);
    }
}
