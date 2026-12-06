fn main() {
    let a: Vec<String> = std::env::args().collect();
    let mj =
        gaitkeeper::io::mjcf::load_mjcf_file(&a[1], &gaitkeeper::io::mjcf::MjcfOptions::default())
            .unwrap();
    let m = mj.model;
    let n: usize = a[2].parse().unwrap();
    let mut best = f64::INFINITY;
    for _ in 0..5 {
        let mut d = gaitkeeper::Data::new(&m);
        if let Some(k) = mj.keyframes.first() {
            k.apply(&mut d);
        }
        let t = std::time::Instant::now();
        for _ in 0..n {
            gaitkeeper::step(&m, &mut d);
        }
        best = best.min(t.elapsed().as_secs_f64() * 1e6 / n as f64);
    }
    println!("{best:.1} us/step");
}
