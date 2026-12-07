"""Measure which MJCF attributes gaitkeeper's parser reads, element by element.

Copies the crate to a temporary directory, routes every `Node::attribute` call in
`src/io/mjcf.rs` through a recorder, loads the given MJCF files (with and without the
constraint solver, since some attributes are read on one path only), and writes the
(element, attribute) pairs it saw as TSV. `scripts/mujoco_model_map.py` compares them
with MuJoCo's schema.

    python3 -I scripts/mjcf_reads.py scripts/data/mjcf_reads.tsv \
        $(find tests/fixtures benches/scenes assets/menagerie assets/menagerie_full \
               scripts/data -name '*.xml' | grep -v '/assets/[^/]*/assets/')

Reading an attribute is not the same as using it: a few are read only to warn that they
are ignored; `mujoco_model_map.py` lists those (IGNORED). An element no file uses is not
measured, which is why `scripts/data/coverage.xml` exists.
"""

import os
import shutil
import subprocess
import sys
import tempfile

RECORDER = """use roxmltree::Node;
pub static SEEN: std::sync::Mutex<BTreeSet<(String, String)>> =
    std::sync::Mutex::new(BTreeSet::new());
trait AttrRec<'a> {
    fn attr_rec(&self, k: &str) -> Option<&'a str>;
}
impl<'a, 'i> AttrRec<'a> for Node<'a, 'i> {
    fn attr_rec(&self, k: &str) -> Option<&'a str> {
        if self.is_element() {
            let t = self.tag_name().name().to_string();
            SEEN.lock().unwrap().insert((t, k.to_string()));
        }
        self.attribute(k)
    }
}"""

MAIN = """fn main() {
    let (mut ok, mut bad) = (0, 0);
    for f in std::env::args().skip(1) {
        for cs in [true, false] {
            let opts = gaitkeeper::io::mjcf::MjcfOptions {
                constraint_solver: cs,
                ..Default::default()
            };
            match gaitkeeper::io::mjcf::load_mjcf_file(&f, &opts) {
                Ok(_) => ok += 1,
                Err(_) => bad += 1, // fragments meant to be <include>d
            }
        }
    }
    eprintln!("loaded {ok}, failed {bad}");
    for (t, a) in gaitkeeper::io::mjcf::SEEN.lock().unwrap().iter() {
        println!("{t}\\t{a}");
    }
}
"""


def main():
    out, files = sys.argv[1], [os.path.abspath(f) for f in sys.argv[2:]]
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    with tempfile.TemporaryDirectory() as tmp:
        crate = os.path.join(tmp, "gk")
        os.makedirs(crate)
        for d in ["src", "examples", "benches", "tests", "docs"]:
            if os.path.isdir(os.path.join(root, d)):
                shutil.copytree(os.path.join(root, d), os.path.join(crate, d))
        for f in ["Cargo.toml", "Cargo.lock", "README.md"]:
            if os.path.exists(os.path.join(root, f)):
                shutil.copy(os.path.join(root, f), crate)
        p = os.path.join(crate, "src/io/mjcf.rs")
        s = open(p).read().replace(".attribute(", ".attr_rec(")
        s = s.replace("use roxmltree::Node;", RECORDER, 1)
        open(p, "w").write(s)
        open(os.path.join(crate, "examples/zz_mjcf_reads.rs"), "w").write(MAIN)
        target = os.path.join(root, "target", "mjcf_reads")
        subprocess.run(
            ["cargo", "build", "--release", "--example", "zz_mjcf_reads"],
            cwd=crate,
            env={**os.environ, "CARGO_TARGET_DIR": target},
            check=True,
        )
        exe = os.path.join(target, "release", "examples", "zz_mjcf_reads")
        with open(out, "w") as f:
            subprocess.run([exe, *files], stdout=f, check=True)


if __name__ == "__main__":
    main()
