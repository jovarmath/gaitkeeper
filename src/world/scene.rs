//! Describe an environment in text: one thing per line, `kind key=value ...`.
//!
//! ```text
//! # a playground (lines starting with # are comments)
//! ground friction=0.8
//! stairs at=1.2,-0.6 steps=5 rise=0.06 run=0.3 width=1.2
//! ramp   at=-1,1.2 yaw=180 angle=11.5 length=2 width=1
//! rough  at=-3.5,-2.5 size=2.5,2 amplitude=0.1 seed=3
//! wall   at=0,-2 length=4 height=0.4
//! block  pos=2,1,0.1 size=0.5,0.5,0.2 yaw=30
//! crate  pos=0.7,1,0.15 size=0.3,0.3,0.3 mass=2
//! ball   pos=-1.2,1.2,0.5 radius=0.08 mass=0.5
//! ```
//!
//! ```
//! use gaitkeeper::{Model, world::scene};
//! let mut model = Model::new(1e-3);
//! scene::add(&mut model, "ground").unwrap();
//! scene::add(&mut model, "ball pos=0,0,1 radius=0.1").unwrap();
//! scene::load(&mut model, "crate pos=1,0,0.2\nstairs at=2,0 steps=3").unwrap();
//! ```
//!
//! Positions are in metres (`at=x,y` on the ground, `pos=x,y,z` for the centre), sizes are
//! full lengths, angles are in degrees (`yaw` turns about the vertical, 0 = facing +x).
//! Every key has a default, except where things go. Run `scene::help()` for the list.

use crate::{GroundContact, Model, WORLD, world};
use std::collections::HashMap;

/// Every kind of thing, its keys and their defaults (`-` = required), and what it is.
const KINDS: &[(&str, &str, &str)] = &[
    (
        "ground",
        "height=0 friction=1 stiffness=2e4 damping=300",
        "the flat floor (needed for anything to stand on)",
    ),
    (
        "stairs",
        "at=- yaw=0 steps=5 rise=0.08 run=0.3 width=1.2",
        "a flight of steps going up along yaw, starting at `at`",
    ),
    (
        "ramp",
        "at=- yaw=0 angle=12 length=2 width=1",
        "a slope going up along yaw from `at`",
    ),
    (
        "wall",
        "at=- yaw=0 length=4 thickness=0.1 height=0.4",
        "a straight wall centred on `at`, running along yaw",
    ),
    (
        "rough",
        "at=- size=3,3 amplitude=0.08 seed=1",
        "bumpy ground (heightfield) with its corner at `at`",
    ),
    (
        "block",
        "pos=- size=0.5,0.5,0.2 yaw=0",
        "a fixed box (an obstacle or platform) centred on `pos`",
    ),
    (
        "crate",
        "pos=- size=0.3,0.3,0.3 mass=2 name=",
        "a box that can be pushed, stacked and knocked over",
    ),
    (
        "ball",
        "pos=- radius=0.1 mass=1 name=",
        "a ball that rolls and bounces off things",
    ),
];

/// The list of kinds and keys, for `--help` texts and error messages.
pub fn help() -> String {
    let mut s = String::from("scene items (sizes in m, angles in degrees, - = required):\n");
    for (kind, keys, what) in KINDS {
        s += &format!("  {kind:<7}{keys}\n         {what}\n");
    }
    s
}

/// One kind of item: `(kind, [(key, default)], description)`.
pub type KindInfo = (
    &'static str,
    Vec<(&'static str, &'static str)>,
    &'static str,
);

/// Every kind of item (see `KindInfo`); a default of `-` means the
/// key is required. For building forms (see `panel`).
pub fn kinds() -> Vec<KindInfo> {
    KINDS
        .iter()
        .map(|&(kind, keys, what)| {
            let keys = keys
                .split_whitespace()
                .map(|kv| kv.split_once('=').unwrap())
                .collect();
            (kind, keys, what)
        })
        .collect()
}

/// Add one item, e.g. `"ball pos=1,0,0.5 radius=0.1"`. Returns the name of the body it made
/// (crates and balls), so it can be found later. Errors say what was wrong.
pub fn add(model: &mut Model, spec: &str) -> Result<Option<String>, String> {
    let mut words = spec.split_whitespace();
    let Some(kind) = words.next() else {
        return Ok(None); // an empty line
    };
    let Some(&(_, defaults, _)) = KINDS.iter().find(|k| k.0 == kind) else {
        let names: Vec<&str> = KINDS.iter().map(|k| k.0).collect();
        return Err(format!(
            "unknown item '{kind}' (one of: {})",
            names.join(", ")
        ));
    };
    // Defaults first, then what was given.
    let mut v: HashMap<&str, &str> = defaults
        .split_whitespace()
        .map(|kv| kv.split_once('=').unwrap())
        .collect();
    for w in words {
        let Some((k, val)) = w.split_once('=') else {
            return Err(format!("{kind}: '{w}' should be key=value"));
        };
        if !v.contains_key(k) {
            return Err(format!("{kind}: unknown key '{k}' (keys: {defaults})"));
        }
        v.insert(k, val);
    }
    let p = Params { kind, v };
    let deg = |x: f64| x.to_radians();
    match kind {
        "ground" => {
            model.ground = Some(GroundContact {
                height: p.num("height")?,
                friction: p.num("friction")?,
                stiffness: p.num("stiffness")?,
                damping: p.num("damping")?,
                ..Default::default()
            });
        }
        "stairs" => {
            world::stairs(
                model,
                p.vec("at")?,
                deg(p.num("yaw")?),
                p.count("steps")?,
                p.num("rise")?,
                p.num("run")?,
                p.num("width")?,
            );
        }
        "ramp" => {
            world::ramp(
                model,
                p.vec("at")?,
                deg(p.num("yaw")?),
                deg(p.num("angle")?),
                p.num("length")?,
                p.num("width")?,
            );
        }
        "wall" => {
            world::wall(
                model,
                p.vec("at")?,
                deg(p.num("yaw")?),
                p.num("length")?,
                p.num("thickness")?,
                p.num("height")?,
            );
        }
        "rough" => {
            world::rough_ground(
                model,
                p.vec("at")?,
                p.vec("size")?,
                p.num("amplitude")?,
                p.count("seed")? as u64,
            );
        }
        "block" => {
            let size: [f64; 3] = p.vec("size")?;
            let q = crate::math::quat_from_axis_angle([0.0, 0.0, 1.0], deg(p.num("yaw")?));
            model.add_geom_box(WORLD, p.vec("pos")?, q, size.map(|s| 0.5 * s));
        }
        "crate" => {
            let size: [f64; 3] = p.vec("size")?;
            let name = p.name(model, "crate");
            if model.body_id(&name).is_some() {
                return Err(format!("crate: there is already a body called '{name}'"));
            }
            world::add_crate(
                model,
                &name,
                p.vec("pos")?,
                size.map(|s| 0.5 * s),
                p.positive("mass")?,
            );
            return Ok(Some(name));
        }
        "ball" => {
            let name = p.name(model, "ball");
            if model.body_id(&name).is_some() {
                return Err(format!("ball: there is already a body called '{name}'"));
            }
            world::add_ball(
                model,
                &name,
                p.vec("pos")?,
                p.positive("radius")?,
                p.positive("mass")?,
            );
            return Ok(Some(name));
        }
        _ => unreachable!(),
    }
    Ok(None)
}

/// Add every line of a scene description (see the module docs). `#` starts a comment.
pub fn load(model: &mut Model, text: &str) -> Result<(), String> {
    for (k, line) in text.lines().enumerate() {
        let line = line.split('#').next().unwrap_or("");
        add(model, line).map_err(|e| format!("line {}: {e}", k + 1))?;
    }
    Ok(())
}

/// `load` from a file.
pub fn load_file(model: &mut Model, path: impl AsRef<std::path::Path>) -> Result<(), String> {
    let path = path.as_ref();
    let text = std::fs::read_to_string(path)
        .map_err(|e| format!("cannot read {}: {e}", path.display()))?;
    load(model, &text).map_err(|e| format!("{}: {e}", path.display()))
}

struct Params<'a> {
    kind: &'a str,
    v: HashMap<&'a str, &'a str>,
}

impl Params<'_> {
    fn raw(&self, key: &str) -> Result<&str, String> {
        match self.v[key] {
            "-" => Err(format!("{}: needs {key}=...", self.kind)),
            s => Ok(s),
        }
    }

    fn num(&self, key: &str) -> Result<f64, String> {
        let s = self.raw(key)?;
        s.parse()
            .map_err(|_| format!("{}: {key}={s} is not a number", self.kind))
    }

    fn positive(&self, key: &str) -> Result<f64, String> {
        let x = self.num(key)?;
        if x > 0.0 {
            Ok(x)
        } else {
            Err(format!("{}: {key} must be > 0", self.kind))
        }
    }

    fn count(&self, key: &str) -> Result<usize, String> {
        let s = self.raw(key)?;
        s.parse()
            .map_err(|_| format!("{}: {key}={s} should be a whole number", self.kind))
    }

    /// `x,y` or `x,y,z` (as many numbers as `N`).
    fn vec<const N: usize>(&self, key: &str) -> Result<[f64; N], String> {
        let s = self.raw(key)?;
        let v: Vec<f64> = s
            .split(',')
            .map(|x| x.trim().parse())
            .collect::<Result<_, _>>()
            .map_err(|_| format!("{}: {key}={s} should be numbers like 1,2", self.kind))?;
        v.try_into().map_err(|_| {
            format!(
                "{}: {key}={s} needs {N} numbers separated by commas",
                self.kind
            )
        })
    }

    /// The given `name=`, or the first free `<kind>N`.
    fn name(&self, model: &Model, kind: &str) -> String {
        match self.v["name"] {
            "" => (1..)
                .map(|n| format!("{kind}{n}"))
                .find(|n| model.body_id(n).is_none())
                .unwrap(),
            n => n.to_string(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_scene_from_text() {
        let mut m = Model::new(1e-3);
        load(
            &mut m,
            "ground friction=0.5   # slippery\n\
             stairs at=1,0 steps=3\n\
             block pos=0,2,0.1 size=1,1,0.2 yaw=90\n\
             crate pos=0,0,0.15\n\
             crate pos=0,0,0.45 name=top\n\
             ball pos=2,2,0.1 radius=0.1",
        )
        .unwrap();
        assert_eq!(m.ground.unwrap().friction, 0.5);
        assert!(m.body_id("crate1").is_some() && m.body_id("top").is_some());
        assert!(m.body_id("ball1").is_some());
        // 3 steps + the block + 2 crates' boxes.
        assert_eq!(m.geoms.body.len(), 6);
    }

    #[test]
    fn helpful_errors() {
        let mut m = Model::new(1e-3);
        let e = |s: &str| add(&mut Model::new(1e-3), s).unwrap_err();
        assert!(e("tree pos=0,0,0").contains("unknown item 'tree'"));
        assert!(e("ball radius=0.1").contains("needs pos="));
        assert!(e("ball pos=1,2").contains("needs 3 numbers"));
        assert!(e("ball pos=0,0,1 colour=red").contains("unknown key 'colour'"));
        assert!(e("ball pos=0,0,1 mass=-1").contains("mass must be > 0"));
        assert!(e("stairs at=0,0 steps=2.5").contains("whole number"));
        assert!(
            load(&mut m, "ground\nball pos=x")
                .unwrap_err()
                .starts_with("line 2:")
        );
    }
}
