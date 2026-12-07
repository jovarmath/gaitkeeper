//! A running world you can change while it runs: add and remove things, throw balls,
//! pause, reset, save. Every action is a short text command, so a terminal, a GUI panel
//! (`panel`, feature `gui`) or your own code can all drive it the same way.
//!
//! ```
//! use gaitkeeper::{Model, world::sandbox::Sandbox};
//! let mut sb = Sandbox::new(Model::new(1e-3)); // usually: your robot
//! sb.command("ground").unwrap();
//! sb.command("ball pos=0,0,1 radius=0.1").unwrap();
//! for _ in 0..100 { sb.step(); }
//! sb.command("crate pos=1,0,0.2").unwrap();   // the ball keeps falling where it was
//! sb.command("remove ball1").unwrap();
//! ```
//!
//! How it works: the world is the starting model (`base`, e.g. a robot) plus a list of scene
//! items (`scene`). A change rebuilds the model from that list, then carries every joint's
//! position and velocity over to the new model by name, so nothing jumps.

use crate::world::scene;
use crate::{Data, JointKind, Model, step};
use std::sync::{Arc, Mutex};

/// What the simulation tells the panel (it updates this, the panel reads it).
#[derive(Debug, Clone, Default)]
pub struct Status {
    /// The added items, as in `Sandbox::items`.
    pub items: Vec<String>,
    /// Replies to commands, newest last.
    pub log: Vec<String>,
    pub time: f64,
    pub paused: bool,
    /// One line about the robot, e.g. its height.
    pub info: String,
}

impl Status {
    /// Record a reply (keeps the last 50).
    pub fn say(&mut self, msg: impl Into<String>) {
        let msg = msg.into();
        if !msg.is_empty() {
            self.log.push(msg);
            let n = self.log.len();
            if n > 50 {
                self.log.drain(..n - 50);
            }
        }
    }
}

pub type SharedStatus = Arc<Mutex<Status>>;

/// What `Sandbox::command` understands, besides scene items.
pub const COMMANDS: &str = "\
commands:
  <scene item>            add it, e.g.  ball pos=0,0,1.5 radius=0.15   (`items` lists them)
  items                   every kind of scene item and its keys
  list                    what has been added
  remove <name or #>      take one away (name as in `list`, or its number)
  clear                   take everything away
  throw [speed=5] [radius=0.1] [mass=1]   throw a ball at the robot
  reset                   back to the start (keeps what was added)
  pause | play            stop / restart time
  walk [speed]            the robot walks (speed 0.2-1.5, default 1)
  stop                    the robot stands still
  left | right | straight steer while walking
  upright                 put a fallen robot back on its feet, where it is
  save <file>             write what was added as a scene file
  load <file>             add everything from a scene file
  help                    this text";

/// What the operator asks the robot to do (`walk`, `stop`, `left`...). The sandbox only
/// keeps it: the robot's own controller reads it and decides how to move the joints.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Drive {
    pub walking: bool,
    /// Stride scale: 1 is a normal walk.
    pub speed: f64,
    /// −1 (hard right) … 0 (straight) … 1 (hard left).
    pub turn: f64,
}

impl Default for Drive {
    fn default() -> Self {
        Self {
            walking: false,
            speed: 1.0,
            turn: 0.0,
        }
    }
}

/// Something that drives the robot's actuators while the sandbox runs: a trained policy
/// (`train::policy::TaskPolicy`), or your own controller. The sandbox calls `control` at
/// time 0 and then every `period` seconds of simulated time.
pub trait Controller: Send {
    /// Seconds of simulated time between decisions.
    fn period(&self, model: &Model) -> f64;
    /// Set the robot's commands (`data.ctrl`) from its state and what the operator asks
    /// (`drive`). May update `data`'s derived quantities (kinematics), not its state.
    fn control(&mut self, model: &Model, data: &mut Data, drive: &Drive);
    /// A new start (the sandbox was reset).
    fn reset(&mut self) {}
    /// What it is, for showing to the user.
    fn name(&self) -> String {
        "controller".into()
    }
    /// Whether it follows `Drive` (`walk`, `stop`, `left`...): the app then shows buttons.
    fn takes_drive(&self) -> bool {
        false
    }
}

pub struct Sandbox {
    base: Model,
    /// The scene items on top of `base`. Crates and balls always carry their `name=`, so
    /// they keep their name (and state) when the list changes.
    items: Vec<String>,
    pub model: Model,
    pub data: Data,
    pub paused: bool,
    pub drive: Drive,
    /// Drives the robot's actuators, if set (see `Controller`).
    pub controller: Option<Box<dyn Controller>>,
    /// Simulated time of the controller's next decision.
    next_control: f64,
    /// Whether the controller drives (off: the commands stay as they are, for a person).
    control_on: bool,
    /// Commands to run at set times (`at`), latest first.
    script: Vec<(f64, String)>,
    /// Replies of scheduled commands, for whoever shows messages (`take_messages`).
    messages: Vec<String>,
    /// Goes up every time `model` is rebuilt (so a viewer knows to redraw the world).
    pub version: u64,
    throws: usize,
}

impl Sandbox {
    /// Start from `base` (a robot, or an empty model).
    pub fn new(base: Model) -> Self {
        let data = Data::new(&base);
        Self {
            model: base.clone(),
            base,
            items: Vec::new(),
            data,
            paused: false,
            drive: Drive::default(),
            controller: None,
            next_control: 0.0,
            control_on: true,
            script: Vec::new(),
            messages: Vec::new(),
            version: 0,
            throws: 0,
        }
    }

    /// Change the model in place (options such as the timestep or the solver), for this
    /// model and every one rebuilt from it when items are added or removed.
    pub fn edit_model(&mut self, f: impl Fn(&mut Model)) {
        f(&mut self.base);
        f(&mut self.model);
    }

    /// The scene items added so far.
    pub fn items(&self) -> &[String] {
        &self.items
    }

    /// Bodies `0..robot_bodies()` belong to the base model; the rest are added objects.
    pub fn robot_bodies(&self) -> usize {
        self.base.nbody()
    }

    /// Put the robot back on its feet where it lies: same place on the floor and heading,
    /// upright, joints in the starting pose, still. Needs a free-floating robot.
    pub fn upright(&mut self) -> Result<String, String> {
        let m = &self.base;
        if m.njoints() == 0 || m.joints.kind[0] != JointKind::Free {
            return Err("upright: the robot is fixed to the world".into());
        }
        let q = &mut self.data.qpos;
        let [w, x, y, z] = [q[3], q[4], q[5], q[6]];
        let yaw = (2.0 * (w * z + x * y)).atan2(1.0 - 2.0 * (y * y + z * z));
        // Lifted to its starting height (above where it is now, if that is higher: terrain).
        q[2] = m.qpos0[2].max(q[2] + 0.1);
        q[3..7].copy_from_slice(&[(0.5 * yaw).cos(), 0.0, 0.0, (0.5 * yaw).sin()]);
        let rest = m.joints.qpos_adr.get(1).copied().unwrap_or(m.nq());
        q[rest..m.nq()].copy_from_slice(&m.qpos0[rest..]);
        self.data.qvel[..m.nv()].fill(0.0);
        Ok("back on its feet".into())
    }

    /// One step of simulation (nothing while paused).
    pub fn step(&mut self) {
        if self.paused {
            return;
        }
        while self
            .script
            .last()
            .is_some_and(|(t, _)| *t <= self.data.time + 1e-9)
        {
            let (t, cmd) = self.script.pop().unwrap();
            let reply = self.command(&cmd).unwrap_or_else(|e| format!("error: {e}"));
            self.messages.push(format!("t = {t:.1} s, {cmd}: {reply}"));
        }
        if let Some(c) = &mut self.controller
            && self.control_on
            && self.data.time >= self.next_control - 1e-9
        {
            c.control(&self.model, &mut self.data, &self.drive);
            self.next_control += c.period(&self.model);
        }
        step(&self.model, &mut self.data);
    }

    /// Let `c` drive the robot from now on (restarting it from the current moment).
    pub fn set_controller(&mut self, mut c: Box<dyn Controller>) {
        c.reset();
        self.next_control = self.data.time;
        self.controller = Some(c);
        self.control_on = true;
    }

    /// Run `command` when the simulated time reaches `time` (e.g. `at(5.0, "left")`).
    pub fn at(&mut self, time: f64, command: &str) {
        self.script.push((time, command.to_string()));
        self.script.sort_by(|a, b| b.0.total_cmp(&a.0)); // latest first: pop the next
    }

    /// Replies of the scheduled commands run since the last call.
    pub fn take_messages(&mut self) -> Vec<String> {
        std::mem::take(&mut self.messages)
    }

    /// The state was set from outside (rewound, loaded): the controller decides next at the
    /// current time.
    pub fn resync(&mut self) {
        self.next_control = self.data.time;
    }

    /// Whether the controller (if any) is driving.
    pub fn controller_on(&self) -> bool {
        self.controller.is_some() && self.control_on
    }

    /// Hand the actuators to the controller (restarting it from now) or take them back.
    pub fn set_controller_on(&mut self, on: bool) {
        if on && !self.control_on {
            self.next_control = self.data.time;
            if let Some(c) = &mut self.controller {
                c.reset();
            }
        }
        self.control_on = on;
    }

    /// Run one command (see `COMMANDS`); returns what happened, for showing to the user.
    pub fn command(&mut self, line: &str) -> Result<String, String> {
        let line = line.split('#').next().unwrap_or("").trim();
        let (word, rest) = line.split_once(char::is_whitespace).unwrap_or((line, ""));
        let rest = rest.trim();
        match word {
            "" => Ok(String::new()),
            "help" => Ok(COMMANDS.into()),
            "items" => Ok(scene::help()),
            "list" => Ok(self.list()),
            "remove" => self.remove(rest),
            "clear" => {
                let n = self.items.len();
                self.rebuild(Vec::new())?;
                Ok(format!("removed {n} items"))
            }
            "throw" => self.throw(rest),
            "reset" => {
                self.data = Data::new(&self.model);
                self.next_control = 0.0;
                if let Some(c) = &mut self.controller {
                    c.reset();
                }
                self.version += 1;
                Ok("back to the start".into())
            }
            "pause" => {
                self.paused = true;
                Ok("paused".into())
            }
            "play" | "resume" => {
                self.paused = false;
                Ok("playing".into())
            }
            "walk" => {
                if !rest.is_empty() {
                    let v: f64 = rest
                        .trim_start_matches("speed=")
                        .parse()
                        .map_err(|_| format!("walk: '{rest}' is not a number"))?;
                    self.drive.speed = v.clamp(0.2, 1.5);
                }
                self.drive.walking = true;
                Ok(format!("walking (speed {})", self.drive.speed))
            }
            "upright" | "getup" => self.upright(),
            "stop" => {
                self.drive.walking = false;
                Ok("standing".into())
            }
            "left" | "right" | "straight" => {
                self.drive.turn = match word {
                    "left" => (self.drive.turn + 0.5).min(1.0),
                    "right" => (self.drive.turn - 0.5).max(-1.0),
                    _ => 0.0,
                };
                Ok(format!("turn {:+.1}", self.drive.turn))
            }
            "save" => self.save(rest),
            "load" => {
                let text = std::fs::read_to_string(rest)
                    .map_err(|e| format!("cannot read '{rest}': {e}"))?;
                let before = self.items.len();
                for (k, l) in text.lines().enumerate() {
                    self.add(l)
                        .map_err(|e| format!("{rest} line {}: {e}", k + 1))?;
                }
                Ok(format!(
                    "added {} items from {rest}",
                    self.items.len() - before
                ))
            }
            _ => self.add(line),
        }
    }

    /// Add a scene item (see `scene`). Returns a message naming what was added.
    pub fn add(&mut self, spec: &str) -> Result<String, String> {
        let spec = spec.split('#').next().unwrap_or("").trim();
        if spec.is_empty() {
            return Ok(String::new());
        }
        // Try it on a copy first: a bad item changes nothing.
        let mut test = self.model.clone();
        let name = scene::add(&mut test, spec)?;
        let mut stored = spec.to_string();
        if let Some(n) = &name
            && !spec.split_whitespace().any(|w| w.starts_with("name="))
        {
            stored += &format!(" name={n}");
        }
        let mut items = self.items.clone();
        items.push(stored);
        self.rebuild(items)?;
        let kind = spec.split_whitespace().next().unwrap_or("");
        Ok(match name {
            Some(n) => format!("added {n}"),
            None => format!("added {kind}"),
        })
    }

    /// Remove the item called `what` (a body name like `ball2`, or a number from `list`).
    pub fn remove(&mut self, what: &str) -> Result<String, String> {
        let k = match what.parse::<usize>() {
            Ok(n) if (1..=self.items.len()).contains(&n) => n - 1,
            Ok(n) => return Err(format!("there is no item {n} (see `list`)")),
            Err(_) => self
                .items
                .iter()
                .position(|it| it.split_whitespace().any(|w| w == format!("name={what}")))
                .ok_or_else(|| format!("nothing called '{what}' (see `list`)"))?,
        };
        let mut items = self.items.clone();
        let gone = items.remove(k);
        self.rebuild(items)?;
        Ok(format!("removed: {gone}"))
    }

    /// Throw a ball at the robot (at the world origin if there is none), from a different
    /// side each time. Options: `speed=5 radius=0.1 mass=1`.
    pub fn throw(&mut self, opts: &str) -> Result<String, String> {
        let (mut speed, mut radius, mut mass) = (5.0, 0.1, 1.0);
        for w in opts.split_whitespace() {
            let (k, v) = w
                .split_once('=')
                .ok_or(format!("throw: '{w}' should be key=value"))?;
            let v: f64 = v
                .parse()
                .map_err(|_| format!("throw: {k}={v} is not a number"))?;
            match k {
                "speed" => speed = v,
                "radius" => radius = v,
                "mass" => mass = v,
                _ => return Err(format!("throw: unknown key '{k}' (speed, radius, mass)")),
            }
        }
        if speed <= 0.0 {
            return Err("throw: speed must be > 0".into());
        }
        crate::forward(&self.model, &mut self.data);
        let target = if self.base.nbody() > 1 {
            self.data.xpos[1]
        } else {
            [0.0; 3]
        };
        // Start 2 m away, from a new direction each time, a bit above the target.
        self.throws += 1;
        let a = self.throws as f64 * 2.4;
        let start = [
            target[0] + 2.0 * a.cos(),
            target[1] + 2.0 * a.sin(),
            target[2] + 0.4,
        ];
        let d = crate::math::sub(target, start);
        let t = (d[0] * d[0] + d[1] * d[1]).sqrt() / speed; // flight time
        let g = -self.model.gravity[2];
        let vel = [d[0] / t, d[1] / t, d[2] / t + 0.5 * g * t];
        let spec = format!(
            "ball pos={:.3},{:.3},{:.3} radius={radius} mass={mass}",
            start[0], start[1], start[2]
        );
        let msg = self.add(&spec)?;
        let name = msg.trim_start_matches("added ").to_string();
        let jnt = self.model.joint_id(&name).expect("the ball just added");
        let da = self.model.joints.dof_adr[jnt];
        self.data.qvel[da..da + 3].copy_from_slice(&vel);
        Ok(format!("threw {name} at {speed} m/s"))
    }

    /// Write the added items as a scene file (load it again with `load` or `--world`).
    pub fn save(&self, path: &str) -> Result<String, String> {
        if path.is_empty() {
            return Err("save: give a file name, e.g. save my.scene".into());
        }
        let text = format!(
            "# saved from the gaitkeeper sandbox\n{}\n",
            self.items.join("\n")
        );
        std::fs::write(path, text).map_err(|e| format!("cannot write '{path}': {e}"))?;
        Ok(format!("saved {} items to {path}", self.items.len()))
    }

    fn list(&self) -> String {
        if self.items.is_empty() {
            return "nothing added yet".into();
        }
        self.items
            .iter()
            .enumerate()
            .map(|(k, it)| format!("{:>3}  {it}", k + 1))
            .collect::<Vec<_>>()
            .join("\n")
    }

    /// Rebuild the model from `base` + `items`, carrying the state over by joint name.
    fn rebuild(&mut self, items: Vec<String>) -> Result<(), String> {
        let mut model = self.base.clone();
        for it in &items {
            scene::add(&mut model, it)?;
        }
        let mut data = Data::new(&model);
        data.time = self.data.time;
        let (old_m, old_d) = (&self.model, &self.data);
        for jnt in 0..model.njoints() {
            let Some(old) = old_m.joint_id(&model.joints.name[jnt]) else {
                continue; // new: starts at its initial pose
            };
            let kind = model.joints.kind[jnt];
            if old_m.joints.kind[old] != kind {
                continue;
            }
            let (q, oq) = (model.joints.qpos_adr[jnt], old_m.joints.qpos_adr[old]);
            let (v, ov) = (model.joints.dof_adr[jnt], old_m.joints.dof_adr[old]);
            data.qpos[q..q + kind.nq()].copy_from_slice(&old_d.qpos[oq..oq + kind.nq()]);
            data.qvel[v..v + kind.nv()].copy_from_slice(&old_d.qvel[ov..ov + kind.nv()]);
        }
        // The base's actuators come first and never change.
        let nu = self.base.nu();
        data.ctrl[..nu].copy_from_slice(&old_d.ctrl[..nu]);
        data.qfrc_applied[..self.base.nv()].copy_from_slice(&old_d.qfrc_applied[..self.base.nv()]);
        self.model = model;
        self.data = data;
        self.items = items;
        self.version += 1;
        Ok(())
    }
}

/// True if `jnt` is a free joint of an added object (not part of the base).
pub fn is_object_joint(sb: &Sandbox, jnt: usize) -> bool {
    sb.model.joints.kind[jnt] == JointKind::Free && sb.model.joints.body[jnt] >= sb.robot_bodies()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{BodyDesc, WORLD};

    fn pendulum() -> Model {
        let mut m = Model::new(1e-3);
        let b = m.add_body(
            "bob",
            WORLD,
            BodyDesc {
                pos: [0.0, 0.0, 2.0],
                mass: 1.0,
                ipos: [0.0, 0.0, -0.5],
                inertia: [0.01; 3],
                ..Default::default()
            },
        );
        m.add_joint(b, JointKind::Hinge, [1.0, 0.0, 0.0]);
        m.qpos0[0] = 0.5;
        m
    }

    #[test]
    fn adding_and_removing_keeps_everything_else_moving() {
        let mut sb = Sandbox::new(pendulum());
        assert_eq!(sb.command("ground").unwrap(), "added ground");
        assert_eq!(sb.command("ball pos=3,0,2").unwrap(), "added ball1");
        assert_eq!(sb.command("crate pos=-3,0,0.15").unwrap(), "added crate1");
        for _ in 0..300 {
            sb.step();
        }
        let before = (sb.data.qpos.clone(), sb.data.qvel.clone(), sb.data.time);
        // A new ball: the pendulum, ball1 and the crate carry on exactly where they were.
        sb.command("ball pos=0,3,1").unwrap();
        assert_eq!(sb.data.qpos[..before.0.len()], before.0[..]);
        assert_eq!(sb.data.qvel[..before.1.len()], before.1[..]);
        assert_eq!(sb.data.time, before.2);
        // Remove ball1 (by name): ball2 keeps its own state under its own name.
        let ball2 = |sb: &Sandbox| sb.model.joints.qpos_adr[sb.model.joint_id("ball2").unwrap()];
        let z = sb.data.qpos[ball2(&sb) + 2];
        sb.command("remove ball1").unwrap();
        assert!(sb.model.body_id("ball1").is_none());
        assert_eq!(sb.data.qpos[ball2(&sb) + 2], z);
        assert_eq!(sb.data.qpos[0], before.0[0], "pendulum untouched");
        // Remove by number, then everything.
        sb.command("remove 2").unwrap(); // crate1
        assert_eq!(sb.items().len(), 2);
        sb.command("clear").unwrap();
        assert_eq!((sb.model.nbody(), sb.items().len()), (2, 0));
    }

    #[test]
    fn upright_puts_a_fallen_robot_back_on_its_feet() {
        let mut model = Model::new(1e-3);
        let b = model.add_body(
            "torso",
            crate::WORLD,
            crate::BodyDesc {
                mass: 1.0,
                inertia: [0.1; 3],
                ..Default::default()
            },
        );
        model.add_joint(b, JointKind::Free, [0.0, 0.0, 1.0]);
        model.qpos0[2] = 0.4;
        let mut sb = Sandbox::new(model);
        // Lying on its back at (2, 1), facing 90°, sliding.
        let roll = crate::math::quat_from_axis_angle([1.0, 0.0, 0.0], 3.0);
        let yaw = crate::math::quat_from_axis_angle([0.0, 0.0, 1.0], 1.0);
        let q = crate::math::quat_mul(yaw, roll);
        sb.data
            .qpos
            .copy_from_slice(&[2.0, 1.0, 0.1, q[0], q[1], q[2], q[3]]);
        sb.data.qvel[0] = 1.0;
        sb.command("upright").unwrap();
        let q = &sb.data.qpos;
        assert_eq!((q[0], q[1], q[2]), (2.0, 1.0, 0.4));
        // Upright (no roll or pitch) and still facing the same way.
        assert!(q[4].abs() < 1e-12 && q[5].abs() < 1e-12);
        let heading = 2.0 * q[6].atan2(q[3]);
        assert!(
            (heading - 1.0).abs() < 1e-9 || (heading + 1.0).abs() < 1e-9,
            "{heading}"
        );
        assert!(sb.data.qvel.iter().all(|&v| v == 0.0));
    }

    #[test]
    fn throw_hits_the_target() {
        let mut sb = Sandbox::new(pendulum());
        sb.command("pause").unwrap();
        sb.command("throw speed=6").unwrap();
        sb.command("play").unwrap();
        // It aims at the root body's origin (the pivot here, 2 m up); nothing is in the way.
        let jnt = sb.model.joint_id("ball1").unwrap();
        let qa = sb.model.joints.qpos_adr[jnt];
        let target = {
            crate::forward(&sb.model, &mut sb.data);
            sb.data.xpos[1]
        };
        let mut closest = f64::MAX;
        for _ in 0..600 {
            sb.step();
            let p = &sb.data.qpos[qa..qa + 3];
            let d = crate::math::sub([p[0], p[1], p[2]], target);
            closest = closest.min(crate::math::dot(d, d).sqrt());
        }
        assert!(closest < 0.05, "missed by {closest} m");
    }

    #[test]
    fn bad_commands_change_nothing_and_save_round_trips() {
        let mut sb = Sandbox::new(Model::new(1e-3));
        sb.command("ground friction=0.5").unwrap();
        sb.command("ball pos=0,0,1 name=red").unwrap();
        let v = sb.version;
        assert!(sb.command("ball pos=0,0").is_err());
        assert!(
            sb.command("ball pos=1,0,1 name=red")
                .unwrap_err()
                .contains("already")
        );
        assert!(sb.command("remove blue").is_err());
        assert!(sb.command("remove 9").is_err());
        assert_eq!((sb.version, sb.items().len()), (v, 2));
        let file = std::env::temp_dir().join(format!("gk_sandbox_{}.scene", std::process::id()));
        let f = file.to_str().unwrap();
        sb.command(&format!("save {f}")).unwrap();
        let mut sb2 = Sandbox::new(Model::new(1e-3));
        sb2.command(&format!("load {f}")).unwrap();
        assert_eq!(sb2.items(), sb.items());
        std::fs::remove_file(&file).ok();
    }
}
