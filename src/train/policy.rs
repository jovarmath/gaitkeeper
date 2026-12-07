//! A trained policy, ready for a robot: no training library, no simulator.
//!
//! `Policy` holds what the actor computes: observations are normalized as in training,
//! go through dense layers with ELU between them, and the result is clamped to [-1, 1]
//! (what `VecEnv` does to every action). Get one from `Ppo::policy` (feature `rl`), then
//! either
//!
//! - run it in Rust with `Policy::act` (any target, no dependencies), saved and loaded
//!   with `save` / `load`; or
//! - write it as ONNX with `Policy::to_onnx` and run it with onnxruntime, TensorRT,
//!   OpenVINO and the like. The graph has the input `obs` `[N, obs]` and the output
//!   `action` `[N, act]`, normalizer included.
//!
//! The deployed program still has to build observations and turn actions into motor
//! commands the way the task does (`Task::observe`, `Task::apply_action`).

/// One dense layer: `y = x · weight + bias`, `weight` row-major `[inputs, outputs]`.
#[derive(Debug, Clone, PartialEq)]
pub struct Layer {
    pub inputs: usize,
    pub outputs: usize,
    pub weight: Vec<f32>,
    pub bias: Vec<f32>,
}

/// A deterministic policy (see the module docs).
#[derive(Debug, Clone, PartialEq)]
pub struct Policy {
    /// Observation mean and standard deviation from training.
    pub obs_mean: Vec<f32>,
    pub obs_std: Vec<f32>,
    /// Normalized observations are clipped to ±this.
    pub obs_clip: f32,
    /// ELU between layers, none after the last.
    pub layers: Vec<Layer>,
}

const MAGIC: &[u8; 8] = b"GKPOLv1\n";

/// A policy driving one robot through its task's own code, outside training: what the
/// policy sees comes from `Task::observe` and its actions go through `Task::apply_action`,
/// with the step clock, kinematics and order of calls as in `VecEnv`. It is a sandbox
/// `Controller`, so the studio app (and the `robot` example) can run trained policies.
pub struct TaskPolicy<T: crate::train::envs::Task> {
    pub task: T,
    pub policy: Policy,
    state: T::State,
    step: u32,
    started: bool,
    action: Vec<f32>,
    prev_action: Vec<f32>,
    obs: Vec<f32>,
    info: Vec<f32>,
}

impl<T: crate::train::envs::Task> TaskPolicy<T> {
    pub fn new(task: T, policy: Policy) -> Result<Self, String> {
        policy.validate()?;
        if (policy.obs_size(), policy.action_size()) != (task.obs_size(), task.action_size()) {
            return Err(format!(
                "the policy maps {} observations to {} actions; the task has {} and {}",
                policy.obs_size(),
                policy.action_size(),
                task.obs_size(),
                task.action_size()
            ));
        }
        let (no, na, ni) = (task.obs_size(), task.action_size(), task.info_names().len());
        Ok(Self {
            task,
            policy,
            state: Default::default(),
            step: 0,
            started: false,
            action: vec![0.0; na],
            prev_action: vec![0.0; na],
            obs: vec![0.0; no],
            info: vec![0.0; ni],
        })
    }

    /// One decision: observe `data`, act, write `data.ctrl`.
    pub fn decide(&mut self, model: &crate::Model, data: &mut crate::Data) {
        use crate::train::envs::Ctx;
        crate::train::envs::kinematics(model, data);
        let dt = model.timestep * self.task.substeps() as f64;
        if self.started {
            // As VecEnv after a control step: count it, score it (the task may keep
            // memory in its state, e.g. how long each foot has been in the air).
            self.step += 1;
            let ctx = Ctx {
                model,
                data,
                action: &self.action,
                prev_action: &self.prev_action,
                step: self.step,
                control_dt: dt,
            };
            self.task.evaluate(&ctx, &mut self.state, &mut self.info);
        }
        let ctx = Ctx {
            model,
            data,
            action: &self.action,
            prev_action: &self.prev_action,
            step: self.step,
            control_dt: dt,
        };
        self.task.observe(&ctx, &self.state, &mut self.obs);
        let a = self.policy.act(&self.obs);
        std::mem::swap(&mut self.prev_action, &mut self.action);
        self.action.copy_from_slice(&a);
        self.task.apply_action(model, &self.action, &mut data.ctrl);
        self.started = true;
    }
}

impl<T: crate::train::envs::Task + Send> crate::world::sandbox::Controller for TaskPolicy<T>
where
    T::State: Send,
{
    fn period(&self, model: &crate::Model) -> f64 {
        model.timestep * self.task.substeps() as f64
    }
    fn control(
        &mut self,
        model: &crate::Model,
        data: &mut crate::Data,
        _: &crate::world::sandbox::Drive,
    ) {
        self.decide(model, data);
    }
    fn reset(&mut self) {
        self.state = Default::default();
        self.step = 0;
        self.started = false;
        self.action.fill(0.0);
        self.prev_action.fill(0.0);
    }
    fn name(&self) -> String {
        format!(
            "policy ({} -> {})",
            self.policy.obs_size(),
            self.policy.action_size()
        )
    }
}

impl Policy {
    pub fn obs_size(&self) -> usize {
        self.obs_mean.len()
    }

    pub fn action_size(&self) -> usize {
        self.layers.last().map_or(0, |l| l.outputs)
    }

    /// Check that the sizes fit together.
    pub fn validate(&self) -> Result<(), String> {
        let n = self.obs_size();
        if self.obs_std.len() != n || self.obs_std.iter().any(|&s| s.is_nan() || s <= 0.0) {
            return Err("observation std must be positive, one per observation".into());
        }
        if self.layers.is_empty() {
            return Err("a policy needs at least one layer".into());
        }
        let mut width = n;
        for (k, l) in self.layers.iter().enumerate() {
            if l.inputs != width
                || l.weight.len() != l.inputs * l.outputs
                || l.bias.len() != l.outputs
            {
                return Err(format!("layer {k} does not fit ({width} inputs expected)"));
            }
            width = l.outputs;
        }
        Ok(())
    }

    /// Actions for one observation (`obs_size` long): what the robot should do.
    pub fn act(&self, obs: &[f32]) -> Vec<f32> {
        assert_eq!(obs.len(), self.obs_size(), "observation size");
        let mut x: Vec<f32> = obs
            .iter()
            .zip(self.obs_mean.iter().zip(&self.obs_std))
            .map(|(&o, (&m, &s))| ((o - m) / s).clamp(-self.obs_clip, self.obs_clip))
            .collect();
        let last = self.layers.len() - 1;
        for (k, l) in self.layers.iter().enumerate() {
            let mut y = l.bias.clone();
            for (i, &xi) in x.iter().enumerate() {
                let row = &l.weight[i * l.outputs..(i + 1) * l.outputs];
                for (yj, &w) in y.iter_mut().zip(row) {
                    *yj += xi * w;
                }
            }
            if k < last {
                for v in &mut y {
                    if *v < 0.0 {
                        *v = v.exp_m1();
                    }
                }
            }
            x = y;
        }
        for v in &mut x {
            *v = if v.is_finite() {
                v.clamp(-1.0, 1.0)
            } else {
                0.0
            };
        }
        x
    }

    // ---- Own file format: little-endian, tiny loader ----

    pub fn to_bytes(&self) -> Vec<u8> {
        let mut b = MAGIC.to_vec();
        let u = |b: &mut Vec<u8>, x: usize| b.extend((x as u32).to_le_bytes());
        let f = |b: &mut Vec<u8>, v: &[f32]| v.iter().for_each(|x| b.extend(x.to_le_bytes()));
        u(&mut b, self.obs_size());
        u(&mut b, self.layers.len());
        b.extend(self.obs_clip.to_le_bytes());
        f(&mut b, &self.obs_mean);
        f(&mut b, &self.obs_std);
        for l in &self.layers {
            u(&mut b, l.inputs);
            u(&mut b, l.outputs);
            f(&mut b, &l.weight);
            f(&mut b, &l.bias);
        }
        b
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Self, String> {
        let rest = bytes
            .strip_prefix(MAGIC.as_slice())
            .ok_or("not a gaitkeeper policy file")?;
        let mut r = Reader { rest };
        let n = r.count()?;
        let nl = r.count()?;
        let obs_clip = r.floats(1)?[0];
        let obs_mean = r.floats(n)?;
        let obs_std = r.floats(n)?;
        let mut layers = Vec::with_capacity(nl.min(64));
        for _ in 0..nl {
            let (inputs, outputs) = (r.count()?, r.count()?);
            layers.push(Layer {
                inputs,
                outputs,
                weight: r.floats(inputs * outputs)?,
                bias: r.floats(outputs)?,
            });
        }
        if !r.rest.is_empty() {
            return Err("policy file has extra bytes at the end".into());
        }
        let p = Self {
            obs_mean,
            obs_std,
            obs_clip,
            layers,
        };
        p.validate()?;
        Ok(p)
    }

    pub fn save(&self, path: &str) -> std::io::Result<()> {
        std::fs::write(path, self.to_bytes())
    }

    pub fn load(path: &str) -> Result<Self, String> {
        let b = std::fs::read(path).map_err(|e| format!("{path}: {e}"))?;
        Self::from_bytes(&b).map_err(|e| format!("{path}: {e}"))
    }

    // ---- ONNX ----

    /// The policy as an ONNX model (opset 13): `obs [N, obs]` → `action [N, act]`.
    pub fn to_onnx(&self) -> Vec<u8> {
        use onnx::*;
        let mut nodes = Vec::new();
        let mut inits = vec![
            tensor("obs_mean", &[1, self.obs_size()], &self.obs_mean),
            tensor("obs_std", &[1, self.obs_size()], &self.obs_std),
            tensor("obs_lo", &[], &[-self.obs_clip]),
            tensor("obs_hi", &[], &[self.obs_clip]),
            tensor("act_lo", &[], &[-1.0]),
            tensor("act_hi", &[], &[1.0]),
        ];
        nodes.push(node("Sub", &["obs", "obs_mean"], "centered", &[]));
        nodes.push(node("Div", &["centered", "obs_std"], "scaled", &[]));
        nodes.push(node("Clip", &["scaled", "obs_lo", "obs_hi"], "x0", &[]));
        let last = self.layers.len() - 1;
        for (k, l) in self.layers.iter().enumerate() {
            let (w, b) = (format!("w{k}"), format!("b{k}"));
            inits.push(tensor(&w, &[l.inputs, l.outputs], &l.weight));
            inits.push(tensor(&b, &[l.outputs], &l.bias));
            let (x, y) = (format!("x{k}"), format!("y{k}"));
            nodes.push(node("Gemm", &[&x, &w, &b], &y, &[]));
            if k < last {
                nodes.push(node(
                    "Elu",
                    &[&y],
                    &format!("x{}", k + 1),
                    &[float_attr("alpha", 1.0)],
                ));
            }
        }
        nodes.push(node(
            "Clip",
            &[&format!("y{last}"), "act_lo", "act_hi"],
            "action",
            &[],
        ));
        let graph = [
            nodes.concat(),
            bytes_field(2, b"gaitkeeper_policy"),
            inits.concat(),
            message(11, &value_info("obs", self.obs_size())),
            message(12, &value_info("action", self.action_size())),
        ]
        .concat();
        let opset = [bytes_field(1, b""), int_field(2, 13)].concat();
        [
            int_field(1, 8), // IR version 8
            bytes_field(2, b"gaitkeeper"),
            message(7, &graph),
            message(8, &opset),
        ]
        .concat()
    }

    pub fn save_onnx(&self, path: &str) -> std::io::Result<()> {
        std::fs::write(path, self.to_onnx())
    }
}

/// Reads the policy file's little-endian words.
struct Reader<'a> {
    rest: &'a [u8],
}

impl Reader<'_> {
    fn word(&mut self) -> Result<[u8; 4], String> {
        let (w, rest) = self
            .rest
            .split_first_chunk::<4>()
            .ok_or("policy file is cut short")?;
        self.rest = rest;
        Ok(*w)
    }

    fn count(&mut self) -> Result<usize, String> {
        self.word().map(|w| u32::from_le_bytes(w) as usize)
    }

    fn floats(&mut self, k: usize) -> Result<Vec<f32>, String> {
        if k.saturating_mul(4) > self.rest.len() {
            return Err("policy file is cut short".into());
        }
        (0..k)
            .map(|_| self.word().map(f32::from_le_bytes))
            .collect()
    }
}

/// The few protobuf messages of ONNX the policy needs, written by hand.
mod onnx {
    fn varint(mut x: u64, out: &mut Vec<u8>) {
        while x >= 0x80 {
            out.push((x as u8) | 0x80);
            x >>= 7;
        }
        out.push(x as u8);
    }

    pub fn int_field(field: u32, x: u64) -> Vec<u8> {
        let mut b = Vec::new();
        varint((field as u64) << 3, &mut b);
        varint(x, &mut b);
        b
    }

    pub fn bytes_field(field: u32, data: &[u8]) -> Vec<u8> {
        let mut b = Vec::new();
        varint(((field as u64) << 3) | 2, &mut b);
        varint(data.len() as u64, &mut b);
        b.extend_from_slice(data);
        b
    }

    pub fn message(field: u32, body: &[u8]) -> Vec<u8> {
        bytes_field(field, body)
    }

    /// GraphProto.initializer (5): a float TensorProto.
    pub fn tensor(name: &str, dims: &[usize], data: &[f32]) -> Vec<u8> {
        let mut t = Vec::new();
        for &d in dims {
            t.extend(int_field(1, d as u64));
        }
        t.extend(int_field(2, 1)); // FLOAT
        t.extend(bytes_field(8, name.as_bytes()));
        let raw: Vec<u8> = data.iter().flat_map(|x| x.to_le_bytes()).collect();
        t.extend(bytes_field(9, &raw));
        message(5, &t)
    }

    /// AttributeProto with a float.
    pub fn float_attr(name: &str, value: f32) -> Vec<u8> {
        let mut a = bytes_field(1, name.as_bytes());
        a.push((2 << 3) | 5); // f, fixed32
        a.extend(value.to_le_bytes());
        a.extend(int_field(20, 1)); // type FLOAT
        a
    }

    /// GraphProto.node (1).
    pub fn node(op: &str, inputs: &[&str], output: &str, attrs: &[Vec<u8>]) -> Vec<u8> {
        let mut n = Vec::new();
        for i in inputs {
            n.extend(bytes_field(1, i.as_bytes()));
        }
        n.extend(bytes_field(2, output.as_bytes()));
        n.extend(bytes_field(3, output.as_bytes()));
        n.extend(bytes_field(4, op.as_bytes()));
        for a in attrs {
            n.extend(message(5, a));
        }
        message(1, &n)
    }

    /// ValueInfoProto of a float `[N, width]` tensor (N: any batch size).
    pub fn value_info(name: &str, width: usize) -> Vec<u8> {
        let dims = [
            message(1, &bytes_field(2, b"N")),
            message(1, &int_field(1, width as u64)),
        ]
        .concat();
        let tensor_type = [int_field(1, 1), message(2, &dims)].concat();
        [
            bytes_field(1, name.as_bytes()),
            message(2, &message(1, &tensor_type)),
        ]
        .concat()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 2 → 3 → 1, with made-up weights.
    fn tiny() -> Policy {
        Policy {
            obs_mean: vec![1.0, -2.0],
            obs_std: vec![2.0, 0.5],
            obs_clip: 5.0,
            layers: vec![
                Layer {
                    inputs: 2,
                    outputs: 3,
                    weight: vec![0.5, -1.0, 0.25, 2.0, 0.1, -0.3],
                    bias: vec![0.1, 0.0, -0.2],
                },
                Layer {
                    inputs: 3,
                    outputs: 1,
                    weight: vec![0.3, -0.2, 0.7],
                    bias: vec![0.05],
                },
            ],
        }
    }

    #[test]
    fn act_is_normalize_dense_elu_dense_clamp() {
        let p = tiny();
        p.validate().unwrap();
        let obs = [2.0f32, -2.5];
        // By hand.
        let x = [(2.0f32 - 1.0) / 2.0, (-2.5f32 + 2.0) / 0.5]; // [0.5, -1]
        let elu = |v: f32| if v > 0.0 { v } else { v.exp() - 1.0 };
        let h = [
            elu(0.1 + x[0] * 0.5 + x[1] * 2.0),
            elu(-x[0] + x[1] * 0.1),
            elu(-0.2 + x[0] * 0.25 + x[1] * -0.3),
        ];
        let y = 0.05 + h[0] * 0.3 + h[1] * -0.2 + h[2] * 0.7;
        let a = p.act(&obs);
        assert!((a[0] - y).abs() < 1e-6, "{} vs {y}", a[0]);
        // Far-off inputs: normalized input clipped, action clamped.
        let big = p.act(&[1e9, -1e9]);
        assert!(big[0].abs() <= 1.0);
        assert_eq!(big, p.act(&[1.0 + 2.0 * 5.0, -2.0 - 0.5 * 5.0]));
    }

    #[test]
    fn a_sandbox_runs_a_policy_exactly_as_training_does() {
        use crate::train::envs::{Rng, VecEnv};
        use crate::train::tasks::walk::QuadrupedWalk;
        use crate::world::sandbox::Sandbox;
        // A random 48 -> 32 -> 12 policy: actions that vary with the state.
        let mut rng = Rng::new(5);
        let mut w = |n: usize| (0..n).map(|_| (0.3 * rng.normal()) as f32).collect();
        let policy = Policy {
            obs_mean: vec![0.0; 48],
            obs_std: vec![1.0; 48],
            obs_clip: 5.0,
            layers: vec![
                Layer {
                    inputs: 48,
                    outputs: 32,
                    weight: w(48 * 32),
                    bias: w(32),
                },
                Layer {
                    inputs: 32,
                    outputs: 12,
                    weight: w(32 * 12),
                    bias: w(12),
                },
            ],
        };
        let task = || QuadrupedWalk {
            max_episode_steps: 1000,
            ..Default::default()
        };
        let model = task().model();

        let mut env = VecEnv::new(crate::CpuBatch::new(model.clone(), 1), task(), 3);
        env.reset(&[0]); // episode clock at 0 (VecEnv::new spreads them out)
        let mut sb = Sandbox::new(model);
        sb.data.qpos.copy_from_slice(&env.data(0).qpos); // the same (random) start
        sb.data.qvel.copy_from_slice(&env.data(0).qvel);
        sb.set_controller(Box::new(TaskPolicy::new(task(), policy.clone()).unwrap()));

        for _ in 0..25 {
            env.step(&policy.act(&env.obs));
            for _ in 0..task().substeps {
                sb.step();
            }
        }
        let (mut q, mut v) = (vec![0.0; sb.model.nq()], vec![0.0; sb.model.nv()]);
        crate::BatchSim::get_state(&mut env.sim, &mut q, &mut v);
        let gap = q
            .iter()
            .zip(&sb.data.qpos)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f64::max);
        assert!(gap < 1e-9, "sandbox and VecEnv drift apart by {gap}");
        assert!(
            (q[0] - sb.model.qpos0[0]).abs() > 1e-3,
            "it should have moved"
        );
    }

    #[test]
    fn file_round_trip_and_damaged_files_are_refused() {
        let p = tiny();
        let b = p.to_bytes();
        assert_eq!(Policy::from_bytes(&b).unwrap(), p);
        assert!(Policy::from_bytes(&b[..b.len() - 3]).is_err());
        assert!(Policy::from_bytes(b"hello").is_err());
        let mut wrong = p.clone();
        wrong.layers[1].inputs = 4;
        assert!(Policy::from_bytes(&wrong.to_bytes()).is_err());
    }

    #[test]
    fn onnx_starts_like_an_onnx_model() {
        let b = tiny().to_onnx();
        assert_eq!(&b[..2], &[0x08, 8]); // ir_version = 8
        let has = |s: &[u8]| b.windows(s.len()).any(|w| w == s);
        for op in ["Gemm", "Elu", "Clip", "Sub", "Div", "obs_mean", "action"] {
            assert!(has(op.as_bytes()), "{op}");
        }
    }
}
