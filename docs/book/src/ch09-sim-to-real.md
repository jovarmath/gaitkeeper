# Sim to real

A policy that is perfect in simulation can fail on the robot. The simulator's robot is not
the real one: masses and motors differ by a few percent, the floor is more or less
slippery, sensors are noisy and late, commands arrive late, motors lose torque at speed. A
policy trained on one exact simulated robot learns to count on those exact details.

The fix is to train on *many* slightly different robots, with *imperfect* sensing and
actuation, so that the real robot is just one more variation. gaitkeeper has three tools
for that, then a way to take the trained policy off the training machine.

## 1. Domain randomization

`train::randomize::Randomization` draws a new variant of the model for every env at every
episode start. Ranges are scale factors, `None` leaves a quantity alone:

| Field | Varies |
|---|---|
| `mass` | each body's mass and inertia |
| `com_shift` | each body's centre of mass (m) |
| `payload` | extra mass on the base (kg) |
| `friction` | friction of every surface |
| `strength` | each actuator's force (gain, bias, torque–speed peak) |
| `damping`, `joint_friction`, `armature` | joint losses and rotor inertia |
| `joint_offset` | each joint's zero: miscalibrated encoders (rad) |
| `push` | random shoves of the base during the episode |

`Randomization::locomotion()` has ranges used in published legged-robot work.

## 2. Imperfect sensing and actuation

`train::realism::Realism` makes what the policy sees and does more like the real loop:

- `Sensing`: fresh `noise` on every reading, a `bias` that stays for the episode, a
  `delay` of whole control steps, `dropout`s (the previous reading again);
- `Actuation`: commands take effect `delay` physics steps late, with `noise`.

`Realism::legged()` has typical values. By default every observation gets the same noise;
a task can say which are exact (a command, a target) or worse than others by overriding
`Task::obs_noise` (1 = normal, 0 = exact):

```rust,ignore
fn obs_noise(&self) -> Vec<f32> {
    vec![1.0, 1.0, 2.0, 0.0] // sin q, cos q, a noisier velocity, an exact target
}
```

`VecEnv::clean_obs` keeps the true observations: a critic may learn from those while the
policy sees the noisy ones (asymmetric actor-critic).

## 3. Motors that fade

An electric motor gives its full torque only at standstill; at speed the back-EMF leaves
less (`peak · (1 − |speed| / no_load_speed)`). MuJoCo has no such limit, and policies
trained without it ask for torque the real motor can't give when the legs move fast.

```rust
let mut model = gaitkeeper::models::pendulum_chain(1, 1e-3);
let motor = model.add_motor(0, 10.0, 10.0);
model.set_torque_speed(motor, 10.0, 20.0); // 10 N·m at rest, none at 20 rad/s
```

Take the numbers from the motor's data sheet (stall torque or the driver's current limit,
and no-load speed after the gearbox).

## 4. Play in the gears

Geared joints have backlash: the output can turn a little before the gear teeth meet. A
servo holding a load sags by half of it, and when the load reverses (a leg going from
stance to swing) the joint swings across the gap before the servo catches it.

```rust
let mut model = gaitkeeper::models::pendulum_chain(1, 1e-3);
let servo = model.add_position_actuator(0, 50.0, 2.0, 20.0);
model.set_backlash(servo, 0.5f64.to_radians()); // half a degree of play in all
```

Torque motors pass their force through whole; only their encoder reads from the motor
side (see `Model::set_backlash`). To train robustly against an unknown amount, draw it per
episode: `Randomization { backlash: Some([0.0, 0.01]), .. }`.

## Checking a controller under all of it

Turning these on is two calls on the `VecEnv`. Before training, it is worth seeing how a
controller you already have copes. Here, chapter 7's PD controller:

```rust
use gaitkeeper::prelude::*;
use gaitkeeper::train::realism::{Actuation, Sensing};
# /// Hold a pendulum at a target angle with a motor.
# struct Hold;
#
# impl Task for Hold {
#     /// Per-env memory: this episode's target angle.
#     type State = f64;
#
#     fn obs_size(&self) -> usize {
#         4 // sin q, cos q, q̇, target
#     }
#     fn action_size(&self) -> usize {
#         1 // motor torque
#     }
#     fn max_episode_steps(&self) -> u32 {
#         100 // 100 × 20 ms = 2 s
#     }
#     fn info_names(&self) -> Vec<String> {
#         vec!["error".into()] // logged during training
#     }
#
#     fn reset(&self, _: &Model, rng: &mut Rng, qpos: &mut [f64], qvel: &mut [f64], target: &mut f64) {
#         // Randomize the start: a policy that only ever saw one start knows only that one.
#         qpos[0] = rng.range(-0.5, 0.5);
#         qvel[0] = rng.range(-1.0, 1.0);
#         *target = rng.range(-1.2, 1.2);
#     }
#
#     fn apply_action(&self, _: &Model, action: &[f32], ctrl: &mut [f64]) {
#         ctrl[0] = action[0] as f64; // the motor's gain turns [-1, 1] into ±10 N·m
#     }
#
#     fn observe(&self, ctx: &Ctx, target: &f64, obs: &mut [f32]) {
#         let (q, v) = (ctx.data.qpos[0], ctx.data.qvel[0]);
#         obs.copy_from_slice(&[q.sin() as f32, q.cos() as f32, v as f32, *target as f32]);
#     }
#
#     fn evaluate(&self, ctx: &Ctx, target: &mut f64, info: &mut [f32]) -> Outcome {
#         let error = ctx.data.qpos[0] - *target;
#         info[0] = error.abs() as f32;
#         Outcome {
#             // Smooth rewards learn best: 1 at the target, falling off around it,
#             // minus a little for effort.
#             reward: ((-4.0 * error * error).exp() - 0.01 * (ctx.action[0] as f64).powi(2)) as f32,
#             terminated: false, // nothing to fail here; a walker would end on a fall
#         }
#     }
# }
#
# fn arm() -> Model {
#     let mut model = gaitkeeper::models::pendulum_chain(1, 1e-3);
#     model.add_motor(0, 10.0, 10.0); // ctrl 1 → 10 N·m
#     model
# }
fn pd(o: &[f32]) -> f32 {
    let q = o[0].atan2(o[1]);
    (0.49 * q.sin() + 3.0 * (o[3] - q) - 0.3 * o[2]).clamp(-1.0, 1.0)
}
let score = |env: &mut VecEnv<CpuBatch, Hold>| {
    let mut total = 0.0;
    for _ in 0..300 {
        let actions: Vec<f32> = env.obs.chunks(4).map(pd).collect();
        total += env.step(&actions).reward.iter().sum::<f32>();
    }
    total / (300.0 * 64.0)
};

let mut perfect = VecEnv::new(CpuBatch::new(arm(), 64), Hold, 0);

let mut varied = VecEnv::new(CpuBatch::new(arm(), 64), Hold, 0);
varied.randomize(Randomization {
    mass: Some([0.5, 2.0]),     // half to twice as heavy
    strength: Some([0.6, 1.0]), // a weaker motor
    ..Default::default()
})?;

let mut late = VecEnv::new(CpuBatch::new(arm(), 64), Hold, 0);
late.realism(Realism {
    sensing: Some(Sensing { noise: 0.02, bias: 0.05, delay: [1, 2], dropout: 0.05 }),
    actuation: Some(Actuation { delay: [5, 20], noise: 0.05 }),
})?;

let (p, v, l) = (score(&mut perfect), score(&mut varied), score(&mut late));
println!("perfect {p:.3}, randomized {v:.3}, late and noisy {l:.3}");
assert!(v < p && l < p);
# Ok::<(), String>(())
```

```text
perfect 0.926, randomized 0.905, late and noisy 0.886
```

The PD controller holds up fairly well: this task is easy, and its feedback corrects most
errors. Its gravity term (`0.49 sin q`) assumes the nominal mass, so heavier arms sag. A
policy trained with the same `randomize` and `realism` settings learns to cope with
exactly these conditions. For a walking robot the differences are much larger.

## 5. Taking the policy to the robot

`Ppo::policy()` gives the trained actor on its own (`train::policy::Policy`): the
observation scaling from training, the layers, and the clamp to [-1, 1]. Save it in either
form:

```rust,ignore
let policy = ppo.policy();
policy.save("hold.policy")?;    // gaitkeeper's own format, for a Rust program
policy.save_onnx("hold.onnx")?; // ONNX, for onnxruntime / TensorRT / OpenVINO
```

`examples/export.rs` does this for the trained trot policy and checks the result: the
exported policy matches the network to 6e-7, and onnxruntime matches it to 5e-7.

**On the robot, in Rust**: `Policy` needs nothing but the standard library, so it builds
for any target. The control loop is yours: read the sensors into the observation exactly as
`Task::observe` does, run the policy, turn its actions into motor commands exactly as
`Task::apply_action` does, at the training control rate.

```rust
use gaitkeeper::train::policy::Policy;
# use gaitkeeper::train::policy::Layer;
# let path = std::env::temp_dir().join("gaitkeeper_tutorial_hold.policy");
# let path = path.to_str().unwrap();
# Policy {
#     obs_mean: vec![0.0; 4], obs_std: vec![1.0; 4], obs_clip: 5.0,
#     layers: vec![Layer { inputs: 4, outputs: 1, weight: vec![0.1, 0.2, -0.3, 0.5], bias: vec![0.0] }],
# }.save(path).unwrap();
# fn read_encoder() -> (f64, f64) { (0.1, 0.0) }
# fn set_motor_torque(_: f64) {}
# fn wait_for_next_tick() {}

let policy = Policy::load(path)?; // e.g. "hold.policy"
let target = 0.8;
for _ in 0..3 { // forever, on the robot
    // 1. Observe, as Hold::observe does.
    let (q, v) = read_encoder();
    let obs = [q.sin() as f32, q.cos() as f32, v as f32, target as f32];
    // 2. Decide.
    let action = policy.act(&obs);
    // 3. Act, as Hold::apply_action plus the motor's gain (ctrl 1 → 10 N·m).
    set_motor_torque(10.0 * action[0] as f64);
    wait_for_next_tick(); // 20 ms: the rate it was trained at
}
# Ok::<(), String>(())
```

**With ONNX**: the model takes `obs` (`[N, obs_size]`, raw observations: the scaling is
inside) and gives `action` (`[N, action_size]`, in [-1, 1]). From Python, for example:

```text
import numpy as np, onnxruntime as ort
policy = ort.InferenceSession("hold.onnx")
action = policy.run(["action"], {"obs": obs.reshape(1, -1).astype(np.float32)})[0][0]
```

## A checklist before hardware

1. The observation contains only what the robot measures, in the same units and order.
2. Train with `randomize` (start from `Randomization::locomotion()` for legged robots)
   and `realism` (`Realism::legged()`), with the motors' torque–speed limits set.
3. The control rate in training (`timestep × substeps`) is the robot's.
4. The trained policy still scores well with randomization and realism made *stronger*
   than in training (as in the check above).
5. On the robot: the same observation code, the same action scaling, actuator limits on,
   and a way to stop it at once.

Next: [Control: inverse dynamics and derivatives](ch10-control.md).
