/// Index of the world body. Every body has it
pub const WORLD: usize = 0;

#[derive(Debug, Copy, PartialEq, Clone)]
pub enum JointKind {
    Free,
    Ball,
    Hinge,
    Slide,
}

impl JointKind {
    pub fn nq(&self) -> usize {
        match self {
            JointKind::Free => 7,
            JointKind::Ball => 4,
            JointKind::Hinge | JointKind::Slide => 1,
        }
    }

    pub fn nv(&self) -> usize {
        match self {
            JointKind::Free => 6,
            JointKind::Ball => 3,
            JointKind::Hinge | JointKind::Slide => 1,
        }
    }
}

#[derive(Debug, Default, PartialEq, Clone)]
pub struct Bodies {
    pub name: Vec<String>,
    /// Parent body index, `None` only for the world body.
    pub parent: Vec<Option<usize>>,
    pub mass: Vec<f64>,
    pub pos: Vec<[f64; 3]>,
    pub quat: Vec<[f64; 4]>,
    pub ipos: Vec<[f64; 3]>,
    pub inertia: Vec<[f64; 3]>,
}

#[derive(Debug, PartialEq, Clone, Default)]
pub struct Joints {
    pub kind: Vec<JointKind>,
    pub body: Vec<usize>,
    pub qpos_adr: Vec<usize>,
    pub dof_adr: Vec<usize>,
    pub axis: Vec<[f64; 3]>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Model {
    pub timestep: f64,
    pub gravity: [f64; 3],
    pub bodies: Bodies,
    pub joints: Joints,
    nq: usize,
    nv: usize,
}

impl Model {
    pub fn new(timestep: f64) -> Self {
        assert!(timestep > 0.0, "timestep must be positive");

        let mut model = Self {
            timestep,
            gravity: [0.0, 0.0, -9.81],
            bodies: Bodies::default(),
            joints: Joints::default(),
            nq: 0,
            nv: 0,
        };
        model.push_body("world", None, BodyDesc::default());
        model
    }

    /// Number of bodies including the world body.
    pub fn nbody(&self) -> usize {
        self.bodies.name.len()
    }

    /// Number of joints
    pub fn njoints(&self) -> usize {
        self.joints.kind.len()
    }

    ///Total number of position values (length of qpos)
    pub fn nq(&self) -> usize {
        self.nq
    }

    ///Total number of velocity values (length of qvel)
    pub fn nv(&self) -> usize {
        self.nv
    }

    /// Add a body attached to the parent and returns its index
    pub fn add_body(&mut self, name: &str, parent: usize, desc: BodyDesc) -> usize {
        assert!(parent < self.nbody(), "parent body {parent} does not exist");
        assert!(desc.mass >= 0.0, "mass must not be negative");
        assert!(
            desc.inertia.iter().all(|&i| i >= 0.0),
            "intertia must not be negative"
        );

        self.push_body(name, Some(parent), desc);

        self.nbody() - 1
    }

    pub fn add_joint(&mut self, body: usize, kind: JointKind, axis: [f64; 3]) -> usize {
        assert!(body != WORLD, "The world body cannot have a joint");
        assert!(body < self.nbody(), "body {body} does not exist");

        self.joints.kind.push(kind);
        self.joints.body.push(body);
        // This joints value starts where the previous joint ended.
        self.joints.qpos_adr.push(self.nq);
        self.joints.dof_adr.push(self.nv);
        self.joints.axis.push(normalize(axis));

        self.nq += kind.nq();
        self.nv += kind.nv();

        self.njoints() - 1
    }

    fn push_body(&mut self, name: &str, parent: Option<usize>, desc: BodyDesc) {
        self.bodies.name.push(name.to_string());
        self.bodies.parent.push(parent);
        self.bodies.pos.push(desc.pos);
        self.bodies.quat.push(normalize(desc.quat));
        self.bodies.mass.push(desc.mass);
        self.bodies.ipos.push(desc.ipos);
        self.bodies.inertia.push(desc.inertia);
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct BodyDesc {
    /// Position of the body frame in the parent's frame.
    pub pos: [f64; 3],

    /// Orientation of the body frame in the parent's frame, as [w, x, y, z]
    pub quat: [f64; 4],
    pub mass: f64,
    /// Center of mass in body's own frame
    pub ipos: [f64; 3],
    /// Diagonal rotational inertia about the center of mass
    pub inertia: [f64; 3],
}

// We use this default because the #[derive(Default)] would make everything 0 for quaternion, so that is invalid
impl Default for BodyDesc {
    fn default() -> Self {
        Self {
            pos: [0.0; 3],
            quat: [1.0, 0.0, 0.0, 0.0],
            mass: 0.0,
            ipos: [0.0; 3],
            inertia: [0.0; 3],
        }
    }
}

fn normalize<const N: usize>(v: [f64; N]) -> [f64; N] {
    let norm = v.iter().map(|x| x * x).sum::<f64>().sqrt();
    assert!(norm > 1e-12, "cannot normalize a zro length vector");
    v.map(|x| x / norm)
}

#[cfg(test)]
mod tests {

    use super::*;

    #[test]
    fn bodies_from_a_tree() {
        let mut model = Model::new(0.002);
        let base = model.add_body(
            "base",
            WORLD,
            BodyDesc {
                mass: 10.0,
                ..Default::default()
            },
        );
        let thigh = model.add_body(
            "thigh",
            base,
            BodyDesc {
                mass: 1.0,
                ..Default::default()
            },
        );

        assert_eq!(model.bodies.parent[base], Some(WORLD));
        assert_eq!(model.bodies.parent[thigh], Some(base));
    }

    #[test]
    fn all_joint_sizes() {
        assert_eq!(JointKind::Free.nq(), 7);
        assert_eq!(JointKind::Ball.nq(), 4);
        assert_eq!(JointKind::Hinge.nq(), 1);
        assert_eq!(JointKind::Slide.nq(), 1);

        assert_eq!(JointKind::Free.nv(), 6);
        assert_eq!(JointKind::Ball.nv(), 3);
        assert_eq!(JointKind::Hinge.nv(), 1);
        assert_eq!(JointKind::Slide.nv(), 1);
    }

    #[test]
    fn check_model() {
        let test_model = Model::new(0.002);
        assert_eq!(test_model.timestep, 0.002);
        assert_eq!(test_model.gravity, [0.0, 0.0, -9.81]);
    }

    #[test]
    #[should_panic(expected = "timestep must be positive")]
    fn zero_timestep_panics() {
        Model::new(0.0);
    }

    #[test]
    fn new_body_has_only_world() {
        let model = Model::new(0.002);
        assert_eq!(model.nbody(), 1);
        assert_eq!(model.bodies.name[WORLD], "world".to_string());
        assert_eq!(model.bodies.parent[WORLD], None);
    }

    #[test]
    fn new_model_has_no_joints() {
        let model = Model::new(0.002);
        assert_eq!(model.nq(), 0);
        assert_eq!(model.nv(), 0);
        assert_eq!(model.njoints(), 0);
    }
}
