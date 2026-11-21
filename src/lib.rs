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
            JointKind::Hinge => 1,
            JointKind::Slide => 1,
        }
    }

    pub fn nv(&self) -> usize {
        match self {
            JointKind::Free => 6,
            JointKind::Ball => 3,
            JointKind::Hinge => 1,
            JointKind::Slide => 1,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hinge_has_one_position_value() {
        assert_eq!(JointKind::Hinge.nq(), 1);
    }

    #[test]
    fn free_has_six_velocity_values() {
        assert_eq!(JointKind::Free.nv(), 6)
    }
}
