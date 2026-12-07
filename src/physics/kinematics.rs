//! Kinematics: where every body is (`fwd_position`) and how fast it moves (`fwd_velocity`).

use crate::math::*;
use crate::physics::data::Data;
use crate::physics::model::{JointKind, Model, WORLD};

const UNIT: [Vec3; 3] = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];

/// Compute body poses (`xpos`, `xquat`, `xipos`), spatial inertias (`cinert`)
/// and DOF motion axes (`cdof`) from `qpos`.
pub fn fwd_position(model: &Model, data: &mut Data) {
    let b = &model.bodies;
    let j = &model.joints;
    data.xpos[WORLD] = [0.0; 3];
    data.xquat[WORLD] = [1.0, 0.0, 0.0, 0.0];
    data.xipos[WORLD] = [0.0; 3];

    // Parents always have a smaller index than children, so one forward pass works.
    for body in 1..model.nbody() {
        let parent = b.parent[body].expect("only the world has no parent");

        // 1. Fixed offset from the parent (a mocap body: where data puts it; its parent is
        // the world).
        let (mut pos, mut quat) = match b.mocap[body] {
            Some(m) => (data.mocap_pos[m], quat_normalize(data.mocap_quat[m])),
            None => (
                add(
                    data.xpos[parent],
                    quat_rotate(data.xquat[parent], b.pos[body]),
                ),
                quat_mul(data.xquat[parent], b.quat[body]),
            ),
        };

        // 2. Joint motion, applied in the order the joints were added.
        for jnt in model.body_joints(body) {
            let qa = j.qpos_adr[jnt];
            let da = j.dof_adr[jnt];
            let q = &data.qpos;
            match j.kind[jnt] {
                JointKind::Free => {
                    // qpos holds the world pose directly: [x y z | qw qx qy qz].
                    pos = [q[qa], q[qa + 1], q[qa + 2]];
                    quat = quat_normalize([q[qa + 3], q[qa + 4], q[qa + 5], q[qa + 6]]);
                    for k in 0..3 {
                        // Linear velocity in world frame...
                        let e = UNIT[k];
                        data.cdof[da + k] = [0.0, 0.0, 0.0, e[0], e[1], e[2]];
                        // ...angular velocity in the body's local frame.
                        data.cdof[da + 3 + k] = motion_about_point(quat_rotate(quat, UNIT[k]), pos);
                    }
                }
                JointKind::Ball => {
                    // About the joint's anchor: the body origin moves with the turn.
                    let jp = j.pos[jnt];
                    let anchor = add(pos, quat_rotate(quat, jp));
                    quat = quat_mul(
                        quat,
                        quat_normalize([q[qa], q[qa + 1], q[qa + 2], q[qa + 3]]),
                    );
                    for k in 0..3 {
                        data.cdof[da + k] = motion_about_point(quat_rotate(quat, UNIT[k]), anchor);
                    }
                    if jp != [0.0; 3] {
                        pos = sub(anchor, quat_rotate(quat, jp));
                    }
                }
                JointKind::Hinge => {
                    let jp = j.pos[jnt];
                    let anchor = add(pos, quat_rotate(quat, jp));
                    let axis = quat_rotate(quat, j.axis[jnt]);
                    data.cdof[da] = motion_about_point(axis, anchor);
                    let angle = q[qa] - j.reference[jnt];
                    quat = quat_mul(quat, quat_from_axis_angle(j.axis[jnt], angle));
                    if jp != [0.0; 3] {
                        pos = sub(anchor, quat_rotate(quat, jp));
                    }
                }
                JointKind::Slide => {
                    let axis = quat_rotate(quat, j.axis[jnt]);
                    data.cdof[da] = [0.0, 0.0, 0.0, axis[0], axis[1], axis[2]];
                    pos = add(pos, scale(axis, q[qa] - j.reference[jnt]));
                }
            }
        }

        data.xpos[body] = pos;
        data.xquat[body] = quat;
        data.xipos[body] = add(pos, quat_rotate(quat, b.ipos[body]));
        let inertia_axes = quat_mul(quat, b.iquat[body]);
        data.cinert[body] = spatial_inertia(
            b.mass[body],
            data.xipos[body],
            inertia_axes,
            b.inertia[body],
        );
    }
}

/// Compute body velocities (`cvel`) and how the DOF axes change (`cdof_dot`) from `qvel`.
/// Requires `fwd_position` first.
pub fn fwd_velocity(model: &Model, data: &mut Data) {
    let j = &model.joints;
    data.cvel[WORLD] = [0.0; 6];

    for body in 1..model.nbody() {
        let parent = model.bodies.parent[body].unwrap();
        // A body moves like its parent, plus whatever its own joints add.
        let mut v = data.cvel[parent];

        for jnt in model.body_joints(body) {
            let da = j.dof_adr[jnt];
            let mut dofs = da..da + j.kind[jnt].nv();

            if j.kind[jnt] == JointKind::Free {
                // Translational axes are fixed in the world: they never change.
                for d in da..da + 3 {
                    data.cdof_dot[d] = [0.0; 6];
                    sp_add_scaled(&mut v, &data.cdof[d], data.qvel[d]);
                }
                dofs = da + 3..da + 6;
            }
            // An axis carried along by velocity v changes at rate v × axis.
            for d in dofs.clone() {
                data.cdof_dot[d] = cross_motion(&v, &data.cdof[d]);
            }
            for d in dofs {
                sp_add_scaled(&mut v, &data.cdof[d], data.qvel[d]);
            }
        }
        data.cvel[body] = v;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::physics::model::BodyDesc;
    use std::f64::consts::FRAC_PI_2;

    fn close(a: &[f64], b: &[f64]) -> bool {
        a.iter().zip(b).all(|(x, y)| (x - y).abs() < 1e-9)
    }

    #[test]
    fn two_link_arm_reaches_expected_point() {
        // Two 1 m links, hinges about z. Bend the elbow 90°: tip goes from (2,0,0) to (1,1,0).
        let mut m = Model::new(0.001);
        let upper = m.add_body("upper", WORLD, BodyDesc::default());
        m.add_joint(upper, JointKind::Hinge, [0.0, 0.0, 1.0]);
        let lower = m.add_body(
            "lower",
            upper,
            BodyDesc {
                pos: [1.0, 0.0, 0.0],
                ..Default::default()
            },
        );
        m.add_joint(lower, JointKind::Hinge, [0.0, 0.0, 1.0]);
        let tip = m.add_body(
            "tip",
            lower,
            BodyDesc {
                pos: [1.0, 0.0, 0.0],
                ..Default::default()
            },
        );

        let mut d = Data::new(&m);
        d.qpos[1] = FRAC_PI_2;
        fwd_position(&m, &mut d);
        assert!(close(&d.xpos[tip], &[1.0, 1.0, 0.0]));
    }

    #[test]
    fn slide_moves_body_along_axis() {
        let mut m = Model::new(0.001);
        let cart = m.add_body("cart", WORLD, BodyDesc::default());
        m.add_joint(cart, JointKind::Slide, [1.0, 0.0, 0.0]);
        let mut d = Data::new(&m);
        d.qpos[0] = 0.5;
        fwd_position(&m, &mut d);
        assert!(close(&d.xpos[cart], &[0.5, 0.0, 0.0]));
    }

    #[test]
    fn spinning_hinge_tip_velocity() {
        // Hinge about z at the origin spinning at 2 rad/s: point (1,0,0) moves at (0,2,0).
        let mut m = Model::new(0.001);
        let arm = m.add_body("arm", WORLD, BodyDesc::default());
        m.add_joint(arm, JointKind::Hinge, [0.0, 0.0, 1.0]);
        let mut d = Data::new(&m);
        d.qvel[0] = 2.0;
        fwd_position(&m, &mut d);
        fwd_velocity(&m, &mut d);
        let (w, v0) = (
            [d.cvel[arm][0], d.cvel[arm][1], d.cvel[arm][2]],
            [d.cvel[arm][3], d.cvel[arm][4], d.cvel[arm][5]],
        );
        // velocity of point p = v0 + w × p
        assert!(close(&add(v0, cross(w, [1.0, 0.0, 0.0])), &[0.0, 2.0, 0.0]));
    }
}
