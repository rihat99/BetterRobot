"""Forward kinematics state fields and Jacobians against their oracles.

`kinematics.forward_kinematics` state fields agree with the poses, and
`frame_jacobian` agrees with autograd.
"""

import pytest
import torch

import better_robot as br
from better_robot import dynamics, kinematics
from better_robot.io import ModelBuilder, build_model
from better_robot.lie import so3
from better_robot.model import JointRevolute
from tests.support.robots import panda_urdf


def test_state_fields_agree_with_poses_and_frame_jacobian_with_autograd():
    """State fields agree with the poses, and `frame_jacobian` with autograd."""
    model = br.load(panda_urdf(), dtype=torch.float64)
    generator = torch.Generator().manual_seed(0)
    q = torch.stack([model.random_configuration(generator=generator) for _ in range(4)])
    frame = "panda_hand"

    state = kinematics.forward_kinematics(model, q)
    torch.testing.assert_close(
        state.frame_translations, state.frame_poses[..., :3], atol=1e-14, rtol=0.0
    )
    torch.testing.assert_close(
        state.frame_rotations,
        so3.to_matrix(state.frame_poses[..., 3:]),
        atol=1e-14,
        rtol=0.0,
    )

    hand = model.frame_id(frame)
    torch.testing.assert_close(state.frame_pose_of(hand), state.frame_poses[:, hand])
    assert state.frame_rotations.shape == (4, model.nframes, 3, 3)
    with pytest.raises(AttributeError):
        state.q = q

    jacobian = kinematics.frame_jacobian(model, state, frame=frame)
    frame_id = model.frame_id(frame)

    # (3, 4, nq). Panda has nq == nv.
    position_jacobian = torch.autograd.functional.jacobian(
        lambda x: (
            kinematics.forward_kinematics(model, x)
            .frame_translations[:, frame_id]
            .sum(0)
        ),
        q,
    )
    torch.testing.assert_close(
        jacobian[:, :3, :], position_jacobian.permute(1, 0, 2), atol=1e-12, rtol=0.0
    )


def test_joint_pose_of_reads_the_named_joint():
    """`joint_pose_of` by id or name equals the joint's row of `joint_poses`.

    This holds for every joint.
    """
    model = br.load(panda_urdf(), dtype=torch.float64)
    generator = torch.Generator().manual_seed(1)
    q = torch.stack([model.random_configuration(generator=generator) for _ in range(3)])
    state = kinematics.forward_kinematics(model, q)

    for joint_id, name in enumerate(model.joint_names):
        torch.testing.assert_close(
            state.joint_pose_of(joint_id),
            state.joint_poses[:, joint_id],
            atol=0.0,
            rtol=0.0,
        )

        torch.testing.assert_close(
            state.joint_pose_of(name),
            state.joint_poses[:, joint_id],
            atol=0.0,
            rtol=0.0,
        )


def test_state_is_differentiable_in_model_values_and_under_torch_func():
    """FK is differentiable in model values, and `torch.func` matches autograd."""
    model = br.load(panda_urdf(), dtype=torch.float64)
    q = model.q_neutral.expand(2, -1)
    hand = model.frame_id("panda_hand")

    def hand_position(placements: torch.Tensor) -> torch.Tensor:
        """Return the (3,) hand position summed over the batch, at `placements`."""
        moved = model.with_values(joint_placements=placements)
        moved_state = kinematics.forward_kinematics(moved, q)
        return moved_state.frame_translations[:, hand].sum(0)

    placements = model.joint_placements.clone()
    by_func = torch.func.jacrev(hand_position)(placements)
    by_autograd = torch.autograd.functional.jacobian(hand_position, placements)
    torch.testing.assert_close(by_func, by_autograd)
    # Moving a joint origin moves the hand.
    assert float(by_func[:, :, :3].abs().max()) > 0.5

    hand_jacobian = torch.func.jacrev(
        lambda x: (
            kinematics.forward_kinematics(model, x).frame_translations[:, hand].sum(0)
        )
    )
    by_q = hand_jacobian(q)
    state = kinematics.forward_kinematics(model, q)
    jacobian = kinematics.frame_jacobian(model, state, frame=hand)
    torch.testing.assert_close(
        by_q.permute(1, 0, 2), jacobian[:, :3, :], atol=1e-12, rtol=0.0
    )


def test_unaligned_axis_moved_placement_and_inference_mode_first_call():
    """Unaligned axes, inference-mode first calls and moved placements work.

    An unaligned joint axis gives orthonormal rotations equal to the pose quaternions.
    A first call in inference mode leaves autograd working. A moved placement in a new
    model moves the joint.
    """
    builder = ModelBuilder("axis")
    base = builder.add_body("base", mass=1.0)
    link = builder.add_body("link", mass=1.0)
    builder.add_joint(
        "joint",
        kind=JointRevolute(axis=(0.6, 0.8, 0.0)),
        parent=base,
        child=link,
        origin=torch.tensor([0.1, 0.2, 0.3, 0.0, 0.0, 0.0, 1.0]),
    )
    model = build_model(builder.finalize(), dtype=torch.float64)
    q = torch.tensor([[0.7], [-2.1]], dtype=torch.float64)

    with torch.inference_mode():
        kinematics.forward_kinematics(model, q)
    q_grad = q.clone().requires_grad_(True)
    state = kinematics.forward_kinematics(model, q_grad)
    state.joint_translations.sum().backward()

    state = br.forward_kinematics(model, q)
    rotation = state.joint_rotations
    torch.testing.assert_close(
        rotation @ rotation.mT,
        torch.eye(3, dtype=torch.float64).expand_as(rotation),
        atol=1e-14,
        rtol=0.0,
    )
    torch.testing.assert_close(
        rotation, so3.to_matrix(state.joint_poses[..., 3:]), atol=1e-14, rtol=0.0
    )

    placements = model.joint_placements.clone()
    placements[-1, 0] += 1.0
    moved_model = model.with_values(joint_placements=placements)
    moved = kinematics.forward_kinematics(moved_model, q)
    torch.testing.assert_close(
        moved.joint_translations[:, -1, 0],
        state.joint_translations[:, -1, 0].detach() + 1.0,
    )


def test_empty_batch_flows_through_fk_and_dynamics():
    """A zero-size batch flows through FK and both dynamics functions.

    A zero-size batch must not hit `reshape(0, -1)`, which cannot infer the trailing
    size.
    """

    model = br.load(
        panda_urdf(), root_joint=br.model.JointFreeFlyer(), dtype=torch.float64
    )
    state = br.forward_kinematics(model, model.q_neutral.expand(0, -1))
    v = torch.zeros(0, model.nv, dtype=torch.float64)
    assert state.frame_poses.shape == (0, model.nframes, 7)
    assert dynamics.forward_dynamics(model, state, v=v, tau=v).shape == (0, model.nv)
    assert dynamics.inverse_dynamics(model, state, v=v, a=v).shape == (0, model.nv)
