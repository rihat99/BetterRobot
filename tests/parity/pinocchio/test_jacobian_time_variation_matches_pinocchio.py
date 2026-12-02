"""Jacobian time-variation (J̇) parity for all three reference frames.

This anchors `joint_jacobian_time_variation` and `frame_jacobian_time_variation`
against Pinocchio's `computeJointJacobiansTimeVariation` oracle. It includes the
`nq != nv` joints (free-flyer, spherical), where a wrong frame convention or a
dropped transport term would hide on Panda.

BetterRobot keeps the fixed joints Pinocchio merges, so joints and frames are
resolved by name in both models (see `test_joint_jacobian_matches_pinocchio`).

Tolerances match the static Jacobian files (`atol=1e-12, rtol=1e-10`, float64). The
measured gap is 1e-14, the one extra `J × v` product of J̇ included.
"""

from __future__ import annotations

import numpy as np
import pinocchio as pin
import pytest
import torch

import better_robot as br
from better_robot.kinematics import (
    frame_jacobian_time_variation,
    joint_jacobian_time_variation,
)

from .conftest import _build_spherical_chain, sample_panda_q, sample_panda_v


_REFERENCES = [
    ("world", pin.ReferenceFrame.WORLD),
    ("local_world_aligned", pin.ReferenceFrame.LOCAL_WORLD_ALIGNED),
    ("local", pin.ReferenceFrame.LOCAL),
]

PANDA_TARGET_JOINTS = ["panda_joint1", "panda_joint4", "panda_joint7"]
# panda_hand is a fixed-joint operational frame with a nontrivial world pose: its
# origin sits away from the world origin with the whole arm's angular DOF above it.
# So the LWA `-v_pt × J_ang` transport term is O(1) here.
PANDA_TARGET_FRAME = ("panda_hand", "panda_hand")


def _fk_both(br_model, pin_model, pin_data, q, v):
    """Run BR forward kinematics at `q`, and the Pinocchio J̇ oracle at q, v.

    Pinocchio also updates its frame placements in `pin_data`.

    Returns:
        The BetterRobot kinematic state.
    """
    state = br.forward_kinematics(br_model, q)
    q_pin = q.detach().cpu().double().numpy()
    v_pin = v.detach().cpu().double().numpy()
    pin.computeJointJacobiansTimeVariation(pin_model, pin_data, q_pin, v_pin)
    pin.updateFramePlacements(pin_model, pin_data)
    return state


@pytest.mark.parametrize("joint_name", PANDA_TARGET_JOINTS)
@pytest.mark.parametrize(("reference", "pin_reference"), _REFERENCES)
def test_joint_time_variation_matches_pinocchio(
    panda_both, joint_name, reference, pin_reference
):
    """Panda joint J̇ agrees with Pinocchio across configs and frames."""
    br_model, pin_model, pin_data, _ = panda_both
    br_jid = br_model.joint_id(joint_name)
    pin_jid = pin_model.getJointId(joint_name)

    for q, v in zip(sample_panda_q(n=3, seed=13), sample_panda_v(n=3, seed=17)):
        state = _fk_both(br_model, pin_model, pin_data, q, v)
        jacobian_dot = joint_jacobian_time_variation(
            br_model, state, v=v, joint=br_jid, reference=reference
        )
        J_br = jacobian_dot.detach().cpu().double().numpy()
        J_pin = pin.getJointJacobianTimeVariation(
            pin_model, pin_data, pin_jid, pin_reference
        )

        np.testing.assert_allclose(
            J_br,
            J_pin,
            atol=1e-12,
            rtol=1e-10,
            err_msg=f"joint {joint_name}, reference {reference}",
        )


@pytest.mark.parametrize(("reference", "pin_reference"), _REFERENCES)
def test_frame_time_variation_matches_pinocchio(panda_both, reference, pin_reference):
    """Panda operational-frame J̇ agrees with Pinocchio across configs, frames."""
    br_model, pin_model, pin_data, _ = panda_both
    br_name, pin_name = PANDA_TARGET_FRAME
    br_fid = br_model.frame_id(br_name)
    pin_fid = pin_model.getFrameId(pin_name)

    for q, v in zip(sample_panda_q(n=3, seed=19), sample_panda_v(n=3, seed=23)):
        state = _fk_both(br_model, pin_model, pin_data, q, v)
        jacobian_dot = frame_jacobian_time_variation(
            br_model, state, v=v, frame=br_fid, reference=reference
        )
        J_br = jacobian_dot.detach().cpu().double().numpy()
        J_pin = pin.getFrameJacobianTimeVariation(
            pin_model, pin_data, pin_fid, pin_reference
        )

        np.testing.assert_allclose(
            J_br,
            J_pin,
            atol=1e-12,
            rtol=1e-10,
            err_msg=f"frame {br_name}, reference {reference}",
        )


@pytest.mark.parametrize("batch_shape", [(4,), (2, 3)], ids=["q1", "q_multi"])
@pytest.mark.parametrize(("reference", "pin_reference"), _REFERENCES)
def test_joint_time_variation_batched_matches_pinocchio(
    panda_both, batch_shape, reference, pin_reference
):
    """Batched joint J̇ agrees with a Pinocchio loop."""
    br_model, pin_model, pin_data, _ = panda_both
    count = int(np.prod(batch_shape))
    qs = sample_panda_q(n=count, seed=31).reshape(*batch_shape, br_model.nq)
    vs = sample_panda_v(n=count, seed=37).reshape(*batch_shape, br_model.nv)

    state = br.forward_kinematics(br_model, qs)
    br_jid = br_model.joint_id("panda_joint7")
    pin_jid = pin_model.getJointId("panda_joint7")
    jacobian_dot = joint_jacobian_time_variation(
        br_model, state, v=vs, joint=br_jid, reference=reference
    )
    J_br = jacobian_dot.detach().cpu().numpy()

    for batch_index in np.ndindex(batch_shape):
        q_pin = qs[batch_index].detach().cpu().numpy()
        v_pin = vs[batch_index].detach().cpu().numpy()
        pin.computeJointJacobiansTimeVariation(pin_model, pin_data, q_pin, v_pin)
        J_pin = pin.getJointJacobianTimeVariation(
            pin_model, pin_data, pin_jid, pin_reference
        )

        np.testing.assert_allclose(
            J_br[batch_index],
            J_pin,
            atol=1e-12,
            rtol=1e-10,
            err_msg=f"batch {batch_index}, reference {reference}",
        )


def _sample_g1(br_model, seed):
    """Sample random fp64 (q, v) for G1 with a unit free-flyer quaternion.

    Every velocity coordinate is at least 0.2 away from zero.
    """
    rng = torch.Generator().manual_seed(seed)
    q = torch.zeros(br_model.nq, dtype=torch.float64)
    q[0:3] = torch.rand(3, generator=rng, dtype=torch.float64) * 0.5 - 0.25
    quat = torch.randn(4, generator=rng, dtype=torch.float64)
    q[3:7] = quat / quat.norm()
    if br_model.nq > 7:
        q[7:] = (
            torch.rand(br_model.nq - 7, generator=rng, dtype=torch.float64) * 0.6 - 0.3
        )

    v = torch.rand(br_model.nv, generator=rng, dtype=torch.float64) * 1.2 - 0.6
    v = torch.sign(v) * (v.abs() + 0.2)
    return q, v


@pytest.mark.parametrize(("reference", "pin_reference"), _REFERENCES)
def test_joint_time_variation_free_flyer_matches_pinocchio(
    g1_both, reference, pin_reference
):
    """Free-flyer (nq != nv) joint J̇ agrees with Pinocchio.

    Pinocchio's columns are gathered by joint name.
    """
    br_model, pin_model, pin_data, perm_q, perm_v = g1_both
    q, v = _sample_g1(br_model, seed=7)

    state = br.forward_kinematics(br_model, q[perm_q])
    pin.computeJointJacobiansTimeVariation(pin_model, pin_data, q.numpy(), v.numpy())

    for joint_name in ["root_joint", "left_hip_yaw_joint", "right_wrist_yaw_joint"]:
        br_jid = br_model.joint_id(joint_name)
        pin_jid = pin_model.getJointId(joint_name)
        jacobian_dot = joint_jacobian_time_variation(
            br_model, state, v=v[perm_v], joint=br_jid, reference=reference
        )
        J_br = jacobian_dot.detach().cpu().numpy()
        J_pin_full = pin.getJointJacobianTimeVariation(
            pin_model, pin_data, pin_jid, pin_reference
        )
        J_pin = J_pin_full[:, perm_v]

        np.testing.assert_allclose(
            J_br,
            J_pin,
            atol=1e-12,
            rtol=1e-10,
            err_msg=f"joint {joint_name}, reference {reference}",
        )


def _sample_spherical(seed):
    """Sample fp64 (q=[quat, angle], v=[omega(3), dtheta]) for the chain.

    Every velocity coordinate is at least 0.2 away from zero.
    """
    rng = torch.Generator().manual_seed(seed)
    quat = torch.randn(4, generator=rng, dtype=torch.float64)
    quat = quat / quat.norm()
    angle = torch.rand(1, generator=rng, dtype=torch.float64) * 2.0 - 1.0
    q = torch.cat([quat, angle])
    v = torch.rand(4, generator=rng, dtype=torch.float64) * 1.2 - 0.6
    v = torch.sign(v) * (v.abs() + 0.2)
    return q, v


def test_joint_time_variation_spherical_matches_pinocchio():
    """Spherical-chain J̇ (nq != nv) agrees with Pinocchio's hand-built model."""
    br_model, pin_model, pin_data = _build_spherical_chain()
    q, v = _sample_spherical(seed=11)

    state = br.forward_kinematics(br_model, q)
    pin.computeJointJacobiansTimeVariation(pin_model, pin_data, q.numpy(), v.numpy())

    for joint_name in ["j_sph", "j_rz"]:
        br_jid = br_model.joint_id(joint_name)
        pin_jid = pin_model.getJointId(joint_name)
        for reference, pin_reference in _REFERENCES:
            jacobian_dot = joint_jacobian_time_variation(
                br_model, state, v=v, joint=br_jid, reference=reference
            )
            J_br = jacobian_dot.detach().cpu().numpy()
            J_pin = pin.getJointJacobianTimeVariation(
                pin_model, pin_data, pin_jid, pin_reference
            )

            # Programmatic, fp64 end to end: no URDF fp32 round trip.
            np.testing.assert_allclose(
                J_br,
                J_pin,
                atol=1e-12,
                rtol=1e-10,
                err_msg=f"joint {joint_name}, reference {reference}",
            )
