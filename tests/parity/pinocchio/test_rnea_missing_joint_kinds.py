"""Parity safety net for joint families absent from the Panda/G1 fixtures."""

from __future__ import annotations

import numpy as np
import pinocchio as pin
import pytest
import torch

from better_robot.model.joints import (
    JointHelical,
    JointPlanar,
    JointRevolute,
    JointRevoluteUnbounded,
    JointTranslation,
)
from better_robot.io import ModelBuilder, build_model
from better_robot.dynamics import inverse_dynamics
from better_robot.kinematics import forward_kinematics

from .conftest import rot_matrix_from_pose


_AXIS = np.array([1.0, 2.0, 3.0], dtype=np.float64)
_AXIS /= np.linalg.norm(_AXIS)


def _planar_q() -> torch.Tensor:
    """Return the (4,) planar configuration `[0.2, -0.1, cos 0.3, sin 0.3]`."""
    theta = torch.tensor(0.3, dtype=torch.float64)
    return torch.stack(
        [
            torch.tensor(0.2, dtype=torch.float64),
            torch.tensor(-0.1, dtype=torch.float64),
            torch.cos(theta),
            torch.sin(theta),
        ]
    )


@pytest.fixture(
    params=[
        pytest.param(
            (
                JointPlanar,
                pin.JointModelPlanar,
                _planar_q(),
                torch.tensor([0.1, -0.2, 0.3], dtype=torch.float64),
            ),
            id="planar",
        ),
        pytest.param(
            (
                JointTranslation,
                pin.JointModelTranslation,
                torch.tensor([0.2, -0.1, 0.3], dtype=torch.float64),
                torch.tensor([0.1, -0.2, 0.3], dtype=torch.float64),
            ),
            id="translation",
        ),
        pytest.param(
            (
                lambda: JointRevoluteUnbounded(axis=(0.0, 0.0, 1.0)),
                pin.JointModelRUBZ,
                torch.tensor([np.cos(0.3), np.sin(0.3)], dtype=torch.float64),
                torch.tensor([0.2], dtype=torch.float64),
            ),
            id="revolute_unbounded",
        ),
        pytest.param(
            (
                lambda: JointRevolute(axis=tuple(_AXIS.tolist())),
                lambda: pin.JointModelRevoluteUnaligned(_AXIS),
                torch.tensor([0.3], dtype=torch.float64),
                torch.tensor([0.2], dtype=torch.float64),
            ),
            id="revolute_unaligned",
        ),
        pytest.param(
            (
                lambda: JointHelical(axis=tuple(_AXIS.tolist()), pitch=0.25),
                lambda: pin.JointModelHelicalUnaligned(_AXIS, 0.25),
                torch.tensor([0.3], dtype=torch.float64),
                torch.tensor([0.2], dtype=torch.float64),
            ),
            id="helical",
        ),
    ]
)
def missing_joint_pair(request):
    """Build the same one-body fixed-base model in BR and Pinocchio."""
    br_joint_factory, pin_joint_factory, q, v = request.param
    mass = 1.2
    com = torch.tensor([0.1, -0.05, 0.2], dtype=torch.float64)
    inertia = torch.diag(torch.tensor([0.04, 0.05, 0.06], dtype=torch.float64))

    # BetterRobot: a fixed base and one tip body on the joint under test.
    builder = ModelBuilder("missing_joint_parity")
    base = builder.add_body("base", mass=0.0)
    tip = builder.add_body("tip", mass=mass, com=com, inertia=inertia)
    builder.add_joint(
        "joint",
        kind=br_joint_factory(),
        parent=base,
        child=tip,
    )

    br_model = build_model(builder.finalize(), dtype=torch.float64)

    # Pinocchio: the same joint and body.
    pin_model = pin.Model()
    pin_joint_id = pin_model.addJoint(
        0,
        pin_joint_factory(),
        pin.SE3.Identity(),
        "joint",
    )

    pin_inertia = pin.Inertia(mass, com.numpy(), inertia.numpy())
    pin_model.appendBodyToJoint(
        pin_joint_id,
        pin_inertia,
        pin.SE3.Identity(),
    )
    return br_model, pin_model, pin_model.createData(), pin_joint_id, q, v


def test_missing_joint_fk_matches_pinocchio(missing_joint_pair):
    """The joint's world pose matches Pinocchio's `oMi` for each joint family."""
    br_model, pin_model, pin_data, pin_joint_id, q, _ = missing_joint_pair
    br_state = forward_kinematics(br_model, q)
    pin.forwardKinematics(pin_model, pin_data, q.numpy())

    pose_br = br_state.joint_poses[2]
    t_br = pose_br[:3].numpy()
    t_pin = np.asarray(pin_data.oMi[pin_joint_id].translation)
    np.testing.assert_allclose(
        t_br,
        t_pin,
        atol=1e-12,
        rtol=1e-10,
    )

    R_br = rot_matrix_from_pose(pose_br)
    R_pin = np.asarray(pin_data.oMi[pin_joint_id].rotation)
    np.testing.assert_allclose(
        R_br,
        R_pin,
        atol=1e-12,
        rtol=1e-10,
    )


def test_missing_joint_rnea_matches_pinocchio(missing_joint_pair):
    """RNEA matches Pinocchio for each joint family."""
    br_model, pin_model, pin_data, _, q, v = missing_joint_pair
    acceleration = torch.arange(1, br_model.nv + 1, dtype=torch.float64) * 0.05

    state = forward_kinematics(br_model, q)
    tau = inverse_dynamics(br_model, state, v=v, a=acceleration)
    tau_br = tau.detach().numpy()

    tau_pin = np.asarray(
        pin.rnea(
            pin_model,
            pin_data,
            q.numpy(),
            v.numpy(),
            acceleration.numpy(),
        )
    )
    np.testing.assert_allclose(tau_br, tau_pin, atol=1e-12, rtol=1e-10)
