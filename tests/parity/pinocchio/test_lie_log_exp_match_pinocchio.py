"""SE(3) log / exp parity with Pinocchio.

Pinocchio's ``log6`` takes an SE3, returns a Motion (linear, angular).
BetterRobot's ``se3.log`` takes a 7-vector pose, returns a 6-vector tangent
``[vx, vy, vz, ωx, ωy, ωz]``.
"""

from __future__ import annotations

import math

import numpy as np
import pinocchio as pin
import pytest
import torch
from scipy.spatial.transform import Rotation as Rot

from better_robot.lie import se3

from .conftest import pose_to_se3, rot_matrix_from_pose


def _random_pose(seed: int) -> torch.Tensor:
    rng = torch.Generator().manual_seed(seed)
    t = (torch.rand(3, generator=rng, dtype=torch.float64) - 0.5) * 2.0
    # Random rotation via uniform quaternion
    q = torch.randn(4, generator=rng, dtype=torch.float64)
    q = q / q.norm()
    # se3 convention is (qx, qy, qz, qw); force qw >= 0 for a unique log.
    if q[3] < 0:
        q = -q
    return torch.cat([t, q])


def _random_xi(seed: int, magnitude: float = 0.5) -> torch.Tensor:
    rng = torch.Generator().manual_seed(seed)
    return (torch.rand(6, generator=rng, dtype=torch.float64) - 0.5) * 2.0 * magnitude


@pytest.mark.parametrize("seed", list(range(8)))
def test_se3_log_matches_pinocchio(seed):
    pose = _random_pose(seed)
    xi_br = se3.log(pose).detach().cpu().double().numpy()
    M_pin = pose_to_se3(pose)
    motion_pin = pin.log6(M_pin)
    xi_pin = np.concatenate(
        [np.asarray(motion_pin.linear), np.asarray(motion_pin.angular)]
    )
    np.testing.assert_allclose(xi_br, xi_pin, atol=1e-10, rtol=1e-8)


@pytest.mark.parametrize("seed", list(range(8)))
def test_se3_exp_matches_pinocchio(seed):
    xi = _random_xi(seed)
    pose_br = se3.exp(xi).detach().cpu().double().numpy()
    # Pinocchio expects Motion object
    motion_pin = pin.Motion(
        np.asarray(xi[:3].double().numpy()), np.asarray(xi[3:].double().numpy())
    )
    M_pin = pin.exp6(motion_pin)
    t_pin = np.asarray(M_pin.translation)
    q_pin = Rot.from_matrix(np.asarray(M_pin.rotation)).as_quat()  # xyzw
    # Normalize scalar-sign to match (quaternions q and -q are the same rotation)
    if np.sign(pose_br[3:][np.argmax(np.abs(pose_br[3:]))]) != np.sign(
        q_pin[np.argmax(np.abs(q_pin))]
    ):
        q_pin = -q_pin
    np.testing.assert_allclose(pose_br[:3], t_pin, atol=1e-10)
    np.testing.assert_allclose(pose_br[3:], q_pin, atol=1e-10)


#: Rotation angles of the tests below: inside and beside the small-angle series (float64 switches at 1e-4 in
#: ``so3`` and at 0.2 in ``tangents``), mid-range, and near the cut at pi.
ANGLES = [
    1e-9,
    1e-6,
    3e-5,
    9e-5,
    1.1e-4,
    1e-3,
    0.19,
    0.21,
    1.0,
    3.0,
    math.pi - 1e-3,
    math.pi - 1e-6,
]
#: Pinocchio's own float64 error at these angles reaches 3e-14 (``exp6`` and ``log6`` at 1e-3 against a 50-digit
#: reference); BetterRobot's stays below 5e-15.
TOLERANCE = 1e-13


def _twist(theta: float, seed: int) -> torch.Tensor:
    """``[v, theta * axis]`` with ``v`` uniform in ``[-1, 1]^3`` and a random unit axis, float64."""
    generator = torch.Generator().manual_seed(seed)
    axis = torch.nn.functional.normalize(
        torch.randn(3, generator=generator, dtype=torch.float64), dim=0
    )
    return torch.cat(
        [
            torch.rand(3, generator=generator, dtype=torch.float64) * 2.0 - 1.0,
            theta * axis,
        ]
    )


@pytest.mark.parametrize("theta", ANGLES)
def test_se3_exp_matches_pinocchio_at_any_angle(theta):
    for seed in range(8):
        xi = _twist(theta, seed)
        pose = se3.exp(xi)
        M_pin = pin.exp6(pin.Motion(xi[:3].numpy(), xi[3:].numpy()))
        np.testing.assert_allclose(
            pose[:3].numpy(), M_pin.translation, atol=TOLERANCE, rtol=0.0
        )
        np.testing.assert_allclose(
            rot_matrix_from_pose(pose), M_pin.rotation, atol=TOLERANCE, rtol=0.0
        )


@pytest.mark.parametrize("theta", ANGLES)
def test_se3_log_matches_pinocchio_at_any_angle_and_either_quaternion_sign(theta):
    """The quaternion of every other pose is negated (``qw < 0``): both signs are the same rotation. The rotation
    part is compared relative to its length, which is ``theta``."""
    for seed in range(8):
        pose = se3.exp(_twist(theta, seed))
        if seed % 2:
            pose = torch.cat([pose[:3], -pose[3:]])
        xi = se3.log(pose).numpy()
        motion_pin = pin.log6(pose_to_se3(pose))
        np.testing.assert_allclose(xi[:3], motion_pin.linear, atol=TOLERANCE, rtol=0.0)
        np.testing.assert_allclose(
            xi[3:], motion_pin.angular, atol=TOLERANCE * theta, rtol=0.0
        )
