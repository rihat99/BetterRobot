"""Right Jacobian of SE(3) parity with Pinocchio's `Jexp6`.

Pinocchio's `Jexp6(xi)` returns `Jr_SE3(xi)` (6, 6), the right Jacobian of the
exponential map. BetterRobot exposes it as `lie.tangents.right_jacobian_se3`.
"""

from __future__ import annotations

import numpy as np
import pinocchio as pin
import pytest
import torch

from better_robot.lie.tangents import right_jacobian_se3


def _random_xi(seed: int, magnitude: float = 0.5) -> torch.Tensor:
    """Draw a (6,) float64 twist, each coordinate in [-magnitude, magnitude]."""
    rng = torch.Generator().manual_seed(seed)
    return (torch.rand(6, generator=rng, dtype=torch.float64) - 0.5) * 2.0 * magnitude


@pytest.mark.parametrize("seed", list(range(8)))
def test_right_jacobian_se3_matches(seed):
    """`right_jacobian_se3` matches `pin.Jexp6`, coordinates in [-0.5, 0.5]."""
    xi = _random_xi(seed)
    jacobian = right_jacobian_se3(xi)
    Jr_br = jacobian.detach().cpu().double().numpy()

    motion_pin = pin.Motion(xi[:3].numpy(), xi[3:].numpy())
    Jr_pin = pin.Jexp6(motion_pin)

    np.testing.assert_allclose(Jr_br, Jr_pin, atol=1e-9, rtol=1e-7)


@pytest.mark.parametrize("seed", list(range(8)))
def test_right_jacobian_se3_matches_at_large_angles(seed):
    """`right_jacobian_se3` matches `pin.Jexp6`, coordinates in [-1.8, 1.8]."""
    xi = _random_xi(seed, magnitude=1.8)
    Jr_br = right_jacobian_se3(xi).numpy()
    motion_pin = pin.Motion(xi[:3].numpy(), xi[3:].numpy())
    Jr_pin = pin.Jexp6(motion_pin)

    np.testing.assert_allclose(Jr_br, Jr_pin, atol=1e-9, rtol=1e-7)
