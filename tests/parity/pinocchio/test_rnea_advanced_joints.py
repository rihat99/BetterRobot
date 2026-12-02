"""RNEA parity with advanced joint types: spherical and free-flyer.

- Free-flyer: the tracked G1 humanoid (`tests/support/robots.py`) with
  `root_joint=JointFreeFlyer()`, compared against Pinocchio's
  `buildModelFromUrdf(..., JointModelFreeFlyer())`.
- Spherical: a 2-body programmatic model built through `ModelBuilder`, compared
  against a hand-assembled `pin.Model`.

Pinocchio orders the joints depth-first while BetterRobot keeps the URDF's order. So
the G1 cases sample `q`, `v` and `a` in Pinocchio's layout and gather them into
BetterRobot's through the `perm_q` and `perm_v` indices of the `g1_both` fixture
(`Model.q_permutation`).
"""

from __future__ import annotations

import numpy as np
import pinocchio as pin
import pytest
import torch

from better_robot.dynamics import inverse_dynamics
from better_robot.kinematics import forward_kinematics

from .conftest import _build_spherical_chain


# ───────────────────────── free-flyer (G1) ─────────────────────────


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_rnea_free_flyer_g1_matches_pinocchio(g1_both, seed):
    """RNEA of G1 with a free flyer matches Pinocchio, gathered by joint name."""
    br_m, pin_m, pin_d, perm_q, perm_v = g1_both

    # Random q in Pinocchio's layout, with a valid free-flyer quaternion
    rng = torch.Generator().manual_seed(seed)
    q = torch.zeros(br_m.nq, dtype=torch.float64)
    # Base translation
    q[0:3] = torch.rand(3, generator=rng, dtype=torch.float64) * 0.5 - 0.25
    # Base quaternion (normalized)
    quat = torch.randn(4, generator=rng, dtype=torch.float64)
    q[3:7] = quat / quat.norm()
    # Remaining revolute joints in a safe range
    if br_m.nq > 7:
        q[7:] = torch.rand(br_m.nq - 7, generator=rng, dtype=torch.float64) * 0.6 - 0.3

    v = torch.randn(br_m.nv, generator=rng, dtype=torch.float64) * 0.2
    a = torch.randn(br_m.nv, generator=rng, dtype=torch.float64) * 0.2

    state = forward_kinematics(br_m, q[perm_q])
    tau = inverse_dynamics(br_m, state, v=v[perm_v], a=a[perm_v])
    tau_br = tau.detach().cpu().numpy()
    tau_pin = np.asarray(pin.rnea(pin_m, pin_d, q.numpy(), v.numpy(), a.numpy()))

    np.testing.assert_allclose(
        tau_br,
        tau_pin[perm_v],
        atol=1e-10,
        err_msg=f"G1 rnea by joint name, seed {seed}",
    )


def test_rnea_free_flyer_base_wrench_matches_pinocchio(g1_both):
    """The base wrench of G1 at rest matches Pinocchio.

    The base wrench (first 6 components) is always at v-index 0 in both.
    """
    br_m, pin_m, pin_d, _, _ = g1_both
    q = torch.zeros(br_m.nq, dtype=torch.float64)
    q[6] = 1.0  # identity quat
    zero = torch.zeros(br_m.nv, dtype=torch.float64)

    state = forward_kinematics(br_m, q)
    tau = inverse_dynamics(br_m, state, v=zero, a=zero)
    tau_br = tau.detach().cpu().numpy()
    tau_pin = np.asarray(pin.rnea(pin_m, pin_d, q.numpy(), zero.numpy(), zero.numpy()))
    np.testing.assert_allclose(
        tau_br[:6], tau_pin[:6], atol=1e-10, err_msg="G1 base wrench at rest"
    )


# ───────────────────────── spherical joint ─────────────────────────


def _spherical_random_qva(seed: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Draw a random state of the 2-body spherical chain.

    Returns:
        The (5,) q = [quat, angle], the (4,) v = [ω, ω_rz] and the (4,)
        a = [α, α_rz].
    """
    rng = torch.Generator().manual_seed(seed)
    quat = torch.randn(4, generator=rng, dtype=torch.float64)
    quat = quat / quat.norm()
    angle = torch.rand(1, generator=rng, dtype=torch.float64) * 2.0 - 1.0
    q = torch.cat([quat, angle])
    v = torch.randn(4, generator=rng, dtype=torch.float64) * 0.3
    a = torch.randn(4, generator=rng, dtype=torch.float64) * 0.3
    return q, v, a


@pytest.mark.parametrize("seed", [10, 20, 30, 40])
def test_rnea_spherical_matches_pinocchio(seed):
    """RNEA of the spherical chain matches Pinocchio at a random state."""
    br_m, pin_m, pin_d = _build_spherical_chain()
    q, v, a = _spherical_random_qva(seed)

    state = forward_kinematics(br_m, q)
    tau = inverse_dynamics(br_m, state, v=v, a=a)
    tau_br = tau.detach().cpu().numpy()
    tau_pin = np.asarray(pin.rnea(pin_m, pin_d, q.numpy(), v.numpy(), a.numpy()))

    # No URDF fp32 round trip here: the model is programmatic, fp64 end to end.
    np.testing.assert_allclose(tau_br, tau_pin, atol=1e-10)


def test_rnea_spherical_gravity_only():
    """RNEA of the spherical chain at rest (gravity only) matches Pinocchio."""
    br_m, pin_m, pin_d = _build_spherical_chain()
    # Identity quaternion and θ = 0.
    q = torch.tensor([0.0, 0.0, 0.0, 1.0, 0.0], dtype=torch.float64)
    z = torch.zeros(4, dtype=torch.float64)

    state = forward_kinematics(br_m, q)
    tau = inverse_dynamics(br_m, state, v=z, a=z)
    tau_br = tau.detach().cpu().numpy()
    tau_pin = np.asarray(pin.rnea(pin_m, pin_d, q.numpy(), z.numpy(), z.numpy()))
    np.testing.assert_allclose(tau_br, tau_pin, atol=1e-12)
