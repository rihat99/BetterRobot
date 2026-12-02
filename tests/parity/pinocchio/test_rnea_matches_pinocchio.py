"""RNEA parity, BetterRobot against Pinocchio."""

from __future__ import annotations

import numpy as np
import pinocchio as pin
import pytest
import torch

from better_robot.dynamics import inverse_dynamics
from better_robot.kinematics import forward_kinematics

from .conftest import sample_panda_q


# Model values and gravity are exact in fp64, and the measured gap to Pinocchio is
# 1e-15.
_RTOL = 1e-10


# ─────────────────────────── helpers ────────────────────────────────


def _random_v(nv: int, seed: int) -> torch.Tensor:
    """Draw a (nv,) float64 vector uniform in [-1, 1]."""
    rng = torch.Generator().manual_seed(seed)
    return torch.rand(nv, generator=rng, dtype=torch.float64) * 2.0 - 1.0


def _random_matched_external_forces(
    br_model, pin_model, seed: int
) -> tuple[torch.Tensor, list]:
    """Build equal per-joint external wrenches for BetterRobot and Pinocchio.

    BetterRobot keeps every URDF joint (including fixed ones) as a Model joint
    (njoints=14 for Panda). Pinocchio collapses fixed joints into the parent body
    (njoints=10). To compare apples to apples, we only place wrenches on joints whose
    name exists in both models. BR-side fixed joints get zero wrench, and Pinocchio's
    matching vector is sized to `pin_model.njoints`.

    Returns:
        The (njoints, 6) BetterRobot wrenches and Pinocchio's `StdVec_Force`.
    """
    rng = torch.Generator().manual_seed(seed)
    br_forces = torch.zeros(br_model.njoints, 6, dtype=torch.float64)
    pin_forces = pin.StdVec_Force()
    for _ in range(pin_model.njoints):
        pin_forces.append(pin.Force.Zero())

    for br_jid, name in enumerate(br_model.joint_names):
        if name == "universe" or not pin_model.existJointName(name):
            continue
        wrench = torch.rand(6, generator=rng, dtype=torch.float64) * 2.0 - 1.0
        br_forces[br_jid] = wrench
        pin_jid = pin_model.getJointId(name)
        w = wrench.numpy()
        pin_forces[pin_jid] = pin.Force(w[:3], w[3:])

    return br_forces, pin_forces


# ─────────────────────────── tests ──────────────────────────────────


@pytest.mark.parametrize("i", range(4))
def test_rnea_gravity_matches_pinocchio(panda_both, i):
    """RNEA at rest matches Pinocchio's generalized gravity."""
    br_model, pin_model, pin_data, _ = panda_both
    q = sample_panda_q(n=4)[i]
    zeros_v = torch.zeros(br_model.nv, dtype=torch.float64)

    state = forward_kinematics(br_model, q)
    tau = inverse_dynamics(br_model, state, v=zeros_v, a=zeros_v)
    tau_br = tau.detach().cpu().numpy()

    q_pin = q.detach().cpu().numpy()
    tau_pin = np.asarray(pin.computeGeneralizedGravity(pin_model, pin_data, q_pin))
    np.testing.assert_allclose(tau_br, tau_pin, atol=1e-10, rtol=_RTOL)


@pytest.mark.parametrize("i", range(4))
def test_rnea_bias_matches_pinocchio(panda_both, i):
    """RNEA at zero acceleration matches Pinocchio's non-linear effects.

    a = 0 → τ = non-linear effects (Coriolis + gravity).
    """
    br_model, pin_model, pin_data, _ = panda_both
    q = sample_panda_q(n=4)[i]
    v = _random_v(br_model.nv, seed=100 + i)

    state = forward_kinematics(br_model, q)
    tau = inverse_dynamics(br_model, state, v=v, a=torch.zeros_like(v))
    tau_br = tau.detach().cpu().numpy()

    q_pin = q.detach().cpu().numpy()
    v_pin = v.detach().cpu().numpy()
    tau_pin = np.asarray(pin.nonLinearEffects(pin_model, pin_data, q_pin, v_pin))
    np.testing.assert_allclose(tau_br, tau_pin, atol=1e-10, rtol=_RTOL)


@pytest.mark.parametrize("i", range(4))
def test_rnea_full_matches_pinocchio(panda_both, i):
    """Full RNEA matches Pinocchio at a random q, v and a.

    Random q, v, a: full τ = M·a + b + g.
    """
    br_model, pin_model, pin_data, _ = panda_both
    q = sample_panda_q(n=4)[i]
    v = _random_v(br_model.nv, seed=200 + i)
    a = _random_v(br_model.nv, seed=300 + i)

    state = forward_kinematics(br_model, q)
    tau = inverse_dynamics(br_model, state, v=v, a=a)
    tau_br = tau.detach().cpu().numpy()

    q_pin = q.detach().cpu().numpy()
    v_pin = v.detach().cpu().numpy()
    a_pin = a.detach().cpu().numpy()
    tau_pin = np.asarray(pin.rnea(pin_model, pin_data, q_pin, v_pin, a_pin))
    np.testing.assert_allclose(tau_br, tau_pin, atol=1e-10, rtol=_RTOL)


@pytest.mark.parametrize("i", range(4))
def test_rnea_with_external_forces_matches_pinocchio(panda_both, i):
    """RNEA with external wrenches matches Pinocchio.

    Random external wrenches in local joint frames.
    """
    br_model, pin_model, pin_data, _ = panda_both
    q = sample_panda_q(n=4)[i]
    v = _random_v(br_model.nv, seed=400 + i)
    a = _random_v(br_model.nv, seed=500 + i)
    br_forces, pin_forces = _random_matched_external_forces(
        br_model, pin_model, seed=600 + i
    )

    state = forward_kinematics(br_model, q)
    tau = inverse_dynamics(br_model, state, v=v, a=a, external_forces=br_forces)
    tau_br = tau.detach().cpu().numpy()

    q_pin = q.detach().cpu().numpy()
    v_pin = v.detach().cpu().numpy()
    a_pin = a.detach().cpu().numpy()
    tau_pin = np.asarray(pin.rnea(pin_model, pin_data, q_pin, v_pin, a_pin, pin_forces))
    np.testing.assert_allclose(
        tau_br, tau_pin, atol=1e-10, rtol=_RTOL, err_msg="RNEA with external forces"
    )


def test_rnea_full_fp32_matches_pinocchio(panda_both):
    """Full RNEA has an explicit fp32 parity band, separate from fp64."""
    br_model_fp64, pin_model, pin_data, _ = panda_both
    br_model = br_model_fp64.to(dtype=torch.float32)
    qs = sample_panda_q(n=4, seed=50).to(torch.float32)

    for i, q in enumerate(qs):
        v = _random_v(br_model.nv, seed=60 + i).to(torch.float32)
        a = _random_v(br_model.nv, seed=70 + i).to(torch.float32)

        state = forward_kinematics(br_model, q)
        tau = inverse_dynamics(br_model, state, v=v, a=a)
        tau_br = tau.detach().double().numpy()

        q_pin = q.double().numpy()
        v_pin = v.double().numpy()
        a_pin = a.double().numpy()
        tau_pin = np.asarray(pin.rnea(pin_model, pin_data, q_pin, v_pin, a_pin))
        np.testing.assert_allclose(tau_br, tau_pin, atol=2e-5, rtol=1e-4)
