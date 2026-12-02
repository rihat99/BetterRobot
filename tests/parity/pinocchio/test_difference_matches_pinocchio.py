"""`kinematics.difference` and `kinematics.integrate` match Pinocchio."""

from __future__ import annotations

import numpy as np
import pinocchio as pin
import torch

from better_robot.kinematics import difference, integrate

from .conftest import sample_panda_q


def test_difference_matches(panda_both):
    """`difference` matches `pin.difference` on 8 random Panda pairs."""
    br_model, pin_model, _, _ = panda_both
    qs_a = sample_panda_q(n=8, seed=1)
    qs_b = sample_panda_q(n=8, seed=2)

    for i in range(8):
        q0, q1 = qs_a[i], qs_b[i]
        dv = difference(br_model, q0, q1)
        dv_br = dv.detach().cpu().double().numpy()
        dv_pin = pin.difference(pin_model, q0.numpy(), q1.numpy())
        np.testing.assert_allclose(dv_br, dv_pin, atol=1e-12, rtol=1e-10)


def test_integrate_matches(panda_both):
    """`integrate` matches `pin.integrate` on 8 random Panda steps."""
    br_model, pin_model, _, _ = panda_both
    qs = sample_panda_q(n=8, seed=3)
    rng = torch.Generator().manual_seed(4)

    for i in range(8):
        q = qs[i]
        v = (torch.rand(br_model.nv, generator=rng, dtype=torch.float64) - 0.5) * 0.5
        q_new = integrate(br_model, q, v)
        q_new_br = q_new.detach().cpu().double().numpy()
        q_new_pin = pin.integrate(pin_model, q.numpy(), v.numpy())
        np.testing.assert_allclose(q_new_br, q_new_pin, atol=1e-12, rtol=1e-10)


def test_integrate_difference_roundtrip(panda_both):
    """Integrating the difference of two configurations recovers the second.

    q ⊕ (q ⊖ q') should equal q'.
    """
    br_model, pin_model, _, _ = panda_both
    qs_a = sample_panda_q(n=8, seed=5)
    qs_b = sample_panda_q(n=8, seed=6)

    for i in range(8):
        q0, q1 = qs_a[i], qs_b[i]
        dv = difference(br_model, q0, q1)
        q1_integrated = integrate(br_model, q0, dv)
        q1_reconstructed = q1_integrated.detach().cpu().double().numpy()
        np.testing.assert_allclose(q1_reconstructed, q1.numpy(), atol=1e-12, rtol=1e-10)
