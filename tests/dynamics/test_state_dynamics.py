"""Consistency of the dynamics on `KinematicState` and of their autograd.

Oracles: each function against another, and autograd against finite differences by
`gradcheck`. Forward dynamics inverts inverse dynamics. The mass matrix is the
acceleration Jacobian of inverse dynamics, and its inverse the torque Jacobian of
forward dynamics.
"""

from __future__ import annotations

import pytest
import torch

import better_robot as br
from better_robot.dynamics import (
    centroidal_map,
    forward_dynamics,
    inverse_dynamics,
    mass_matrix,
)
from better_robot.kinematics import forward_kinematics
from tests.support.robots import g1_urdf, panda_urdf


@pytest.fixture(scope="module")
def g1() -> br.Model:
    """Load the free-flying G1 in float64."""
    return br.load(g1_urdf(), root_joint=br.model.JointFreeFlyer(), dtype=torch.float64)


@pytest.fixture(scope="module")
def panda() -> br.Model:
    """Load the Panda in float64."""
    return br.load(panda_urdf(), dtype=torch.float64)


def _inputs(model: br.Model, batch: tuple[int, ...], seed: int = 0):
    """Draw seeded q, v and external forces with the leading axes `batch`."""
    generator = torch.Generator().manual_seed(seed)
    q = torch.stack(
        [
            model.random_configuration(generator=generator)
            for _ in range(int(torch.tensor(batch).prod()))
        ]
    )
    q = q.view(*batch, model.nq)

    v = torch.randn(*batch, model.nv, dtype=torch.float64, generator=generator)
    external_forces = torch.randn(
        *batch, model.njoints, 6, dtype=torch.float64, generator=generator
    )
    return q, v, external_forces


def test_forward_dynamics_inverts_inverse_dynamics_with_leading_batch_axes(
    g1: br.Model,
) -> None:
    """`forward_dynamics` inverts `inverse_dynamics` over batch axes (2, 3)."""
    q, v, external_forces = _inputs(g1, (2, 3))
    generator = torch.Generator().manual_seed(3)
    a = torch.randn(2, 3, g1.nv, dtype=torch.float64, generator=generator)

    state = forward_kinematics(g1, q)
    tau = inverse_dynamics(g1, state, v=v, a=a, external_forces=external_forces)
    assert tau.shape == (2, 3, g1.nv)
    torch.testing.assert_close(
        forward_dynamics(g1, state, v=v, tau=tau, external_forces=external_forces),
        a,
        rtol=1e-9,
        atol=1e-9,
    )


def test_a_mass_matrix_that_is_not_positive_definite_gives_nan_accelerations(
    g1: br.Model,
) -> None:
    """A batch element with a singular mass matrix gets NaN, the others not.

    The factorization is not checked on the host, because a CUDA graph can capture the
    call. A batch element whose mass matrix is singular, here with every body massless,
    gets NaN, and the others their accelerations. Gradients of the others stay finite
    only for inputs batched per element. A shared input's gradient is not finite, even
    from a loss that reads only the finite element. That is the documented cost of one
    factorization per call.
    """
    q, v, _ = _inputs(g1, (2,), seed=7)
    generator = torch.Generator().manual_seed(8)
    tau = torch.randn(2, g1.nv, dtype=torch.float64, generator=generator)
    inertias = torch.stack((g1.body_inertias, torch.zeros_like(g1.body_inertias)))
    massless = g1.with_values(body_inertias=inertias)

    q = q.requires_grad_()
    ddq = forward_dynamics(massless, forward_kinematics(massless, q), v=v, tau=tau)
    torch.testing.assert_close(
        ddq[0], forward_dynamics(g1, forward_kinematics(g1, q[0]), v=v[0], tau=tau[0])
    )
    assert ddq[1].isnan().all()

    ddq[0].sum().backward()
    assert q.grad[0].isfinite().all()

    shared = q[0].detach().requires_grad_()
    shared_ddq = forward_dynamics(
        massless, forward_kinematics(massless, shared), v=v, tau=tau
    )
    shared_ddq[0].sum().backward()
    assert not shared.grad.isfinite().all()


def test_mass_matrix_is_the_acceleration_jacobian_of_inverse_dynamics(
    g1: br.Model,
) -> None:
    """The mass matrix is positive definite and RNEA's acceleration Jacobian."""
    # The mass matrix comes from composite inertias, the torque from body wrenches: two
    # formulas.
    q, v, _ = _inputs(g1, (2,), seed=1)
    state = forward_kinematics(g1, q)
    mass = mass_matrix(g1, state)
    torch.testing.assert_close(mass, mass.mT, rtol=0, atol=1e-12)
    assert (torch.linalg.eigvalsh(mass) > 0).all()

    acceleration_jacobian = torch.func.jacrev(
        lambda a: inverse_dynamics(g1, state, v=v, a=a)
    )
    jacobian = acceleration_jacobian(torch.zeros(2, g1.nv, dtype=torch.float64))

    # (2, nv, 2, nv): batch elements do not interact, so the diagonal blocks are the
    # mass matrices.
    torch.testing.assert_close(
        torch.stack([jacobian[i, :, i] for i in range(2)]), mass, rtol=1e-9, atol=1e-9
    )

    momentum = (centroidal_map(g1, state) @ v.unsqueeze(-1)).squeeze(-1)
    assert momentum.shape == (2, 6)


def test_inverse_dynamics_gradcheck_through_the_state(g1: br.Model) -> None:
    """Inverse dynamics passes gradcheck through the state in q, v and a."""
    q, v, external_forces = _inputs(g1, (1,), seed=2)
    generator = torch.Generator().manual_seed(4)
    a = torch.randn(1, g1.nv, dtype=torch.float64, generator=generator)

    def function(q_: torch.Tensor, v_: torch.Tensor, a_: torch.Tensor) -> torch.Tensor:
        """Run inverse dynamics from the configuration."""
        return inverse_dynamics(
            g1, forward_kinematics(g1, q_), v=v_, a=a_, external_forces=external_forces
        )

    # q is a point on the free-flyer manifold; gradcheck perturbs it in the ambient
    # space, which is fine for finite differences of a smooth map.
    assert torch.autograd.gradcheck(
        function, (q.requires_grad_(), v.requires_grad_(), a.requires_grad_())
    )


def test_forward_dynamics_gradcheck_through_the_state(panda: br.Model) -> None:
    """Forward dynamics passes gradcheck through the state in q, v and tau."""
    rng = torch.Generator().manual_seed(1)
    q_draw = torch.rand(panda.nq, generator=rng, dtype=torch.float64) * 0.2
    q = q_draw.requires_grad_(True)
    v_draw = torch.rand(panda.nv, generator=rng, dtype=torch.float64) * 0.1
    v = v_draw.requires_grad_(True)
    tau_draw = torch.rand(panda.nv, generator=rng, dtype=torch.float64) * 0.1
    tau = tau_draw.requires_grad_(True)

    def f(q_, v_, tau_):
        """Run forward dynamics from the configuration."""
        return forward_dynamics(panda, forward_kinematics(panda, q_), v=v_, tau=tau_)

    assert torch.autograd.gradcheck(f, (q, v, tau), eps=1e-6, atol=1e-4, rtol=1e-3)


def test_the_torque_jacobian_of_forward_dynamics_is_the_inverse_mass_matrix(
    panda: br.Model,
) -> None:
    """The torque Jacobian of forward dynamics is the inverse mass matrix."""
    rng = torch.Generator().manual_seed(3)
    q = torch.rand(panda.nq, generator=rng, dtype=torch.float64) * 0.2
    v = torch.rand(panda.nv, generator=rng, dtype=torch.float64) * 0.1
    tau = torch.rand(panda.nv, generator=rng, dtype=torch.float64) * 0.1

    da_dtau = torch.autograd.functional.jacobian(
        lambda torque: forward_dynamics(
            panda, forward_kinematics(panda, q), v=v, tau=torque
        ),
        tau,
    )
    M = mass_matrix(panda, forward_kinematics(panda, q))
    M_inv = torch.linalg.inv(M)
    torch.testing.assert_close(da_dtau, M_inv, rtol=1e-9, atol=1e-9)


def test_float32_accuracy_does_not_depend_on_distance_from_the_world_origin(
    g1: br.Model,
) -> None:
    """A float32 mass matrix 100 m away is positive, 1e-5 relative to float64."""
    # World quantities are taken about the first joint, so a robot 100 m away keeps
    # short lever arms.
    q, v, _ = _inputs(g1, (4,), seed=3)
    q = q.clone()
    q[:, :3] += torch.tensor([100.0, 50.0, 0.8], dtype=torch.float64)
    reference = mass_matrix(g1, forward_kinematics(g1, q))

    g1_32 = g1.to(dtype=torch.float32)
    state_32 = forward_kinematics(g1_32, q.float())
    mass = mass_matrix(g1_32, state_32)
    assert (torch.linalg.eigvalsh(mass) > 0).all()
    assert ((mass.double() - reference).abs().max() / reference.abs().max()) < 1e-5


def test_state_reuse_sees_the_inertias_of_another_model(g1: br.Model) -> None:
    """A state reused with heavier inertias gives the heavier model's torques."""
    q, v, _ = _inputs(g1, (1,), seed=4)
    a = torch.zeros(1, g1.nv, dtype=torch.float64)
    state = forward_kinematics(g1, q)
    before = inverse_dynamics(g1, state, v=v, a=a)

    doubled_mass = g1.body_inertias * torch.tensor(
        [2.0] + [1.0] * 9, dtype=torch.float64
    )
    heavier = g1.with_values(body_inertias=doubled_mass)
    edited = inverse_dynamics(heavier, state, v=v, a=a)
    assert not torch.allclose(edited, before)
    fresh = inverse_dynamics(heavier, forward_kinematics(heavier, q), v=v, a=a)
    torch.testing.assert_close(edited, fresh)
    torch.testing.assert_close(inverse_dynamics(g1, state, v=v, a=a), before)


def test_armature_adds_to_the_torque_and_the_mass_matrix_diagonal(g1: br.Model) -> None:
    """Armature adds `armature * a` to the torque and to the mass diagonal."""
    q, v, external_forces = _inputs(g1, (2, 3), seed=5)
    generator = torch.Generator().manual_seed(6)
    a = torch.randn(2, 3, g1.nv, dtype=torch.float64, generator=generator)

    # The free flyer has no armature.
    free_flyer = torch.zeros(6)
    joints = 0.03 * torch.rand(g1.nv - 6, generator=generator)
    armature = torch.cat((free_flyer, joints)).double()
    geared = g1.with_values(armature=armature)

    state = forward_kinematics(g1, q)
    tau = inverse_dynamics(geared, state, v=v, a=a, external_forces=external_forces)
    bare = inverse_dynamics(g1, state, v=v, a=a, external_forces=external_forces)
    torch.testing.assert_close(tau, bare + armature * a)

    mass = mass_matrix(geared, state)
    torch.testing.assert_close(mass, mass_matrix(g1, state) + torch.diag(armature))
    torch.testing.assert_close(mass, mass.mT, rtol=0, atol=1e-12)
    assert (torch.linalg.eigvalsh(mass) > 0).all()

    torch.testing.assert_close(
        forward_dynamics(geared, state, v=v, tau=tau, external_forces=external_forces),
        a,
        rtol=1e-9,
        atol=1e-9,
    )
