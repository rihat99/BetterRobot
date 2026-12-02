"""Centroidal momentum: invariants every valid convention satisfies.

The whole-body convention here includes every body in `model.body_inertias`. That
includes the bodies attached via the synthetic `root_joint`, a fixed joint inserted by
`io.build_model`. Pinocchio collapses fixed-joint bodies into the `universe` slot and
excludes that slot from `pin.centerOfMass` and `pin.ccrba`, so a direct numeric match
would require fabricating a one-off Pinocchio model. The oracles are instead:

- `h_g[:3] == total_mass · v_com`, with `v_com` the forward-mode derivative of
  `center_of_mass`.
- A pure base translation of the free-flying G1 at unit speed gives
  `total_mass · ê_x` and no angular momentum.
"""

from __future__ import annotations

import pytest
import torch

import better_robot as br
from better_robot.dynamics import center_of_mass, centroidal_map, centroidal_momentum
from better_robot.exceptions import ShapeError
from better_robot.kinematics import forward_kinematics
from tests.support.robots import g1_urdf, panda_urdf


def _panda(dtype=torch.float64):
    """Load the Panda in `dtype`."""
    return br.load(panda_urdf(), dtype=dtype)


def _sample_q(model, count: int, seed: int) -> torch.Tensor:
    """Draw (count, nq) float64 configurations uniform in [-1, 1)."""
    generator = torch.Generator().manual_seed(seed)
    unit = torch.rand(count, model.nq, generator=generator, dtype=torch.float64)
    return unit * 2.0 - 1.0


def test_hg_linear_equals_mass_times_vcom():
    """`h_g[:3] = m_total · v_com` at four sampled (q, v)."""
    model = _panda()
    qs = _sample_q(model, 4, seed=0)
    rng = torch.Generator().manual_seed(1)
    mass_sum = sum(model.body_inertias[i, 0].item() for i in range(model.njoints))
    total_mass = torch.tensor(mass_sum, dtype=torch.float64)

    for i in range(qs.shape[0]):
        q = qs[i]
        v = torch.rand(model.nv, generator=rng, dtype=torch.float64) - 0.5

        # Panda is all-revolute, so dq/dt = v and v_com is the directional derivative
        # of the COM.
        _, v_com = torch.func.jvp(
            lambda q_: center_of_mass(model, forward_kinematics(model, q_)), (q,), (v,)
        )
        h_g = centroidal_momentum(model, forward_kinematics(model, q), v=v)
        torch.testing.assert_close(h_g[:3], total_mass * v_com, rtol=1e-10, atol=1e-10)


def test_centroidal_g1_free_flyer():
    """A unit base translation of the G1 has momentum `total_mass · ê_x`."""

    model = br.load(
        g1_urdf(), root_joint=br.model.JointFreeFlyer(), dtype=torch.float64
    )
    q = model.q_neutral.clone()
    # Free-flyer first 6 v slots: [vx, vy, vz, wx, wy, wz]; pure x-translation.
    v = torch.zeros(model.nv, dtype=torch.float64)
    v[0] = 1.0

    h_g = centroidal_momentum(model, forward_kinematics(model, q), v=v)
    total_mass = sum(model.body_inertias[i, 0].item() for i in range(model.njoints))
    torch.testing.assert_close(
        h_g[0],
        torch.tensor(total_mass, dtype=torch.float64),
        rtol=1e-10,
        atol=1e-10,
    )

    # No rotation ⇒ angular momentum stays zero (body is rigid as a whole).
    # ~1e-8 fp noise from cross-product accumulation across 30+ joints.
    torch.testing.assert_close(
        h_g[3:],
        torch.zeros(3, dtype=torch.float64),
        rtol=1e-7,
        atol=1e-7,
    )


def test_centroidal_momentum_broadcasts_v_with_the_state_batch_and_raises_shape_error_otherwise():  # noqa: E501
    """`v` broadcasts with the state batch both ways, else raises ShapeError.

    As in `frame_jacobian_time_variation`, a shared (nv,) and a (5, 3, nv) give each
    element's `A_g(q) v`, computed one configuration at a time. The (5, 3, nv) holds
    five velocities per configuration of a batch (3,). A (5, nv) against the batch (3,)
    raises `ShapeError`, not a raw torch error.
    """
    model = _panda()
    q = _sample_q(model, 3, seed=2)
    state = forward_kinematics(model, q)
    maps = [centroidal_map(model, forward_kinematics(model, q[j])) for j in range(3)]

    generator = torch.Generator().manual_seed(3)
    shared = torch.randn(model.nv, generator=generator, dtype=torch.float64)
    expected = torch.stack([maps[j] @ shared for j in range(3)])
    torch.testing.assert_close(
        centroidal_momentum(model, state, v=shared), expected, rtol=0.0, atol=1e-12
    )

    per_element = torch.randn(5, 3, model.nv, generator=generator, dtype=torch.float64)
    expected = torch.stack(
        [torch.stack([maps[j] @ per_element[i, j] for j in range(3)]) for i in range(5)]
    )
    torch.testing.assert_close(
        centroidal_momentum(model, state, v=per_element), expected, rtol=0.0, atol=1e-12
    )

    with pytest.raises(
        ShapeError,
        match=r"state has batch axes \(3,\) and v \(5,\), which do not broadcast",
    ):
        centroidal_momentum(
            model, state, v=torch.zeros(5, model.nv, dtype=torch.float64)
        )
