"""Jacobian time-variation (J̇) tests, in fp32 on builder models.

Central finite differences of the same-frame Jacobian along `v` (via the
`kinematics.integrate` retraction) cross-check the analytic getters in all three
reference frames, for joints and frames. Non-degeneracy is mandatory:

- `v` is nonzero in every coordinate.
- The tested joint or frame sits at a nonzero world origin with angular DOF above it,
  so the LWA `-v_pt × J_ang` transport term is O(1).
- One case asserts `WORLD J̇ != LWA J̇`, to prove the fixture exercises that term
  rather than greening a stripped implementation.
"""

from __future__ import annotations

import math

import pytest
import torch

from better_robot.io import build_model
from better_robot.io.builder import ModelBuilder
from better_robot.kinematics import (
    forward_kinematics,
    frame_jacobian,
    frame_jacobian_time_variation,
    integrate,
    joint_jacobian,
    joint_jacobian_time_variation,
)
from better_robot.model import JointRevolute

_REFERENCES = ("world", "local_world_aligned", "local")
_FD_DT = 1e-3  # fp32 central-difference step
_FD_ATOL = 3e-4
_FD_RTOL = 1e-2


def _chain_with_frame():
    """Build a 3-revolute chain with nonzero joint origins and a tool frame.

    Mixed axes (Z, Y, X) give a rich Jacobian. The origins push every body away from
    the world origin, so the LWA point-transport term does not vanish. The `tool`
    frame carries a nontrivial local placement (offset + rotation).
    """
    b = ModelBuilder("jdot_chain")
    for name in ("root", "l1", "l2", "l3"):
        b.add_body(name)

    b.add_joint(
        "j1",
        kind=JointRevolute(axis=(0.0, 0.0, 1.0)),
        parent="root",
        child="l1",
        origin=torch.tensor([0.1, 0.2, 0.5, 0.0, 0.0, 0.0, 1.0]),
        lower=-math.pi,
        upper=math.pi,
    )

    b.add_joint(
        "j2",
        kind=JointRevolute(axis=(0.0, 1.0, 0.0)),
        parent="l1",
        child="l2",
        origin=torch.tensor([0.3, 0.0, 0.5, 0.0, 0.0, 0.0, 1.0]),
        lower=-math.pi,
        upper=math.pi,
    )

    b.add_joint(
        "j3",
        kind=JointRevolute(axis=(1.0, 0.0, 0.0)),
        parent="l2",
        child="l3",
        origin=torch.tensor([0.0, 0.4, 0.5, 0.0, 0.0, 0.0, 1.0]),
        lower=-math.pi,
        upper=math.pi,
    )

    b.add_frame(
        "tool",
        parent="l3",
        placement=torch.tensor([0.15, -0.1, 0.2, 0.0, 0.3826834, 0.0, 0.9238795]),
    )

    return build_model(b.finalize())


@pytest.fixture(scope="module")
def chain():
    """Build the 3-revolute chain with its tool frame."""
    return _chain_with_frame()


def _q_v(model):
    """Return a fixed, fully nonzero fp32 (q, v) for the chain."""
    q = torch.tensor([0.3, -0.5, 0.7])
    v = torch.tensor([0.9, -1.1, 0.6])
    assert (v != 0).all()
    return q, v


def _static_jacobian(model, q, *, joint_id=None, frame_id=None, reference):
    """Compute the Jacobian of the joint, or else of the frame, at `q`."""
    state = forward_kinematics(model, q)
    if joint_id is not None:
        return joint_jacobian(model, state, joint=joint_id, reference=reference)
    return frame_jacobian(model, state, frame=frame_id, reference=reference)


def _finite_diff_dot(model, q, v, *, joint_id=None, frame_id=None, reference):
    """Estimate J̇ by central differences of the Jacobian along `v`."""
    q_plus = integrate(model, q, v * _FD_DT)
    q_minus = integrate(model, q, -v * _FD_DT)

    j_plus = _static_jacobian(
        model, q_plus, joint_id=joint_id, frame_id=frame_id, reference=reference
    )
    j_minus = _static_jacobian(
        model, q_minus, joint_id=joint_id, frame_id=frame_id, reference=reference
    )
    return (j_plus - j_minus) / (2.0 * _FD_DT)


def _getter_dot(model, q, v, *, joint_id=None, frame_id=None, reference):
    """Compute J̇ of the joint, or else of the frame, with the analytic getter."""
    state = forward_kinematics(model, q)
    if joint_id is not None:
        return joint_jacobian_time_variation(
            model, state, v=v, joint=joint_id, reference=reference
        )
    return frame_jacobian_time_variation(
        model, state, v=v, frame=frame_id, reference=reference
    )


# ── finite-difference cross-checks ────────────────────────────────────────────


@pytest.mark.parametrize("reference", _REFERENCES)
def test_joint_time_variation_matches_finite_diff(chain, reference):
    """The joint J̇ getter matches central finite differences."""
    q, v = _q_v(chain)
    joint_id = chain.joint_id("j3")
    analytic = _getter_dot(chain, q, v, joint_id=joint_id, reference=reference)
    finite = _finite_diff_dot(chain, q, v, joint_id=joint_id, reference=reference)
    torch.testing.assert_close(analytic, finite, atol=_FD_ATOL, rtol=_FD_RTOL)


@pytest.mark.parametrize("reference", _REFERENCES)
def test_frame_time_variation_matches_finite_diff(chain, reference):
    """The frame J̇ getter matches central finite differences."""
    q, v = _q_v(chain)
    frame_id = chain.frame_id("tool")
    analytic = _getter_dot(chain, q, v, frame_id=frame_id, reference=reference)
    finite = _finite_diff_dot(chain, q, v, frame_id=frame_id, reference=reference)
    torch.testing.assert_close(analytic, finite, atol=_FD_ATOL, rtol=_FD_RTOL)


def test_world_and_lwa_are_non_degenerate(chain):
    """WORLD and LWA J̇ of joint j3 differ by more than 0.1.

    The fixture must actually exercise the LWA transport term (O(1) gap).
    """
    q, v = _q_v(chain)
    joint_id = chain.joint_id("j3")
    world = _getter_dot(chain, q, v, joint_id=joint_id, reference="world")
    lwa = _getter_dot(chain, q, v, joint_id=joint_id, reference="local_world_aligned")
    assert (world - lwa).abs().max() > 0.1


# ── autograd / compile safety ─────────────────────────────────────────────────


def test_jacrev_equals_jacfwd(chain):
    """Reverse- and forward-mode Jacobians of J̇ agree, in `q` and in `v`."""
    q, v = _q_v(chain)
    joint_id = chain.joint_id("j3")

    def evaluate(q_value, v_value):
        """Compute the world J̇ of joint j3."""
        state = forward_kinematics(chain, q_value)
        return joint_jacobian_time_variation(
            chain, state, v=v_value, joint=joint_id, reference="world"
        )

    for argnums in (0, 1):
        reverse = torch.func.jacrev(evaluate, argnums=argnums)(q, v)
        forward = torch.func.jacfwd(evaluate, argnums=argnums)(q, v)
        torch.testing.assert_close(reverse, forward, atol=1e-4, rtol=1e-4)


def test_time_variation_compiles_fullgraph(chain):
    """J̇ compiles as one graph and matches eager."""
    q, v = _q_v(chain)
    q = q.expand(2, -1).clone()
    v = v.expand(2, -1).clone()
    joint_id = chain.joint_id("j3")

    def evaluate(q_value, v_value):
        """Compute the world J̇ of joint j3."""
        state = forward_kinematics(chain, q_value)
        return joint_jacobian_time_variation(
            chain, state, v=v_value, joint=joint_id, reference="world"
        )

    compiled = torch.compile(evaluate, fullgraph=True, backend="eager")
    torch.testing.assert_close(compiled(q, v), evaluate(q, v))
