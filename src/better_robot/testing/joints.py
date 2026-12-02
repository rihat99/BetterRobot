"""The contract of a joint kind, checked on one instance.

The check covers the shapes, the identity at `neutral`, the manifold round trip, and
the motion subspace against finite differences of the placement.
"""

from __future__ import annotations

import torch

from ..model.joints import JointModel
from ..model.manifolds import RIGID

_BATCHES = ((), (5,), (2, 3))
_IDENTITY = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0)


def _step(joint: JointModel, q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Return `q ⊕ v` on the joint's slices, block by block on its manifold.

    Args:
        q: (..., nq) configuration.
        v: (..., nv) tangent.

    Returns:
        (..., nq) configuration.
    """
    manifold = joint.manifold
    blocks = manifold.integrate(
        q.unflatten(-1, (-1, manifold.nq)), v.unflatten(-1, (-1, manifold.nv))
    )
    return blocks.flatten(start_dim=-2)


def _difference(joint: JointModel, q0: torch.Tensor, q1: torch.Tensor) -> torch.Tensor:
    """Return `q1 ⊖ q0` on the joint's own slices.

    Args:
        q0: (..., nq) start configuration.
        q1: (..., nq) end configuration.

    Returns:
        (..., nv) tangent.
    """
    manifold = joint.manifold
    blocks = manifold.difference(
        q0.unflatten(-1, (-1, manifold.nq)), q1.unflatten(-1, (-1, manifold.nq))
    )
    return blocks.flatten(start_dim=-2)


def _close(
    actual: torch.Tensor, expected: torch.Tensor, *, tolerance: float, what: str
) -> None:
    """Raise `AssertionError` naming `what` when the error passes `tolerance`."""
    error = (actual - expected).abs().max().item() if actual.numel() else 0.0
    if error > tolerance:
        raise AssertionError(f"{what}: max error {error:.3e} > {tolerance:.1e}")


def check_joint_model(
    joint: JointModel, *, dtype: torch.dtype, generator: torch.Generator
) -> None:
    """Check that `joint` honours the `JointModel` contract on the CPU.

    The checks run in `dtype`, on configurations drawn by `joint.random` with limits
    [-0.9, 0.9] and on tangents drawn from `generator`:

    - `neutral()` is (nq,) and places the child at the identity. `qw = -1` is accepted,
      since it is the same rotation.
    - `placement` and `motion_subspace` keep the dtype and return (B..., 7) and
      (B..., 6, nv) for the batch shapes (), (5,) and (2, 3).
    - The placement of every drawn `q` carries a unit quaternion. A non-unit axis
      would scale it.
    - `motion_subspace(q)` equals `motion_subspace(neutral())`. The subspace is
      constant in the child frame, which the plans rely on.
    - The manifold round trips: `difference(q, integrate(q, v)) == v` and
      `integrate(q, 0) == q`. On arbitrary pairs of drawn configurations,
      `integrate(q0, difference(q0, q1)) == q1` holds, compared as placements,
      because `q` and `-q` are one rotation.
    - The derivative of `placement` along `integrate(q, t v)` at `t = 0` equals the
      child-frame twist `motion_subspace(q) @ v`. A forward difference of the
      relative pose measures it.

    The finite-difference step is `sqrt(eps(dtype))` and the tolerance 50 times that.
    A joint with `nv == 0` stops after the shape checks.

    Args:
        joint: The joint kind to check.
        dtype: The dtype of every check.
        generator: Draws the configurations and the tangents.

    Raises:
        AssertionError: A part of the contract that `joint` breaks.
    """
    nq = joint.nq
    nv = joint.nv
    neutral = joint.neutral().to(dtype)
    if tuple(neutral.shape) != (nq,):
        raise AssertionError(
            f"neutral() has shape {tuple(neutral.shape)}, expected ({nq},)"
        )

    # Six configurations drawn inside the limits.
    limits = torch.full((nq,), 0.9, dtype=dtype)
    samples = [
        joint.random(generator, lower=-limits, upper=limits).to(dtype) for _ in range(6)
    ]
    if any(tuple(sample.shape) != (nq,) for sample in samples):
        raise AssertionError(f"random() must return ({nq},)")

    # The neutral placement is the identity; qw = -1 is the identity rotation too.
    identity = torch.tensor(_IDENTITY, dtype=dtype)
    at_neutral = joint.placement(neutral)
    at_neutral = torch.cat((at_neutral[:6], at_neutral[6:].abs()))
    _close(
        at_neutral,
        identity,
        tolerance=1e-6,
        what="placement(neutral()) is the identity pose",
    )

    for batch in _BATCHES:
        q = neutral.expand(*batch, nq)
        pose = joint.placement(q)
        subspace = joint.motion_subspace(q)
        if pose.dtype != dtype or subspace.dtype != dtype:
            raise AssertionError(f"placement/motion_subspace changed the dtype {dtype}")
        if tuple(pose.shape) != (*batch, 7) or tuple(subspace.shape) != (*batch, 6, nv):
            raise AssertionError(
                f"placement{batch} is {tuple(pose.shape)}, "
                f"motion_subspace {tuple(subspace.shape)}"
            )

    if nv == 0:
        return

    # A unit quaternion at every drawn q.
    q = torch.stack(samples)  # (6, nq)
    eps = torch.finfo(dtype).eps
    quaternion_norm = joint.placement(q)[..., 3:].norm(dim=-1)
    _close(
        quaternion_norm,
        torch.ones_like(quaternion_norm),
        tolerance=100 * eps,
        what="placement(q) quaternion is unit",
    )

    # A motion subspace that does not depend on q.
    subspace = joint.motion_subspace(q)
    neutral_subspace = joint.motion_subspace(neutral).expand_as(subspace)
    _close(
        subspace,
        neutral_subspace,
        tolerance=0.0,
        what="motion_subspace(q) is constant in the child frame",
    )

    # The manifold round trips, first with a zero step.
    v = 0.3 * torch.randn(q.shape[0], nv, generator=generator, dtype=dtype)
    unmoved = _step(joint, q, torch.zeros_like(v))
    _close(
        unmoved,
        q,
        tolerance=1e-6,
        what="integrate(q, 0) == q",
    )

    tolerance = 1e-5 if dtype == torch.float32 else 1e-10
    stepped = _step(joint, q, v)
    _close(
        _difference(joint, q, stepped),
        v,
        tolerance=tolerance,
        what="difference(q, integrate(q, v)) == v",
    )

    # Arbitrary pairs: each sample against the next one, compared as poses.
    other = q.roll(1, dims=0)
    towards_other = _difference(joint, q, other)
    round_trip = joint.placement(_step(joint, q, towards_other))
    round_trip_error = RIGID.difference(round_trip, joint.placement(other))
    _close(
        round_trip_error,
        torch.zeros(q.shape[0], 6, dtype=dtype),
        tolerance=tolerance,
        what="integrate(q0, difference(q0, q1)) == q1, as placements",
    )

    # The twist of a small step, measured by a forward difference of the placement.
    step = eps**0.5
    moved = joint.placement(_step(joint, q, step * v))
    twist = RIGID.difference(joint.placement(q), moved) / step
    expected = (joint.motion_subspace(q) @ v.unsqueeze(-1)).squeeze(-1)
    _close(
        twist,
        expected,
        tolerance=50 * step,
        what="motion_subspace(q) @ v against the placement's derivative",
    )


__all__ = ["check_joint_model"]
