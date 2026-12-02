"""`JointModel`: the abstract joint kind.

The class says what every final kind declares.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from typing import ClassVar

import torch

from ...exceptions import ArgumentError
from ..manifolds import JointManifold


class JointModel(ABC):
    """A joint kind: the map from its coordinates to the child placement.

    A kind also names the manifold those coordinates live on. The kinds are final
    frozen dataclasses whose fields are the joint's data, so two joints with equal
    fields are equal. `q` and `v` below are the joint's own slices, `(B..., nq)` and
    `(B..., nv)`. Every method broadcasts over the leading axes and returns tensors in
    the dtype and on the device of `q`.

    Attributes:
        nq: Width of the joint's configuration slice.
        nv: Width of the joint's tangent slice.
        manifold: How `kinematics.integrate` and `kinematics.difference` step the
            joint's coordinates.
        axis: Axis in the joint frame of a revolute, prismatic or helical joint, a
            tuple of three finite floats of unit norm checked by `check_axis` at
            construction. None for the other kinds.
    """

    nq: ClassVar[int]
    nv: ClassVar[int]
    manifold: ClassVar[JointManifold]
    axis: tuple[float, float, float] | None

    @abstractmethod
    def placement(self, q: torch.Tensor) -> torch.Tensor:
        """Return the pose of the child frame in the joint frame.

        Args:
            q: (B..., nq) joint configuration.

        Returns:
            (B..., 7) pose of the child frame.
        """

    @abstractmethod
    def motion_subspace(self, q: torch.Tensor) -> torch.Tensor:
        """Return the motion subspace `S` of the joint.

        The child's twist in its own frame is `S @ v`. `S` is constant in the child
        frame: the kinematics and dynamics plans read it once, at `neutral()`, and
        `better_robot.testing.check_joint_model` asserts
        `motion_subspace(q) == motion_subspace(neutral())`. A motion whose subspace
        moves with `q` in the child frame is not a joint kind of this library.

        Args:
            q: (B..., nq) joint configuration.

        Returns:
            (B..., 6, nv) motion subspace `S`.
        """

    @abstractmethod
    def neutral(self) -> torch.Tensor:
        """Return the configuration with the identity placement.

        Returns:
            (nq,) configuration, float32 on the CPU.
        """

    @abstractmethod
    def random(
        self, generator: torch.Generator, *, lower: torch.Tensor, upper: torch.Tensor
    ) -> torch.Tensor:
        """Draw a configuration inside the limits, where the kind has limits.

        Rotations and angles without finite limits are drawn uniformly over their full
        range. The draw happens on the limits' device with `generator`, which lives
        there.

        Args:
            generator: Random generator on the limits' device.
            lower: (nq,) lower limits.
            upper: (nq,) upper limits.

        Returns:
            (nq,) configuration in the limits' dtype.
        """


def check_axis(axis: object) -> None:
    """Check that `axis` is a tuple of three finite floats with unit norm.

    The axis must be a tuple, and its norm within 1e-6 of one. A list or a tensor is
    rejected too: the kinds are hashable values, and a non-unit axis would scale the
    placement and the Jacobian column it builds.

    Args:
        axis: Candidate axis of a joint kind.

    Raises:
        ArgumentError: Any other `axis`.
    """
    if not (isinstance(axis, tuple) and len(axis) == 3) or not all(
        isinstance(c, (int, float)) and not isinstance(c, bool) and math.isfinite(c)
        for c in axis
    ):
        raise ArgumentError(
            f"axis must be a tuple of three finite floats, got {axis!r}; "
            "convert a list, array or tensor with tuple(float(c) for c in axis)"
        )

    norm = math.sqrt(sum(c * c for c in axis))
    if abs(norm - 1.0) > 1e-6:
        raise ArgumentError(
            f"axis {axis!r} has norm {norm:.8g}; pass a unit axis (divide by its norm)"
        )


def _axis_column(axis: torch.Tensor, batch: torch.Size, *, row: int) -> torch.Tensor:
    """Return a one-column motion subspace that holds `axis` in three rows.

    Args:
        axis: (3,) axis.
        batch: Batch shape B... of the result.
        row: First of the three rows: 0 for a linear axis, 3 for an angular one.

    Returns:
        (B..., 6, 1) column with `axis` in rows `row:row + 3` and zeros elsewhere.
    """
    column = axis.new_zeros(6)
    column[row : row + 3] = axis
    return column.expand(*batch, 6).unsqueeze(-1)


def _uniform(
    generator: torch.Generator, lower: torch.Tensor, upper: torch.Tensor
) -> torch.Tensor:
    """Draw uniformly inside `[lower, upper]`.

    The draw has the shape and dtype of the limits, and lies on their device.
    """
    return lower + (upper - lower) * torch.rand(
        lower.shape, generator=generator, dtype=lower.dtype, device=lower.device
    )


__all__ = ["JointModel"]
