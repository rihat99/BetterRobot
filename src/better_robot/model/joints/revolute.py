"""`JointRevolute` and `JointRevoluteUnbounded`: rotations about an axis.

`JointRevolute` turns by an angle about `axis`, and `JointRevoluteUnbounded` does the
same on `[cos θ, sin θ]`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar, final, override

import torch

from ...lie import se3
from ..manifolds import CIRCLE, EUCLIDEAN, JointManifold
from .base import JointModel, _axis_column, _uniform, check_axis


def _random_angle(
    generator: torch.Generator, lower: torch.Tensor, upper: torch.Tensor
) -> torch.Tensor:
    """Draw a (1,) angle uniformly in `[lower, upper]`.

    A missing limit is one turn from the other, and `[-pi, pi]` replaces two missing
    limits.
    """
    finite_lower = torch.isfinite(lower)
    finite_upper = torch.isfinite(upper)
    fallback_lower = torch.where(finite_upper, upper - 2.0 * torch.pi, -torch.pi)
    lower = torch.where(finite_lower, lower, fallback_lower)
    fallback_upper = torch.where(finite_lower, lower + 2.0 * torch.pi, torch.pi)
    upper = torch.where(finite_upper, upper, fallback_upper)
    return _uniform(generator, lower, upper)


@final
@dataclass(frozen=True)
class JointRevolute(JointModel):
    """Rotation about `axis` by the angle `q`, with `nq = nv = 1`.

    Attributes:
        axis: Unit axis in the joint frame.
    """

    axis: tuple[float, float, float]
    nq: ClassVar[int] = 1
    nv: ClassVar[int] = 1
    manifold: ClassVar[JointManifold] = EUCLIDEAN

    def __post_init__(self) -> None:
        """Raise `ArgumentError` unless `axis` is a unit tuple of three floats."""
        check_axis(self.axis)

    @override
    def placement(self, q: torch.Tensor) -> torch.Tensor:
        return se3.from_axis_angle_raw(q.new_tensor(self.axis), q[..., 0])

    @override
    def motion_subspace(self, q: torch.Tensor) -> torch.Tensor:
        return _axis_column(q.new_tensor(self.axis), q.shape[:-1], row=3)

    @override
    def neutral(self) -> torch.Tensor:
        return torch.zeros(1)

    @override
    def random(
        self, generator: torch.Generator, *, lower: torch.Tensor, upper: torch.Tensor
    ) -> torch.Tensor:
        return _random_angle(generator, lower, upper)


@final
@dataclass(frozen=True)
class JointRevoluteUnbounded(JointModel):
    """Rotation about `axis` without limits, on `q = [cos θ, sin θ]`.

    `nq = 2` and `nv = 1`.

    Attributes:
        axis: Unit axis in the joint frame.
    """

    axis: tuple[float, float, float]
    nq: ClassVar[int] = 2
    nv: ClassVar[int] = 1
    manifold: ClassVar[JointManifold] = CIRCLE

    def __post_init__(self) -> None:
        """Raise `ArgumentError` unless `axis` is a unit tuple of three floats."""
        check_axis(self.axis)

    @override
    def placement(self, q: torch.Tensor) -> torch.Tensor:
        axis = q.new_tensor(self.axis)
        angle = torch.atan2(q[..., 1], q[..., 0])
        return se3.from_axis_angle_raw(axis, angle)

    @override
    def motion_subspace(self, q: torch.Tensor) -> torch.Tensor:
        return _axis_column(q.new_tensor(self.axis), q.shape[:-1], row=3)

    @override
    def neutral(self) -> torch.Tensor:
        return torch.tensor([1.0, 0.0])

    @override
    def random(
        self, generator: torch.Generator, *, lower: torch.Tensor, upper: torch.Tensor
    ) -> torch.Tensor:
        # Drawn in the limits' dtype: a float32 (cos, sin) pair cast to float64 is not
        # unit.
        unit = torch.rand(
            1, generator=generator, dtype=lower.dtype, device=lower.device
        )
        angle = (unit * 2.0 - 1.0) * torch.pi
        return torch.cat((torch.cos(angle), torch.sin(angle)))
