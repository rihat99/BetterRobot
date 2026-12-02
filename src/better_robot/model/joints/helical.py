"""`JointHelical`: a rotation coupled to a translation along its axis.

`nq = nv = 1`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar, final, override

import torch

from ...lie import se3
from ..manifolds import EUCLIDEAN, JointManifold
from .base import JointModel, _uniform, check_axis


@final
@dataclass(frozen=True)
class JointHelical(JointModel):
    """Screw motion about an axis.

    The joint rotates by the angle `q` about `axis` and translates by `pitch * q`
    along it.

    Attributes:
        axis: Unit axis in the joint frame.
        pitch: Translation per radian.
    """

    axis: tuple[float, float, float]
    pitch: float
    nq: ClassVar[int] = 1
    nv: ClassVar[int] = 1
    manifold: ClassVar[JointManifold] = EUCLIDEAN

    def __post_init__(self) -> None:
        """Raise `ArgumentError` unless `axis` is a unit tuple of three floats."""
        check_axis(self.axis)

    @override
    def placement(self, q: torch.Tensor) -> torch.Tensor:
        axis = q.new_tensor(self.axis)
        angle = q[..., 0]
        translation = se3.from_translation_raw(axis * (self.pitch * q))
        rotation = se3.from_axis_angle_raw(axis, angle)
        return se3.compose_raw(translation, rotation)

    @override
    def motion_subspace(self, q: torch.Tensor) -> torch.Tensor:
        axis = q.new_tensor(self.axis)
        column = torch.cat((self.pitch * axis, axis))
        return column.expand(*q.shape[:-1], 6).unsqueeze(-1)

    @override
    def neutral(self) -> torch.Tensor:
        return torch.zeros(1)

    @override
    def random(
        self, generator: torch.Generator, *, lower: torch.Tensor, upper: torch.Tensor
    ) -> torch.Tensor:
        return _uniform(generator, lower, upper)
