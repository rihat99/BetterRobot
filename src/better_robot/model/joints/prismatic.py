"""`JointPrismatic`: a translation along `axis`, with `nq = nv = 1`."""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar, final, override

import torch

from ...lie import se3
from ..manifolds import EUCLIDEAN, JointManifold
from .base import JointModel, _axis_column, _uniform, check_axis


@final
@dataclass(frozen=True)
class JointPrismatic(JointModel):
    """Translation along `axis` by the displacement `q`, with `nq = nv = 1`.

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
        return se3.from_translation_raw(q.new_tensor(self.axis) * q)

    @override
    def motion_subspace(self, q: torch.Tensor) -> torch.Tensor:
        return _axis_column(q.new_tensor(self.axis), q.shape[:-1], row=0)

    @override
    def neutral(self) -> torch.Tensor:
        return torch.zeros(1)

    @override
    def random(
        self, generator: torch.Generator, *, lower: torch.Tensor, upper: torch.Tensor
    ) -> torch.Tensor:
        return _uniform(generator, lower, upper)
