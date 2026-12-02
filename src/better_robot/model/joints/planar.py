"""`JointPlanar`: a rigid motion in the joint's `xy` plane.

`nq = 4` and `nv = 3`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar, final, override

import torch

from ..manifolds import PLANE, JointManifold
from .base import JointModel, _uniform


@final
@dataclass(frozen=True)
class JointPlanar(JointModel):
    """Translation `[x, y]` in the plane and rotation `θ` about `z`.

    The configuration is `q = [x, y, cos θ, sin θ]`. The tangent `v = [vx, vy, dθ]` is
    the SE(2) twist in the child frame. `nq = 4` and `nv = 3`.
    """

    nq: ClassVar[int] = 4
    nv: ClassVar[int] = 3
    manifold: ClassVar[JointManifold] = PLANE
    axis: ClassVar[None] = None

    @override
    def placement(self, q: torch.Tensor) -> torch.Tensor:
        x, y, cos_t, sin_t = q.unbind(-1)

        # The half angle through atan2: the half-angle identities have an infinite
        # derivative at θ = 0.
        half = torch.atan2(sin_t, cos_t) * 0.5
        zero = torch.zeros_like(x)
        return torch.stack(
            (x, y, zero, zero, zero, torch.sin(half), torch.cos(half)), dim=-1
        )

    @override
    def motion_subspace(self, q: torch.Tensor) -> torch.Tensor:
        columns = torch.zeros(6, 3, dtype=q.dtype, device=q.device)
        columns[0, 0] = columns[1, 1] = columns[5, 2] = 1.0
        return columns.expand(*q.shape[:-1], 6, 3)

    @override
    def neutral(self) -> torch.Tensor:
        return torch.tensor([0.0, 0.0, 1.0, 0.0])

    def random(
        self, generator: torch.Generator, *, lower: torch.Tensor, upper: torch.Tensor
    ) -> torch.Tensor:
        """Draw `x` and `y` uniformly inside the limits and `θ` on the circle.

        Args:
            generator: Random generator on the limits' device.
            lower: (4,) lower limits, of which the first two are read.
            upper: (4,) upper limits, of which the first two are read.

        Returns:
            (4,) configuration in the limits' dtype and on their device.
        """
        x = _uniform(generator, lower[:1], upper[:1])
        # A draw of its own, so the random stream is x's then y's.
        y = _uniform(generator, lower[1:2], upper[1:2])

        unit = torch.rand(
            1, generator=generator, dtype=lower.dtype, device=lower.device
        )
        angle = (unit * 2.0 - 1.0) * torch.pi
        return torch.cat((x, y, torch.cos(angle), torch.sin(angle)))
