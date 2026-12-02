"""`JointFreeFlyer`: a floating base on a pose, with `nq = 7` and `nv = 6`."""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar, final, override

import torch

from ...lie import se3
from ..manifolds import RIGID, JointManifold
from .base import JointModel


@final
@dataclass(frozen=True)
class JointFreeFlyer(JointModel):
    """Floating base: a pose with the SE(3) body-frame twist `v`.

    The configuration is the pose `q = [tx, ty, tz, qx, qy, qz, qw]`, so `nq = 7` and
    `nv = 6`. A floating base is this joint at index 1 of the model. The
    rest of the library never treats it as a special case.
    """

    nq: ClassVar[int] = 7
    nv: ClassVar[int] = 6
    manifold: ClassVar[JointManifold] = RIGID
    axis: ClassVar[None] = None

    @override
    def placement(self, q: torch.Tensor) -> torch.Tensor:
        return se3.normalize_raw(q)

    @override
    def motion_subspace(self, q: torch.Tensor) -> torch.Tensor:
        return torch.eye(6, dtype=q.dtype, device=q.device).expand(*q.shape[:-1], 6, 6)

    @override
    def neutral(self) -> torch.Tensor:
        return torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0])

    def random(
        self, generator: torch.Generator, *, lower: torch.Tensor, upper: torch.Tensor
    ) -> torch.Tensor:
        """Draw a pose with a unit Gaussian translation and a uniform rotation.

        Args:
            generator: Random generator on the limits' device.
            lower: (7,) lower limits, unread.
            upper: (7,) upper limits, unread.

        Returns:
            (7,) configuration in the limits' dtype.
        """
        translation = torch.randn(
            3, generator=generator, dtype=lower.dtype, device=lower.device
        )
        quaternion = torch.randn(
            4, generator=generator, dtype=lower.dtype, device=lower.device
        )
        rotation = quaternion / quaternion.norm().clamp(min=1e-8)
        return torch.cat((translation, rotation))
