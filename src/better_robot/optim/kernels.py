"""Robust kernels that down-weight outliers of least-squares terms.

Each kernel gives an objective and IRLS weights.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import final, override

import torch

from ..exceptions import ArgumentError


class RobustKernel(ABC):
    """A rule that down-weights outliers but keeps the residual structure.

    A new kernel subclasses this class. `Problem.residual(..., kernel=)` applies it to
    the squared norm of each group, the last axis of the weighted residual. Without a
    kernel the loss is the plain half squared norm. The library's kernels are frozen
    values, so a kernel held by a registered term cannot change under it.
    `better_robot.testing.check_robust_kernel` checks a new kernel against this
    contract.
    """

    @abstractmethod
    def rho(self, squared_norm: torch.Tensor) -> torch.Tensor:
        """Return the objective values of squared residual norms.

        Args:
            squared_norm: (...) squared residual norms.

        Returns:
            (...) objective values.
        """

    @abstractmethod
    def weight(self, squared_norm: torch.Tensor) -> torch.Tensor:
        """Return the IRLS row weights 2 d rho / ds of squared residual norms.

        The weight is twice the derivative, because the solvers scale against the
        plain loss s / 2, whose weight is 1.

        Args:
            squared_norm: (...) squared residual norms.

        Returns:
            (...) row weights.
        """


@final
@dataclass(frozen=True, kw_only=True)
class Huber(RobustKernel):
    """Quadratic loss inside `delta` and linear loss outside it.

    Attributes:
        delta: Residual norm at which the loss turns from quadratic to linear.
    """

    delta: float = 1.0

    @override
    def rho(self, squared_norm: torch.Tensor) -> torch.Tensor:
        d2 = self.delta * self.delta

        # Ones inside delta keep the unused sqrt branch, and its gradient, finite.
        safe_squared_norm = torch.where(
            squared_norm > d2,
            squared_norm,
            torch.ones_like(squared_norm),
        )
        outside = self.delta * torch.sqrt(safe_squared_norm) - 0.5 * d2
        return torch.where(squared_norm <= d2, 0.5 * squared_norm, outside)

    @override
    def weight(self, squared_norm: torch.Tensor) -> torch.Tensor:
        d2 = self.delta * self.delta
        squared_norm = squared_norm.clamp(min=0.0)

        # Ones inside delta keep the unused sqrt branch, and its gradient, finite.
        safe_squared_norm = torch.where(
            squared_norm > d2,
            squared_norm,
            torch.ones_like(squared_norm),
        )
        return torch.where(
            squared_norm <= d2,
            torch.ones_like(squared_norm),
            self.delta / torch.sqrt(safe_squared_norm + 1e-30),
        )


@final
@dataclass(frozen=True, kw_only=True)
class Cauchy(RobustKernel):
    """Cauchy (Lorentzian) loss.

    Attributes:
        c: Scale of the loss.
    """

    c: float = 1.0

    @override
    def rho(self, squared_norm: torch.Tensor) -> torch.Tensor:
        c2 = self.c * self.c
        return 0.5 * c2 * torch.log1p(squared_norm / c2)

    @override
    def weight(self, squared_norm: torch.Tensor) -> torch.Tensor:
        c2 = self.c * self.c
        return 1.0 / (1.0 + squared_norm / c2)


@final
@dataclass(frozen=True, kw_only=True)
class Tukey(RobustKernel):
    """Tukey biweight loss with a re-descending cutoff.

    Attributes:
        c: Cutoff. A residual norm beyond `c` gets zero weight.
    """

    c: float = 4.685

    @override
    def rho(self, squared_norm: torch.Tensor) -> torch.Tensor:
        c2 = self.c * self.c
        inside = (c2 / 6.0) * (1.0 - (1.0 - squared_norm / c2) ** 3)
        return torch.where(
            squared_norm <= c2, inside, torch.full_like(squared_norm, c2 / 6.0)
        )

    @override
    def weight(self, squared_norm: torch.Tensor) -> torch.Tensor:
        return (1.0 - squared_norm / (self.c * self.c)).clamp(min=0.0).square()


@final
@dataclass(frozen=True, kw_only=True)
class GemanMcClure(RobustKernel):
    """Smooth, bounded, re-descending Geman-McClure loss.

    Attributes:
        c: Scale of the loss, finite and positive.
    """

    c: float = 1.0

    def __post_init__(self) -> None:
        """Check that the scale `c` is finite and positive.

        Raises:
            ArgumentError: A scale that is not finite and positive.
        """
        if not math.isfinite(self.c) or self.c <= 0.0:
            raise ArgumentError(f"c must be finite and positive, got {self.c!r}")

    @override
    def rho(self, squared_norm: torch.Tensor) -> torch.Tensor:
        c2 = self.c * self.c
        return 0.5 * c2 * squared_norm / (c2 + squared_norm)

    @override
    def weight(self, squared_norm: torch.Tensor) -> torch.Tensor:
        c2 = self.c * self.c
        return (c2 / (c2 + squared_norm)).square()


__all__ = ["Cauchy", "GemanMcClure", "Huber", "RobustKernel", "Tukey"]
