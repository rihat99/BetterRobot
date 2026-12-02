"""Manifolds: how a variable is stepped along a tangent vector.

A variable tensor has shape (B, *event). Its tangent is always flat, (B, n).
Second-order solvers step with `Manifold.retract`. `torch.optim` steps the ambient
tensor and calls `Manifold.project` afterwards.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import final, override

import torch


class Manifold(ABC):
    """The stepping rule of a variable that is not a plain tensor.

    It holds what the optimizer needs to know about such a variable. A new manifold
    subclasses this class.
    """

    @abstractmethod
    def tangent_dim(self, x: torch.Tensor) -> int:
        """Return the tangent size n of one batch element.

        Args:
            x: (B, *event) variable.

        Returns:
            The tangent size n.
        """

    @abstractmethod
    def retract(self, x: torch.Tensor, delta: torch.Tensor) -> torch.Tensor:
        """Step a variable along a tangent vector.

        `retract(x, 0) == x`.

        Args:
            x: (B, *event) variable.
            delta: (B, n) tangent step.

        Returns:
            (B, *event) stepped variable.
        """

    @abstractmethod
    def project(self, x: torch.Tensor) -> torch.Tensor:
        """Map an ambient tensor back onto the manifold.

        Args:
            x: (B, *event) ambient tensor.

        Returns:
            (B, *event) point on the manifold.
        """

    @abstractmethod
    def tangent_bounds(
        self, x: torch.Tensor, *, lower: torch.Tensor, upper: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the allowed step range at a variable for box bounds.

        Args:
            x: (B, *event) variable.
            lower: Lower box bound that broadcasts to (B, *event).
            upper: Upper box bound that broadcasts to (B, *event).

        Returns:
            The lower and upper step bounds, each (B, n).
        """


@final
class Euclidean(Manifold):
    """Plain tensor: the tangent is the flattened event."""

    @override
    def __repr__(self) -> str:
        return "Euclidean()"

    @override
    def tangent_dim(self, x: torch.Tensor) -> int:
        return x.shape[1:].numel()

    @override
    def retract(self, x: torch.Tensor, delta: torch.Tensor) -> torch.Tensor:
        return x + delta.reshape(x.shape)

    @override
    def project(self, x: torch.Tensor) -> torch.Tensor:
        return x

    @override
    def tangent_bounds(
        self, x: torch.Tensor, *, lower: torch.Tensor, upper: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        lower_step = (lower - x).expand_as(x).flatten(1)
        upper_step = (upper - x).expand_as(x).flatten(1)
        return lower_step, upper_step


__all__ = ["Euclidean", "Manifold"]
