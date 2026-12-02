"""Batch alignment of public tensor inputs with the model's value batch.

The value batch is I..., that of the placement and inertia fields. Every public
boundary checks each tensor input once with the one validator,
`lie.checks.check_tensor` (contract 06). It then aligns the input here with
`batch_shape` and `expand_batch`. Raw passes below trust the result.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from ..exceptions import ShapeError
from ..lie.checks import broadcast_batch

if TYPE_CHECKING:
    from .model import Model


def batch_shape(
    model: Model, name: str, value: torch.Tensor, event: tuple[int, ...]
) -> tuple[int, ...]:
    """Broadcast the leading axes of `value` with the model's value batch.

    The leading axes are those before `event`. The value batch I... is the batch of
    the placement and inertia fields.

    Args:
        name: Name of the input, for the error message.
        value: (..., *event) tensor input.
        event: Event shape that ends the shape of `value`.

    Returns:
        The broadcast batch shape.

    Raises:
        ShapeError: A batch that does not broadcast with the model's.
    """
    batch = tuple(value.shape[: value.ndim - len(event)])

    for field in ("joint_placements", "body_inertias", "frame_placements"):
        values = getattr(model, field)
        value_batch = tuple(values.shape[:-2])
        try:
            batch = broadcast_batch(batch, value_batch)
        except ShapeError as error:
            raise ShapeError(
                f"cannot broadcast {name} batch {batch} "
                f"with {field} batch {value_batch}"
            ) from error

    return batch


def expand_batch(
    name: str, value: torch.Tensor, batch: tuple[int, ...], event: tuple[int, ...]
) -> torch.Tensor:
    """Return `value` broadcast to `(*batch, *event)` as a view.

    Args:
        name: Name of the input, for the error message.
        value: (..., *event) tensor input.
        batch: Batch shape to broadcast to.
        event: Event shape that ends the shape of `value`.

    Raises:
        ShapeError: A `value` that does not broadcast to that shape.
    """
    try:
        return torch.broadcast_to(value, (*batch, *event))
    except RuntimeError as error:
        raise ShapeError(
            f"cannot broadcast {name} {tuple(value.shape)} to batch {batch}"
        ) from error


__all__ = ["batch_shape", "expand_batch"]
