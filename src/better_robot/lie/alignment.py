"""Differentiable weighted point-set alignment.

``umeyama`` fits ``target ~= scale * (rotation @ source) + translation`` and returns
``(scale (...), rotation (..., 3, 3), translation (..., 3))`` as plain tensors, not a pose.
"""

from __future__ import annotations

import torch

from ..exceptions import ArgumentError, ShapeError
from .checks import check_broadcast, check_tensor


def _check_values(condition: torch.Tensor, message: str) -> None:
    """``ArgumentError`` with ``message`` unless every element of ``condition`` holds; it reads values (a host sync), so
    only ``umeyama(..., check_values=True)`` calls it."""
    if not bool(condition.all()):  # bench-ok: opt-in check_values
        raise ArgumentError(message)


def _validate_point_sets(source: torch.Tensor, target: torch.Tensor) -> None:
    check_tensor("source", source, shape=(3,))
    check_tensor(
        "target",
        target,
        shape=(3,),
        dtype=source.dtype,
        device=source.device,
        owner="source",
    )
    if source.ndim < 2 or target.ndim < 2:
        raise ShapeError(
            f"source and target must have shape (..., N, 3), got {tuple(source.shape)} and {tuple(target.shape)}"
        )
    if source.shape[-2] != target.shape[-2]:
        raise ShapeError(
            f"source and target need the same N, got {source.shape[-2]} and {target.shape[-2]}"
        )
    if source.shape[-2] < 3:
        raise ShapeError(f"at least 3 points are required, got {source.shape[-2]}")
    check_broadcast(source=source.shape[:-2], target=target.shape[:-2])


def _fit_weights(source: torch.Tensor, weights: torch.Tensor | None) -> torch.Tensor:
    weight_shape = source.shape[:-1]
    if weights is None:
        return source.new_ones(weight_shape)
    check_tensor(
        "weights",
        weights,
        shape=(),
        dtype=source.dtype,
        device=source.device,
        owner="source",
    )
    try:
        return torch.broadcast_to(weights, weight_shape)
    except RuntimeError as exc:
        raise ShapeError(
            f"weights must broadcast to {tuple(weight_shape)}, got {tuple(weights.shape)}"
        ) from exc


def umeyama(
    source: torch.Tensor,
    target: torch.Tensor,
    *,
    weights: torch.Tensor | None = None,
    estimate_scale: bool = True,
    check_values: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fit a proper 3D similarity transform by weighted Umeyama alignment.

    Finds ``target ~= scale * (rotation @ source) + translation`` for point
    sets ``source, target: (..., N, 3)``.  Leading batch dimensions of ``source`` and
    ``target`` broadcast; ``weights`` may be ``(N,)`` or ``(..., N)`` and
    broadcasts over the same batch.  Weights must be non-negative with a
    positive sum.  Set ``estimate_scale=False`` for a rigid (6-DoF) fit.

    Returns ``(scale, rotation, translation)`` with shapes ``(...)``,
    ``(..., 3, 3)``, and ``(..., 3)``.  The SVD reflection correction
    guarantees ``det(rotation) = +1``.

    ``check_values=True`` also reads the values, one host sync per check, and
    raises ``ArgumentError`` for non-finite points, weights that are not finite
    and non-negative or do not sum to a positive number, and a source with
    zero weighted variance. It is off by default, like every value check
    (C-ERR-1): such input then gives non-finite results, or torch's own error
    from the SVD.
    """
    _validate_point_sets(source, target)
    source, target = torch.broadcast_tensors(source, target)
    fit_weights = _fit_weights(source, weights)
    weight_sum = fit_weights.sum(dim=-1, keepdim=True)
    if check_values:
        _check_values(
            torch.isfinite(source) & torch.isfinite(target),
            "source and target must contain only finite values",
        )
        _check_values(
            torch.isfinite(fit_weights) & (fit_weights >= 0),
            "weights must be finite and non-negative",
        )
        _check_values(weight_sum > 0, "weights must have a positive sum")
    normalized_weights = fit_weights / weight_sum

    source_mean = (normalized_weights.unsqueeze(-1) * source).sum(dim=-2)
    target_mean = (normalized_weights.unsqueeze(-1) * target).sum(dim=-2)
    source_centered = source - source_mean.unsqueeze(-2)
    target_centered = target - target_mean.unsqueeze(-2)

    covariance = torch.einsum(
        "...n,...ni,...nj->...ij",
        normalized_weights,
        target_centered,
        source_centered,
    )
    u, singular_values, vh = torch.linalg.svd(covariance)
    uncorrected_det = torch.linalg.det(u @ vh)
    final_sign = torch.where(
        uncorrected_det < 0,
        -torch.ones_like(uncorrected_det),
        torch.ones_like(uncorrected_det),
    )
    correction = torch.cat(
        (torch.ones_like(singular_values[..., :2]), final_sign.unsqueeze(-1)),
        dim=-1,
    )
    rotation = (u * correction.unsqueeze(-2)) @ vh

    source_variance = (normalized_weights * source_centered.square().sum(dim=-1)).sum(
        dim=-1
    )
    if check_values:
        _check_values(
            source_variance > torch.finfo(source.dtype).eps,
            "source point set has zero weighted variance",
        )
    if estimate_scale:
        scale = (singular_values * correction).sum(dim=-1) / source_variance
    else:
        scale = torch.ones_like(source_variance)
    rotated_mean = torch.einsum("...ij,...j->...i", rotation, source_mean)
    translation = target_mean - scale.unsqueeze(-1) * rotated_mean
    return scale, rotation, translation


__all__ = ["umeyama"]
