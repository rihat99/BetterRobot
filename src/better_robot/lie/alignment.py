"""Differentiable weighted point-set alignment.

`umeyama` fits `target ~= scale * (rotation @ source) + translation` and returns
`(scale (...), rotation (..., 3, 3), translation (..., 3))` as plain tensors, not a
pose.
"""

from __future__ import annotations

import torch

from ..exceptions import ArgumentError, ShapeError
from .checks import check_broadcast, check_tensor


def _check_values(condition: torch.Tensor, message: str) -> None:
    """Raise `ArgumentError` with `message` unless all of `condition` holds.

    It reads values (a host sync), so only `umeyama(..., check_values=True)` calls it.
    """
    if not bool(condition.all()):  # bench-ok: opt-in check_values
        raise ArgumentError(message)


def _validate_point_sets(source: torch.Tensor, target: torch.Tensor) -> None:
    """Raise unless the point sets are `(..., N, 3)` with one N of at least 3.

    Their dtypes, devices and batch axes must match as well.
    """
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
            "source and target must have shape (..., N, 3), "
            f"got {tuple(source.shape)} and {tuple(target.shape)}"
        )

    if source.shape[-2] != target.shape[-2]:
        raise ShapeError(
            "source and target need the same N, "
            f"got {source.shape[-2]} and {target.shape[-2]}"
        )

    if source.shape[-2] < 3:
        raise ShapeError(f"at least 3 points are required, got {source.shape[-2]}")
    check_broadcast(source=source.shape[:-2], target=target.shape[:-2])


def _fit_weights(source: torch.Tensor, weights: torch.Tensor | None) -> torch.Tensor:
    """Return the `(..., N)` weights of the points of `source`.

    They are ones by default.
    """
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
            f"weights must broadcast to {tuple(weight_shape)}, "
            f"got {tuple(weights.shape)}"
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

    It finds `target ~= scale * (rotation @ source) + translation`. Leading batch
    dimensions of `source` and `target` broadcast. Weights must be non-negative with a
    positive sum. The SVD reflection correction guarantees `det(rotation) = +1`.

    Args:
        source: (..., N, 3) points to move.
        target: (..., N, 3) points to reach.
        weights: (N,) or (..., N) point weights, broadcast over the same batch.
        estimate_scale: False for a rigid (6-DoF) fit.
        check_values: Also read the values, one host sync per check. It is off by
            default, like every value check (C-ERR-1): input that would raise
            `ArgumentError` then gives non-finite results, or torch's own error from
            the SVD.

    Returns:
        `(scale, rotation, translation)` with shapes `(...)`, `(..., 3, 3)` and
        `(..., 3)`.

    Raises:
        ArgumentError: With `check_values=True`, non-finite points, weights that are
            not finite and non-negative or do not sum to a positive number, and a
            source with zero weighted variance.
    """
    _validate_point_sets(source, target)
    source, target = torch.broadcast_tensors(source, target)
    fit_weights = _fit_weights(source, weights)
    weight_sum = fit_weights.sum(dim=-1, keepdim=True)

    # The opt-in value checks, one host sync each.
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

    # The rotation comes from the SVD of the weighted covariance.
    covariance = torch.einsum(
        "...n,...ni,...nj->...ij",
        normalized_weights,
        target_centered,
        source_centered,
    )
    u, singular_values, vh = torch.linalg.svd(covariance)

    # Flip the last singular direction when the uncorrected product is a reflection.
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

    # Kept as one statement, so the (..., N) squared norms are freed once summed.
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
