"""Signed distances from a sphere to simple shapes and between capsules.

The shapes are spheres, capsules, half-spaces, oriented boxes and sampled SDF grids.
Each function takes a sphere `center (..., 3)`, `radius (...)` and one shape
(`capsule_capsule` takes two capsules), and returns `(...)`. Positive is the gap
between surfaces, and negative is penetration depth. Leading batch axes broadcast, and
all inputs are in one common frame (usually `WORLD`). The norm has a zero, not NaN,
gradient at a zero vector, so gradients stay finite even when a centre lies exactly on
a segment or on another centre.
"""

from __future__ import annotations

import itertools

import torch

from ..exceptions import ShapeError
from ..lie.checks import check_tensor, check_tensors


def _norm(vector: torch.Tensor) -> torch.Tensor:
    # The smallest normal number keeps the gradient at a zero vector zero and adds at
    # most 1e-19 (float32), 1e-154 (float64) to the norm. A floor of 1e-24 added 1e-12
    # to every distance between touching shapes. Kept as one statement, so the squared
    # norm is freed once its root is taken.
    return vector.square().sum(-1).clamp_min(torch.finfo(vector.dtype).tiny).sqrt()


def sphere_sphere(
    center_a: torch.Tensor,
    radius_a: torch.Tensor,
    *,
    center_b: torch.Tensor,
    radius_b: torch.Tensor,
) -> torch.Tensor:
    """Compute the signed distance between two spheres.

    Args:
        center_a: (..., 3) center of the first sphere.
        radius_a: (...) radius of the first sphere.
        center_b: (..., 3) center of the second sphere.
        radius_b: (...) radius of the second sphere.

    Returns:
        (...) signed distance.
    """
    check_tensors(
        center_a=(center_a, (3,)),
        radius_a=(radius_a, ()),
        center_b=(center_b, (3,)),
        radius_b=(radius_b, ()),
    )
    return sphere_sphere_raw(center_a, radius_a, center_b=center_b, radius_b=radius_b)


def sphere_sphere_raw(
    center_a: torch.Tensor,
    radius_a: torch.Tensor,
    *,
    center_b: torch.Tensor,
    radius_b: torch.Tensor,
) -> torch.Tensor:
    """Compute `sphere_sphere` without input checks, for checked inputs.

    Args:
        center_a: (..., 3) center of the first sphere.
        radius_a: (...) radius of the first sphere.
        center_b: (..., 3) center of the second sphere.
        radius_b: (...) radius of the second sphere.

    Returns:
        (...) signed distance.
    """
    return _norm(center_a - center_b) - radius_a - radius_b


def sphere_capsule(
    center: torch.Tensor,
    radius: torch.Tensor,
    *,
    start: torch.Tensor,
    end: torch.Tensor,
    capsule_radius: torch.Tensor,
) -> torch.Tensor:
    """Compute the signed distance from a sphere to a capsule.

    The capsule surrounds the segment from `start` to `end`. A zero-length segment is
    a sphere at `start`.

    Args:
        center: (..., 3) sphere center.
        radius: (...) sphere radius.
        start: (..., 3) start of the capsule's segment.
        end: (..., 3) end of the capsule's segment.
        capsule_radius: (...) capsule radius.

    Returns:
        (...) signed distance.
    """
    check_tensors(
        center=(center, (3,)),
        radius=(radius, ()),
        start=(start, (3,)),
        end=(end, (3,)),
        capsule_radius=(capsule_radius, ()),
    )

    # The point of the segment closest to the center, at a parameter in [0, 1].
    axis = end - start
    t = ((center - start) * axis).sum(-1) / axis.square().sum(-1).clamp_min(1e-24)
    closest = start + t.clamp(0.0, 1.0)[..., None] * axis
    return _norm(center - closest) - radius - capsule_radius


def _closest_parameters(
    axis_a: torch.Tensor, axis_b: torch.Tensor, offset: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Find the parameters of the closest points of two segments.

    The closest points are `start_a + s axis_a` and `start_b + t axis_b`, with `s` and
    `t` in [0, 1]. The method is Ericson's (Real-Time Collision Detection 5.1.9)
    without branches: `s` from the infinite lines, `t` closest to that point, then `s`
    closest to the clamped `t`. A zero denominator (a point, or parallel segments)
    gives 0, which the next step makes exact, with a zero derivative.

    Args:
        axis_a: (..., 3) first segment, from its start to its end.
        axis_b: (..., 3) second segment, from its start to its end.
        offset: (..., 3) `start_a - start_b`.

    Returns:
        (...) parameters `s` and `t`.
    """
    # linalg.cross does not broadcast ranks.
    axis_a, axis_b, offset = torch.broadcast_tensors(axis_a, axis_b, offset)
    length_a = axis_a.square().sum(-1)
    length_b = axis_b.square().sum(-1)
    cross = (axis_a * axis_b).sum(-1)
    along_a = (axis_a * offset).sum(-1)
    along_b = (axis_b * offset).sum(-1)

    # |a x b|² and (a x b).(b x offset), not their equals |a|²|b|² - (a.b)² and
    # (a.b)(b.offset) - (a.offset)|b|², which cancel to rounding noise for
    # near-parallel axes (float32 put crossing segments 1e-4 apart). The first `s` is
    # one statement, so its two products are freed once summed.
    normal = torch.linalg.cross(axis_a, axis_b)
    s = _divide(
        (normal * torch.linalg.cross(axis_b, offset)).sum(-1), normal.square().sum(-1)
    ).clamp(0.0, 1.0)
    t = _divide(cross * s + along_b, length_b).clamp(0.0, 1.0)
    s = _divide(cross * t - along_a, length_a).clamp(0.0, 1.0)
    return s, t


def _divide(numerator: torch.Tensor, denominator: torch.Tensor) -> torch.Tensor:
    """Divide, with 0 where the denominator is at most `finfo(dtype).tiny`.

    That is the smallest normal number, and the result has a zero derivative there.
    Dividing by that number instead overflows the derivative of a parameter that sits
    on a bound.
    """
    usable = denominator > torch.finfo(denominator.dtype).tiny
    return torch.where(usable, numerator / torch.where(usable, denominator, 1.0), 0.0)


def capsule_capsule(
    start_a: torch.Tensor,
    end_a: torch.Tensor,
    *,
    radius_a: torch.Tensor,
    start_b: torch.Tensor,
    end_b: torch.Tensor,
    radius_b: torch.Tensor,
) -> torch.Tensor:
    """Compute the signed distance between two capsules.

    Each capsule surrounds the segment from its start to its end. A zero-length
    segment is a sphere, and parallel segments use one of their closest pairs. The
    first and second derivatives are those of the distance.

    Args:
        start_a: (..., 3) start of the first segment.
        end_a: (..., 3) end of the first segment.
        radius_a: (...) radius of the first capsule.
        start_b: (..., 3) start of the second segment.
        end_b: (..., 3) end of the second segment.
        radius_b: (...) radius of the second capsule.

    Returns:
        (...) signed distance.
    """
    check_tensors(
        start_a=(start_a, (3,)),
        end_a=(end_a, (3,)),
        radius_a=(radius_a, ()),
        start_b=(start_b, (3,)),
        end_b=(end_b, (3,)),
        radius_b=(radius_b, ()),
    )

    return capsule_capsule_raw(
        start_a,
        end_a,
        radius_a=radius_a,
        start_b=start_b,
        end_b=end_b,
        radius_b=radius_b,
    )


def capsule_capsule_raw(
    start_a: torch.Tensor,
    end_a: torch.Tensor,
    *,
    radius_a: torch.Tensor,
    start_b: torch.Tensor,
    end_b: torch.Tensor,
    radius_b: torch.Tensor,
) -> torch.Tensor:
    """Compute `capsule_capsule` without input checks, for checked inputs.

    Args:
        start_a: (..., 3) start of the first segment.
        end_a: (..., 3) end of the first segment.
        radius_a: (...) radius of the first capsule.
        start_b: (..., 3) start of the second segment.
        end_b: (..., 3) end of the second segment.
        radius_b: (...) radius of the second capsule.

    Returns:
        (...) signed distance.
    """
    axis_a = end_a - start_a
    axis_b = end_b - start_b
    offset = start_a - start_b
    s, t = _closest_parameters(axis_a, axis_b, offset)
    fixed_s = s.detach()
    fixed_t = t.detach()

    # The distance is stationary in s and t at the closest points (or they sit on a
    # bound), so fixed parameters give its exact gradient and keep the near-parallel
    # division out of it. Their motion adds -|J Δ|² / (2 distance), with
    # J Δ = Δs axis_a - Δt axis_b. That term is zero in value and in gradient, and it
    # carries what the motion adds to the second derivative.
    distance = _norm(offset + fixed_s[..., None] * axis_a - fixed_t[..., None] * axis_b)
    shift = (s - fixed_s)[..., None] * axis_a - (t - fixed_t)[..., None] * axis_b
    return distance - 0.5 * shift.square().sum(-1) / distance - radius_a - radius_b


def sphere_halfspace(
    center: torch.Tensor,
    radius: torch.Tensor,
    *,
    normal: torch.Tensor,
    offset: torch.Tensor | float,
) -> torch.Tensor:
    """Compute the signed distance from a sphere to a half-space.

    The half-space is the solid `{x : normal . x <= offset}`.

    Args:
        center: (..., 3) sphere center.
        radius: (...) sphere radius.
        normal: (..., 3) unit normal of the boundary plane.
        offset: (...) offset of the plane along `normal`, or a number.

    Returns:
        (...) signed distance.
    """
    tensors: dict[str, tuple[object, tuple[int, ...]]] = {
        "center": (center, (3,)),
        "radius": (radius, ()),
        "normal": (normal, (3,)),
    }
    if isinstance(offset, torch.Tensor):
        tensors["offset"] = (offset, ())
    check_tensors(**tensors)
    return (center * normal).sum(-1) - offset - radius


def sphere_box(
    center: torch.Tensor,
    radius: torch.Tensor,
    *,
    box_center: torch.Tensor,
    box_rotation: torch.Tensor,
    half_extents: torch.Tensor,
) -> torch.Tensor:
    """Compute the signed distance from a sphere to an oriented box.

    The distance is the exact Euclidean distance outside the box. Inside, it is minus
    the distance to the nearest face.

    Args:
        center: (..., 3) sphere center.
        radius: (...) sphere radius.
        box_center: (..., 3) box center.
        box_rotation: (..., 3, 3) rotation of the box. Its columns are the box axes in
            the common frame, so the center in the box frame is
            Rᵀ (center - box_center).
        half_extents: (..., 3) half of the box size along each box axis.

    Returns:
        (...) signed distance.
    """
    check_tensors(
        center=(center, (3,)),
        radius=(radius, ()),
        box_center=(box_center, (3,)),
        box_rotation=(box_rotation, (3, 3)),
        half_extents=(half_extents, (3,)),
    )

    # The center in the box frame, and its excess over the half extents on each axis.
    local = ((center - box_center)[..., None, :] @ box_rotation)[..., 0, :]
    excess = local.abs() - half_extents
    return _norm(excess.clamp_min(0.0)) + excess.amax(-1).clamp_max(0.0) - radius


def sphere_sdf(
    center: torch.Tensor,
    radius: torch.Tensor,
    *,
    grid: torch.Tensor,
    origin: torch.Tensor,
    voxel_size: float,
) -> torch.Tensor:
    """Compute the signed distance from a sphere to a sampled SDF grid.

    The field is interpolated trilinearly. Points outside the grid are clamped to its
    boundary.

    Args:
        center: (..., 3) sphere center.
        radius: (...) sphere radius.
        grid: (X, Y, Z) field values, each size at least 2, at the points
            `origin + voxel_size * (i, j, k)`.
        origin: (3,) position of the grid sample (0, 0, 0).
        voxel_size: Spacing of the grid samples.

    Returns:
        (...) signed distance.

    Raises:
        ShapeError: A grid that is not (X, Y, Z) with each size at least 2, or an
            origin that is not one-dimensional.
    """
    check_tensors(center=(center, (3,)), radius=(radius, ()), origin=(origin, (3,)))
    check_tensor(
        "grid", grid, shape=(), dtype=center.dtype, device=center.device, owner="center"
    )
    if grid.ndim != 3 or min(grid.shape) < 2 or origin.ndim != 1:
        raise ShapeError(
            "grid must have shape (X, Y, Z) with each size at least 2 and origin (3,), "
            f"got {tuple(grid.shape)} and {tuple(origin.shape)}"
        )

    # The grid index of each center, clamped to the grid, and the lower corner of its
    # cell. The corner stays below the last sample, so the upper corner exists.
    # `lower` is one statement, so the floored index is freed once clamped.
    size = torch.tensor(grid.shape, dtype=center.dtype, device=center.device)
    index = torch.minimum(((center - origin) / voxel_size).clamp_min(0.0), size - 1)
    lower = torch.minimum(index.detach().floor(), size - 2)
    weight = index - lower
    lower = lower.long()

    # Trilinear interpolation: the sum over the 8 corners of the cell of the sample
    # times the product of the 1D weights.
    value = torch.zeros_like(radius * center[..., 0])
    for corner in itertools.product((0, 1), repeat=3):
        sample = grid[
            lower[..., 0] + corner[0],
            lower[..., 1] + corner[1],
            lower[..., 2] + corner[2],
        ]

        factor = torch.ones_like(sample)
        for axis, bit in enumerate(corner):
            factor = factor * (weight[..., axis] if bit else 1.0 - weight[..., axis])
        value = value + factor * sample
    return value - radius
