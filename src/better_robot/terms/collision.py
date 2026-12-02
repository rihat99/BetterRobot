"""Clearance terms of robot spheres to obstacles and to each other.

Residuals are `margin - distance`, hinged at zero by default, so a clear configuration
costs nothing. The hinge is C1: `gap² / (2 margin)` while the gap `margin - distance`
is below `margin`, then `gap - margin / 2`, so the Gauss-Newton model does not jump
when a contact starts. With `hinge=False` the plain `margin - distance` is the row of
`problem.inequality(..., upper=0.0)`, or a residual named in
`optim.solve_constrained(inequalities=)`.

Jacobians are analytic: the gradient of each distance with respect to its sphere
centre times `kinematics.point_jacobian`. For `sphere_clearance` that gradient is the
reverse-mode derivative of `distance_fn` alone (`torch.func.vjp`). So every obstacle
shape gets it without code of its own: the SDF, and a caller's function that meets
the two requirements `sphere_clearance` states. On a time axis, register the terms
with `window=1`.
"""

from __future__ import annotations

from collections.abc import Callable

import torch

from ..collision import RobotSpheres, self_distances
from ..exceptions import ArgumentError, ShapeError
from ..kinematics import KinematicState
from ..kinematics.jacobians import point_jacobian_of_ids
from ..optim import TermFn
from .robot import hinge_band, smooth_hinge, smooth_hinge_slope


def sphere_clearance(
    spheres: RobotSpheres,
    distance_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    *,
    margin: float,
    hinge: bool = True,
    closest: int | None = None,
    state: str = "state",
    q: str = "q",
) -> TermFn:
    """Build the clearance term of every sphere to static obstacles.

    `distance_fn(centers, radii)` takes centers (B..., S, 3) and radii (S,), and
    returns signed distances (B..., S), or (B..., S, K) for K obstacles. With
    `hinge=True` each residual is zero while `distance >= margin`, `margin / 2` at
    contact (`distance = 0`) and `margin / 2 - distance` beyond it. With
    `hinge=False` it is `margin - distance`. With `closest` below `S * K`, only the
    `closest` smallest distances of each configuration are kept, nearest first, as in
    `self_clearance`.

    The Jacobian, with respect to the variable `q` that the cached `state` reads,
    pulls back through `distance_fn` alone. So the function must meet two
    requirements (C-EXT-8): entry `s` depends on centre `s` only, and `torch.func`
    can transform it (a `torch.autograd.Function` defines `setup_context`). For any
    other function, register `optim.TermFn(fn=term.fn, reads=term.reads)`: the same
    residual, differentiated by autodiff.

    Args:
        spheres: The robot's spheres.
        distance_fn: Signed distance of each sphere to the obstacles.
        margin: The clearance to keep.
        hinge: Whether to hinge the residual at zero.
        closest: Number of smallest distances kept per configuration, all when None.
        state: Name of the cached kinematic state.
        q: Name of the configuration variable.

    Returns:
        The term, with residual (B..., S * K), or (B..., closest) when `closest` is
        below `S * K`. With `window=1` on a time axis the residual is (B, T, S * K).

    Raises:
        ArgumentError: `closest` below 1.
    """
    if closest is not None and closest < 1:
        raise ArgumentError(f"closest must be at least 1, got {closest}")
    band_width = torch.tensor(
        max(margin, 0.0), dtype=spheres.radii.dtype, device=spheres.radii.device
    )
    band = hinge_band(band_width)

    def kept(distance: torch.Tensor) -> torch.Tensor | None:
        """Index the smallest entries of `distance`, nearest first.

        `distance` is (B..., S * K), and the result (B..., closest), or None when
        every entry is kept.
        """
        if closest is None or closest >= distance.shape[-1]:
            return None
        return distance.topk(closest, dim=-1, largest=False)[1]

    def residual(kinematics: KinematicState) -> torch.Tensor:
        centers = spheres.centers(kinematics)
        distance = distance_fn(centers, spheres.radii).flatten(centers.dim() - 2)
        index = kept(distance)
        gap = margin - (
            distance if index is None else torch.take_along_dim(distance, index, dim=-1)
        )
        return smooth_hinge(gap, band) if hinge else gap

    def jacobian(kinematics: KinematicState) -> dict[str, torch.Tensor]:
        # The distances, (B..., S, K), and their pullback to the centres.
        centers = spheres.centers(kinematics)
        distance, pull, *_ = torch.func.vjp(
            lambda at: distance_fn(at, spheres.radii).reshape(*at.shape[:-1], -1),
            centers,
        )

        # The gradient of each distance with respect to its centre, (B..., S, K, 3).
        # With several obstacles, one pullback per obstacle k runs batched, and seed k
        # picks column k.
        count = distance.shape[-1]
        if count == 1:
            gradient = pull(torch.ones_like(distance))[0].unsqueeze(-2)
        else:
            seeds = torch.eye(count, dtype=distance.dtype, device=distance.device)
            seeds = seeds.reshape(count, *(1,) * (distance.dim() - 1), count).expand(
                count, *distance.shape
            )
            gradient = torch.func.vmap(pull)(seeds)[0].movedim(0, -2)

        points = point_jacobian_of_ids(
            kinematics.model, kinematics, spheres.frame_ids, spheres.offsets
        )
        rows = gradient @ points  # (B..., S, K, nv)
        if hinge:
            rows = smooth_hinge_slope(margin - distance, band)[..., None] * rows
        rows = rows.flatten(-3, -2)  # (B..., S * K, nv)
        index = None if closest is None else kept(distance.flatten(-2))
        if index is not None:
            rows = torch.take_along_dim(rows, index.unsqueeze(-1), dim=-2)
        return {q: -rows}

    return TermFn(fn=residual, reads=(state,), jacobian=jacobian)


def self_clearance(
    spheres: RobotSpheres,
    *,
    pairs: torch.Tensor,
    margin: float | torch.Tensor,
    hinge: bool = True,
    closest: int | None = None,
    state: str = "state",
    q: str = "q",
) -> TermFn:
    """Build the clearance term between pairs of spheres.

    A pair that sits closer than the common margin in the robot's rest pose takes a
    smaller margin of its own, so that every pair is held and the rest pose holds
    every row. The residual is `margin - distance`, hinged as in `sphere_clearance`.
    When `closest` is below P, only the `closest` pairs of each configuration are
    kept, the one with the least room first. Keeping a fixed number of rows bounds
    the cost on robots with thousands of pairs. A pair outside them costs nothing, so
    choose `closest` above the number of pairs that can be inside the margin at once.
    The Jacobian is with respect to the variable `q` that the cached `state` reads.

    Args:
        spheres: The robot's spheres.
        pairs: (P, 2) sphere index pairs, as `collision.self_collision_pairs`
            returns them.
        margin: (P,) margin of each pair, or one number for every pair.
        hinge: Whether to hinge the residual at zero.
        closest: Number of pairs kept per configuration, all when None.
        state: Name of the cached kinematic state.
        q: Name of the configuration variable.

    Returns:
        The term, with residual (B..., P), or (B..., closest) when `closest` is
        below P.

    Raises:
        ArgumentError: `closest` below 1.
        ShapeError: A `margin` that is neither a number nor (P,).
    """
    if closest is not None and closest < 1:
        raise ArgumentError(f"closest must be at least 1, got {closest}")
    width = torch.as_tensor(
        margin, dtype=spheres.radii.dtype, device=spheres.radii.device
    )
    if width.shape not in ((), (pairs.shape[0],)):
        raise ShapeError(
            f"margin must be a number or have shape ({pairs.shape[0]},), "
            f"got {tuple(width.shape)}"
        )

    band = hinge_band(width.clamp_min(0.0))
    shared = width.dim() == 0  # one margin for every pair
    keep = pairs.shape[0] if closest is None else min(closest, pairs.shape[0])

    def nearest(kinematics: KinematicState) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Return the distances of the pairs with the least room.

        The distances are (B..., keep). The second result holds their indices into
        `pairs` when only some pairs are kept, and None otherwise.
        """
        distance = self_distances(spheres, kinematics, pairs=pairs)
        if keep == pairs.shape[0]:
            return distance, None

        # With a shared margin, the least room is the smallest distance, and no gap is
        # computed twice.
        if shared:
            distance, index = distance.topk(keep, dim=-1, largest=False)
            return distance, index
        index = (width - distance).topk(keep, dim=-1).indices
        return distance.gather(-1, index), index

    def gap(distance: torch.Tensor, index: torch.Tensor | None) -> torch.Tensor:
        """Return `margin - distance` of the kept pairs."""
        return (width if index is None or shared else width[index]) - distance

    def banded(index: torch.Tensor | None) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the hinge constants of the kept pairs."""
        return band if index is None or shared else (band[0][index], band[1][index])

    def residual(kinematics: KinematicState) -> torch.Tensor:
        distance, index = nearest(kinematics)
        return (
            smooth_hinge(gap(distance, index), banded(index))
            if hinge
            else gap(distance, index)
        )

    def jacobian(kinematics: KinematicState) -> dict[str, torch.Tensor]:
        distance, index = nearest(kinematics)

        # The sphere indices of each kept pair, (B..., keep).
        first = pairs[:, 0]
        second = pairs[:, 1]
        if index is not None:
            first = first[index]
            second = second[index]
        first = first.expand(distance.shape)
        second = second.expand(distance.shape)

        centers = spheres.centers(kinematics)  # (B..., S, 3)
        points = point_jacobian_of_ids(
            kinematics.model, kinematics, spheres.frame_ids, spheres.offsets
        )
        batch = centers.shape[:-2]

        def gather(table: torch.Tensor, rows: torch.Tensor) -> torch.Tensor:
            """Take the rows `rows` (B..., keep) of `table` (B..., S, *event)."""
            index = rows.reshape(*rows.shape, *(1,) * (table.dim() - len(batch) - 1))
            return torch.take_along_dim(table, index, dim=len(batch))

        delta = gather(centers, first) - gather(centers, second)  # (B..., keep, 3)

        # The gradient of collision's clamped norm: zero, not NaN, for coincident
        # centres.
        length = delta.square().sum(-1, keepdim=True)
        tiny = torch.finfo(delta.dtype).tiny
        normal = torch.where(length > tiny, delta / length.clamp_min(tiny).sqrt(), 0.0)
        rows = (
            normal.unsqueeze(-2) @ (gather(points, first) - gather(points, second))
        ).squeeze(-2)
        # Kept as one statement, so the hinge slope is freed once multiplied.
        if hinge:
            rows = (
                smooth_hinge_slope(gap(distance, index), banded(index))[..., None]
                * rows
            )
        return {q: -rows}

    return TermFn(fn=residual, reads=(state,), jacobian=jacobian)
