"""Normal equations of a batch of independent least-squares problems."""

from __future__ import annotations

from dataclasses import KW_ONLY, dataclass
from typing import final, override

import torch


def blocked(
    g: torch.Tensor, lower: torch.Tensor, upper: torch.Tensor, tolerance: float = 1e-9
) -> torch.Tensor:
    """``(B, N)`` bool: the coordinates on a bound of the step box ``lower, upper: (B, N)`` that the gradient
    ``g: (B, N)`` pushes outward."""
    return ((lower >= -tolerance) & (g > 0)) | ((upper <= tolerance) & (g < 0))


def unit_diagonal(
    matrix: torch.Tensor, damping: torch.Tensor | float, floor: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """``matrix: (B, ..., n, n)`` scaled to unit diagonal, with ``damping + floor`` added to that diagonal.

    Returns ``scale: (B, ..., n)`` and ``scale · matrix · scale + (damping + floor) · I``; a diagonal entry that is
    not positive keeps the scale 1. ``damping`` is a number or ``(B,)``, one per problem.
    """
    diagonal = matrix.diagonal(dim1=-2, dim2=-1)
    scale = torch.where(diagonal > 0, diagonal, 1.0).rsqrt()
    scaled = matrix * scale.unsqueeze(-1) * scale.unsqueeze(-2)
    # A number stays a Python scalar: torch.as_tensor of it is a host-to-device copy, a stream sync on CUDA.
    if isinstance(damping, torch.Tensor):
        damping = damping.to(scaled).reshape(-1, *[1] * (scaled.ndim - 2))
    scaled.diagonal(dim1=-2, dim2=-1).add_(damping + floor)
    return scale, scaled


def factored_solve(factor: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    """``right: (B..., n, k)`` solved against ``factor @ factor.mT``, ``factor: (B..., n, n)`` a lower Cholesky factor.

    Two triangular solves, not ``torch.cholesky_solve``: that one reads its status back to the host.
    """
    return torch.linalg.solve_triangular(
        factor.mT, torch.linalg.solve_triangular(factor, right, upper=False), upper=True
    )


def _cut(right: torch.Tensor, failed: torch.Tensor) -> torch.Tensor:
    """``right: (B, ...)`` with no gradient path where the factorization failed (``failed: (B,)`` nonzero): back
    through a factor of NaN even the zero gradient of a rejected step turns NaN, which would reach the caller's
    tensors."""
    if (
        not right.requires_grad
    ):  # a solver's step: no graph to cut, and no operator added
        return right
    return torch.where(
        failed.reshape(-1, *[1] * (right.ndim - 1)) != 0, right.detach(), right
    )


def _usable_step(
    delta: torch.Tensor,
    solved: torch.Tensor,
    dtype: torch.dtype,
    lower: torch.Tensor | None,
    upper: torch.Tensor | None,
) -> torch.Tensor:
    """``delta: (B, N)`` as a solve returns it: 0 for a problem whose factorization failed (``solved: (B,)`` false) or
    whose step is not finite (a rejected step for LM), in ``dtype``, inside the step box ``lower, upper: (B, N)``."""
    ok = solved.unsqueeze(-1) & torch.isfinite(delta).all(dim=-1, keepdim=True)
    delta = torch.where(ok, delta, 0.0).to(dtype)
    delta = delta if lower is None else torch.maximum(delta, lower)
    return delta if upper is None else torch.minimum(delta, upper)


@final
@dataclass(frozen=True)
class Normal:
    """Gauss-Newton model ``loss(delta) ≈ loss + g·delta + ½ delta·H·delta`` per batch element."""

    H: torch.Tensor  #: ``(B, N, N)`` symmetric positive semi-definite.
    g: torch.Tensor  #: ``(B, N)`` gradient of the loss in tangent coordinates.
    _: KW_ONLY
    lower: torch.Tensor | None = (
        None  #: ``(B, N)`` most negative allowed step, or ``None``.
    )
    upper: torch.Tensor | None = (
        None  #: ``(B, N)`` most positive allowed step, or ``None``.
    )

    @override
    def __repr__(self) -> str:
        dtype = str(self.g.dtype).removeprefix("torch.")
        return f"Normal(B={self.g.shape[0]}, N={self.g.shape[1]}, {dtype}, {self.g.device})"

    def restrict(
        self, lower: torch.Tensor, upper: torch.Tensor, *, tolerance: float = 1e-9
    ) -> Normal:
        """Box-constrain the step to ``lower, upper: (B, N)`` (projected Newton, one active-set pass).

        A coordinate that sits on a bound and whose gradient pushes it outward is frozen: its
        gradient entry becomes 0 and its row and column of ``H`` become the identity. The step
        of the other coordinates is clamped to the box by ``solve``.
        """
        out = self.masked(~blocked(self.g, lower, upper, tolerance))
        return Normal(H=out.H, g=out.g, lower=lower, upper=upper)

    def masked(self, keep: torch.Tensor) -> Normal:
        """Freeze columns where ``keep: (B or 1, N)`` is 0: zero gradient, identity row and column."""
        keep = keep.expand(self.g.shape[0], -1).to(self.g.dtype)
        H = self.H * keep.unsqueeze(-1) * keep.unsqueeze(-2) + torch.diag_embed(
            1.0 - keep
        )
        return Normal(H=H, g=self.g * keep, lower=self.lower, upper=self.upper)

    def solve(
        self,
        damping: torch.Tensor | float = 0.0,
        *,
        floor: float = 1e-9,
        g: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Solve ``(H + damping · diag(H)) delta = -g``. Returns ``delta: (B, N)``.

        Columns are scaled to unit diagonal and the factorization runs in float64, because a
        float32 Cholesky fails on the rank-deficient ``H`` of redundant robots. A batch element
        whose factorization still fails gets ``delta = 0`` (a rejected step for LM).
        ``damping`` is a number or ``(B,)``, one per problem. ``g: (B, N)`` replaces the stored gradient; the result
        is differentiable w.r.t. it.
        """
        g = (self.g if g is None else g).double()
        scale, scaled = unit_diagonal(self.H.double(), damping, floor)
        factor, info = torch.linalg.cholesky_ex(scaled)
        g = _cut(g, info)
        delta = factored_solve(factor, -(g * scale).unsqueeze(-1)).squeeze(-1) * scale
        return _usable_step(delta, info == 0, self.g.dtype, self.lower, self.upper)

    def predicted_decrease(self, delta: torch.Tensor) -> torch.Tensor:
        """Loss decrease the quadratic model predicts for ``delta: (B, N)``. Returns ``(B,)``."""
        curvature = (
            (delta.unsqueeze(-2) @ self.H @ delta.unsqueeze(-1)).squeeze(-1).squeeze(-1)
        )
        return -(self.g * delta).sum(-1) - 0.5 * curvature


@final
@dataclass(frozen=True)
class BandLayout:
    """Where each tangent column sits in a block-tridiagonal arrangement of the time axis.

    Knots are grouped into super-blocks of ``group`` consecutive knots, so a term whose window
    spans at most ``group + 1`` knots only couples neighbouring super-blocks.
    """

    block_of_column: torch.Tensor  #: ``(N,)`` super-block index of each column.
    row_of_column: (
        torch.Tensor
    )  #: ``(N,)`` position of each column inside its super-block.
    blocks: int
    block_size: int
    time_columns: torch.Tensor | None = (
        None  #: ``(Nt,)`` columns with a time axis; ``None`` means all.
    )
    shared_columns: torch.Tensor | None = (
        None  #: ``(Ns,)`` columns of variables shared over time.
    )

    @property
    def position(self) -> torch.Tensor:
        """``(Nt,)`` index of each time column in the banded ordering."""
        position = self.block_of_column * self.block_size + self.row_of_column
        return position if self.time_columns is None else position[self.time_columns]


@final
@dataclass(frozen=True)
class BandedNormal:
    """Normal equations of a trajectory problem stored as a block-tridiagonal matrix.

    Same interface as ``Normal``; ``g`` and every ``delta`` use the problem's column order.
    Padding rows (when the horizon is not a multiple of the group size) carry an identity diagonal.
    """

    diagonal: torch.Tensor  #: ``(B, K, S, S)`` diagonal super-blocks.
    upper: (
        torch.Tensor
    )  #: ``(B, K - 1, S, S)`` blocks coupling super-block ``i`` to ``i + 1``.
    _: KW_ONLY
    g: torch.Tensor  #: ``(B, N)``
    layout: BandLayout
    lower: torch.Tensor | None = None
    upper_bound: torch.Tensor | None = None

    @override
    def __repr__(self) -> str:
        batch, blocks, size = self.diagonal.shape[:3]
        dtype = str(self.g.dtype).removeprefix("torch.")
        return f"BandedNormal(B={batch}, N={self.g.shape[1]}, K={blocks}, S={size}, {dtype}, {self.g.device})"

    def _to_band(self, vector: torch.Tensor, fill: float = 0.0) -> torch.Tensor:
        """``(B, N, ...)`` in problem order to ``(B, K, S, ...)`` in banded order."""
        batch, rest = vector.shape[0], vector.shape[2:]
        out = vector.new_full(
            (batch, self.layout.blocks * self.layout.block_size, *rest), fill
        )
        out[:, self.layout.position] = vector
        return out.view(batch, self.layout.blocks, self.layout.block_size, *rest)

    def _from_band(self, banded: torch.Tensor) -> torch.Tensor:
        return banded.flatten(1)[:, self.layout.position]

    def masked(self, keep: torch.Tensor) -> BandedNormal:
        """Freeze columns where ``keep: (B or 1, N)`` is 0: zero gradient, identity row and column."""
        keep = keep.expand(self.g.shape[0], -1).to(self.g.dtype)
        k = self._to_band(keep, fill=1.0)
        diagonal = self.diagonal * k.unsqueeze(-1) * k.unsqueeze(-2) + torch.diag_embed(
            1.0 - k
        )
        upper = self.upper * k[:, :-1].unsqueeze(-1) * k[:, 1:].unsqueeze(-2)
        return BandedNormal(
            diagonal,
            upper,
            g=self.g * keep,
            layout=self.layout,
            lower=self.lower,
            upper_bound=self.upper_bound,
        )

    def restrict(
        self, lower: torch.Tensor, upper: torch.Tensor, *, tolerance: float = 1e-9
    ) -> BandedNormal:
        """Box-constrain the step to ``lower, upper: (B, N)``; see ``Normal.restrict``."""
        out = self.masked(~blocked(self.g, lower, upper, tolerance))
        return BandedNormal(
            out.diagonal,
            out.upper,
            g=out.g,
            layout=self.layout,
            lower=lower,
            upper_bound=upper,
        )

    def solve(
        self,
        damping: torch.Tensor | float = 0.0,
        *,
        floor: float = 1e-9,
        g: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Solve ``(H + damping · diag(H)) delta = -g`` by block-tridiagonal Cholesky in float64.

        ``damping`` is a number or ``(B,)``, one per problem. ``g: (B, N)`` replaces the stored gradient; the result
        ``delta`` is ``(B, N)``, differentiable w.r.t. ``g``.
        """
        g = self.g if g is None else g
        scale, factorization, failed = self._factor(damping, floor)
        g = _cut(g, failed)
        rhs = -self._to_band(g.double()) * scale
        delta = self._from_band(
            self._substitute(factorization, rhs.unsqueeze(-1)).squeeze(-1) * scale
        )
        return _usable_step(delta, ~failed, self.g.dtype, self.lower, self.upper_bound)

    def _factor(self, damping: torch.Tensor | float, floor: float):
        """Block Cholesky of the scaled, damped matrix. Returns ``(scale (B, K, S), factorization, failed (B,))``."""
        scale, diagonal = unit_diagonal(self.diagonal.double(), damping, floor)
        upper = (
            self.upper.double()
            * scale[:, :-1].unsqueeze(-1)
            * scale[:, 1:].unsqueeze(-2)
        )
        batch, blocks = diagonal.shape[:2]
        factors, links = [], []
        failed = torch.zeros(batch, dtype=torch.bool, device=diagonal.device)
        schur = diagonal[:, 0]
        for index in range(blocks):
            factor, info = torch.linalg.cholesky_ex(schur)
            failed |= info != 0
            factors.append(factor)
            if index + 1 < blocks:
                links.append(
                    torch.linalg.solve_triangular(factor, upper[:, index], upper=False)
                )
                schur = diagonal[:, index + 1] - links[-1].mT @ links[-1]
        return scale, (factors, links), failed

    @staticmethod
    def _substitute(
        factorization: tuple[list[torch.Tensor], list[torch.Tensor]], rhs: torch.Tensor
    ) -> torch.Tensor:
        """Solve the factored system for ``rhs: (B, K, S, R)``. Returns ``(B, K, S, R)``."""
        factors, links = factorization
        blocks = len(factors)
        forward = []
        for index in range(blocks):
            right = (
                rhs[:, index]
                if index == 0
                else rhs[:, index] - links[index - 1].mT @ forward[-1]
            )
            forward.append(
                torch.linalg.solve_triangular(factors[index], right, upper=False)
            )
        backward: list[torch.Tensor] = []  # last block first
        for index in reversed(range(blocks)):
            right = (
                forward[index]
                if index + 1 == blocks
                else forward[index] - links[index] @ backward[-1]
            )
            backward.append(
                torch.linalg.solve_triangular(factors[index].mT, right, upper=True)
            )
        return torch.stack(backward[::-1], dim=1)

    def predicted_decrease(self, delta: torch.Tensor) -> torch.Tensor:
        """Loss decrease the quadratic model predicts for ``delta: (B, N)``. Returns ``(B,)``."""
        d = self._to_band(delta)
        product = (self.diagonal @ d.unsqueeze(-1)).squeeze(-1)
        cross = (self.upper @ d[:, 1:].unsqueeze(-1)).squeeze(-1)  # (B, K - 1, S)
        curvature = (d * product).sum((-1, -2)) + 2.0 * (d[:, :-1] * cross).sum(
            (-1, -2)
        )
        return -(self.g * delta).sum(-1) - 0.5 * curvature

    def dense(self) -> torch.Tensor:
        """The full ``(B, N, N)`` matrix in problem order (for tests and small problems)."""
        batch, blocks, size, _ = self.diagonal.shape
        full = self.diagonal.new_zeros(batch, blocks * size, blocks * size)
        for index in range(blocks):
            rows = slice(index * size, (index + 1) * size)
            full[:, rows, rows] = self.diagonal[:, index]
            if index + 1 < blocks:
                cols = slice((index + 1) * size, (index + 2) * size)
                full[:, rows, cols] = self.upper[:, index]
                full[:, cols, rows] = self.upper[:, index].mT
        position = self.layout.position
        return full[:, position[:, None], position[None, :]]


@final
@dataclass(frozen=True)
class ArrowNormal:
    """Block-tridiagonal normal equations bordered by variables shared over time (an arrowhead matrix).

    Same interface as ``Normal``. The time part is eliminated by the banded factorization
    and the shared part by a dense Schur complement, so cost stays linear in the horizon.
    """

    band: BandedNormal  #: time columns; its vectors are ``(B, Nt)`` in ``layout.time_columns`` order.
    border: (
        torch.Tensor
    )  #: ``(B, K, S, Ns)`` coupling of banded rows to shared columns.
    _: KW_ONLY
    corner: torch.Tensor  #: ``(B, Ns, Ns)``
    g: torch.Tensor  #: ``(B, N)``
    lower: torch.Tensor | None = None
    upper: torch.Tensor | None = None

    @override
    def __repr__(self) -> str:
        batch, blocks, size, shared = self.border.shape
        dtype = str(self.g.dtype).removeprefix("torch.")
        sizes = f"B={batch}, N={self.g.shape[1]}, K={blocks}, S={size}, Ns={shared}"
        return f"ArrowNormal({sizes}, {dtype}, {self.g.device})"

    def masked(self, keep: torch.Tensor) -> ArrowNormal:
        """Freeze columns where ``keep: (B or 1, N)`` is 0: zero gradient, identity row and column."""
        keep = keep.expand(self.g.shape[0], -1).to(self.g.dtype)
        layout = self.band.layout
        keep_time, keep_shared = (
            keep[:, layout.time_columns],
            keep[:, layout.shared_columns],
        )
        border = (
            self.border
            * self.band._to_band(keep_time, fill=1.0).unsqueeze(-1)
            * keep_shared[:, None, None]
        )
        corner = self.corner * keep_shared.unsqueeze(-1) * keep_shared.unsqueeze(
            -2
        ) + torch.diag_embed(1.0 - keep_shared)
        return ArrowNormal(
            self.band.masked(keep_time),
            border,
            corner=corner,
            g=self.g * keep,
            lower=self.lower,
            upper=self.upper,
        )

    def restrict(
        self, lower: torch.Tensor, upper: torch.Tensor, *, tolerance: float = 1e-9
    ) -> ArrowNormal:
        """Box-constrain the step to ``lower, upper: (B, N)``; see ``Normal.restrict``."""
        out = self.masked(~blocked(self.g, lower, upper, tolerance))
        return ArrowNormal(
            out.band, out.border, corner=out.corner, g=out.g, lower=lower, upper=upper
        )

    def solve(
        self,
        damping: torch.Tensor | float = 0.0,
        *,
        floor: float = 1e-9,
        g: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Solve ``(H + damping · diag(H)) delta = -g`` in float64. Returns ``delta: (B, N)``.

        ``damping`` is a number or ``(B,)``, one per problem. ``g: (B, N)`` replaces the stored gradient; the result
        is differentiable w.r.t. it.
        """
        g = (self.g if g is None else g).double()
        layout = self.band.layout
        scale, factorization, failed = self.band._factor(damping, floor)
        g = _cut(g, failed)
        scale_shared, corner = unit_diagonal(self.corner.double(), damping, floor)
        border = (
            self.border.double() * scale.unsqueeze(-1) * scale_shared[:, None, None]
        )
        rhs_time = -self.band._to_band(g[:, layout.time_columns]) * scale
        rhs_shared = -g[:, layout.shared_columns] * scale_shared
        solved = self.band._substitute(
            factorization, torch.cat([border, rhs_time.unsqueeze(-1)], dim=-1)
        )
        flat_border, solved = (
            border.flatten(1, 2),
            solved.flatten(1, 2),
        )  # (B, K·S, Ns), (B, K·S, Ns + 1)
        schur = corner - flat_border.mT @ solved[..., :-1]
        factor, info = torch.linalg.cholesky_ex(schur)
        column, rhs_shared = _cut(solved[..., -1:], info), _cut(rhs_shared, info)
        right = rhs_shared.unsqueeze(-1) - flat_border.mT @ column
        shared = factored_solve(factor, right)  # (B, Ns, 1)
        time = (column - solved[..., :-1] @ shared).view_as(rhs_time) * scale
        delta = g.new_zeros(g.shape)
        delta = delta.index_copy(1, layout.time_columns, self.band._from_band(time))
        delta = delta.index_copy(
            1, layout.shared_columns, shared.squeeze(-1) * scale_shared
        )
        return _usable_step(
            delta, ~(failed | (info != 0)), self.g.dtype, self.lower, self.upper
        )

    def predicted_decrease(self, delta: torch.Tensor) -> torch.Tensor:
        """Loss decrease the quadratic model predicts for ``delta: (B, N)``. Returns ``(B,)``."""
        layout = self.band.layout
        time, shared = delta[:, layout.time_columns], delta[:, layout.shared_columns]
        cross = (
            self.band._to_band(time)
            * (self.border @ shared[:, None, :, None]).squeeze(-1)
        ).sum((-1, -2))
        corner = (
            (shared.unsqueeze(-2) @ self.corner @ shared.unsqueeze(-1))
            .squeeze(-1)
            .squeeze(-1)
        )
        gradient = (self.g[:, layout.shared_columns] * shared).sum(-1)
        return self.band.predicted_decrease(time) - gradient - cross - 0.5 * corner

    def dense(self) -> torch.Tensor:
        """The full ``(B, N, N)`` matrix in problem order (for tests and small problems)."""
        layout = self.band.layout
        time, shared = layout.time_columns, layout.shared_columns
        full = self.g.new_zeros(*self.g.shape, self.g.shape[1])
        full[:, time[:, None], time[None, :]] = self.band.dense()
        border = self.border.flatten(1, 2)[:, layout.position]  # (B, Nt, Ns)
        full[:, time[:, None], shared[None, :]] = border
        full[:, shared[:, None], time[None, :]] = border.mT
        full[:, shared[:, None], shared[None, :]] = self.corner
        return full


@final
class DenseSink:
    """Accumulates Jacobian products into a dense ``H: (B, N, N)``."""

    def __init__(self, reference: torch.Tensor, batch: int, size: int) -> None:
        self.H = reference.new_zeros(batch, size, size)
        self.size = size

    def add(
        self,
        columns_a: torch.Tensor,
        columns_b: torch.Tensor,
        values: torch.Tensor,
        *,
        shared: tuple[bool, bool],
    ) -> None:
        """Add ``values: (B, G, na, nb)`` where group ``g`` touches ``columns_a[g] × columns_b[g]``.

        ``shared`` says which side's columns belong to variables without a time axis; a dense matrix has no use
        for it.
        """
        if columns_a.shape[0] == 1:
            self.H[:, columns_a[0][:, None], columns_b[0][None, :]] += values[:, 0]
            return
        index = (columns_a[:, :, None] * self.size + columns_b[:, None, :]).reshape(
            1, -1
        )
        self.H.view(values.shape[0], -1).scatter_add_(
            1, index.expand(values.shape[0], -1), values.flatten(1)
        )

    def finish(self, g: torch.Tensor) -> Normal:
        """The normal equations of the accumulated ``H`` and the gradient ``g: (B, N)``."""
        return Normal(H=self.H, g=g)


@final
class BandSink:
    """Accumulates Jacobian products into block-tridiagonal storage."""

    def __init__(self, reference: torch.Tensor, batch: int, layout: BandLayout) -> None:
        self.layout = layout
        size = layout.block_size
        # One spare slot at the end swallows the lower-triangle entries, which the symmetric call stores.
        self.diagonal = reference.new_zeros(batch, layout.blocks * size * size + 1)
        self.upper = reference.new_zeros(
            batch, max(layout.blocks - 1, 0) * size * size + 1
        )

    def add(
        self,
        columns_a: torch.Tensor,
        columns_b: torch.Tensor,
        values: torch.Tensor,
        *,
        shared: tuple[bool, bool],
    ) -> None:
        """Add ``values: (B, G, na, nb)`` where group ``g`` touches ``columns_a[g] × columns_b[g]``.

        ``shared`` is ``(False, False)``: a band layout has only time columns.
        """
        layout, size = self.layout, self.layout.block_size
        block_a = layout.block_of_column[columns_a][:, :, None]
        block_b = layout.block_of_column[columns_b][:, None, :]
        inner = (
            layout.row_of_column[columns_a][:, :, None] * size
            + layout.row_of_column[columns_b][:, None, :]
        )
        index = block_a * size * size + inner
        batch = values.shape[0]
        flat = values.flatten(1)
        same = torch.where(
            block_a == block_b, index, self.diagonal.shape[1] - 1
        ).reshape(1, -1)
        self.diagonal.scatter_add_(1, same.expand(batch, -1), flat)
        above = torch.where(
            block_b == block_a + 1, index, self.upper.shape[1] - 1
        ).reshape(1, -1)
        self.upper.scatter_add_(1, above.expand(batch, -1), flat)

    def finish(self, g: torch.Tensor) -> BandedNormal:
        """The block-tridiagonal normal equations of the accumulated blocks and the gradient ``g: (B, N)``; a column
        no block touches gets a unit diagonal, so the factorization never sees a zero pivot."""
        layout, size, batch = self.layout, self.layout.block_size, g.shape[0]
        diagonal = self.diagonal[:, :-1].reshape(batch, layout.blocks, size, size)
        used = g.new_zeros(layout.blocks * size).index_fill_(0, layout.position, 1.0)
        diagonal = diagonal + torch.diag_embed(1.0 - used.view(layout.blocks, size))
        upper = self.upper[:, :-1].reshape(batch, max(layout.blocks - 1, 0), size, size)
        return BandedNormal(diagonal=diagonal, upper=upper, g=g, layout=layout)


@final
class ArrowSink:
    """Accumulates Jacobian products into a band, a border and a dense corner.

    Every call passes columns that are all time columns or all shared columns, and says which in ``shared``.
    """

    def __init__(self, reference: torch.Tensor, batch: int, layout: BandLayout) -> None:
        self.layout = layout
        self.band = BandSink(reference, batch, layout)
        shared = layout.shared_columns
        self.count = shared.numel()
        self.shared_index = torch.full_like(layout.block_of_column, -1)
        self.shared_index[shared] = torch.arange(self.count, device=shared.device)
        self.border = reference.new_zeros(
            batch, layout.blocks * layout.block_size * self.count
        )
        self.corner = reference.new_zeros(batch, self.count * self.count)

    def add(
        self,
        columns_a: torch.Tensor,
        columns_b: torch.Tensor,
        values: torch.Tensor,
        *,
        shared: tuple[bool, bool],
    ) -> None:
        """Add ``values: (B, G, na, nb)`` where group ``g`` touches ``columns_a[g] × columns_b[g]``.

        ``shared`` says which side's columns belong to variables without a time axis: the caller knows it from the
        variables, so the sink reads no index value.
        """
        shared_a, shared_b = self.shared_index[columns_a], self.shared_index[columns_b]
        a_is_shared, b_is_shared = shared
        batch = values.shape[0]
        if not a_is_shared and not b_is_shared:
            self.band.add(columns_a, columns_b, values, shared=shared)
        elif a_is_shared and b_is_shared:
            index = (shared_a[:, :, None] * self.count + shared_b[:, None, :]).reshape(
                1, -1
            )
            self.corner.scatter_add_(1, index.expand(batch, -1), values.flatten(1))
        elif (
            not a_is_shared
        ):  # the mirrored call (shared × time) carries the same numbers
            layout = self.layout
            position = (
                layout.block_of_column[columns_a] * layout.block_size
                + layout.row_of_column[columns_a]
            )
            index = (position[:, :, None] * self.count + shared_b[:, None, :]).reshape(
                1, -1
            )
            self.border.scatter_add_(1, index.expand(batch, -1), values.flatten(1))

    def finish(self, g: torch.Tensor) -> ArrowNormal:
        """The arrow normal equations (time band, border, corner) of the accumulated blocks and ``g: (B, N)``."""
        layout, batch = self.layout, g.shape[0]
        band = self.band.finish(g[:, layout.time_columns])
        border = self.border.view(batch, layout.blocks, layout.block_size, self.count)
        return ArrowNormal(
            band=band,
            border=border,
            corner=self.corner.view(batch, self.count, self.count),
            g=g,
        )


__all__ = [
    "ArrowNormal",
    "ArrowSink",
    "BandLayout",
    "BandSink",
    "BandedNormal",
    "DenseSink",
    "Normal",
    "blocked",
    "factored_solve",
    "unit_diagonal",
]
