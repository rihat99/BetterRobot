"""Normal equations of a batch of independent least-squares problems."""

from __future__ import annotations

from dataclasses import KW_ONLY, dataclass
from typing import final, override

import torch


def blocked(
    g: torch.Tensor, lower: torch.Tensor, upper: torch.Tensor, tolerance: float = 1e-9
) -> torch.Tensor:
    """Mark the coordinates on a step bound that the gradient pushes outward.

    Args:
        g: (B, N) gradient.
        lower: (B, N) most negative allowed step.
        upper: (B, N) most positive allowed step.
        tolerance: Distance from 0 within which a step bound counts as reached.

    Returns:
        (B, N) bool, true for a coordinate on a bound that `g` pushes outward.
    """
    return ((lower >= -tolerance) & (g > 0)) | ((upper <= tolerance) & (g < 0))


def unit_diagonal(
    matrix: torch.Tensor, damping: torch.Tensor | float, floor: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """Scale a matrix to unit diagonal, then damp that diagonal.

    `damping + floor` is added to the unit diagonal. A diagonal entry that is not
    positive keeps the scale 1.

    Args:
        matrix: (B, ..., n, n) matrix.
        damping: A number, or (B,) with one entry per problem.
        floor: Added to the unit diagonal with `damping`.

    Returns:
        The (B, ..., n) `scale` and `scale · matrix · scale + (damping + floor) · I`.
    """
    diagonal = matrix.diagonal(dim1=-2, dim2=-1)
    scale = torch.where(diagonal > 0, diagonal, 1.0).rsqrt()
    scaled = matrix * scale.unsqueeze(-1) * scale.unsqueeze(-2)

    # A number stays a Python scalar: torch.as_tensor of it is a host-to-device copy,
    # a stream sync on CUDA.
    if isinstance(damping, torch.Tensor):
        damping = damping.to(scaled).reshape(-1, *[1] * (scaled.ndim - 2))
    scaled.diagonal(dim1=-2, dim2=-1).add_(damping + floor)
    return scale, scaled


def factored_solve(factor: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    """Solve against `factor @ factor.mT` by two triangular solves.

    Two triangular solves, not `torch.cholesky_solve`: that one reads its status back
    to the host.

    Args:
        factor: (B..., n, n) lower Cholesky factor.
        right: (B..., n, k) right-hand side.

    Returns:
        (B..., n, k) solution.
    """
    return torch.linalg.solve_triangular(
        factor.mT, torch.linalg.solve_triangular(factor, right, upper=False), upper=True
    )


def _cut(right: torch.Tensor, failed: torch.Tensor) -> torch.Tensor:
    """Cut the gradient path of `right` where the factorization failed.

    Back through a factor of NaN even the zero gradient of a rejected step turns NaN,
    which would reach the caller's tensors.

    Args:
        right: (B, ...) tensor.
        failed: (B,) nonzero where the factorization failed.
    """
    # A solver's step: no graph to cut, and no operator added.
    if not right.requires_grad:
        return right

    cut = failed.reshape(-1, *[1] * (right.ndim - 1)) != 0
    return torch.where(cut, right.detach(), right)


def _usable_step(
    delta: torch.Tensor,
    solved: torch.Tensor,
    dtype: torch.dtype,
    lower: torch.Tensor | None,
    upper: torch.Tensor | None,
) -> torch.Tensor:
    """Return the step of a solve, safe to use.

    The step is 0 for a problem whose factorization failed or whose step is not
    finite (a rejected step for LM). It is cast to `dtype` and kept inside the step
    box.

    Args:
        delta: (B, N) step as the solve returns it.
        solved: (B,) bool, false where the factorization failed.
        dtype: The dtype of the result.
        lower: (B, N) most negative allowed step, or None.
        upper: (B, N) most positive allowed step, or None.
    """
    ok = solved.unsqueeze(-1) & torch.isfinite(delta).all(dim=-1, keepdim=True)
    delta = torch.where(ok, delta, 0.0).to(dtype)
    delta = delta if lower is None else torch.maximum(delta, lower)
    return delta if upper is None else torch.minimum(delta, upper)


@final
@dataclass(frozen=True)
class Normal:
    """Gauss-Newton model of the loss of each batch element.

    The model is `loss(delta) ≈ loss + g·delta + ½ delta·H·delta`.

    Attributes:
        H: (B, N, N) symmetric positive semi-definite.
        g: (B, N) gradient of the loss in tangent coordinates.
        lower: (B, N) most negative allowed step, or None.
        upper: (B, N) most positive allowed step, or None.
    """

    H: torch.Tensor
    g: torch.Tensor
    _: KW_ONLY
    lower: torch.Tensor | None = None
    upper: torch.Tensor | None = None

    @override
    def __repr__(self) -> str:
        dtype = str(self.g.dtype).removeprefix("torch.")
        return (
            f"Normal(B={self.g.shape[0]}, N={self.g.shape[1]}, {dtype}, "
            f"{self.g.device})"
        )

    def restrict(
        self, lower: torch.Tensor, upper: torch.Tensor, *, tolerance: float = 1e-9
    ) -> Normal:
        """Box-constrain the step (projected Newton, one active-set pass).

        A coordinate that sits on a bound and whose gradient pushes it outward is
        frozen: its gradient entry becomes 0 and its row and column of `H` become the
        identity. The step of the other coordinates is clamped to the box by `solve`.

        Args:
            lower: (B, N) most negative allowed step.
            upper: (B, N) most positive allowed step.
            tolerance: Distance from 0 within which a step bound counts as reached.
        """
        out = self.masked(~blocked(self.g, lower, upper, tolerance))
        return Normal(H=out.H, g=out.g, lower=lower, upper=upper)

    def masked(self, keep: torch.Tensor) -> Normal:
        """Freeze the columns where `keep` is 0.

        A frozen column gets a zero gradient and an identity row and column.

        Args:
            keep: (B or 1, N) mask, 0 for a column to freeze.
        """
        keep = keep.expand(self.g.shape[0], -1).to(self.g.dtype)
        # Kept as one statement, so the (B, N, N) products are freed once summed.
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
        """Solve `(H + damping · diag(H)) delta = -g`.

        Columns are scaled to unit diagonal and the factorization runs in float64,
        because a float32 Cholesky fails on the rank-deficient `H` of redundant
        robots. A batch element whose factorization still fails gets `delta = 0` (a
        rejected step for LM).

        Args:
            damping: A number, or (B,) with one entry per problem.
            floor: Added to the unit diagonal with `damping`.
            g: (B, N) gradient that replaces the stored one. The result is
                differentiable w.r.t. it.

        Returns:
            (B, N) step `delta`.
        """
        g = (self.g if g is None else g).double()
        scale, scaled = unit_diagonal(self.H.double(), damping, floor)
        factor, info = torch.linalg.cholesky_ex(scaled)
        g = _cut(g, info)
        # Kept as one statement, so the (B, N, 1) right-hand side is freed once
        # solved.
        delta = factored_solve(factor, -(g * scale).unsqueeze(-1)).squeeze(-1) * scale
        return _usable_step(delta, info == 0, self.g.dtype, self.lower, self.upper)

    def predicted_decrease(self, delta: torch.Tensor) -> torch.Tensor:
        """Return the loss decrease the quadratic model predicts for a step.

        Args:
            delta: (B, N) step.

        Returns:
            (B,) predicted decrease.
        """
        curvature = (
            (delta.unsqueeze(-2) @ self.H @ delta.unsqueeze(-1)).squeeze(-1).squeeze(-1)
        )
        return -(self.g * delta).sum(-1) - 0.5 * curvature


@final
@dataclass(frozen=True)
class BandLayout:
    """Where each tangent column sits in the block-tridiagonal time order.

    Knots are grouped into super-blocks of `group` consecutive knots, so a term whose
    window spans at most `group + 1` knots only couples neighbouring super-blocks.

    Attributes:
        block_of_column: (N,) super-block index of each column.
        row_of_column: (N,) position of each column inside its super-block.
        blocks: Number K of super-blocks.
        block_size: Number S of columns in a super-block.
        time_columns: (Nt,) columns with a time axis. None means all.
        shared_columns: (Ns,) columns of variables shared over time, or None.
    """

    block_of_column: torch.Tensor
    row_of_column: torch.Tensor
    blocks: int
    block_size: int
    time_columns: torch.Tensor | None = None
    shared_columns: torch.Tensor | None = None

    @property
    def position(self) -> torch.Tensor:
        """Index (Nt,) of each time column in the banded order."""
        position = self.block_of_column * self.block_size + self.row_of_column
        return position if self.time_columns is None else position[self.time_columns]


@final
@dataclass(frozen=True)
class BandedNormal:
    """Normal equations of a trajectory problem as a block-tridiagonal matrix.

    Same interface as `Normal`. `g` and every `delta` use the problem's column order.
    Padding rows (when the horizon is not a multiple of the group size) carry an
    identity diagonal.

    Attributes:
        diagonal: (B, K, S, S) diagonal super-blocks.
        upper: (B, K - 1, S, S) blocks coupling super-block i to i + 1.
        g: (B, N) gradient.
        layout: The place of each column in the band.
        lower: (B, N) most negative allowed step, or None.
        upper_bound: (B, N) most positive allowed step, or None.
    """

    diagonal: torch.Tensor
    upper: torch.Tensor
    _: KW_ONLY
    g: torch.Tensor
    layout: BandLayout
    lower: torch.Tensor | None = None
    upper_bound: torch.Tensor | None = None

    @override
    def __repr__(self) -> str:
        batch, blocks, size = self.diagonal.shape[:3]
        dtype = str(self.g.dtype).removeprefix("torch.")
        return (
            f"BandedNormal(B={batch}, N={self.g.shape[1]}, K={blocks}, S={size}, "
            f"{dtype}, {self.g.device})"
        )

    def _to_band(self, vector: torch.Tensor, fill: float = 0.0) -> torch.Tensor:
        """Move (B, N, ...) in problem order to (B, K, S, ...) in banded order."""
        batch, rest = vector.shape[0], vector.shape[2:]
        out = vector.new_full(
            (batch, self.layout.blocks * self.layout.block_size, *rest), fill
        )
        out[:, self.layout.position] = vector
        return out.view(batch, self.layout.blocks, self.layout.block_size, *rest)

    def _from_band(self, banded: torch.Tensor) -> torch.Tensor:
        return banded.flatten(1)[:, self.layout.position]

    def masked(self, keep: torch.Tensor) -> BandedNormal:
        """Freeze the columns where `keep` is 0.

        A frozen column gets a zero gradient and an identity row and column.

        Args:
            keep: (B or 1, N) mask, 0 for a column to freeze.
        """
        keep = keep.expand(self.g.shape[0], -1).to(self.g.dtype)
        k = self._to_band(keep, fill=1.0)
        # Kept as one statement, so the (B, K, S, S) products are freed once summed.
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
        """Box-constrain the step, as `Normal.restrict` does.

        Args:
            lower: (B, N) most negative allowed step.
            upper: (B, N) most positive allowed step.
            tolerance: Distance from 0 within which a step bound counts as reached.
        """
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
        """Solve `(H + damping · diag(H)) delta = -g` by block Cholesky.

        The block-tridiagonal Cholesky runs in float64.

        Args:
            damping: A number, or (B,) with one entry per problem.
            floor: Added to the unit diagonal with `damping`.
            g: (B, N) gradient that replaces the stored one.

        Returns:
            (B, N) step `delta`, differentiable w.r.t. `g`.
        """
        g = self.g if g is None else g
        scale, factorization, failed = self._factor(damping, floor)
        g = _cut(g, failed)
        rhs = -self._to_band(g.double()) * scale
        # Kept as one statement, so the (B, K, S, 1) solution is freed once scaled.
        delta = self._from_band(
            self._substitute(factorization, rhs.unsqueeze(-1)).squeeze(-1) * scale
        )
        return _usable_step(delta, ~failed, self.g.dtype, self.lower, self.upper_bound)

    def _factor(self, damping: torch.Tensor | float, floor: float):
        """Factor the scaled, damped matrix by block Cholesky.

        Returns:
            The (B, K, S) scale, the factorization `(factors, links)` and the (B,)
            bool `failed`.
        """
        scale, diagonal = unit_diagonal(self.diagonal.double(), damping, floor)
        upper = (
            self.upper.double()
            * scale[:, :-1].unsqueeze(-1)
            * scale[:, 1:].unsqueeze(-2)
        )

        # Each diagonal block is factored after the link of the block before it is
        # taken out of it (its Schur complement).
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
        """Solve the factored system.

        Args:
            factorization: `(factors, links)` from `_factor`.
            rhs: (B, K, S, R) right-hand side.

        Returns:
            (B, K, S, R) solution.
        """
        factors, links = factorization
        blocks = len(factors)

        # Forward substitution with the lower factors, first block first.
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

        # Back substitution with their transposes, last block first.
        backward: list[torch.Tensor] = []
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
        """Return the loss decrease the quadratic model predicts for a step.

        Args:
            delta: (B, N) step.

        Returns:
            (B,) predicted decrease.
        """
        d = self._to_band(delta)
        product = (self.diagonal @ d.unsqueeze(-1)).squeeze(-1)
        cross = (self.upper @ d[:, 1:].unsqueeze(-1)).squeeze(-1)  # (B, K - 1, S)
        on_diagonal = (d * product).sum((-1, -2))
        off_diagonal = (d[:, :-1] * cross).sum((-1, -2))
        curvature = on_diagonal + 2.0 * off_diagonal
        return -(self.g * delta).sum(-1) - 0.5 * curvature

    def dense(self) -> torch.Tensor:
        """Return the full (B, N, N) matrix in problem order.

        For tests and small problems.
        """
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
    """Block-tridiagonal normal equations with a border of shared variables.

    The matrix is an arrowhead matrix, with the same interface as `Normal`. The time
    part is eliminated by the banded factorization and the shared part by a dense
    Schur complement, so cost stays linear in the horizon.

    Attributes:
        band: The time columns. Its vectors are (B, Nt) in `layout.time_columns`
            order.
        border: (B, K, S, Ns) coupling of banded rows to shared columns.
        corner: (B, Ns, Ns) block of the shared columns.
        g: (B, N) gradient.
        lower: (B, N) most negative allowed step, or None.
        upper: (B, N) most positive allowed step, or None.
    """

    band: BandedNormal
    border: torch.Tensor
    _: KW_ONLY
    corner: torch.Tensor
    g: torch.Tensor
    lower: torch.Tensor | None = None
    upper: torch.Tensor | None = None

    @override
    def __repr__(self) -> str:
        batch, blocks, size, shared = self.border.shape
        dtype = str(self.g.dtype).removeprefix("torch.")
        sizes = f"B={batch}, N={self.g.shape[1]}, K={blocks}, S={size}, Ns={shared}"
        return f"ArrowNormal({sizes}, {dtype}, {self.g.device})"

    def masked(self, keep: torch.Tensor) -> ArrowNormal:
        """Freeze the columns where `keep` is 0.

        A frozen column gets a zero gradient and an identity row and column.

        Args:
            keep: (B or 1, N) mask, 0 for a column to freeze.
        """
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
        # Kept as one statement, so the (B, Ns, Ns) products are freed once summed.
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
        """Box-constrain the step, as `Normal.restrict` does.

        Args:
            lower: (B, N) most negative allowed step.
            upper: (B, N) most positive allowed step.
            tolerance: Distance from 0 within which a step bound counts as reached.
        """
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
        """Solve `(H + damping · diag(H)) delta = -g` in float64.

        Args:
            damping: A number, or (B,) with one entry per problem.
            floor: Added to the unit diagonal with `damping`.
            g: (B, N) gradient that replaces the stored one. The result is
                differentiable w.r.t. it.

        Returns:
            (B, N) step `delta`.
        """
        g = (self.g if g is None else g).double()
        layout = self.band.layout
        scale, factorization, failed = self.band._factor(damping, floor)
        g = _cut(g, failed)

        # The border and the corner take the unit-diagonal scales of their rows and
        # columns.
        scale_shared, corner = unit_diagonal(self.corner.double(), damping, floor)
        border = (
            self.border.double() * scale.unsqueeze(-1) * scale_shared[:, None, None]
        )
        rhs_time = -self.band._to_band(g[:, layout.time_columns]) * scale
        rhs_shared = -g[:, layout.shared_columns] * scale_shared

        # The band eliminates the time part: one substitution solves for the border
        # columns and the time right-hand side together. Kept as one statement, so
        # their (B, K, S, Ns + 1) stack is freed once solved.
        solved = self.band._substitute(
            factorization, torch.cat([border, rhs_time.unsqueeze(-1)], dim=-1)
        )
        flat_border = border.flatten(1, 2)  # (B, K·S, Ns)
        solved = solved.flatten(1, 2)  # (B, K·S, Ns + 1)

        # The dense Schur complement gives the shared step.
        schur = corner - flat_border.mT @ solved[..., :-1]
        factor, info = torch.linalg.cholesky_ex(schur)
        column = _cut(solved[..., -1:], info)
        rhs_shared = _cut(rhs_shared, info)
        right = rhs_shared.unsqueeze(-1) - flat_border.mT @ column
        shared = factored_solve(factor, right)  # (B, Ns, 1)

        # The shared step gives the time step, and both go back to problem order.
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
        """Return the loss decrease the quadratic model predicts for a step.

        Args:
            delta: (B, N) step.

        Returns:
            (B,) predicted decrease.
        """
        layout = self.band.layout
        time, shared = delta[:, layout.time_columns], delta[:, layout.shared_columns]

        # Kept as one statement, so the two (B, K, S) factors are freed once summed.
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
        """Return the full (B, N, N) matrix in problem order.

        For tests and small problems.
        """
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
    """Accumulator of Jacobian products into a dense H (B, N, N)."""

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
        """Add products where group g touches `columns_a[g] × columns_b[g]`.

        Args:
            columns_a: (G, na) tangent columns of the rows of each group.
            columns_b: (G, nb) tangent columns of the columns of each group.
            values: (B, G, na, nb) products.
            shared: Which side's columns belong to variables without a time axis. A
                dense matrix has no use for it.
        """
        if columns_a.shape[0] == 1:
            self.H[:, columns_a[0][:, None], columns_b[0][None, :]] += values[:, 0]
            return

        index = (columns_a[:, :, None] * self.size + columns_b[:, None, :]).reshape(
            1, -1
        )
        flat_matrix = self.H.view(values.shape[0], -1)
        flat_matrix.scatter_add_(
            1, index.expand(values.shape[0], -1), values.flatten(1)
        )

    def finish(self, g: torch.Tensor) -> Normal:
        """Return the normal equations of the accumulated H and the gradient.

        Args:
            g: (B, N) gradient.
        """
        return Normal(H=self.H, g=g)


@final
class BandSink:
    """Accumulator of Jacobian products into block-tridiagonal storage."""

    def __init__(self, reference: torch.Tensor, batch: int, layout: BandLayout) -> None:
        self.layout = layout
        size = layout.block_size
        # One spare slot at the end swallows the lower-triangle entries, which the
        # symmetric call stores.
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
        """Add products where group g touches `columns_a[g] × columns_b[g]`.

        Args:
            columns_a: (G, na) tangent columns of the rows of each group.
            columns_b: (G, nb) tangent columns of the columns of each group.
            values: (B, G, na, nb) products.
            shared: (False, False): a band layout has only time columns.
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

        # An entry within one super-block goes to the diagonal blocks, one that
        # couples a super-block to the next to the upper blocks, and every other
        # entry to the spare slot.
        same = torch.where(
            block_a == block_b, index, self.diagonal.shape[1] - 1
        ).reshape(1, -1)
        self.diagonal.scatter_add_(1, same.expand(batch, -1), flat)
        above = torch.where(
            block_b == block_a + 1, index, self.upper.shape[1] - 1
        ).reshape(1, -1)
        self.upper.scatter_add_(1, above.expand(batch, -1), flat)

    def finish(self, g: torch.Tensor) -> BandedNormal:
        """Return the block-tridiagonal normal equations of the accumulated blocks.

        A column no block touches gets a unit diagonal, so the factorization never
        sees a zero pivot.

        Args:
            g: (B, N) gradient.
        """
        layout, size, batch = self.layout, self.layout.block_size, g.shape[0]
        diagonal = self.diagonal[:, :-1].reshape(batch, layout.blocks, size, size)
        used = g.new_zeros(layout.blocks * size).index_fill_(0, layout.position, 1.0)
        diagonal = diagonal + torch.diag_embed(1.0 - used.view(layout.blocks, size))
        upper = self.upper[:, :-1].reshape(batch, max(layout.blocks - 1, 0), size, size)
        return BandedNormal(diagonal=diagonal, upper=upper, g=g, layout=layout)


@final
class ArrowSink:
    """Accumulator of Jacobian products into a band, a border and a corner.

    The corner is dense. Every call passes columns that are all time columns or all
    shared columns, and says which in `shared`.
    """

    def __init__(self, reference: torch.Tensor, batch: int, layout: BandLayout) -> None:
        self.layout = layout
        self.band = BandSink(reference, batch, layout)

        # The index of each shared column among the shared columns, -1 for a time
        # column.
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
        """Add products where group g touches `columns_a[g] × columns_b[g]`.

        Args:
            columns_a: (G, na) tangent columns of the rows of each group.
            columns_b: (G, nb) tangent columns of the columns of each group.
            values: (B, G, na, nb) products.
            shared: Which side's columns belong to variables without a time axis.
                The caller knows it from the variables, so the sink reads no index
                value.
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
        elif not a_is_shared:
            # Only time × shared goes to the border: the mirrored call (shared × time)
            # carries the same numbers.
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
        """Return the arrow normal equations of the accumulated blocks.

        The equations hold the time band, the border and the corner.

        Args:
            g: (B, N) gradient.
        """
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
