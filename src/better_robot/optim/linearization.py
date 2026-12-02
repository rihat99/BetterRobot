"""Gauss-Newton normal equations of a `Problem`, accumulated into one sink.

A term's Jacobian comes by one of three routes: from its analytic `jacobian`, from
autodiff by knot colours for a time-local term (`window=`), or from one batched
backward pass shared by every other term. `linearize` adds each block's `JᵀJ` and
`Jᵀr` to a dense, banded or arrowhead sink. From the same evaluation it returns the
constraint terms as dense `Rows`. `check_jacobian` compares each route with plain
autodiff.
"""

from __future__ import annotations

import functools
import warnings
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, final

import torch

from ..exceptions import ArgumentError, ShapeError

from .evaluation import (
    CONSTRAINTS,
    Evaluation,
    Values,
    active_terms,
    checked_values,
    depends,
    evaluate,
    irls,
    residual_loss,
    term_output,
    weight_of,
    weighted,
    zero_loss,
)
from .linear import (
    ArrowNormal,
    ArrowSink,
    BandedNormal,
    BandLayout,
    BandSink,
    DenseSink,
    Normal,
)

if TYPE_CHECKING:
    from .problem import Problem, Term


@final
@dataclass(frozen=True)
class _Piece:
    """Jacobian block of one term, grouped by the columns its rows share.

    `block[b, g, r, i]` is the derivative of row r of group g w.r.t. column
    `columns[g, i]`. A time-local term has one group per knot, and any other term has
    one group.

    Attributes:
        columns: (G, n) tangent columns of each group.
        block: (B, G, m, n) derivative of each row of each group.
        shared: Whether the columns belong to variables without a time axis (the
            border of an arrow layout).
    """

    columns: torch.Tensor
    block: torch.Tensor
    shared: bool


@final
@dataclass(frozen=True)
class Rows:
    """The active constraint terms linearized at one point.

    `lower <= value + jacobian · delta <= upper` holds them to first order after a
    tangent step `delta`. Each row is scaled by its term's weight. `violation` is not:
    it is in the terms' own units.

    Attributes:
        value: (B, M) the terms' outputs, flattened and stacked in registration
            order.
        jacobian: (B, M, N) in tangent coordinates, frozen coordinates zeroed.
        lower: (B, M) lower bounds, -inf where a row has no lower bound.
        upper: (B, M) upper bounds, inf where a row has no upper bound.
        violation: (B,) largest distance of an output from its bounds, 0 where every
            row holds.
    """

    value: torch.Tensor
    jacobian: torch.Tensor
    lower: torch.Tensor
    upper: torch.Tensor
    violation: torch.Tensor


def _accumulate(
    sink: DenseSink | BandSink | ArrowSink,
    g: torch.Tensor,
    pieces: list[_Piece],
    rows: torch.Tensor,
) -> None:
    """Add one term's `JᵀJ` to `sink` and its `Jᵀr` to `g` in place.

    Args:
        sink: The sink of the normal matrix.
        g: (B, N) gradient.
        pieces: The term's Jacobian blocks.
        rows: (B, G, m) the term's reweighted residual rows.
    """
    batch = g.shape[0]
    for piece in pieces:
        gradient = (piece.block.mT @ rows.unsqueeze(-1)).squeeze(-1)  # (B, G, n)
        index = piece.columns.reshape(1, -1).expand(batch, -1)
        g.scatter_add_(1, index, gradient.flatten(1))

    # Each pair of pieces adds its block of JᵀJ, and a pair of distinct pieces also
    # its mirror.
    for first_index, first in enumerate(pieces):
        for second in pieces[first_index:]:
            product = first.block.mT @ second.block  # (B, G, na, nb)
            sink.add(
                first.columns,
                second.columns,
                product,
                shared=(first.shared, second.shared),
            )

            if first is not second:
                sink.add(
                    second.columns,
                    first.columns,
                    product.mT,
                    shared=(second.shared, first.shared),
                )


def _batched_jacobian(
    stacked: torch.Tensor, delta: torch.Tensor, *, retain_graph: bool
) -> torch.Tensor:
    """Differentiate stacked rows w.r.t. the tangent step of their trace.

    Batch elements are independent, so row i of every element comes from one backward
    pass.

    Args:
        stacked: (B, M) rows.
        delta: (B, N) tangent step.
        retain_graph: Keep the graph for a later backward pass.

    Returns:
        (B, M, N) Jacobian.
    """
    seeds = torch.eye(stacked.shape[1], dtype=stacked.dtype, device=stacked.device)
    seeds = seeds.unsqueeze(1).expand(-1, stacked.shape[0], -1)
    (jacobian,) = torch.autograd.grad(
        stacked, delta, seeds, is_grads_batched=True, retain_graph=retain_graph
    )
    return jacobian.permute(1, 0, 2)


def _stepped(
    problem: Problem, x: Values, delta: torch.Tensor
) -> dict[str, torch.Tensor]:
    """Step `x` along `delta` on each manifold, without the bounds clamp.

    A derivative taken through the result is then that of the terms alone.

    Args:
        x: Variable values {name: (B, *event)}.
        delta: (B, N) tangent step.
    """
    slices = problem.slices()
    return {
        name: problem.manifolds[name].retract(value, delta[:, slices[name]])
        for name, value in x.items()
    }


def linearize(
    problem: Problem, x: Values | None = None
) -> tuple[
    Normal | BandedNormal | ArrowNormal,
    torch.Tensor,
    dict[str, torch.Tensor],
    Rows | None,
]:
    """Linearize a problem at `x` from one evaluation.

    Args:
        x: Variable values {name: (B, *event)}, by default the problem's variables.

    Returns:
        The Gauss-Newton normal equations, the (B,) loss, the detached (B,) loss of
        every active cost term by name, and the active constraint terms as `Rows`
        (None without one).
    """
    return _normal_equations(problem, x, active_terms(problem))


def _side(
    bound: float | torch.Tensor | None,
    weight: float | torch.Tensor,
    value: torch.Tensor,
    open: float,
):
    """Return the (B, M) bound of a constraint term's weighted value.

    Args:
        bound: The bound, or None for none.
        weight: The term's weight.
        value: (B, ..., k) the term's weighted output.
        open: The infinity that stands for a missing bound.
    """
    if bound is None:
        return value.new_full(value.shape, open).flatten(1)
    return (torch.zeros_like(value) + bound * weight).flatten(1)


def _normal_equations(
    problem: Problem, x: Values | None, terms: list[Term]
) -> tuple[
    Normal | BandedNormal | ArrowNormal,
    torch.Tensor,
    dict[str, torch.Tensor],
    Rows | None,
]:
    """Build the normal equations of the cost terms among `terms`.

    `terms` are registered on `problem`, or derived from its terms. The result also
    holds their loss, the loss of each, and the constraint terms among them as rows.
    """
    x = {name: value.detach() for name, value in checked_values(problem, x).items()}
    traced = [t for t in terms if t.kind == "scalar" or t.jacobian is None]
    loss = zero_loss(problem)
    batch, size = loss.shape[0], problem.tangent_dim

    # The sink is dense, banded or arrowhead, by the time layout of the terms.
    layout = _band_layout(problem, terms)
    if layout is None:
        sink = DenseSink(loss, batch, size)
    else:
        sink = (BandSink if layout.shared_columns is None else ArrowSink)(
            loss, batch, layout
        )
    g = loss.new_zeros(batch, size)

    with torch.enable_grad() if traced else torch.no_grad():
        # Terms differentiated by autodiff are traced through a zero tangent step.
        if traced:
            delta = loss.new_zeros(batch, size, requires_grad=True)
            evaluation = Evaluation(problem, _stepped(problem, x, delta))
        else:
            delta = None
            evaluation = Evaluation(problem, x)

        # The constraint terms become rows at the same point.
        held = _rows(
            problem,
            [term for term in terms if term.kind in CONSTRAINTS],
            evaluation,
            delta,
        )

        # Each cost term adds its loss, and each residual term its Jacobian blocks by
        # its route. Rows without an analytic or windowed route wait for one pass.
        dense_rows, scalar_total, losses = [], None, {}
        for term in [term for term in terms if term.kind not in CONSTRAINTS]:
            value = weighted(problem, term, evaluation)
            if term.kind == "scalar":
                losses[term.name] = value.detach()
                loss = loss + losses[term.name]
                scalar_total = value if scalar_total is None else scalar_total + value
                continue

            losses[term.name] = residual_loss(term, value).detach()
            loss = loss + losses[term.name]
            reweighted = value * irls(term, value)

            if term.jacobian is not None:
                with torch.no_grad():
                    pieces = _analytic_pieces(problem, term, evaluation, value)
            elif term.window is not None:
                pieces = _windowed_pieces(problem, term, reweighted, delta, term.window)
            else:
                dense_rows.append(reweighted.flatten(1))
                continue

            rows = reweighted.detach()
            _accumulate(
                sink,
                g,
                pieces,
                rows.flatten(2)
                if term.window is not None
                else rows.flatten(1)[:, None],
            )

        # A scalar term may read only data or cached values that do not depend on the
        # variables.
        if scalar_total is not None and scalar_total.requires_grad:
            g += torch.autograd.grad(
                scalar_total.sum(),
                delta,
                retain_graph=True,
                allow_unused=True,
                materialize_grads=True,
            )[0]

        # The remaining rows share one batched backward pass.
        if dense_rows:
            stacked = torch.cat(dense_rows, dim=1)  # (B, M)
            jacobian = _batched_jacobian(stacked, delta, retain_graph=False)
            # Under a time layout the only terms on this route read variables without
            # a time axis.
            columns = (
                torch.arange(size, device=g.device)
                if layout is None
                else layout.shared_columns
            )
            block = jacobian[:, None, :, columns]
            _accumulate(
                sink,
                g,
                [_Piece(columns[None], block, layout is not None)],
                stacked.detach()[:, None],
            )

    normal, mask = sink.finish(g), free_mask(problem)
    return (normal if mask is None else normal.masked(mask)), loss, losses, held


def _rows(
    problem: Problem,
    terms: list[Term],
    evaluation: Evaluation,
    delta: torch.Tensor | None,
) -> Rows | None:
    """Return the constraint terms as dense rows at the evaluation's point.

    A term without a `jacobian` is differentiated through `delta`, the tangent step
    the evaluation was traced with: one batched backward pass shared by all such
    terms. Returns None without a term.
    """
    if not terms:
        return None

    batch, size, slices = evaluation.batch, problem.tangent_dim, problem.slices()
    values, blocks, lowers, uppers, violations = [], [], [], [], []

    for term in terms:
        value, weight = weighted(problem, term, evaluation), weight_of(problem, term)
        flat = value.flatten(1)
        lower, upper = (
            _side(term.lower, weight, value, -torch.inf),
            _side(term.upper, weight, value, torch.inf),
        )
        scale = (
            weight.expand_as(value).flatten(1)
            if isinstance(weight, torch.Tensor)
            else weight
        )

        # The violation is in the term's own units. An entry of weight 0 switches its
        # row off: a zero row in the step, and no violation rather than 0 / 0. The
        # masked (B, m) excess is not named, so it is freed once reduced.
        excess = torch.maximum(flat - upper, lower - flat).clamp_min(0.0) / scale
        violations.append(
            (
                torch.where(scale > 0, excess, 0.0)
                if isinstance(scale, torch.Tensor)
                else excess
            ).amax(-1)
        )

        # An analytic Jacobian is scaled like the rows; the others are traced below.
        block = None
        if term.jacobian is not None:
            block = value.new_zeros(batch, flat.shape[1], size)
            for name, part in term.jacobian(*evaluation.args(term.reads)).items():
                block[:, :, slices[name]] = part.detach().reshape(
                    batch, flat.shape[1], -1
                )
            block = block * (
                scale.unsqueeze(-1) if isinstance(scale, torch.Tensor) else scale
            )

        (
            values.append(flat),
            blocks.append(block),
            lowers.append(lower),
            uppers.append(upper),
        )

    # The traced terms share one batched backward pass.
    traced = [value for value, block in zip(values, blocks) if block is None]
    if traced and delta is not None:
        jacobian = _batched_jacobian(torch.cat(traced, dim=1), delta, retain_graph=True)
        pieces = iter(jacobian.split([value.shape[1] for value in traced], dim=1))
        blocks = [next(pieces) if block is None else block for block in blocks]

    jacobian, mask = torch.cat(blocks, dim=1).detach(), free_mask(problem)
    return Rows(
        value=torch.cat(values, dim=1).detach(),
        jacobian=jacobian if mask is None else jacobian * mask.unsqueeze(-2),
        lower=torch.cat(lowers, dim=1).detach(),
        upper=torch.cat(uppers, dim=1).detach(),
        violation=torch.stack(violations).amax(0).detach(),
    )


def gradient(
    problem: Problem, x: Values | None = None, *, create_graph: bool = False
) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
    """Compute the loss and its gradient in tangent coordinates.

    Args:
        x: Variable values {name: (B, *event)}, by default the problem's variables.
        create_graph: Keep the gradient differentiable.

    Returns:
        The (B,) loss, its (B, N) gradient in tangent coordinates (frozen ones zeroed)
        and the detached term losses.
    """
    x = {name: value.detach() for name, value in checked_values(problem, x).items()}
    with torch.enable_grad():
        zeros = zero_loss(problem)
        delta = zeros.new_zeros(zeros.shape[0], problem.tangent_dim, requires_grad=True)
        loss, terms, _ = evaluate(problem, _stepped(problem, x, delta))
        (g,) = torch.autograd.grad(loss.sum(), delta, create_graph=create_graph)

    mask = free_mask(problem)
    terms = {name: value.detach() for name, value in terms.items()}
    return loss.detach(), (g if mask is None else g * mask), terms


def free_mask(problem: Problem) -> torch.Tensor | None:
    """Return the mask of free tangent coordinates, or None when all are free.

    Returns:
        (B or 1, N) mask: 1 for free tangent coordinates, 0 for frozen ones.
    """
    if problem.free is None:
        return None

    first = next(iter(problem.variables.values()))
    rows = max(
        [1] + [mask.shape[0] for mask in problem.free.values() if mask.ndim == 2]
    )
    out = first.new_ones(rows, problem.tangent_dim)
    slices = problem.slices()
    for name, mask in problem.free.items():
        out[:, slices[name]] = mask.to(first.dtype)
    return out


def _band_layout(problem: Problem, terms: list[Term]) -> BandLayout | None:
    """Return the band layout of a time problem, or None for dense equations.

    The layout applies when every residual term is time-local or reads no time
    variable. Variables without a time axis become the border of an arrowhead matrix.
    """
    residual_terms = [t for t in terms if t.kind == "residual"]
    windows = [t.window for t in residual_terms if t.window is not None]
    if problem.dense or not problem.time or not windows:
        return None

    unwindowed = [
        t.name
        for t in residual_terms
        if t.window is None and depends(problem, t.reads) & set(problem.time)
    ]

    if unwindowed:
        # Python's default filter shows this once per call site, not once per solver
        # step.
        warnings.warn(
            f"time problem uses dense normal equations: residual terms {unwindowed} "
            "read a time variable without window=; declare window= for the banded "
            "solve or pass dense=True to silence this",
            stacklevel=2,
        )
        return None

    knots = {problem.variables[name].shape[1] for name in problem.time}
    if len(knots) != 1:
        return None

    spans = tuple(
        (span.start, span.stop, name in problem.time)
        for name, span in problem.slices().items()
    )
    device = next(iter(problem.variables.values())).device
    knot_count = knots.pop()
    group = max(max(windows) - 1, 1)
    return _layout(spans, knot_count, group, device)


# Process-wide on purpose (C-STATE-4): Problem keeps its private names to problem.py,
# and the layout depends only on hashable structure, so problems of one shape share
# it.
@functools.lru_cache(maxsize=64)
def _layout(
    spans: tuple[tuple[int, int, bool], ...],
    knots: int,
    group: int,
    device: torch.device,
) -> BandLayout:
    """Build the band layout of `knots` knots in blocks of `group` knots.

    The layout is built once per problem structure (C-STATE-4).

    Args:
        spans: Each variable's tangent columns start:stop and whether it has a time
            axis.
        knots: Number of knots.
        group: Number of knots per block.
        device: Device of the index tensors.
    """
    size = spans[-1][1]
    knot_of = torch.zeros(size, dtype=torch.long, device=device)
    local_of = torch.zeros(size, dtype=torch.long, device=device)
    offset = 0
    time_columns, shared_columns = [], []

    # Each time column gets its knot and its place among the time columns of one knot.
    # offset ends as the number of time columns per knot.
    for start, stop, timed in spans:
        index = torch.arange(stop - start, device=device)
        if not timed:
            shared_columns.append(start + index)
            continue
        n = (stop - start) // knots
        knot_of[start:stop] = index // n
        local_of[start:stop] = offset + index % n
        offset += n
        time_columns.append(start + index)

    return BandLayout(
        block_of_column=knot_of // group,
        row_of_column=(knot_of % group) * offset + local_of,
        blocks=-(-knots // group),
        block_size=group * offset,
        time_columns=torch.cat(time_columns) if shared_columns else None,
        shared_columns=torch.cat(shared_columns) if shared_columns else None,
    )


def _window_columns(
    problem: Problem, name: str, rows: int, offset: int, device: torch.device
) -> torch.Tensor:
    """Return the columns of knot t + offset of a time variable, per row t.

    Returns:
        (rows, n) tangent columns.
    """
    span = problem.slices()[name]
    n = (span.stop - span.start) // problem.variables[name].shape[1]
    knot = torch.arange(rows, device=device) + offset
    return span.start + knot[:, None] * n + torch.arange(n, device=device)


def _analytic_pieces(
    problem: Problem, term: Term, evaluation: Evaluation, weighted_value: torch.Tensor
) -> list[_Piece]:
    """Build the pieces of a term from its analytic Jacobian.

    The pieces are those of the weighted, reweighted residual, from the blocks that
    `term.jacobian` returns.
    """
    blocks = term.jacobian(*evaluation.args(term.reads))
    weight = weight_of(problem, term)

    # The square root of the weight and the robust kernel's reweighting scale the
    # rows. Kept as one statement, so the square root of a (B, m) weight is freed
    # once multiplied.
    scale = (weight.sqrt() if isinstance(weight, torch.Tensor) else weight**0.5) * irls(
        term, weighted_value
    )
    batch = weighted_value.shape[0]
    windowed = term.window is not None
    if isinstance(scale, torch.Tensor):
        scale = scale.expand_as(weighted_value)
        grouped = scale.flatten(2) if windowed else scale.flatten(1)[:, None]
        scale = grouped.unsqueeze(-1)  # (B, G, m, 1)

    # A time variable of a time-local term gives one piece per knot of the window, and
    # any other variable one piece.
    slices = problem.slices()
    pieces = []
    for name, raw in blocks.items():
        block = raw.detach()
        span = slices[name]
        if windowed and name in problem.time:
            if block.ndim == 4:
                block = block.unsqueeze(3)

            # One piece per knot of the window; a 4-d block is that of one knot.
            for offset in range(block.shape[3]):
                columns = _window_columns(
                    problem, name, block.shape[1], offset, block.device
                )
                pieces.append(_Piece(columns, block[:, :, :, offset] * scale, False))
        elif windowed:
            span_columns = torch.arange(span.start, span.stop, device=block.device)
            columns = span_columns.expand(block.shape[1], -1)
            pieces.append(_Piece(columns, block * scale, True))
        else:
            columns = torch.arange(span.start, span.stop, device=block.device)[None]

            # Explicit row count: a -1 is ambiguous when the batch is empty.
            rows = weighted_value.shape[1:].numel()
            if block.shape[1:].numel() != rows * (span.stop - span.start):
                raise ShapeError(
                    f"residual {term.name!r}: its jacobian block for {name!r} has "
                    f"shape {tuple(block.shape)}, not "
                    f"(B, {rows}, {span.stop - span.start}); a jacobian per knot of a "
                    "time variable needs window=1"
                )
            block = block.reshape(batch, 1, rows, span.stop - span.start) * scale
            pieces.append(_Piece(columns, block, name not in problem.time))
    return pieces


def _windowed_pieces(
    problem: Problem,
    term: Term,
    reweighted: torch.Tensor,
    delta: torch.Tensor,
    window: int,
) -> list[_Piece]:
    """Build the autodiff pieces of a time-local term.

    Rows whose windows do not overlap share a backward pass. `window` is
    `term.window`, passed by the caller that checked it is set.

    Columns of variables without a time axis are read by every row, so they come from
    one forward-mode product per column, computed as the derivative of a backward
    pass.
    """
    rows_by_knot = reweighted.flatten(2)  # (B, T_out, m)
    batch, rows, width = rows_by_knot.shape
    color = torch.arange(rows, device=delta.device) % window

    # seeds[c, j, :, t, k] = 1 where row t has colour c and k == j: one backward pass
    # per (colour, output) pair.
    all_colours = torch.arange(window, device=delta.device)[:, None]
    of_colour = (color == all_colours).to(rows_by_knot.dtype)  # (window, T_out)
    eye = torch.eye(width, dtype=rows_by_knot.dtype, device=delta.device)
    seeds = of_colour[:, None, None, :, None] * eye[None, :, None, None, :]
    seeds = seeds.expand(window, width, batch, rows, width).contiguous()

    (gradients,) = torch.autograd.grad(
        rows_by_knot,
        delta,
        seeds.flatten(0, 1),
        is_grads_batched=True,
        retain_graph=True,
    )
    # No -1: a batch of 0 leaves it ambiguous.
    gradients = gradients.view(window, width, batch, delta.shape[-1])

    pieces = []
    read_variables = depends(problem, term.reads)
    slices = problem.slices()
    shared = [
        torch.arange(s.start, s.stop, device=delta.device)
        for n, s in slices.items()
        if n in read_variables and n not in problem.time
    ]

    # The columns of variables without a time axis: the derivative of the backward
    # pass with respect to its zero probe, one seed per column.
    if shared:
        columns = torch.cat(shared)
        probe = torch.zeros_like(rows_by_knot, requires_grad=True)
        (pulled,) = torch.autograd.grad(rows_by_knot, delta, probe, create_graph=True)

        eye = torch.eye(columns.numel(), dtype=pulled.dtype, device=pulled.device)
        (block,) = torch.autograd.grad(
            pulled[:, columns],
            probe,
            eye[:, None].expand(-1, batch, -1),
            is_grads_batched=True,
            retain_graph=True,
        )
        block = block.permute(1, 2, 3, 0)  # (B, T_out, m, ns)

        # A custom Function whose backward autograd cannot differentiate drops out of
        # this product without an error; require_twice_differentiable refuses such a
        # term when Problem.residual registers it.
        row_columns = columns.expand(rows, -1)
        pieces.append(_Piece(row_columns, block, True))

    # The columns of each time variable, one piece per knot offset in the window.
    for name in sorted(read_variables & set(problem.time)):
        span = slices[name]
        knots = problem.variables[name].shape[1]
        by_knot = gradients[..., span].reshape(
            window, width, batch, knots, (span.stop - span.start) // knots
        )
        for offset in range(window):
            knot = torch.arange(rows, device=delta.device) + offset
            block = by_knot[color, :, :, knot]  # (T_out, m, B, n)
            columns = _window_columns(problem, name, rows, offset, delta.device)
            batch_first = block.permute(2, 0, 1, 3)  # (B, T_out, m, n)
            pieces.append(_Piece(columns, batch_first, False))
    return pieces


def require_twice_differentiable(problem: Problem, term: Term) -> None:
    """Refuse a time-local term whose backward autograd cannot differentiate.

    The check covers each custom `torch.autograd.Function` on the path from a variable
    without a time axis to the time-local residual `term` (`window=`, no `jacobian`).
    `_windowed_pieces` takes the columns of those variables as a derivative of a
    backward pass, from which such a backward drops out without an error.

    `Problem.residual` calls this once, when it registers the term: one backward pass
    at the problem's variables, from the variables without a time axis alone, that
    keeps its graph and watches each custom `Function` it runs. A gradient a watched
    backward returns that does not hang off the incoming gradient in that graph is
    found (its backward runs under `torch.no_grad`, detaches its result or is
    `once_differentiable`). A gradient for an input off the path from those variables
    is discarded by autograd and passes. The check reads graph structure, never a
    tensor value, so a batch element that is not finite changes nothing.

    Limitation: a backward that returns a gradient built without the incoming one,
    such as the zeros of a rounding op, is refused although its derivative is right.
    Such a term needs an analytic `jacobian=`.

    Args:
        problem: The problem the term is registered on.
        term: A time-local residual term without `jacobian`.

    Raises:
        ArgumentError: A backward on the path that autograd cannot differentiate.
    """
    shared = sorted(depends(problem, term.reads) - set(problem.time))
    if not shared:
        return

    slices = problem.slices()
    dropped: set[str] = set()
    with torch.enable_grad():
        zeros = zero_loss(problem)
        delta = zeros.new_zeros(zeros.shape[0], problem.tangent_dim, requires_grad=True)

        # Only the variables without a time axis move, so the pass below runs only the
        # nodes on their paths.
        x = {name: value.detach() for name, value in problem.variables.items()}
        for name in shared:
            x[name] = problem.manifolds[name].retract(x[name], delta[:, slices[name]])
        rows = term_output(term, Evaluation(problem, x))
        if not rows.requires_grad:
            return

        # Under create_graph every gradient of the pass hangs off the probe, as
        # _windowed_pieces' does.
        probe = torch.zeros_like(rows, requires_grad=True)
        root = torch.autograd.graph.get_gradient_edge(probe).node
        leaf = torch.autograd.graph.get_gradient_edge(delta).node

        # A hook on each custom Function records one whose gradient toward delta does
        # not hang off the probe.
        handles = []
        for node in _nodes(rows.grad_fn):
            if not isinstance(node, torch.autograd.function.BackwardCFunction):
                continue

            def watch(
                gradients: tuple,
                incoming: tuple,
                node: torch.autograd.graph.Node = node,
            ) -> None:
                # Autograd discards the gradient of an input off the path from delta
                # (a constant, a tensor of data).
                if any(g is not None and g.requires_grad for g in incoming) and any(
                    g is not None
                    and (not g.requires_grad or root not in _nodes(g.grad_fn))
                    for g, (child, _) in zip(
                        gradients, node.next_functions, strict=True
                    )
                    if leaf in _nodes(child)
                ):
                    function_name = type(node).__name__.removesuffix("Backward")
                    dropped.add(function_name)

            handles.append(node.register_hook(watch))

        try:
            torch.autograd.grad(
                rows, delta, probe, create_graph=True, allow_unused=True
            )
        finally:
            for handle in handles:
                handle.remove()

    if dropped:
        raise ArgumentError(
            f"residual {term.name!r}: the backward of {sorted(dropped)} on its path "
            f"from {shared}, variables without a time axis, cannot be differentiated, "
            "so window= would drop it from the Jacobian without an error; make that "
            "backward differentiable, or give the term an analytic jacobian= (also "
            "when that backward returns a gradient built without the incoming one, "
            "such as the zeros of a rounding op)"
        )


def _nodes(root: torch.autograd.graph.Node | None) -> set[torch.autograd.graph.Node]:
    """Return every node of the autograd graph at and below `root`."""
    seen, stack = set(), [root]
    while stack:
        node = stack.pop()
        if node is not None and node not in seen:
            seen.add(node)
            stack.extend(child for child, _ in node.next_functions)
    return seen


def check_jacobian(problem: Problem, x: Values | None = None) -> dict[str, float]:
    """Compare each term's own Jacobian route with plain autodiff.

    Checks every residual term that has an analytic `jacobian` or a `window` and
    every constraint term that has a `jacobian`. The reference differentiates the
    same term row by row with no assumption.

    Args:
        x: Variable values {name: (B, *event)}, by default the problem's variables.

    Returns:
        `{term name: error}`, the largest absolute difference measured on `H` and
        `g`, relative to the largest entry of `H`. A constraint term is measured on
        its rows, relative to their largest entry.
    """
    x, errors = checked_values(problem, x), {}
    for term in active_terms(problem):
        if term.kind == "scalar" or (term.jacobian is None and term.window is None):
            continue

        normal_a, _, _, rows_a = _normal_equations(problem, x, [term])
        normal_b, _, _, rows_b = _normal_equations(
            problem, x, [replace(term, jacobian=None, window=None)]
        )
        if rows_a is not None and rows_b is not None:
            scale = max(float(rows_b.jacobian.abs().max()), 1e-300)
            difference = float((rows_a.jacobian - rows_b.jacobian).abs().max())
            errors[term.name] = difference / scale
            continue

        H_a = normal_a.H if isinstance(normal_a, Normal) else normal_a.dense()
        H_b = normal_b.H if isinstance(normal_b, Normal) else normal_b.dense()
        scale = max(float(H_b.abs().max()), 1e-300)
        h_error = float((H_a - H_b).abs().max())
        g_error = float((normal_a.g - normal_b.g).abs().max())
        errors[term.name] = max(h_error, g_error) / scale
    return errors


__all__ = [
    "Rows",
    "check_jacobian",
    "free_mask",
    "gradient",
    "linearize",
    "require_twice_differentiable",
]
