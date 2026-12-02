"""Gauss-Newton normal equations of a ``Problem``: Jacobian blocks by route, accumulated into one sink.

A term's Jacobian comes from its analytic ``jacobian``, from autodiff by knot colours for a time-local term
(``window=``), or from one batched backward pass shared by every other term. ``linearize`` adds each
block's ``JᵀJ`` and ``Jᵀr`` to a dense, banded or arrowhead sink and returns, from the same evaluation, the
constraint terms as dense ``Rows``; ``check_jacobian`` compares each route with plain autodiff.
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

    ``block[b, g, r, i]`` is the derivative of row ``r`` of group ``g`` w.r.t. column
    ``columns[g, i]``. A time-local term has one group per knot; any other term has one group.
    """

    columns: torch.Tensor  #: ``(G, n)``
    block: torch.Tensor  #: ``(B, G, m, n)``
    shared: bool  #: whether the columns belong to variables without a time axis (the border of an arrow layout)


@final
@dataclass(frozen=True)
class Rows:
    """The active constraint terms linearized at one point: ``lower <= value + jacobian · delta <= upper`` holds
    them to first order after a tangent step ``delta``. Each row is scaled by its term's weight; ``violation`` is
    not: it is in the terms' own units."""

    value: (
        torch.Tensor
    )  #: ``(B, M)`` the terms' outputs, flattened and stacked in registration order.
    jacobian: (
        torch.Tensor
    )  #: ``(B, M, N)`` in tangent coordinates, frozen coordinates zeroed.
    lower: torch.Tensor  #: ``(B, M)``; ``-inf`` where a row has no lower bound.
    upper: torch.Tensor  #: ``(B, M)``; ``inf`` where a row has no upper bound.
    violation: torch.Tensor  #: ``(B,)`` largest distance of an output from its bounds, 0 where every row holds.


def _accumulate(
    sink: DenseSink | BandSink | ArrowSink,
    g: torch.Tensor,
    pieces: list[_Piece],
    rows: torch.Tensor,
) -> None:
    """Add ``JᵀJ`` of one term to ``sink`` and ``Jᵀr`` (``rows: (B, G, m)``) to ``g: (B, N)`` in place."""
    batch = g.shape[0]
    for piece in pieces:
        gradient = (piece.block.mT @ rows.unsqueeze(-1)).squeeze(-1)  # (B, G, n)
        g.scatter_add_(
            1, piece.columns.reshape(1, -1).expand(batch, -1), gradient.flatten(1)
        )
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
    """Jacobian ``(B, M, N)`` of ``stacked: (B, M)`` w.r.t. the tangent step ``delta: (B, N)`` it was traced with;
    batch elements are independent, so row ``i`` of every element comes from one backward pass."""
    seeds = torch.eye(stacked.shape[1], dtype=stacked.dtype, device=stacked.device)
    seeds = seeds.unsqueeze(1).expand(-1, stacked.shape[0], -1)
    (jacobian,) = torch.autograd.grad(
        stacked, delta, seeds, is_grads_batched=True, retain_graph=retain_graph
    )
    return jacobian.permute(1, 0, 2)


def _stepped(
    problem: Problem, x: Values, delta: torch.Tensor
) -> dict[str, torch.Tensor]:
    """``x`` stepped along ``delta: (B, N)`` on each variable's manifold, without the bounds clamp, so a derivative
    taken through it is that of the terms alone."""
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
    """Gauss-Newton normal equations, the loss ``(B,)``, the detached loss of every active cost term ``{name: (B,)}``
    and the active constraint terms as `Rows` (``None`` without one) at ``x`` (default: the problem's variables),
    from one evaluation."""
    return _normal_equations(problem, x, active_terms(problem))


def _side(
    bound: float | torch.Tensor | None,
    weight: float | torch.Tensor,
    value: torch.Tensor,
    open: float,
):
    """Bound ``(B, M)`` of a constraint term's weighted ``value: (B, ..., k)``: ``open``, an infinity, without one."""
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
    """Normal equations of the cost terms among ``terms`` (registered on ``problem``, or derived from its terms),
    their loss, the loss of each, and the constraint terms among them as rows."""
    x = {name: value.detach() for name, value in checked_values(problem, x).items()}
    traced = [t for t in terms if t.kind == "scalar" or t.jacobian is None]
    loss = zero_loss(problem)
    batch, size = loss.shape[0], problem.tangent_dim
    layout = _band_layout(problem, terms)
    if layout is None:
        sink = DenseSink(loss, batch, size)
    else:
        sink = (BandSink if layout.shared_columns is None else ArrowSink)(
            loss, batch, layout
        )
    g = loss.new_zeros(batch, size)
    with torch.enable_grad() if traced else torch.no_grad():
        if traced:
            delta = loss.new_zeros(batch, size, requires_grad=True)
            evaluation = Evaluation(problem, _stepped(problem, x, delta))
        else:
            delta = None
            evaluation = Evaluation(problem, x)
        held = _rows(
            problem,
            [term for term in terms if term.kind in CONSTRAINTS],
            evaluation,
            delta,
        )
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
        # A scalar term may read only data or cached values that do not depend on the variables.
        if scalar_total is not None and scalar_total.requires_grad:
            g += torch.autograd.grad(
                scalar_total.sum(),
                delta,
                retain_graph=True,
                allow_unused=True,
                materialize_grads=True,
            )[0]
        if dense_rows:
            stacked = torch.cat(dense_rows, dim=1)  # (B, M)
            jacobian = _batched_jacobian(stacked, delta, retain_graph=False)
            # Under a time layout the only terms on this route read variables without a time axis.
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
    """The constraint terms ``terms`` as dense rows at the point of ``evaluation``; ``None`` without one.

    A term without a ``jacobian`` is differentiated through ``delta``, the tangent step the evaluation was traced
    with: one batched backward pass shared by all such terms.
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
        excess = torch.maximum(flat - upper, lower - flat).clamp_min(0.0) / scale
        # An entry of weight 0 switches its row off: a zero row in the step, and no violation rather than 0 / 0.
        violations.append(
            (
                torch.where(scale > 0, excess, 0.0)
                if isinstance(scale, torch.Tensor)
                else excess
            ).amax(-1)
        )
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
    """Loss ``(B,)``, its gradient ``(B, N)`` in tangent coordinates (frozen ones zeroed) and the detached term losses."""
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
    """Float mask ``(B or 1, N)``: 1 for free tangent coordinates, 0 for frozen ones; ``None`` when all are free."""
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
    """Time layout when every residual term is time-local or reads no time variable.

    Variables without a time axis become the border of an arrowhead matrix.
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
        # Python's default filter shows this once per call site, not once per solver step.
        warnings.warn(
            f"time problem uses dense normal equations: residual terms {unwindowed} read a time variable "
            "without window=; declare window= for the banded solve or pass dense=True to silence this",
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
    return _layout(spans, knots.pop(), max(max(windows) - 1, 1), device)


# Process-wide on purpose (C-STATE-4): Problem keeps its private names to problem.py, and the layout depends only on
# hashable structure, so problems of one shape share it.
@functools.lru_cache(maxsize=64)
def _layout(
    spans: tuple[tuple[int, int, bool], ...],
    knots: int,
    group: int,
    device: torch.device,
) -> BandLayout:
    """Band layout of ``knots`` knots in blocks of ``group`` knots, built once per problem structure (C-STATE-4).

    ``spans`` gives each variable's tangent columns ``start:stop`` and whether it has a time axis.
    """
    size = spans[-1][1]
    knot_of = torch.zeros(size, dtype=torch.long, device=device)
    local_of = torch.zeros(size, dtype=torch.long, device=device)
    offset = 0
    time_columns, shared_columns = [], []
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
    """Columns ``(rows, n)`` of knot ``t + offset`` of time variable ``name`` for each row ``t``."""
    span = problem.slices()[name]
    n = (span.stop - span.start) // problem.variables[name].shape[1]
    knot = torch.arange(rows, device=device) + offset
    return span.start + knot[:, None] * n + torch.arange(n, device=device)


def _analytic_pieces(
    problem: Problem, term: Term, evaluation: Evaluation, weighted_value: torch.Tensor
) -> list[_Piece]:
    """Pieces of the weighted, reweighted residual from the blocks returned by ``term.jacobian``."""
    blocks = term.jacobian(*evaluation.args(term.reads))
    weight = weight_of(problem, term)
    scale = (weight.sqrt() if isinstance(weight, torch.Tensor) else weight**0.5) * irls(
        term, weighted_value
    )
    batch = weighted_value.shape[0]
    windowed = term.window is not None
    if isinstance(scale, torch.Tensor):
        scale = scale.expand_as(weighted_value)
        scale = (scale.flatten(2) if windowed else scale.flatten(1)[:, None]).unsqueeze(
            -1
        )  # (B, G, m, 1)
    slices = problem.slices()
    pieces = []
    for name, raw in blocks.items():
        block = raw.detach()
        span = slices[name]
        if windowed and name in problem.time:
            if block.ndim == 4:
                block = block.unsqueeze(3)
            for offset in range(block.shape[3]):
                columns = _window_columns(
                    problem, name, block.shape[1], offset, block.device
                )
                pieces.append(_Piece(columns, block[:, :, :, offset] * scale, False))
        elif windowed:
            columns = torch.arange(span.start, span.stop, device=block.device).expand(
                block.shape[1], -1
            )
            pieces.append(_Piece(columns, block * scale, True))
        else:
            columns = torch.arange(span.start, span.stop, device=block.device)[None]
            # Explicit row count: a -1 is ambiguous when the batch is empty.
            rows = weighted_value.shape[1:].numel()
            if block.shape[1:].numel() != rows * (span.stop - span.start):
                raise ShapeError(
                    f"residual {term.name!r}: its jacobian block for {name!r} has shape {tuple(block.shape)}, not "
                    f"(B, {rows}, {span.stop - span.start}); a jacobian per knot of a time variable needs window=1"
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
    """Autodiff pieces of a time-local term: rows whose windows do not overlap share a backward pass.

    ``window`` is ``term.window``, passed by the caller that checked it is set.

    Columns of variables without a time axis are read by every row, so they come from one
    forward-mode product per column, computed as the derivative of a backward pass.
    """
    rows_by_knot = reweighted.flatten(2)  # (B, T_out, m)
    batch, rows, width = rows_by_knot.shape
    color = torch.arange(rows, device=delta.device) % window
    # seeds[c, j, :, t, k] = 1 where row t has colour c and k == j: one backward pass per (colour, output) pair.
    of_colour = (color == torch.arange(window, device=delta.device)[:, None]).to(
        rows_by_knot.dtype
    )  # (window, T_out)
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
    gradients = gradients.view(
        window, width, batch, delta.shape[-1]
    )  # no -1: a batch of 0 leaves it ambiguous
    pieces = []
    read_variables = depends(problem, term.reads)
    slices = problem.slices()
    shared = [
        torch.arange(s.start, s.stop, device=delta.device)
        for n, s in slices.items()
        if n in read_variables and n not in problem.time
    ]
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
        # A custom Function whose backward autograd cannot differentiate drops out of this product without an error;
        # require_twice_differentiable refuses such a term when Problem.residual registers it.
        pieces.append(_Piece(columns.expand(rows, -1), block, True))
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
            pieces.append(_Piece(columns, block.permute(2, 0, 1, 3), False))
    return pieces


def require_twice_differentiable(problem: Problem, term: Term) -> None:
    """Raise ``ArgumentError`` when a custom ``torch.autograd.Function`` on the path from a variable without a time
    axis to the time-local residual ``term`` (``window=``, no ``jacobian``) has a backward that autograd cannot
    differentiate.

    `_windowed_pieces` takes the columns of those variables as a derivative of a backward pass, from which such a
    backward drops out without an error. ``Problem.residual`` calls this once, when it registers the term: one
    backward pass at the problem's variables, from the variables without a time axis alone, that keeps its graph and
    watches each custom ``Function`` it runs. A gradient it returns that does not hang off the incoming gradient in
    that graph (its backward runs under ``torch.no_grad``, detaches its result or is ``once_differentiable``) is
    found; one for an input off the path from those variables is discarded by autograd and passes. The check reads
    graph structure, never a tensor value, so a batch element that is not finite changes nothing. Limitation: a
    backward that returns a gradient built without the incoming one, such as the zeros of a rounding op, is refused
    although its derivative is right; such a term needs an analytic ``jacobian=``.
    """
    shared = sorted(depends(problem, term.reads) - set(problem.time))
    if not shared:
        return
    slices = problem.slices()
    dropped: set[str] = set()
    with torch.enable_grad():
        zeros = zero_loss(problem)
        delta = zeros.new_zeros(zeros.shape[0], problem.tangent_dim, requires_grad=True)
        # Only the variables without a time axis move, so the pass below runs only the nodes on their paths.
        x = {name: value.detach() for name, value in problem.variables.items()}
        for name in shared:
            x[name] = problem.manifolds[name].retract(x[name], delta[:, slices[name]])
        rows = term_output(term, Evaluation(problem, x))
        if not rows.requires_grad:
            return
        # Under create_graph every gradient of the pass hangs off the probe, as _windowed_pieces' does.
        probe = torch.zeros_like(rows, requires_grad=True)
        root = torch.autograd.graph.get_gradient_edge(probe).node
        leaf = torch.autograd.graph.get_gradient_edge(delta).node
        handles = []
        for node in _nodes(rows.grad_fn):
            if not isinstance(node, torch.autograd.function.BackwardCFunction):
                continue

            def watch(
                gradients: tuple,
                incoming: tuple,
                node: torch.autograd.graph.Node = node,
            ) -> None:
                # Autograd discards the gradient of an input off the path from delta (a constant, a tensor of data).
                if any(g is not None and g.requires_grad for g in incoming) and any(
                    g is not None
                    and (not g.requires_grad or root not in _nodes(g.grad_fn))
                    for g, (child, _) in zip(
                        gradients, node.next_functions, strict=True
                    )
                    if leaf in _nodes(child)
                ):
                    dropped.add(type(node).__name__.removesuffix("Backward"))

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
            f"residual {term.name!r}: the backward of {sorted(dropped)} on its path from {shared}, variables without a "
            "time axis, cannot be differentiated, so window= would drop it from the Jacobian without an error; make "
            "that backward differentiable, or give the term an analytic jacobian= (also when that backward returns "
            "a gradient built without the incoming one, such as the zeros of a rounding op)"
        )


def _nodes(root: torch.autograd.graph.Node | None) -> set[torch.autograd.graph.Node]:
    """Every node of the autograd graph at and below ``root``."""
    seen, stack = set(), [root]
    while stack:
        node = stack.pop()
        if node is not None and node not in seen:
            seen.add(node)
            stack.extend(child for child, _ in node.next_functions)
    return seen


def check_jacobian(problem: Problem, x: Values | None = None) -> dict[str, float]:
    """Largest absolute difference between each term's own Jacobian route and plain autodiff.

    Checks every residual term that has an analytic ``jacobian`` or a ``window`` and every constraint term that
    has a ``jacobian``; the reference differentiates the same term row by row with no assumption. Returns
    ``{term name: error}`` measured on ``H`` and ``g``, relative to the largest entry of ``H`` (a constraint term: on
    its rows, relative to their largest entry).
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
            errors[term.name] = (
                float((rows_a.jacobian - rows_b.jacobian).abs().max()) / scale
            )
            continue
        H_a = normal_a.H if isinstance(normal_a, Normal) else normal_a.dense()
        H_b = normal_b.H if isinstance(normal_b, Normal) else normal_b.dense()
        scale = max(float(H_b.abs().max()), 1e-300)
        errors[term.name] = (
            max(
                float((H_a - H_b).abs().max()),
                float((normal_a.g - normal_b.g).abs().max()),
            )
            / scale
        )
    return errors


__all__ = [
    "Rows",
    "check_jacobian",
    "free_mask",
    "gradient",
    "linearize",
    "require_twice_differentiable",
]
