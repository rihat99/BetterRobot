"""`SequentialQP`, Levenberg-Marquardt whose step is a quadratic program holding the constraint terms, and `track`,
one such program per call."""

from __future__ import annotations

from typing import Any, final, override

import torch

from ...exceptions import ArgumentError, ShapeError
from ..linear import DenseSink, Normal
from ..linearization import Rows, linearize
from ..problem import Problem
from ..qp import QPSolution, solve_qp
from .base import (
    Solver,
    State,
    nielsen,
    select,
    selected_fields,
    selected_terms,
    tolerances,
)


@final
class SequentialQP(Solver):
    """Sequential quadratic programming: Levenberg-Marquardt whose step is a quadratic program with the problem's
    constraint terms and bounds as rows, solved by `solve_qp`.

    Each step minimizes the damped Gauss-Newton model of the loss subject to the constraint terms linearized at
    the iterate: a term held to ``lower <= value <= upper`` gives the rows ``gain · (lower - value) <= J · delta <=
    gain · (upper - value)``, so a step uses at most ``gain`` of a row's distance to its bound and repairs ``gain``
    of a violation (1 is the plain linearization, smaller keeps a reserve for the curvature the rows do not see);
    the problem's bounds are a box on the step. The quadratic program starts from the solution of the last one
    (``State.extra["qp"]``, also kept by a warm start), so the row count must stay fixed between steps.

    A step is taken where it lowers the merit: the loss plus the constraint terms' summed violation times a price
    (the step's largest multiplier, capped by two prices that redundant rows do not inflate). The damping follows the
    ratio of that decrease to the one the program predicted by Nielsen's rule, also on a step that is taken: it
    stands in for the curvature of the constraint terms, which the rows do not carry. The step is also scaled back
    to a radius on its largest entry, which a taken step doubles and a refused one shrinks once the damping has
    reached 1; there is none at first.

    The iterate may leave a curved constraint by what its rows do not see, and later steps bring it back.
    ``State.x`` is the last iterate that was within ``tolerance`` of every bound (in the terms' own units) or,
    before any was, the closest one: a solve started within ``tolerance`` returns a point within it after any
    number of steps. ``State.loss``, ``State.extra["violation"]`` and the ``violation`` diagnostic describe that
    point; the iterate and its loss are ``State.extra["iterate"]``, and ``normal`` and ``rows`` are linearized
    there. A problem is done once its iterate is within ``tolerance`` and either the gradient of the loss plus the
    rows' multipliers has no entry over ``gradient_tolerance`` or a step it took had none over ``step_tolerance``
    (LM's defaults; LM's test on the loss decrease has no place here, the merit being flat along a step that only
    repairs a row), or when its damping has reached the maximum or its radius the minimum.

    The normal equations must be dense (``Problem(dense=True)`` for a ``time=`` problem), and the problem needs a
    constraint term or bounds: without either, use `LevenbergMarquardt`.
    """

    warm_keys = ("damping", "growth", "radius", "qp")

    def __init__(
        self,
        *,
        damping: float = 1e-3,
        gain: float = 0.5,
        tolerance: float = 1e-4,
        gradient_tolerance: float | None = None,
        step_tolerance: float | None = None,
    ) -> None:
        if damping < 0:
            raise ArgumentError(f"damping must be at least 0, got {damping}")
        if not 0 < gain <= 1:
            raise ArgumentError(f"gain must be in (0, 1], got {gain}")
        if tolerance <= 0:
            raise ArgumentError(f"tolerance must be above 0, got {tolerance}")
        self.damping, self.gain, self.tolerance = damping, gain, tolerance
        self.gradient_tolerance, self.step_tolerance = (
            gradient_tolerance,
            step_tolerance,
        )

    @override
    def init(self, problem: Problem, x: dict[str, torch.Tensor]) -> State:
        normal, loss, terms, rows = linearize(problem, x)
        if not isinstance(normal, Normal):
            raise ArgumentError(
                "SequentialQP takes dense normal equations; build the problem with dense=True"
            )
        if rows is None and not problem.bounds:
            raise ArgumentError(
                "SequentialQP holds constraint terms and bounds, and the problem has neither; use LevenbergMarquardt"
            )
        damping = torch.full_like(loss, self.damping)
        matrix, lower, upper = _program(problem, x, rows, self.gain, 1.0)
        # The first program is solved here, cold: a first state then has every key of a stepped one.
        solution = solve_qp(
            _damped(normal, damping), normal.g, rows=matrix, lower=lower, upper=upper
        )
        extra: dict[str, Any] = {
            "damping": damping,
            "growth": torch.full_like(loss, 2.0),
            "radius": torch.full_like(loss, torch.inf),
            "grad_norm": (normal.g + (solution.dual.unsqueeze(-2) @ matrix).squeeze(-2))
            .abs()
            .amax(-1),
            "step_norm": torch.zeros_like(loss),
            "accepted": torch.zeros_like(loss, dtype=torch.bool),
            "violation": torch.zeros_like(loss) if rows is None else rows.violation,
            "terms": terms,
            "normal": normal,
            "rows": rows,
            "qp": solution,
            "iterate": (dict(x), loss),
        }
        return State(
            x=dict(x),
            loss=loss,
            done=torch.zeros_like(loss, dtype=torch.bool),
            solver=type(self),
            extra=extra,
        )

    @override
    def step(self, problem: Problem, state: State) -> State:
        damping, radius, normal, rows = (
            state.extra[key] for key in ("damping", "radius", "normal", "rows")
        )
        point, point_loss = state.extra["iterate"]
        matrix, lower, upper = _program(problem, point, rows, self.gain, 1.0)
        solution = solve_qp(
            _damped(normal, damping),
            normal.g,
            rows=matrix,
            lower=lower,
            upper=upper,
            warm=state.extra["qp"],
        )
        # The radius scales the program's step back and leaves the program alone: a shorter step along it still
        # descends the program's convex model, and a box of the radius in the program makes its solutions inexact.
        length = solution.x.abs().amax(-1)
        tiny = torch.finfo(length.dtype).tiny
        delta = solution.x * (radius / length.clamp_min(tiny)).clamp(max=1.0).unsqueeze(
            -1
        )
        step_norm = delta.abs().amax(-1)
        with torch.no_grad():
            candidate = problem.retract(point, delta)
        normal_new, loss_new, terms_new, rows_new = linearize(problem, candidate)
        decrease, predicted = point_loss - loss_new, normal.predicted_decrease(delta)
        violation = violation_new = torch.zeros_like(loss_new)
        if rows is not None and rows_new is not None:
            dual = solution.dual[:, : rows.value.shape[1]]
            excess = _excess(rows, rows.value)
            linear = rows.value + (rows.jacobian @ delta.unsqueeze(-1)).squeeze(-1)
            repair = excess - _excess(rows, linear)
            # Two prices of a unit of violation that multipliers drifting apart on redundant rows do not raise:
            # the share of the multipliers' pull along a row, and what the step's repair costs the loss model.
            pull = (
                (rows.jacobian @ (dual.unsqueeze(-2) @ rows.jacobian).transpose(-1, -2))
                .squeeze(-1)
                .abs()
            )
            along = torch.where(
                dual != 0, pull / rows.jacobian.square().sum(-1).clamp_min(tiny), 0.0
            ).amax(-1)
            steering = torch.where(
                repair > 0,
                (-predicted).clamp_min(0.0) / (0.9 * repair).clamp_min(tiny),
                0.0,
            )
            penalty = torch.minimum(dual.abs().amax(-1), torch.maximum(along, steering))
            decrease = decrease + penalty * (excess - _excess(rows_new, rows_new.value))
            predicted = predicted + penalty * repair
            violation, violation_new = rows.violation, rows_new.violation
        accept = (decrease > 0) & ~state.done
        # Nielsen's factor whole: a taken step whose ratio is under a half raises the damping.
        new_damping, new_growth = nielsen(state, decrease, predicted, accept, most=2.0)
        # Below a damping of 1 a refusal is the damping's to answer, and the radius stays. Past it a refused step
        # leaves its length, and a quarter of it where the damping cannot shorten it: the step was already cut to
        # the radius, or it is no shorter than the last one refused.
        stiff = damping >= 1.0
        forced = (length > radius) | (stiff & (step_norm >= 0.9 * radius))
        refused = torch.where(
            forced, 0.25 * step_norm, torch.where(stiff, step_norm, radius)
        )
        new_radius = torch.where(accept, 2.0 * radius, refused)
        # A done problem keeps its radius (and, in `nielsen`, its damping and growth): a warm start begins at no limit.
        new_radius = torch.where(state.done, radius, new_radius.clamp_min(1e-12))
        gradient_tolerance, _, step_tolerance = tolerances(
            state.loss.dtype, self.gradient_tolerance, None, self.step_tolerance
        )
        grad_norm = (
            (normal.g + (solution.dual.unsqueeze(-2) @ matrix).squeeze(-2))
            .abs()
            .amax(-1)
        )
        inside = torch.where(accept, violation_new, violation) <= self.tolerance
        settled = inside & (
            (grad_norm < gradient_tolerance) | (accept & (step_norm < step_tolerance))
        )
        reported = state.extra["violation"]
        # State.x follows the iterate while it is within the tolerance, or closer to the bounds than any before.
        report = accept & (violation_new <= reported.clamp_min(self.tolerance))
        return State(
            x=select(report, candidate, state.x),
            loss=torch.where(report, loss_new, state.loss),
            done=state.done | settled | (new_damping >= 1e12) | (new_radius <= 1e-12),
            solver=type(self),
            iteration=state.iteration + 1,
            extra={
                "damping": new_damping,
                "growth": new_growth,
                "radius": new_radius,
                "grad_norm": grad_norm,
                "step_norm": torch.where(
                    accept, step_norm, torch.zeros_like(step_norm)
                ),
                "accepted": accept,
                "violation": torch.where(report, violation_new, reported),
                "terms": selected_terms(report, terms_new, state.extra["terms"]),
                "normal": selected_fields(accept, normal_new, normal),
                "rows": None
                if rows is None or rows_new is None
                else selected_fields(accept, rows_new, rows),
                "qp": solution,
                "iterate": (
                    select(accept, candidate, point),
                    torch.where(accept, loss_new, point_loss),
                ),
            },
        )


def track(
    problem: Problem,
    x: dict[str, torch.Tensor],
    *,
    step: float | torch.Tensor,
    warm: QPSolution | None = None,
    gain: float = 0.5,
    damping: float = 1e-3,
    iterations: int = 20,
) -> tuple[dict[str, torch.Tensor], QPSolution]:
    """One step of differential inverse kinematics: ``x`` moved toward the problem's targets under its constraint
    terms and bounds, by one quadratic program. Returns the new point and the program's solution; pass that back as
    ``warm=`` on the next call (it is all the state a loop carries).

    ``x`` holds one ``(B, *event)`` tensor per variable. The step ``delta`` minimizes ``½ deltaᵀ(H + damping·I) delta
    + gᵀdelta``, the Gauss-Newton model of the cost terms at ``x`` (``H``, ``g`` of `Problem.linearize`) with
    ``damping`` on its diagonal, subject to the rows of `SequentialQP` at ``gain``: a constraint term held to ``lower
    <= value <= upper`` gives ``gain · (lower - value) <= J · delta <= gain · (upper - value)``, and the problem's
    bounds give the box ``gain · (lower - x) <= delta <= gain · (upper - x)``. So a row's distance to its bound
    shrinks by at most ``1 - gain`` per call (a discrete barrier: exact for rows linear in ``x``, such as the bounds,
    and up to the curvature the rows do not see for the others), and a violation is repaired at the same rate.
    ``step``, a positive number or ``(N,)`` of them, bounds every entry of ``delta`` (a robot's velocity limits times
    the time step); it has no default, because the curved rows hold only for small steps. The retraction clamps to
    the bounds, as in every solver: a start outside them is back inside after one call, whatever ``step``. The
    damping is added as a multiple of the identity, so ``H + damping·I`` stays positive definite where the targets'
    Jacobian loses rank and on coordinates no cost term reads; it shortens every step and moves no fixed point.

    Unlike `SequentialQP` nothing is accepted or refused: a step is taken every call, with its rows elastic as in
    `solve_qp`, and the program's step may not be its exact solution (``solution.exact`` unset). Two things keep
    such a step on the rows. The program holds each constraint row with a reserve: a tenth of what a step as long
    as the last program's (``warm.x``; none on a first call) can change that row by, never more than half the
    row's own width. A point that moves along a row keeps that reserve over ``gain`` short of it; one that comes to
    rest closes in on the row itself. And the step taken is the program's clamped to the box, moved the least
    distance that puts it back on the rows it leaves (among the coordinates the box leaves free), then scaled back
    until it leaves no row by more than 1e-6 in that row's unit and takes no violated row further out. So
    ``solution.x`` is the program's step and the new point carries the step taken. The scale-back shortens a step
    to nothing where the rows leave it no direction: rows in conflict, or a program still far from solved; the next
    calls go on solving it from ``warm``. ``iterations`` goes to `solve_qp`: more per call make more of its steps
    exact where many rows press at once.
    The targets move between calls through ``problem.with_(data=...)``; the rows must keep their count (``closest=``)
    so that ``warm`` fits. The problem needs dense normal equations. One evaluation, one `solve_qp` and one
    retraction per call, with no read back to the host.
    """
    if not 0 < gain <= 1:
        raise ArgumentError(f"gain must be in (0, 1], got {gain}")
    if damping < 0:
        raise ArgumentError(f"damping must be at least 0, got {damping}")
    if isinstance(step, torch.Tensor):
        if step.shape not in ((), (problem.tangent_dim,)):
            raise ShapeError(
                f"step must be a number or have shape ({problem.tangent_dim},), got {tuple(step.shape)}"
            )
    elif (  # bench-ok: a Python number on this branch; a tensor's values are not scanned
        step <= 0
    ):
        raise ArgumentError(f"step must be positive, got {step}")
    normal, _, _, rows = linearize(problem, x)
    if not isinstance(normal, Normal):
        raise ArgumentError(
            "track takes dense normal equations; build the problem with dense=True"
        )
    matrix, lower, upper = _program(problem, x, rows, gain, gain, step)
    count = 0 if rows is None else rows.value.shape[1]
    travel = 0.0 if warm is None else warm.x.abs().unsqueeze(-2)
    reach = (matrix[:, :count].abs() * travel).sum(-1)
    reserve = torch.minimum(_RESERVE * reach, (upper[:, :count] - lower[:, :count]) / 2)
    diagonal = torch.full_like(normal.g, damping)
    solution = solve_qp(
        normal.H + torch.diag_embed(diagonal),
        normal.g,
        rows=matrix,
        lower=torch.cat((lower[:, :count] + reserve, lower[:, count:]), dim=1),
        upper=torch.cat((upper[:, :count] - reserve, upper[:, count:]), dim=1),
        iterations=iterations,
        warm=warm,
    )
    delta = _held(solution.x, matrix, lower, upper, count)
    with torch.no_grad():
        return problem.retract(x, delta), solution


def _held(
    delta: torch.Tensor,
    matrix: torch.Tensor,
    lower: torch.Tensor,
    upper: torch.Tensor,
    count: int,
) -> torch.Tensor:
    """``delta: (B, N)`` clamped to the box rows (the rows after the first ``count``), moved back onto the first
    ``count`` rows it leaves and scaled back so that it leaves none of them by more than `_SLACK`, nor takes a
    violated one further out."""
    box_low, box_high = lower[:, count:], upper[:, count:]
    delta = torch.clamp(delta, box_low, box_high)
    if count:
        rows = matrix[:, :count]
        low, high = lower[:, :count].clamp(max=0.0), upper[:, :count].clamp(min=0.0)
        value = (rows @ delta.unsqueeze(-1)).squeeze(-1)
        excess = value - torch.clamp(value, low, high)
        # The least change of delta that takes the excess off the rows it leaves, among the coordinates that the
        # box does not hold against it: scaling alone would give up the whole step for one row left by a hair.
        left = rows * (excess != 0).unsqueeze(-1)
        columns = torch.arange(left.shape[-1], device=left.device)[None]
        sink = DenseSink(left, left.shape[0], left.shape[-1])
        sink.add(columns, columns, (left.mT @ left).unsqueeze(1), shared=(False, False))
        back = sink.finish((excess.unsqueeze(-2) @ left).squeeze(-2))
        delta = delta + back.restrict(box_low - delta, box_high - delta).solve()
        value = (rows @ delta.unsqueeze(-1)).squeeze(-1)
        low, high = low - _SLACK, high + _SLACK
        ratio = torch.where(
            value > high, high / value, torch.where(value < low, low / value, 1.0)
        )
        delta = delta * ratio.amin(-1, keepdim=True)
    return delta


_SLACK = 1e-6  # how far the step of `track` may leave a row that held at its start, in the row's unit
_RESERVE = 0.1  # share of what the last step could change a row by that the program of `track` keeps short of its bound


def _program(
    problem: Problem,
    x: dict[str, torch.Tensor],
    rows: Rows | None,
    gain: float,
    box: float,
    step: float | torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Rows ``(B, M, N)`` and bounds ``(B, M), (B, M)`` of a step from ``x``: the constraint terms at ``gain``, then
    the box of the problem's bounds at ``box``, clamped to ``±step`` (a number or ``(N,)``)."""
    matrices, lowers, uppers = [], [], []
    if rows is not None:
        matrices.append(rows.jacobian)
        lowers.append(gain * (rows.lower - rows.value))
        uppers.append(gain * (rows.upper - rows.value))
    bounds = problem.step_bounds(x)
    if bounds is None and step is not None:
        first = next(iter(x.values()))
        infinite = first.new_full((first.shape[0], problem.tangent_dim), torch.inf)
        bounds = (-infinite, infinite)
    if bounds is not None:
        low, high = bounds if box == 1.0 else (box * bounds[0], box * bounds[1])
        # both sides inside ±step, so a box that ``step`` cannot reach still has lower <= upper
        if isinstance(step, torch.Tensor):
            limit = torch.as_tensor(step, dtype=low.dtype, device=low.device)
            low, high = (
                torch.clamp(low, -limit, limit),
                torch.clamp(high, -limit, limit),
            )
        elif (
            step is not None
        ):  # a number clamps as a scalar: a tensor of it is a copy to the device that waits for it
            # torch refuses a scalar beyond the dtype's range; such a step clamps nothing, as inf does.
            bound = step if step <= torch.finfo(low.dtype).max else torch.inf
            low, high = (
                torch.clamp(low, -bound, bound),
                torch.clamp(high, -bound, bound),
            )
        identity = torch.eye(low.shape[-1], dtype=low.dtype, device=low.device)
        matrices.append(identity.expand(low.shape[0], -1, -1))
        lowers.append(low)
        uppers.append(high)
    if not matrices:
        raise ArgumentError(
            "the problem has no constraint term and no bounds, and no step limit was given"
        )
    return (
        torch.cat(matrices, dim=1),
        torch.cat(lowers, dim=1),
        torch.cat(uppers, dim=1),
    )


def _excess(rows: Rows, value: torch.Tensor) -> torch.Tensor:
    """Summed distance of ``value: (B, M)`` from the bounds of ``rows``, ``(B,)``, in the rows' weighted units."""
    return torch.maximum(value - rows.upper, rows.lower - value).clamp_min(0.0).sum(-1)


def _damped(normal: Normal, damping: torch.Tensor) -> torch.Tensor:
    """``H + damping · D``, ``(B, N, N)``, for `solve_qp`. ``D`` is the diagonal of ``H``, and 1 where that is 0 but
    the gradient ``g`` is not: there the model is a slope with no curvature (a scalar term, whose curvature ``H`` leaves
    out), whose step runs to the box unless damped, as `Normal.solve` damps it. Where both are 0 the model is flat and
    the step is the rows' alone, at no cost."""
    diagonal = normal.H.diagonal(dim1=-2, dim2=-1)
    scale = torch.where(
        diagonal > 0, diagonal, normal.g != 0
    )  # the bool promotes to 1.0 or 0.0
    return normal.H + torch.diag_embed(damping.unsqueeze(-1) * scale)


__all__ = ["SequentialQP", "track"]
