"""`LBFGS`: batched L-BFGS in tangent coordinates.

Each problem has its own backtracking line search.
"""

from __future__ import annotations

from typing import Any, final, override

import torch

from ...exceptions import ArgumentError
from ..problem import Problem
from .base import (
    Solver,
    State,
    cost_only,
    projected,
    select,
    selected_terms,
    tolerances,
    unblocked,
)


@final
class LBFGS(Solver):
    """Batched L-BFGS in tangent coordinates.

    Each problem has its own history and backtracking line search. Every step tries
    the step sizes 1, ½, ¼, ... (at most `line_search` of them), and each problem takes
    the largest one that satisfies the Armijo condition on the step actually taken. The
    search stops as soon as every problem has its step, with one host read per trial.
    With `stop_search=False` it runs all `line_search` trials and reads nothing: the
    same steps at more evaluations.

    The first trial is evaluated with its gradient. When every problem takes it, that
    is the step's only evaluation, and otherwise the gradient is evaluated again at the
    new points. The plain gradient step (no history yet) has length `1 / |g|_1`, a
    guess: a stiff term that adds curvature but little gradient (a residual near zero)
    can need 10 or more halvings of it.

    With bounds, a coordinate held by an active bound that the gradient pushes against
    does not move, and every step is clipped to the bounds. A problem that finds no
    step keeps its variables and drops its history. When that happens on a plain
    gradient step (no history to drop) it is done, as every later step would repeat
    the same search.

    Args:
        history: Number of stored curvature pairs.
        line_search: Most trials per step, at least 1.
        armijo: Sufficient-decrease constant.
        gradient_tolerance: Bound on the largest gradient entry. None takes the dtype
            default, as for LM.
        stop_search: Stop the line search once every problem has its step.

    Raises:
        ArgumentError: A `line_search` below 1.
    """

    warm_keys = ("s", "y", "rho")

    def __init__(
        self,
        *,
        history: int = 10,
        line_search: int = 20,
        armijo: float = 1e-4,
        gradient_tolerance: float | None = None,
        stop_search: bool = True,
    ) -> None:
        if line_search < 1:
            raise ArgumentError(f"line_search must be at least 1, got {line_search}")
        self.history, self.line_search, self.armijo = history, line_search, armijo
        self.gradient_tolerance, self.stop_search = gradient_tolerance, stop_search

    @override
    def init(self, problem: Problem, x: dict[str, torch.Tensor]) -> State:
        cost_only(problem, self)
        loss, g, terms = problem.gradient(x)

        # Empty curvature pairs: a slot with rho 0 drops out of the two-loop recursion.
        memory = g.new_zeros(g.shape[0], self.history, g.shape[1])
        extra = {
            "g": g,
            "s": memory,
            "y": memory.clone(),
            "rho": g.new_zeros(g.shape[0], self.history),
            "terms": terms,
        }

        return State(
            x=dict(x),
            loss=loss,
            done=torch.zeros_like(loss, dtype=torch.bool),
            solver=type(self),
            extra=extra,
        )

    def _direction(
        self, g: torch.Tensor, s: torch.Tensor, y: torch.Tensor, rho: torch.Tensor
    ) -> torch.Tensor:
        """Return the L-BFGS direction by the two-loop recursion.

        Slots with `rho == 0` are empty and drop out.

        Args:
            g: (B, n) gradient.
            s: (B, history, n) stored steps.
            y: (B, history, n) stored gradient changes.
            rho: (B, history) inverse curvatures `1 / (s · y)`, 0 in an empty slot.

        Returns:
            (B, n) direction.
        """
        # The first loop runs from the newest pair to the oldest.
        q = g.clone()
        alphas = []
        for i in reversed(range(self.history)):
            alpha = rho[:, i] * (s[:, i] * q).sum(-1)
            q = q - alpha.unsqueeze(-1) * y[:, i]
            alphas.append(alpha)

        # The initial Hessian scale `s · y / y · y` of the newest pair, 1 without one.
        newest = self.history - 1
        curvature = (y[:, newest] * y[:, newest]).sum(-1)
        gamma = torch.where(
            rho[:, newest] > 0,
            (s[:, newest] * y[:, newest]).sum(-1) / curvature.clamp_min(1e-30),
            1.0,
        )

        # The second loop runs from the oldest pair to the newest.
        r = gamma.unsqueeze(-1) * q
        for i, alpha in zip(range(self.history), reversed(alphas)):
            beta = rho[:, i] * (y[:, i] * r).sum(-1)
            r = r + (alpha - beta).unsqueeze(-1) * s[:, i]
        return -r

    @override
    def step(self, problem: Problem, state: State) -> State:
        g, s, y, rho = (state.extra[key] for key in ("g", "s", "y", "rho"))
        bounds = problem.step_bounds(state.x)

        # The direction. Coordinates held by a bound stay put, and an uphill direction
        # falls back to the gradient step.
        free = unblocked(g, bounds)
        g = g * free
        direction = self._direction(g, s, y, rho) * free
        slope = (g * direction).sum(-1)
        uphill = slope >= 0
        direction = torch.where(uphill.unsqueeze(-1), -g, direction)

        # No curvature yet: scale the gradient step.
        first_step = (rho[:, -1] == 0) | uphill
        scale = torch.where(first_step, 1.0 / g.abs().sum(-1).clamp_min(1.0), 1.0)

        # The line search keeps the best point of each problem. `g_first` is the
        # gradient at the first trial's points, while no later trial has run.
        best_x, best_loss, best_step, best_terms = (
            state.x,
            state.loss,
            torch.zeros_like(g),
            state.extra["terms"],
        )
        found = torch.zeros_like(state.done)
        g_first = None

        with torch.no_grad():
            for trial in range(self.line_search):
                # The trial step, clipped to the bounds.
                step = direction * (scale * 0.5**trial).unsqueeze(-1)
                if bounds is not None:
                    step = torch.minimum(torch.maximum(step, bounds[0]), bounds[1])
                candidate = problem.retract(state.x, step)

                # The first trial is usually accepted: its gradient is then the one at
                # the new point.
                if trial == 0:
                    loss, g_first, terms = problem.gradient(candidate)
                else:
                    loss, terms, _ = problem.evaluate(candidate)
                    g_first = None

                # Armijo on the step actually taken. A bound may have shortened it, even
                # into a direction whose linear model rises (slope > 0). The clamp then
                # asks for no increase at all.
                slope = (g * step).sum(-1).clamp_max(0.0)
                ok = (
                    (loss <= state.loss + self.armijo * slope)
                    & torch.isfinite(loss)
                    & ~found
                )
                ok &= ~state.done

                # A problem takes the first trial that passes, its largest step.
                best_x = select(ok, candidate, best_x)
                best_loss = torch.where(ok, loss, best_loss)
                best_step = torch.where(ok.unsqueeze(-1), step, best_step)
                best_terms = selected_terms(ok, terms, best_terms)
                found |= ok
                if self.stop_search and bool(  # bench-ok: later trials change nothing
                    (found | state.done).all()
                ):
                    break

        # A problem may have taken a later trial: evaluate the gradient at the new
        # points.
        if g_first is None:
            _, g_new, _ = problem.gradient(best_x)
        else:
            # Every problem kept its start point or took the first trial.
            g_new = torch.where(found.unsqueeze(-1), g_first, state.extra["g"])

        # Push the new curvature pair where its curvature is positive enough.
        change = g_new - state.extra["g"]
        curvature = (best_step * change).sum(-1)
        keep = found & (curvature > 1e-10 * (change * change).sum(-1))
        pushed = lambda memory, new: torch.cat([memory[:, 1:], new.unsqueeze(1)], dim=1)  # noqa: E731
        s_new = torch.where(keep[:, None, None], pushed(s, best_step), s)
        y_new = torch.where(keep[:, None, None], pushed(y, change), y)
        rho_new = torch.where(
            keep[:, None], pushed(rho, 1.0 / curvature.clamp_min(1e-30)), rho
        )

        # A failed search forgets the history. A done problem searched nothing and
        # keeps its pairs.
        rho_new = torch.where(
            (found | state.done)[:, None], rho_new, torch.zeros_like(rho_new)
        )

        # Done on a small gradient at the new point, or when a plain gradient step
        # finds no step.
        gradient_tolerance, _, _ = tolerances(
            g.dtype, self.gradient_tolerance, None, None
        )
        grad_norm = projected(g_new, problem.step_bounds(best_x)).abs().amax(-1)
        done = state.done | (grad_norm < gradient_tolerance) | (first_step & ~found)

        extra: dict[str, Any] = {
            "g": g_new,
            "s": s_new,
            "y": y_new,
            "rho": rho_new,
            "grad_norm": grad_norm,
        }
        extra.update(
            step_norm=best_step.abs().amax(-1), accepted=found, terms=best_terms
        )

        return State(
            x=best_x,
            loss=best_loss,
            done=done,
            solver=type(self),
            iteration=state.iteration + 1,
            extra=extra,
        )


__all__ = ["LBFGS"]
