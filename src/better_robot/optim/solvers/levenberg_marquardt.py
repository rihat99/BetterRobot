"""`LevenbergMarquardt`: Gauss-Newton steps damped per problem.

A step is taken where it lowers the loss.
"""

from __future__ import annotations

from typing import Any, final, override

import torch

from ...exceptions import ArgumentError
from ..linearization import linearize
from ..problem import Problem
from .base import (
    Solver,
    State,
    cost_only,
    nielsen,
    no_step,
    select,
    selected_fields,
    selected_terms,
    tolerances,
)


@final
class LevenbergMarquardt(Solver):
    """Levenberg-Marquardt with per-problem damping and Marquardt scaling.

    The damping follows Nielsen's update. A problem is done when its gradient is below
    `gradient_tolerance`, an accepted step changes the loss by less than
    `loss_tolerance` (relative) or the variables by less than `step_tolerance`, or its
    damping has reached the maximum (no step is accepted any more). A tolerance left at
    None takes a default the dtype can resolve: `1e-8, 1e-12, 1e-10` in float64, and
    `1e-7, 0, 0` otherwise.

    Args:
        damping: Initial damping, at least 0.
        gradient_tolerance: Bound on the largest gradient entry, or None.
        loss_tolerance: Relative bound on the loss change of an accepted step, or None.
        step_tolerance: Bound on the largest entry of an accepted step, or None.

    Raises:
        ArgumentError: A negative `damping`.
    """

    warm_keys = ("damping", "growth")

    def __init__(
        self,
        *,
        damping: float = 1e-3,
        gradient_tolerance: float | None = None,
        loss_tolerance: float | None = None,
        step_tolerance: float | None = None,
    ) -> None:
        if damping < 0:
            raise ArgumentError(f"damping must be at least 0, got {damping}")
        self.damping, self.gradient_tolerance = damping, gradient_tolerance
        self.loss_tolerance, self.step_tolerance = loss_tolerance, step_tolerance

    @override
    def init(self, problem: Problem, x: dict[str, torch.Tensor]) -> State:
        cost_only(problem, self)
        normal, loss, terms, _ = linearize(problem, x)

        # The damping state, then the diagnostics of no step.
        extra: dict[str, Any] = {
            "damping": torch.full_like(loss, self.damping),
            "growth": torch.full_like(loss, 2.0),
        }
        diagnostics = no_step(normal.g, problem.step_bounds(x), loss)
        extra.update(diagnostics, terms=terms, normal=normal)

        return State(
            x=dict(x),
            loss=loss,
            done=torch.zeros_like(loss, dtype=torch.bool),
            solver=type(self),
            extra=extra,
        )

    @override
    def step(self, problem: Problem, state: State) -> State:
        # The damped step of the normal equations at x, within the step bounds.
        normal = state.extra["normal"]
        bounds = problem.step_bounds(state.x)
        if bounds is not None:
            normal = normal.restrict(*bounds)
        delta = normal.solve(state.extra["damping"])

        # The step is taken where it lowers the loss to a finite value.
        with torch.no_grad():
            candidate = problem.retract(state.x, delta)
        normal_new, loss_new, terms_new, _ = linearize(problem, candidate)
        decrease = state.loss - loss_new
        accept = (decrease > 0) & torch.isfinite(loss_new) & ~state.done
        predicted = normal.predicted_decrease(delta)
        new_damping, new_growth = nielsen(state, decrease, predicted, accept, most=1.0)

        # Done on a small gradient, on a small change by an accepted step, or at the
        # largest damping.
        gradient_tolerance, loss_tolerance, step_tolerance = tolerances(
            state.loss.dtype,
            self.gradient_tolerance,
            self.loss_tolerance,
            self.step_tolerance,
        )
        grad_norm = normal.g.abs().amax(-1)
        step_norm = delta.abs().amax(-1)
        small_gradient = grad_norm < gradient_tolerance
        small_change = accept & (
            (decrease <= loss_tolerance * state.loss.abs())
            | (step_norm < step_tolerance)
        )

        return State(
            x=select(accept, candidate, state.x),
            loss=torch.where(accept, loss_new, state.loss),
            done=state.done | small_gradient | small_change | (new_damping >= 1e12),
            solver=type(self),
            iteration=state.iteration + 1,
            extra={
                "damping": new_damping,
                "growth": new_growth,
                "grad_norm": grad_norm,
                "step_norm": torch.where(
                    accept, step_norm, torch.zeros_like(step_norm)
                ),
                "accepted": accept,
                "terms": selected_terms(accept, terms_new, state.extra["terms"]),
                "normal": selected_fields(accept, normal_new, state.extra["normal"]),
            },
        )


__all__ = ["LevenbergMarquardt"]
