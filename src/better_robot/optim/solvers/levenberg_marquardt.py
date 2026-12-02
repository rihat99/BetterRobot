"""`LevenbergMarquardt`: Gauss-Newton steps damped per problem, taken where they lower the loss."""

from __future__ import annotations

from typing import Any, final, override

import torch

from ...exceptions import ArgumentError
from ..linearization import linearize
from ..problem import Problem
from .base import Solver, State, cost_only, no_step, select, selected_fields, selected_terms, tolerances


@final
class LevenbergMarquardt(Solver):
    """Levenberg-Marquardt with per-problem damping (Nielsen update) and Marquardt scaling.

    A problem is done when its gradient is below ``gradient_tolerance``, an accepted step changes the loss
    by less than ``loss_tolerance`` (relative) or the variables by less than ``step_tolerance``, or its
    damping has reached the maximum (no step is accepted any more). ``damping`` is the initial damping.
    ``gradient_tolerance`` bounds the largest gradient entry; a tolerance left at ``None`` takes a default the
    dtype can resolve (``1e-8, 1e-12, 1e-10`` in float64, ``1e-7, 0, 0`` otherwise).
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
        extra: dict[str, Any] = {"damping": torch.full_like(loss, self.damping), "growth": torch.full_like(loss, 2.0)}
        extra.update(no_step(normal.g, problem.step_bounds(x), loss), terms=terms, normal=normal)
        return State(
            x=dict(x), loss=loss, done=torch.zeros_like(loss, dtype=torch.bool), solver=type(self), extra=extra
        )

    @override
    def step(self, problem: Problem, state: State) -> State:
        damping, growth, normal = state.extra["damping"], state.extra["growth"], state.extra["normal"]
        bounds = problem.step_bounds(state.x)
        if bounds is not None:
            normal = normal.restrict(*bounds)
        delta = normal.solve(damping)
        with torch.no_grad():
            candidate = problem.retract(state.x, delta)
        normal_new, loss_new, terms_new, _ = linearize(problem, candidate)
        decrease = state.loss - loss_new
        accept = (decrease > 0) & torch.isfinite(loss_new) & ~state.done
        ratio = decrease / normal.predicted_decrease(delta).clamp_min(1e-30)
        shrink = (1.0 - (2.0 * ratio - 1.0) ** 3).clamp(min=1.0 / 3.0, max=1.0)
        # A done problem keeps its damping and growth, so a warm start from it does not begin at a limit.
        new_damping = (damping * torch.where(accept, shrink, torch.where(state.done, 1.0, growth))).clamp(1e-12, 1e12)
        new_growth = torch.where(accept, 2.0, torch.where(state.done, growth, growth * 2.0))
        gradient_tolerance, loss_tolerance, step_tolerance = tolerances(
            state.loss.dtype, self.gradient_tolerance, self.loss_tolerance, self.step_tolerance
        )
        grad_norm, step_norm = normal.g.abs().amax(-1), delta.abs().amax(-1)
        small_gradient = grad_norm < gradient_tolerance
        small_change = accept & ((decrease <= loss_tolerance * state.loss.abs()) | (step_norm < step_tolerance))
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
                "step_norm": torch.where(accept, step_norm, torch.zeros_like(step_norm)),
                "accepted": accept,
                "terms": selected_terms(accept, terms_new, state.extra["terms"]),
                "normal": selected_fields(accept, normal_new, state.extra["normal"]),
            },
        )


__all__ = ["LevenbergMarquardt"]
