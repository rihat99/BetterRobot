"""`GaussNewton`: the full step of the linearized problem.

The step is taken wherever its loss is finite.
"""

from __future__ import annotations

from typing import final, override

import torch

from ...exceptions import ArgumentError
from ..linearization import linearize
from ..problem import Problem
from .base import (
    Solver,
    State,
    cost_only,
    no_step,
    select,
    selected_fields,
    selected_terms,
    tolerances,
)


@final
class GaussNewton(Solver):
    """Gauss-Newton: the full step of the linearized problem.

    Args:
        damping: Fixed damping of the step, at least 0.
        gradient_tolerance: A problem is done when its largest gradient entry falls
            below this. None takes a value the dtype can resolve.
        step_tolerance: A problem is done when the largest entry of its step falls
            below this. None takes a value the dtype can resolve.

    Raises:
        ArgumentError: A negative `damping`.
    """

    def __init__(
        self,
        *,
        damping: float = 0.0,
        gradient_tolerance: float | None = None,
        step_tolerance: float | None = None,
    ) -> None:
        if damping < 0:
            raise ArgumentError(f"damping must be at least 0, got {damping}")
        self.damping, self.gradient_tolerance, self.step_tolerance = (
            damping,
            gradient_tolerance,
            step_tolerance,
        )

    @override
    def init(self, problem: Problem, x: dict[str, torch.Tensor]) -> State:
        cost_only(problem, self)
        normal, loss, terms, _ = linearize(problem, x)

        return State(
            x=dict(x),
            loss=loss,
            done=torch.zeros_like(loss, dtype=torch.bool),
            solver=type(self),
            extra={
                **no_step(normal.g, problem.step_bounds(x), loss),
                "terms": terms,
                "normal": normal,
            },
        )

    @override
    def step(self, problem: Problem, state: State) -> State:
        # The full step of the normal equations at x, within the step bounds.
        normal = state.extra["normal"]
        bounds = problem.step_bounds(state.x)
        if bounds is not None:
            normal = normal.restrict(*bounds)
        delta = normal.solve(self.damping)

        # The step is taken wherever the new loss is finite.
        with torch.no_grad():
            candidate = problem.retract(state.x, delta)
        normal_new, loss_new, terms_new, _ = linearize(problem, candidate)
        move = torch.isfinite(loss_new) & ~state.done

        # Done on a small gradient or a small step.
        gradient_tolerance, _, step_tolerance = tolerances(
            state.loss.dtype, self.gradient_tolerance, None, self.step_tolerance
        )
        grad_norm = normal.g.abs().amax(-1)
        step_norm = delta.abs().amax(-1)
        done = (
            state.done | (grad_norm < gradient_tolerance) | (step_norm < step_tolerance)
        )

        return State(
            x=select(move, candidate, state.x),
            loss=torch.where(move, loss_new, state.loss),
            done=done,
            solver=type(self),
            iteration=state.iteration + 1,
            extra={
                "grad_norm": grad_norm,
                "step_norm": torch.where(move, step_norm, torch.zeros_like(step_norm)),
                "accepted": move,
                "terms": selected_terms(move, terms_new, state.extra["terms"]),
                "normal": selected_fields(move, normal_new, state.extra["normal"]),
            },
        )


__all__ = ["GaussNewton"]
