"""`TorchOptim`: any `torch.optim` optimizer on the problem's loss."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, final, override

import torch

from ...exceptions import ShapeError
from ..problem import Problem
from .base import Solver, State, cost_only


@final
class TorchOptim(Solver):
    """Any `torch.optim` optimizer, run on the problem's loss.

    The optimizer steps the ambient tensors, and afterwards they are projected onto
    their manifolds and bounds. `State.loss` is the loss before the step (no extra
    evaluation). `extra["terms"]` and `extra["info"]` come from the same, last closure
    evaluation. Adam-like optimizers keep batch elements independent.
    `torch.optim.LBFGS` couples them through its line search and treats the batch as
    one problem.

    Args:
        factory: `factory(params)` builds the optimizer over the list of variable
            tensors, such as
            `TorchOptim(lambda params: torch.optim.Adam(params, lr=1e-2))`.
        scheduler: `scheduler(optimizer)` may return a `torch.optim.lr_scheduler`
            object, or None. Its `step()` is called without arguments once per solver
            step.
    """

    def __init__(
        self,
        factory: Callable[[list[torch.Tensor]], torch.optim.Optimizer],
        *,
        scheduler: Callable[[torch.optim.Optimizer], Any] | None = None,
    ) -> None:
        self.factory, self.scheduler = factory, scheduler

    @override
    def init(self, problem: Problem, x: dict[str, torch.Tensor]) -> State:
        cost_only(problem, self)

        # Detached leaf copies of the variables, which the optimizer steps.
        params = {
            name: value.detach().clone().requires_grad_(True)
            for name, value in x.items()
        }
        optimizer = self.factory(list(params.values()))

        # No loss is known before the first step.
        loss = next(iter(x.values())).new_full(
            (next(iter(x.values())).shape[0],), float("inf")
        )
        extra = {"params": params, "optimizer": optimizer}
        if self.scheduler is not None:
            extra["scheduler"] = self.scheduler(optimizer)

        return State(
            x=params,
            loss=loss,
            done=torch.zeros_like(loss, dtype=torch.bool),
            solver=type(self),
            extra=extra,
        )

    @override
    def step(self, problem: Problem, state: State) -> State:
        params = state.extra["params"]
        optimizer = state.extra["optimizer"]

        # The closure keeps the loss, terms and info of its last evaluation.
        last = {}

        def closure() -> torch.Tensor:
            optimizer.zero_grad()
            loss, terms, info = problem.evaluate(params)
            total = loss.sum()
            total.backward()
            self._mask_gradients(problem, params)

            last.update(
                loss=loss.detach(),
                terms={name: value.detach() for name, value in terms.items()},
                info=info,
            )
            return total

        optimizer.step(closure)
        if self.scheduler is not None:
            state.extra["scheduler"].step()

        # Project the stepped tensors onto their manifolds and bounds, in place.
        with torch.no_grad():
            for name, value in problem.project(params).items():
                params[name].copy_(value)
        current = {name: value.detach().clone() for name, value in params.items()}
        extra = {**state.extra, "terms": last["terms"], "info": last["info"]}

        return State(
            x=current,
            loss=last["loss"],
            done=state.done,
            solver=type(self),
            iteration=state.iteration + 1,
            extra=extra,
        )

    @staticmethod
    def _mask_gradients(problem: Problem, params: dict[str, torch.Tensor]) -> None:
        """Multiply the gradient of each variable by its free mask, in place.

        Raises:
            ShapeError: A free mask whose tangent coordinates are not the variable's
                ambient coordinates.
        """
        for name, mask in (problem.free or {}).items():
            gradient = params[name].grad
            if gradient is None:
                continue
            if gradient.shape[1:].numel() != mask.shape[-1]:
                raise ShapeError(
                    f"free mask of {name!r} is in tangent coordinates "
                    f"({mask.shape[-1]}) but the variable has "
                    f"{gradient.shape[1:].numel()} ambient coordinates; "
                    f"use a second-order solver for this phase"
                )

            gradient.mul_(
                mask.to(gradient.dtype).reshape(-1, *gradient.shape[1:])
                if mask.ndim == 2
                else mask.to(gradient.dtype).reshape(gradient.shape[1:])
            )


__all__ = ["TorchOptim"]
