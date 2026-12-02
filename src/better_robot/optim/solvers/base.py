"""`Solver`, `State` and the rules that several solvers' steps follow.

Each rule is written once.

- Where a batch element takes no step (it is done, or its step was refused), it keeps
  its variables, loss, per-term losses and normal equations. `select`,
  `selected_terms` and `selected_fields` take the new value only where the step was
  taken.
- The damping of LM and `SequentialQP` follows Nielsen's rule, and a done problem
  keeps its damping and growth: `nielsen`.
- A first state has the diagnostics of a stepped one, for no step: `no_step`.
- A tolerance left at None takes a value the dtype can resolve: `tolerances`.
- A solver that minimizes the loss alone refuses an active constraint term:
  `cost_only`.
- A coordinate held by an active step bound that the gradient pushes against does not
  move: `unblocked`, `projected`.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import KW_ONLY, dataclass, field, fields, replace
from typing import Any, ClassVar, final, override

import torch

from ...exceptions import ArgumentError
from ..evaluation import CONSTRAINTS, active_terms
from ..linear import ArrowNormal, BandedNormal, Normal, blocked
from ..linearization import Rows
from ..problem import Problem


@final
@dataclass(frozen=True)
class State:
    """Optimizer state of a batch of problems.

    After a `step`, `extra` holds the diagnostic keys of `DIAGNOSTICS` that the solver
    computes, each (B,):

    - `grad_norm`: the largest gradient entry before the step.
    - `step_norm`: the largest entry of the step taken, 0 where none was taken.
    - `accepted`: bool, the step moved the variables.
    - `damping`: LM and `SequentialQP` only, the damping for the next step.
    - `violation`: `SequentialQP` only, the largest distance of a constraint term's
      output from its bounds at `x`, in that term's unit, 0 where every constraint
      holds.

    LM, Gauss-Newton and L-BFGS write the first three, and `TorchOptim` writes none.
    `run` stacks them into `Result.diagnostics`. The `init` of LM, Gauss-Newton and
    `SequentialQP` writes them too, for no step: `grad_norm` at `x`, `step_norm` 0,
    `accepted` false. So a first state has the keys of a stepped one, and a compiled
    step serves both with one key. `Solver.warm_keys` names the `extra` entries a warm
    start keeps.

    Every solver also writes `terms`, `{name: (B,)}`: the detached loss of each active
    term from the evaluation that `loss` comes from, so logging needs no second
    forward. `TorchOptim` adds `info`, the `{name: info}` dicts of terms returning
    `(value, info)` (see `Problem.evaluate`). LM, Gauss-Newton and `SequentialQP` keep
    `normal`, the normal equations at `x`. A step linearizes once, at its candidate,
    and that serves the next step where the candidate is taken.

    `SequentialQP` steps an iterate that `x` follows only while it is within the
    solver's tolerance of the constraints. Its `accepted` and `step_norm` are the
    iterate's, and it keeps five entries.

    - `iterate`: the iterate's variables and its loss.
    - `normal`: the normal equations at the iterate.
    - `rows`: the constraint terms linearized at the iterate, None without one.
    - `radius`: the bound on the largest entry of its next step, infinite until a
      refused step sets it.
    - `qp`: the `QPSolution` of its last quadratic program, which starts the next one.

    A state belongs to the problem `init` made it for: `step` it with that problem
    only. A loop that changes the problem's data (a new target each tick) calls `init`
    again, or `run(..., state=)`, which does. Stepping the old state would reuse the
    previous data's `normal`.

    Attributes:
        x: Variables by name, each (B, *event).
        loss: (B,) loss at `x`.
        done: (B,) bool, per-problem convergence.
        solver: The solver kind that made this state. A warm start needs a solver of
            that class.
        iteration: Steps taken so far. It is 0 inside a `Phase.step` hook, whose count
            `run` keeps.
        extra: Solver-owned entries (damping, moments, ...), described above.
    """

    x: dict[str, torch.Tensor] = field(repr=False)
    loss: torch.Tensor = field(repr=False)
    _: KW_ONLY
    done: torch.Tensor = field(repr=False)
    solver: type[Solver]
    iteration: int = 0
    extra: dict[str, Any] = field(default_factory=dict, repr=False)


# The diagnostic keys of `State.extra` that `run` stacks into `Result.diagnostics`.
DIAGNOSTICS = ("grad_norm", "step_norm", "accepted", "damping", "violation")


class Solver(ABC):
    """A solver: an `init` that makes a `State` and a `step` that advances it.

    The two are `init(problem, x) -> State` and `step(problem, state) -> State`, and a
    new solver subclasses this class. `solve` and `run` call `init` once and then
    `step` up to the iteration budget, stopping early once every batch element is done
    (see `Phase.stop_every`). `warm_keys` names the `State.extra` entries a warm start
    (`run(..., state=)`) keeps, and `init` recomputes the rest. Every `State` a solver
    returns names it (`solver=type(self)`) and carries its `warm_keys` entries.

    Attributes:
        warm_keys: The `State.extra` entries a warm start keeps.
    """

    warm_keys: ClassVar[tuple[str, ...]] = ()

    @override
    def __repr__(self) -> str:
        # A setting left at None takes the dtype's default, so only the set ones are
        # printed.
        settings = ", ".join(
            f"{name}={value!r}"
            for name, value in vars(self).items()
            if value is not None
        )
        return f"{type(self).__name__}({settings})"

    @abstractmethod
    def init(self, problem: Problem, x: dict[str, torch.Tensor]) -> State:
        """Return the start state at variables `x`.

        The loss is evaluated, nothing is done, and the solver-owned `extra` is set up.

        Args:
            x: (B, *event) value of each variable, by name.

        Returns:
            The start state.
        """

    @abstractmethod
    def step(self, problem: Problem, state: State) -> State:
        """Take one iteration for every batch element.

        Done or rejected elements keep their values. `problem` is the one `state` was
        made for (see `State`).

        Returns:
            The next state.
        """


def select(
    mask: torch.Tensor, new: dict[str, torch.Tensor], old: dict[str, torch.Tensor]
) -> dict[str, torch.Tensor]:
    """Take `new` where `mask` is true, else `old`, per batch element.

    Args:
        mask: (B,) bool.
        new: (B, ...) tensors by name.
        old: (B, ...) tensors by name, with the names of `new`.

    Returns:
        (B, ...) tensors by name.
    """
    return {
        name: torch.where(mask.reshape(-1, *([1] * (value.ndim - 1))), value, old[name])
        for name, value in new.items()
    }


def selected_fields[Fields: Normal | BandedNormal | ArrowNormal | Rows](
    mask: torch.Tensor, new: Fields, old: Fields
) -> Fields:
    """Select normal equations, or constraint rows, per batch element.

    The result is `new` where `mask` is true, else `old`. The band of an arrow is
    selected too, as one layout.

    Args:
        mask: (B,) bool.

    Returns:
        The selected fields, of the type of `new`.
    """
    changes: dict[str, Any] = {}
    for item in fields(new):
        value = getattr(new, item.name)
        if isinstance(value, torch.Tensor):
            keep = mask.reshape(-1, *([1] * (value.ndim - 1)))
            changes[item.name] = torch.where(keep, value, getattr(old, item.name))
        elif isinstance(value, BandedNormal):
            changes[item.name] = selected_fields(mask, value, getattr(old, item.name))
    return replace(new, **changes)


def selected_terms(
    mask: torch.Tensor, new: dict[str, torch.Tensor], old: dict[str, torch.Tensor]
) -> dict[str, torch.Tensor]:
    """Select per-term losses per batch element.

    Args:
        mask: (B,) bool.
        new: (B,) loss of each term, by name.
        old: (B,) loss of each term, by name.

    Returns:
        (B,) loss of each term, by name: `new` where `mask` is true, else `old`.
    """
    return {name: torch.where(mask, value, old[name]) for name, value in new.items()}


def nielsen(
    state: State,
    decrease: torch.Tensor,
    predicted: torch.Tensor,
    taken: torch.Tensor,
    *,
    most: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the damping and growth after a step, by Nielsen's rule.

    The rule acts on the ratio of the `decrease` of the loss to the `predicted` one.
    Where the step was `taken`, the damping is scaled by `1 - (2 · ratio - 1)³`
    clamped to `[1/3, most]`, and the growth is reset to 2. A `most` of 1 never raises
    the damping on a taken step, and 2 is Nielsen's factor whole. Elsewhere the
    damping is multiplied by the growth and the growth doubles. A done problem keeps
    both, so that a warm start from it does not begin at a limit. The damping stays
    within `[1e-12, 1e12]`.

    Args:
        state: The state before the step, with `extra["damping"]` and
            `extra["growth"]`.
        decrease: (B,) decrease of the loss.
        predicted: (B,) predicted decrease of the loss.
        taken: (B,) bool, true where the step was taken.
        most: Largest factor of the damping on a taken step.

    Returns:
        The (B,) damping and the (B,) growth.
    """
    damping, growth = state.extra["damping"], state.extra["growth"]
    ratio = decrease / predicted.clamp_min(1e-30)
    factor = (1.0 - (2.0 * ratio - 1.0) ** 3).clamp(min=1.0 / 3.0, max=most)

    # A taken step scales the damping by Nielsen's factor. Elsewhere it grows, but a
    # done problem keeps it.
    untaken_scale = torch.where(state.done, 1.0, growth)
    scale = torch.where(taken, factor, untaken_scale)
    new_damping = (damping * scale).clamp(1e-12, 1e12)

    # A taken step resets the growth to 2. Elsewhere it doubles, but a done problem
    # keeps it.
    untaken_growth = torch.where(state.done, growth, growth * 2.0)
    new_growth = torch.where(taken, 2.0, untaken_growth)
    return new_damping, new_growth


def cost_only(problem: Problem, solver: Solver) -> None:
    """Refuse a problem with active constraint terms.

    `solver` minimizes the loss alone.

    Raises:
        ArgumentError: An active constraint term.
    """
    held = [term.name for term in active_terms(problem) if term.kind in CONSTRAINTS]
    if held:
        raise ArgumentError(
            f"{type(solver).__name__} minimizes the loss and holds no constraint term, "
            f"and {held} are active; "
            "solve with SequentialQP, or switch them off with weights"
        )


def tolerances(
    dtype: torch.dtype, gradient: float | None, loss: float | None, step: float | None
) -> tuple[float, float, float]:
    """Fill unset tolerances with values the dtype can resolve.

    Args:
        gradient: Gradient tolerance, or None.
        loss: Relative loss tolerance, or None.
        step: Step tolerance, or None.

    Returns:
        The gradient, relative loss and step tolerances.
    """
    default_gradient, default_loss, default_step = (
        (1e-8, 1e-12, 1e-10) if dtype == torch.float64 else (1e-7, 0.0, 0.0)
    )
    return (
        default_gradient if gradient is None else gradient,
        default_loss if loss is None else loss,
        default_step if step is None else step,
    )


def no_step(
    g: torch.Tensor,
    bounds: tuple[torch.Tensor, torch.Tensor] | None,
    loss: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """Return the diagnostic keys of a state that no step has made.

    `init` writes them so that its state has the keys of a stepped one, one
    `kinematics.compiled` key for both.

    Args:
        g: (B, n) gradient at the state's `x`.
        bounds: Lower and upper step bounds at `x`, each (B, n), or None.
        loss: (B,) loss at `x`.

    Returns:
        `grad_norm`, `step_norm` and `accepted`, each (B,).
    """
    free_gradient = projected(g, bounds)
    return {
        "grad_norm": free_gradient.abs().amax(-1),
        "step_norm": torch.zeros_like(loss),
        "accepted": torch.zeros_like(loss, dtype=torch.bool),
    }


def unblocked(
    g: torch.Tensor, bounds: tuple[torch.Tensor, torch.Tensor] | None
) -> torch.Tensor | bool:
    """Return the mask of the coordinates that no active step bound holds.

    An active step bound holds a coordinate that the gradient `g` pushes against it.

    Args:
        g: (B, n) gradient.
        bounds: Lower and upper step bounds, each (B, n), or None.

    Returns:
        (B, n) mask, or True without bounds.
    """
    return True if bounds is None else ~blocked(g, *bounds)


def projected(
    g: torch.Tensor, bounds: tuple[torch.Tensor, torch.Tensor] | None
) -> torch.Tensor:
    """Zero the gradient entries that push against an active step bound.

    Args:
        g: (B, n) gradient.
        bounds: Lower and upper step bounds, each (B, n), or None.

    Returns:
        (B, n) gradient.
    """
    return g * unblocked(g, bounds)
