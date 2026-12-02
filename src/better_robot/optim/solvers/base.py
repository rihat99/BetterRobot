"""`Solver` and `State`, and the rules that more than one solver's step follows, each written once.

- Where a batch element takes no step (it is done, or its step was refused), it keeps its variables, loss, per-term
  losses and normal equations: `select`, `selected_terms` and `selected_fields` take the new value only where the
  step was taken.
- The damping of LM and ``SequentialQP`` follows Nielsen's rule, and a done problem keeps its damping and growth:
  `nielsen`.
- A first state has the diagnostics of a stepped one, for no step: `no_step`.
- A tolerance left at ``None`` takes a value the dtype can resolve: `tolerances`.
- A solver that minimizes the loss alone refuses an active constraint term: `cost_only`.
- A coordinate held by an active step bound that the gradient pushes against does not move: `unblocked`,
  `projected`.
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

    After a ``step``, ``extra`` holds the diagnostic keys of ``DIAGNOSTICS`` that the solver
    computes, each ``(B,)``: ``grad_norm`` (largest gradient entry before the step), ``step_norm``
    (largest entry of the step taken, 0 where none was taken), ``accepted`` (bool, the step
    moved the variables), ``damping`` (LM and ``SequentialQP``, damping for the next step) and ``violation``
    (``SequentialQP`` only: the largest distance of a constraint term's output from its bounds at ``x``, in that
    term's unit, 0 where every constraint holds). LM, Gauss-Newton and L-BFGS write the first three;
    ``TorchOptim`` writes none. ``run`` stacks them into
    ``Result.diagnostics``. The ``init`` of LM, Gauss-Newton and ``SequentialQP`` writes them too, for no step
    (``grad_norm`` at ``x``, ``step_norm`` 0, ``accepted`` false): a first state has the keys of a stepped one, so a
    compiled step serves both with one key.
    ``Solver.warm_keys`` names the ``extra`` entries a warm start keeps.

    Every solver also writes ``terms``, ``{name: (B,)}``: the detached loss of each active term from
    the evaluation that ``loss`` comes from, so logging needs no second forward. ``TorchOptim`` adds
    ``info``, the ``{name: info}`` dicts of terms returning ``(value, info)`` (see ``Problem.evaluate``).
    LM, Gauss-Newton and ``SequentialQP`` keep ``normal``, the normal equations at ``x``: a step linearizes once,
    at its candidate, and that serves the next step where the candidate is taken. ``SequentialQP`` steps an iterate
    that ``x`` follows only while it is within the solver's tolerance of the constraints: it keeps ``iterate`` (the
    iterate's variables and its loss), ``normal`` and ``rows`` there (the constraint terms linearized, ``None``
    without one), ``radius`` (the bound on the largest entry of its next step, infinite until a refused step sets
    it) and ``qp``, the ``QPSolution`` of its last quadratic program, which starts the next one; its ``accepted``
    and ``step_norm`` are the iterate's.
    ``solver`` is the class of the solver that made the state; a warm start needs a solver of that class.
    A state belongs to the problem ``init`` made it for: ``step`` it with that problem only. A loop that changes the
    problem's data (a new target each tick) calls ``init`` again, or ``run(..., state=)``, which does; stepping the old
    state would reuse the previous data's ``normal``.
    """

    x: dict[str, torch.Tensor] = field(repr=False)  #: variables, each ``(B, *event)``.
    loss: torch.Tensor = field(repr=False)  #: ``(B,)`` loss at ``x``.
    _: KW_ONLY
    done: torch.Tensor = field(repr=False)  #: ``(B,)`` bool, per-problem convergence.
    solver: type[Solver]  #: the solver kind that made this state.
    iteration: int = 0  #: steps taken so far; 0 inside a ``Phase.step`` hook, whose count ``run`` keeps.
    extra: dict[str, Any] = field(
        default_factory=dict, repr=False
    )  #: solver-owned (damping, moments, ...).


DIAGNOSTICS = ("grad_norm", "step_norm", "accepted", "damping", "violation")


class Solver(ABC):
    """A solver is ``init(problem, x) -> State`` and ``step(problem, state) -> State``; a new one subclasses this.

    ``solve`` and ``run`` call ``init`` once and then ``step`` up to the iteration budget, stopping
    early once every batch element is done (see ``Phase.stop_every``). ``warm_keys`` names the
    ``State.extra`` entries a warm start (``run(..., state=)``) keeps; ``init`` recomputes the rest. Every
    ``State`` a solver returns names it (``solver=type(self)``) and carries its ``warm_keys`` entries.
    """

    warm_keys: ClassVar[tuple[str, ...]] = ()

    @override
    def __repr__(self) -> str:
        # a setting left at None takes the dtype's default, so only the set ones are printed
        settings = ", ".join(
            f"{name}={value!r}"
            for name, value in vars(self).items()
            if value is not None
        )
        return f"{type(self).__name__}({settings})"

    @abstractmethod
    def init(self, problem: Problem, x: dict[str, torch.Tensor]) -> State:
        """Start state at variables ``x``: loss evaluated, nothing done, solver-owned ``extra`` set up."""

    @abstractmethod
    def step(self, problem: Problem, state: State) -> State:
        """One iteration for every batch element; done or rejected elements keep their values. ``problem`` is the one
        ``state`` was made for (see ``State``)."""


def select(
    mask: torch.Tensor, new: dict[str, torch.Tensor], old: dict[str, torch.Tensor]
) -> dict[str, torch.Tensor]:
    """Per batch element, take ``new`` where ``mask: (B,)`` is true, else ``old``."""
    return {
        name: torch.where(mask.reshape(-1, *([1] * (value.ndim - 1))), value, old[name])
        for name, value in new.items()
    }


def selected_fields[Fields: Normal | BandedNormal | ArrowNormal | Rows](
    mask: torch.Tensor, new: Fields, old: Fields
) -> Fields:
    """Normal equations, or constraint rows: ``new`` where ``mask: (B,)`` is true, else ``old``; the band of an arrow
    too, one layout."""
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
    """Per-term losses ``{name: (B,)}``: ``new`` where ``mask: (B,)`` is true, else ``old``."""
    return {name: torch.where(mask, value, old[name]) for name, value in new.items()}


def nielsen(
    state: State,
    decrease: torch.Tensor,
    predicted: torch.Tensor,
    taken: torch.Tensor,
    *,
    most: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """The damping and growth, each ``(B,)``, after a step from ``state`` (``extra["damping"]`` and
    ``extra["growth"]``), by Nielsen's rule on the ratio of the ``decrease`` of the loss to the ``predicted`` one.

    Where the step was ``taken`` the damping is scaled by ``1 - (2 · ratio - 1)³`` clamped to ``[1/3, most]`` (1 never
    raises the damping on a taken step, 2 is Nielsen's factor whole) and the growth is reset to 2; elsewhere the
    damping is multiplied by the growth and the growth doubles, except on a done problem, which keeps both so that a
    warm start from it does not begin at a limit. The damping stays within ``[1e-12, 1e12]``.
    """
    damping, growth = state.extra["damping"], state.extra["growth"]
    ratio = decrease / predicted.clamp_min(1e-30)
    factor = (1.0 - (2.0 * ratio - 1.0) ** 3).clamp(min=1.0 / 3.0, max=most)
    new_damping = (
        damping * torch.where(taken, factor, torch.where(state.done, 1.0, growth))
    ).clamp(1e-12, 1e12)
    return new_damping, torch.where(
        taken, 2.0, torch.where(state.done, growth, growth * 2.0)
    )


def cost_only(problem: Problem, solver: Solver) -> None:
    """Refuse a problem with active constraint terms (``ArgumentError``): ``solver`` minimizes the loss alone."""
    held = [term.name for term in active_terms(problem) if term.kind in CONSTRAINTS]
    if held:
        raise ArgumentError(
            f"{type(solver).__name__} minimizes the loss and holds no constraint term, and {held} are active; solve "
            "with SequentialQP, or switch them off with weights"
        )


def tolerances(
    dtype: torch.dtype, gradient: float | None, loss: float | None, step: float | None
) -> tuple[float, float, float]:
    """Fill unset tolerances with values the dtype can resolve (gradient, relative loss, step)."""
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
    """The diagnostic keys of a state no step has made, from the gradient ``g: (B, n)`` at its ``x`` and the step
    bounds there: ``init`` writes them so that its state has the keys of a stepped one (one `kinematics.compiled` key
    for both)."""
    return {
        "grad_norm": projected(g, bounds).abs().amax(-1),
        "step_norm": torch.zeros_like(loss),
        "accepted": torch.zeros_like(loss, dtype=torch.bool),
    }


def unblocked(
    g: torch.Tensor, bounds: tuple[torch.Tensor, torch.Tensor] | None
) -> torch.Tensor | bool:
    """``(B, n)`` mask of the coordinates not held by an active step bound that the gradient ``g`` pushes against."""
    return True if bounds is None else ~blocked(g, *bounds)


def projected(
    g: torch.Tensor, bounds: tuple[torch.Tensor, torch.Tensor] | None
) -> torch.Tensor:
    """Gradient ``(B, n)`` with the entries that push against an active step bound zeroed."""
    return g * unblocked(g, bounds)
