"""Phases that run solvers one after another on the same problem.

Each phase can change the term weights and the free masks.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import KW_ONLY, dataclass, field, replace
from typing import Any, final

import torch

from ..exceptions import ArgumentError, ShapeError
from .evaluation import active_terms, checked_values
from .linear import blocked
from .problem import Problem
from .solvers import DIAGNOSTICS, Solver, State


@final
@dataclass(frozen=True)
class Phase:
    """One stage of a solve.

    `on_start(problem, x) -> (x, data)` runs before the first step. The phase starts
    from the returned variables, and `data` replaces entries of the phase's problem
    (`Problem.with_(data=)`) to refresh what terms read, such as contact labels.
    `(x, {})` changes nothing.

    `on_step(problem, state)` runs after every step, for logging.
    `state.extra["terms"]` holds the loss of every term from the step's own evaluation,
    so logging costs no second forward. Under `TorchOptim`, `state.extra["info"]` also
    holds the terms' info dicts.

    Every `stop_every` iterations the driver stops early if all problems are done,
    which reads `done` back to the host. 0 runs exactly `iterations` steps and reads
    nothing. With LM, Gauss-Newton, or `LBFGS(stop_search=False)`, that is a fixed
    budget the device runs without waiting for the host.

    `step(problem, state) -> State` replaces `solver.step`, for one compiled once and
    reused across solves:

    ```python
    kinematics.compiled(
        lambda problem, state: solver.step(problem, state), mode="reduce-overhead"
    )
    ```

    Here `solver` is this phase's `solver`. `init` comes from it, and a step of
    another solver reads a state it did not make. The step is handed
    `state.iteration == 0` on every call and the driver counts, so a compiled step does
    not specialise on the count. Without `step`, `solver.step` sees the steps taken so
    far.

    Attributes:
        solver: The solver of the phase.
        iterations: Step budget, at least 0.
        name: Key of the phase in `Result.history` and `Result.diagnostics`.
        weights: Term weight overrides by name. A weight of 0 switches a term off.
        free: Bool masks of the free tangent coordinates by variable, false freezes
            (see `Problem.with_`).
        on_start: Hook run before the first step, or None.
        on_step: Hook run after every step, or None.
        stop_every: Iterations between early-stop checks, or 0 for none.
        step: Replacement of `solver.step`, or None.
    """

    solver: Solver
    iterations: int
    _: KW_ONLY
    name: str = "phase"
    weights: Mapping[str, float] | None = None
    free: Mapping[str, torch.Tensor] | None = None
    on_start: (
        Callable[
            [Problem, dict[str, torch.Tensor]],
            tuple[Mapping[str, torch.Tensor], Mapping[str, Any]],
        ]
        | None
    ) = None
    on_step: Callable[[Problem, State], None] | None = None
    stop_every: int = 1
    step: Callable[[Problem, State], State] | None = None

    def __post_init__(self) -> None:
        """Refuse a negative step budget.

        Raises:
            ArgumentError: A negative `iterations`.
        """
        if self.iterations < 0:
            raise ArgumentError(f"iterations must be at least 0, got {self.iterations}")


@final
@dataclass(frozen=True)
class Result:
    """The outcome of `run`: solved variables, their loss and a record.

    Attributes:
        x: The solved variables, by name, such as `result.x["q"]`.
        loss: (B,) final loss under the last phase's weights.
        done: (B,) convergence flag of the last phase.
        iterations: Total steps taken.
        history: Losses of each phase, `{phase: (steps, B)}`.
        diagnostics: Per-step solver diagnostics of each phase,
            `{phase: {key: (steps, B)}}`. The key set is in the `State` docstring.
        state: Final solver state of the last phase. Pass it as `state=` to
            warm-start.
    """

    x: dict[str, torch.Tensor] = field(repr=False)
    loss: torch.Tensor = field(repr=False)
    _: KW_ONLY
    done: torch.Tensor = field(repr=False)
    iterations: int
    history: dict[str, torch.Tensor] = field(default_factory=dict, repr=False)
    diagnostics: dict[str, dict[str, torch.Tensor]] = field(
        default_factory=dict, repr=False
    )
    state: State | None = None


def run(
    problem: Problem,
    phases: Sequence[Phase],
    *,
    x: Mapping[str, torch.Tensor] | None = None,
    state: State | None = None,
) -> Result:
    """Run `phases` in order, each starting from the previous result.

    `state`, a previous `Result.state`, warm-starts the first phase. Its solver keeps
    the `warm_keys` entries of `state.extra` (LM damping, L-BFGS memory) and recomputes
    the rest at the start point. The start point is `x`, else `state.x`, else the
    problem's variables. The state must come from the same solver kind as the first
    phase's, and the batch size must match. The start point and every `x` an
    `on_start` returns hold one (B, *event) tensor per variable.

    Args:
        x: (B, *event) start value of each variable, by name, or None.
        state: A previous `Result.state` to warm-start from, or None.

    Returns:
        The solved variables, their loss under the last phase's weights, and the
        record of every phase.

    Raises:
        ArgumentError: A `state` that is not a `State`, a warm start from another
            solver kind, an `on_start` that does not return `(x, data)`, or a start
            point that misses a variable.
        ShapeError: A warm-start state of another batch size, or a start point of
            another batch size.
        UnknownNameError: A start point with a name that is not a variable.
    """
    if state is not None and not isinstance(state, State):
        raise ArgumentError(
            f"state must be a solver State (e.g. Result.state), "
            f"got {type(state).__name__}"
        )

    # Start from x, else the warm state's x, else the problem's variables.
    start = x if x is not None else state.x if state is not None else problem.variables
    current = {
        name: value.detach() for name, value in checked_values(problem, start).items()
    }
    history: dict[str, torch.Tensor] = {}
    diagnostics: dict[str, dict[str, torch.Tensor]] = {}
    # The caller's state warm-starts the first phase only.
    total, view, warm, state = 0, problem, state, None

    for phase in phases:
        # The phase's view of the problem, and its start from `on_start`.
        view = problem.with_(weights=phase.weights, free=phase.free)
        if phase.on_start is not None:
            returned = phase.on_start(view, current)
            if not (isinstance(returned, tuple) and len(returned) == 2):
                raise ArgumentError(
                    f"phase {phase.name!r}: on_start(problem, x) must return "
                    f"(x, data), got {type(returned).__name__}"
                )

            current = dict(checked_values(view, returned[0]))
            view = view.with_(data=returned[1])

        # A warm start must come from the same solver kind and batch size. It keeps the
        # solver's `warm_keys` entries of the caller's state.
        state = phase.solver.init(view, current)

        if warm is not None:
            if warm.solver is not type(phase.solver):
                raise ArgumentError(
                    f"warm-start state comes from {warm.solver.__name__}, "
                    f"but phase {phase.name!r} runs {type(phase.solver).__name__}; "
                    f"warm-start a solver with a state of its own kind"
                )
            if warm.done.shape != state.done.shape:
                raise ShapeError(
                    f"warm-start state has batch {tuple(warm.done.shape)}, "
                    f"problem has {tuple(state.done.shape)}"
                )

            kept = {key: warm.extra[key] for key in phase.solver.warm_keys}
            state = replace(state, extra={**state.extra, **kept})
            warm = None

        # The steps. A replacement `step` sees iteration 0 and the driver counts.
        losses, steps = [], []
        for iteration in range(phase.iterations):
            state = (
                phase.solver.step(view, state)
                if phase.step is None
                else replace(
                    phase.step(view, replace(state, iteration=0)),
                    iteration=state.iteration + 1,
                )
            )

            losses.append(state.loss)
            steps.append(
                {key: state.extra[key] for key in DIAGNOSTICS if key in state.extra}
            )
            if phase.on_step is not None:
                phase.on_step(view, state)

            # Every `stop_every` steps, stop once every problem is done: a host read.
            if (
                phase.stop_every
                and (iteration + 1) % phase.stop_every == 0
                and bool(state.done.all())
            ):
                break

        # The next phase starts from this one's result.
        total += state.iteration
        current = {name: value.detach() for name, value in state.x.items()}
        if losses:
            history[phase.name] = torch.stack(losses)
            diagnostics[phase.name] = {
                key: torch.stack([step[key] for step in steps]) for key in steps[0]
            }

    # The loss under the last phase's weights. Without a phase, no problem is done.
    with torch.no_grad():
        loss = view.loss(current)
    done = state.done if state is not None else torch.zeros_like(loss, dtype=torch.bool)

    return Result(
        x=current,
        loss=loss,
        done=done,
        iterations=total,
        history=history,
        diagnostics=diagnostics,
        state=state,
    )


def solve(
    problem: Problem,
    solver: Solver,
    *,
    iterations: int = 50,
    x: Mapping[str, torch.Tensor] | None = None,
    state: State | None = None,
    step: Callable[[Problem, State], State] | None = None,
) -> Result:
    """Run one solver for at most `iterations` steps.

    `state` warm-starts it (see `run`). `step` replaces `solver.step` (see `Phase`) and
    is that same solver's step, such as
    `kinematics.compiled(lambda problem, state: solver.step(problem, state))` of the
    `solver` passed here. It raises as `run` does.

    Args:
        x: (B, *event) start value of each variable, by name, or None.
        state: A previous `Result.state` to warm-start from, or None.
        step: Replacement of `solver.step`, or None.

    Returns:
        The solved variables, their loss and the record of the solve.
    """
    return run(
        problem,
        [Phase(solver=solver, iterations=iterations, step=step)],
        x=x,
        state=state,
    )


def solve_layer(
    problem: Problem,
    solver: Solver,
    *,
    iterations: int = 50,
    x: Mapping[str, torch.Tensor] | None = None,
    damping: float = 1e-6,
) -> Result:
    """Solve, then attach the solution to the autograd graph of the data.

    The solve itself runs without a graph. The returned value is exactly the solver's
    `x*`. Its derivative is that of one Newton step `-H⁻¹ g(x*, data)` with a constant
    Gauss-Newton `H`, which at a converged solution is the implicit-function
    derivative of the solution w.r.t. the data. It is valid when the solve has
    converged. Coordinates on an active bound get zero sensitivity, and with large
    residuals at the optimum the Gauss-Newton `H` is approximate. `damping` keeps the
    step finite along directions the residuals do not constrain (a redundant arm),
    where the sensitivity is zero.

    Problems with scalar or constraint terms are rejected: a scalar's curvature is
    not in `H` and a constraint's rows are not in the step, so the derivative would be
    wrong.

    Args:
        iterations: Most solver steps.
        x: (B, *event) start value of each variable, by name, or None.
        damping: Damping of the Newton step, at least 0.

    Returns:
        The result of the solve, whose `x` carries the derivative w.r.t. the data.

    Raises:
        ArgumentError: A negative `damping`, or an active scalar or constraint term.
    """
    if damping < 0:
        raise ArgumentError(f"damping must be at least 0, got {damping}")
    others = [term.name for term in active_terms(problem) if term.kind != "residual"]
    if others:
        raise ArgumentError(
            f"solve_layer supports residual terms only; "
            f"active scalar or constraint terms: {others}"
        )

    # One Newton step from the solution, with the gradient in the graph of the data.
    result = solve(problem, solver, iterations=iterations, x=x)
    normal, _ = problem.linearize(result.x)
    _, g, _ = problem.gradient(result.x, create_graph=True)
    bounds = problem.step_bounds(result.x)
    if bounds is not None:
        free = ~blocked(normal.g, *bounds)
        normal = normal.masked(free)
        g = g * free
    step = normal.solve(damping, g=g)

    # The unclamped retract: x* itself, carrying the derivative of the step (an active
    # bound has none).
    slices = problem.slices()
    zero = step - step.detach()
    attached = {
        name: problem.manifolds[name].retract(value, zero[:, slices[name]])
        for name, value in result.x.items()
    }
    return replace(result, x=attached)


__all__ = ["Phase", "Result", "run", "solve", "solve_layer"]
