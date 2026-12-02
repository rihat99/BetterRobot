"""Hard constraints by the augmented-Lagrangian method, over any solver."""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping, Sequence

import torch

from ..exceptions import ArgumentError, UnknownNameError
from .evaluation import CONSTRAINTS, active_terms, zero_loss
from .phases import Result, solve
from .problem import Problem, Term
from .solvers import Solver


def _shifted(term: Term, shift_name: str, *, inequality: bool) -> Term:
    """Return the term `c + shift`, which reads the shift from data.

    For an inequality `c <= 0` the term is clamped at 0 from below. A term that returns
    `(value, info)` keeps its `info`.
    """

    def fn(*args):
        output = term.fn(*args[:-1])
        value, info = output if isinstance(output, tuple) else (output, None)
        value = value + args[-1]
        value = value.clamp_min(0.0) if inequality else value
        return value if info is None else (value, info)

    jacobian = None
    if term.jacobian is not None and not inequality:
        # The shift is constant, so the Jacobian is the term's.
        jacobian = lambda *args: term.jacobian(*args[:-1])  # noqa: E731
    return dataclasses.replace(
        term, fn=fn, reads=(*term.reads, shift_name), jacobian=jacobian, kernel=None
    )


def _augmented(
    problem: Problem, terms: Mapping[str, Term], shifts: Mapping[str, torch.Tensor]
) -> Problem:
    """Return a sealed copy of `problem` with other terms and more data.

    `terms` take the place of the terms of their names, and `shifts` join the data. The
    copy is built from the public fields: the same variables, cached values and terms
    in the same order, and the same weight overrides and free masks. A constraint term
    that is switched off is left out, and an active one is refused.
    """
    out = Problem(
        problem.variables,
        manifolds=problem.manifolds,
        bounds=problem.bounds,
        data={**problem.data, **shifts},
        time=problem.time,
        dense=problem.dense,
    )
    for name, cached in problem.cached_values.items():
        out.cached(cached, name=name)

    # The terms in the same order. A constraint term is left out when switched off,
    # and refused when active.
    active = {term.name for term in active_terms(problem)}
    for name in problem.terms:
        term = terms.get(name, problem.terms[name])

        if term.kind in CONSTRAINTS:
            if name in active:
                raise ArgumentError(
                    f"solve_constrained holds residual terms named in its arguments, "
                    f"and {name!r} is registered as {term.kind}; "
                    f"solve the problem with SequentialQP, "
                    f"or register the term as a residual"
                )
            continue

        if term.kind == "scalar":
            out.scalar(name, term.fn, weight=term.weight, reads=term.reads)
        else:
            out.residual(
                name,
                term.fn,
                weight=term.weight,
                kernel=term.kernel,
                reads=term.reads,
                jacobian=term.jacobian,
                window=term.window,
            )

    weights = {
        name: weight for name, weight in problem.weights.items() if name in out.terms
    }
    return out.with_(weights=weights, free=problem.free)


def solve_constrained(
    problem: Problem,
    solver: Solver,
    *,
    equalities: Sequence[str] = (),
    inequalities: Sequence[str] = (),
    outer: int = 10,
    iterations: int = 30,
    penalty: float = 10.0,
    growth: float = 10.0,
    tolerance: float = 1e-6,
    x: Mapping[str, torch.Tensor] | None = None,
) -> Result:
    """Minimize a problem subject to equality and inequality constraints.

    The constraints are `term = 0` (`equalities`) and `term <= 0` (`inequalities`),
    each a residual term already registered on `problem` and named here. Their own
    weight and kernel are ignored.

    Each of at most `outer` rounds runs `solver` for `iterations` steps on the problem
    with every constraint replaced by the least-squares term `½ ρ ‖c + λ/ρ‖²`. The
    round then updates the multipliers `λ`. The penalty `ρ`, per batch element and
    starting at `penalty`, grows by `growth` when the violation did not fall to a
    quarter. The rounds stop when the largest violation of every batch element is
    below `tolerance`. They run without a graph, so `Result.x` is detached and no
    gradient reaches the problem's tensors (C-DIFF-1). `solve_layer` is the
    differentiable solve, and it takes no constraints.

    It wins where `SequentialQP` cannot run: with a first-order solver (`LBFGS`,
    `TorchOptim`), and on a `time=` problem, whose banded normal equations it keeps, so
    a constrained trajectory costs time linear in its knots. Elsewhere prefer
    `SequentialQP` with `Problem.equality` and `Problem.inequality` terms. It holds the
    constraints at every step instead of as its rounds of whole solves converge, and
    `track` takes one such step per call. Both need dense normal equations.

    Args:
        equalities: Names of the residual terms held at 0.
        inequalities: Names of the residual terms held at or below 0.
        outer: Largest number of rounds, at least 1.
        iterations: Solver steps per round.
        penalty: Starting penalty `ρ`.
        growth: Factor by which `ρ` grows.
        tolerance: Violation below which a batch element is done.
        x: (B, *event) start value of each variable, by name, or None for the
            problem's variables.

    Returns:
        The solution. `Result.loss` is the loss of the other terms only, and
        `Result.history["violation"]` is (rounds, B).

    Raises:
        ArgumentError: No constraint named, `outer` below 1, or an active term that
            `Problem.equality` or `Problem.inequality` registered.
        UnknownNameError: A name that is not a residual term.
    """
    names = [*equalities, *inequalities]
    if not names:
        raise ArgumentError(
            "solve_constrained needs at least one equality or inequality"
        )

    residuals = [
        name for name, term in problem.terms.items() if term.kind == "residual"
    ]
    for name in names:
        if name not in residuals:
            raise UnknownNameError("residual term", name, valid=residuals)
    if outer < 1:
        raise ArgumentError(f"outer must be at least 1, got {outer}")

    # The multipliers start at zero, in the shape of the constraint values at the
    # start.
    plain = problem.with_(weights=dict.fromkeys(names, 1.0))
    current = {
        key: value.detach()
        for key, value in (x if x is not None else problem.variables).items()
    }
    with torch.no_grad():
        values = plain.residuals(current)
    multipliers = {name: torch.zeros_like(values[name]) for name in names}

    # Each constraint becomes a residual that reads its shift λ/ρ from data.
    shifted_terms = {
        name: _shifted(
            problem.terms[name], f"{name}.shift", inequality=name in inequalities
        )
        for name in names
    }
    shift_data = {f"{name}.shift": multipliers[name] for name in names}
    shifted = _augmented(problem, shifted_terms, shift_data)

    rho = zero_loss(problem) + penalty
    previous = torch.full_like(rho, float("inf"))
    violations, total, result = [], 0, None
    for _ in range(outer):
        # Solve with the shifts and the penalty weights of this round.
        weights, shifts = {}, {}
        for name in names:
            shaped = rho.reshape(-1, *([1] * (multipliers[name].ndim - 1)))
            shifts[f"{name}.shift"] = multipliers[name] / shaped
            weights[name] = shaped

        result = solve(
            shifted.with_(data=shifts, weights=weights),
            solver,
            iterations=iterations,
            x=current,
        )
        current = result.x
        total = total + result.iterations

        # Update the multipliers and take the largest violation of each batch element.
        with torch.no_grad():
            values = plain.residuals(current)
        violation = torch.zeros_like(rho)
        for name in names:
            shaped = rho.reshape(-1, *([1] * (multipliers[name].ndim - 1)))
            multipliers[name] = multipliers[name] + shaped * values[name]
            broken = values[name]
            if name in inequalities:
                multipliers[name] = multipliers[name].clamp_min(0.0)
                broken = broken.clamp_min(0.0)

            largest = broken.abs().flatten(1).amax(-1)
            violation = torch.maximum(violation, largest)
        violations.append(violation)

        # Stop, or grow the penalty where the violation did not fall to a quarter.
        converged = (violation < tolerance).all()
        if bool(converged):  # bench-ok: one read per outer round, a whole inner solve
            break
        rho = torch.where(violation > 0.25 * previous, rho * growth, rho)
        previous = violation

    # The loss of the other terms only: every constraint gets weight 0.
    history = {"violation": torch.stack(violations)}
    with torch.no_grad():
        others = problem.with_(weights=dict.fromkeys(names, 0.0))
        loss = others.loss(current)
    return Result(
        x=current,
        loss=loss,
        done=violations[-1] < tolerance,
        iterations=total,
        history=history,
    )


__all__ = ["solve_constrained"]
