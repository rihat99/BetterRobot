"""Hard constraints by the augmented-Lagrangian method, on top of any solver."""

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
    """The term ``c + shift`` (clamped at 0 from below for ``c <= 0``), reading the shift from data; a term that
    returns ``(value, info)`` keeps its ``info``."""

    def fn(*args):
        output = term.fn(*args[:-1])
        value, info = output if isinstance(output, tuple) else (output, None)
        value = value + args[-1]
        value = value.clamp_min(0.0) if inequality else value
        return value if info is None else (value, info)

    jacobian = None
    if term.jacobian is not None and not inequality:
        jacobian = lambda *args: term.jacobian(*args[:-1])  # noqa: E731 - the shift is constant
    return dataclasses.replace(
        term, fn=fn, reads=(*term.reads, shift_name), jacobian=jacobian, kernel=None
    )


def _augmented(
    problem: Problem, terms: Mapping[str, Term], shifts: Mapping[str, torch.Tensor]
) -> Problem:
    """``problem`` with ``terms`` in place of the terms of their names and ``shifts`` added to its data, sealed.

    Built from the public fields: the same variables, cached values and terms in the same order, and the same
    weight overrides and free masks. A constraint term that is switched off is left out; an active one is refused.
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
    active = {term.name for term in active_terms(problem)}
    for name in problem.terms:
        term = terms.get(name, problem.terms[name])
        if term.kind in CONSTRAINTS:
            if name in active:
                raise ArgumentError(
                    f"solve_constrained holds residual terms named in its arguments, and {name!r} is registered as "
                    f"{term.kind}; solve the problem with SequentialQP, or register the term as a residual"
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
    """Minimize the problem subject to ``term = 0`` (``equalities``) and ``term <= 0`` (``inequalities``).

    The constraints are residual terms already registered on ``problem``, named here; their
    own weight and kernel are ignored. Each of at most ``outer`` rounds runs ``solver`` for
    ``iterations`` steps on the problem with every constraint replaced by the least-squares term
    ``½ ρ ‖c + λ/ρ‖²``, then updates the multipliers ``λ``. The penalty ``ρ`` (per batch
    element, starting at ``penalty``) grows by ``growth`` when the violation did not fall
    to a quarter. Stops when the largest violation of every batch element is below
    ``tolerance``. ``Result.loss`` is the loss of the other terms only;
    ``Result.history["violation"]`` is ``(rounds, B)``. The rounds run without a graph, so
    ``Result.x`` is detached and no gradient reaches the problem's tensors (C-DIFF-1);
    ``solve_layer`` is the differentiable solve, and it takes no constraints.

    It wins where `SequentialQP` cannot run: with a first-order solver (`LBFGS`, `TorchOptim`), and on a ``time=``
    problem, whose banded normal equations it keeps, so a constrained trajectory costs time linear in its knots.
    Elsewhere prefer `SequentialQP` with ``Problem.equality`` and ``Problem.inequality`` terms: it holds the
    constraints at every step instead of as its rounds of whole solves converge, and `track` takes one such step per
    call; both need dense normal equations.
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
    plain = problem.with_(weights=dict.fromkeys(names, 1.0))
    current = {
        key: value.detach()
        for key, value in (x if x is not None else problem.variables).items()
    }
    with torch.no_grad():
        values = plain.residuals(current)
    multipliers = {name: torch.zeros_like(values[name]) for name in names}
    shifted = _augmented(
        problem,
        {
            name: _shifted(
                problem.terms[name], f"{name}.shift", inequality=name in inequalities
            )
            for name in names
        },
        {f"{name}.shift": multipliers[name] for name in names},
    )
    rho = zero_loss(problem) + penalty
    previous = torch.full_like(rho, float("inf"))
    violations, total, result = [], 0, None
    for _ in range(outer):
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
        current, total = result.x, total + result.iterations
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
            violation = torch.maximum(violation, broken.abs().flatten(1).amax(-1))
        violations.append(violation)
        if bool(  # bench-ok: one read per outer round, each a whole inner solve
            (violation < tolerance).all()
        ):
            break
        rho = torch.where(violation > 0.25 * previous, rho * growth, rho)
        previous = violation
    history = {"violation": torch.stack(violations)}
    with torch.no_grad():
        loss = problem.with_(weights=dict.fromkeys(names, 0.0)).loss(current)
    return Result(
        x=current,
        loss=loss,
        done=violations[-1] < tolerance,
        iterations=total,
        history=history,
    )


__all__ = ["solve_constrained"]
