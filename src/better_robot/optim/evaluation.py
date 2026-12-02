"""One evaluation of a `Problem`.

An evaluation holds the values computed at most once, the weighted terms and their
losses.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, final

import torch

from ..exceptions import ArgumentError, ShapeError, UnknownNameError

if TYPE_CHECKING:
    from .problem import Problem, Term

Values = Mapping[str, torch.Tensor]

# The term kinds that are rows of a step, not part of the loss.
CONSTRAINTS = (
    "equality",
    "inequality",
)


def checked_values(problem: Problem, x: Values | None) -> Values:
    """Check `x`, or take the problem's variables when `x` is None.

    `x` must hold one (B, *event) tensor per variable, with the problem's batch size
    B. `x` never overrides data.

    Args:
        x: (B, *event) tensor of each variable, by name, or None.

    Returns:
        `x`, or the problem's variables when `x` is None.

    Raises:
        UnknownNameError: A name in `x` that is not a variable.
        ArgumentError: A variable that `x` misses.
        ShapeError: Another batch size, or a 0-d tensor.
    """
    variables = problem.variables
    if x is None:
        return variables

    # Every name is a variable and every variable has a value.
    for name in x:
        if name not in variables:
            raise UnknownNameError("variable", name, valid=list(variables))
    missing = [name for name in variables if name not in x]
    if missing:
        raise ArgumentError(
            f"x has no value for the variables {missing}; give every variable"
        )

    # Every value has the batch size of the problem's variables.
    batch = next(iter(variables.values())).shape[0]
    for name, value in x.items():
        if value.ndim == 0 or value.shape[0] != batch:
            raise ShapeError(
                f"x[{name!r}] has shape {tuple(value.shape)}; "
                f"a variable is (B, *event) with B = {batch}"
            )
    return x


@final
class Evaluation:
    """The values of one evaluation: variables, data and cached values.

    A cached value is computed at most once.

    Args:
        x: (B, *event) tensor of each variable, by name, already checked: the output
            of `checked_values` or a step taken from it.

    Attributes:
        batch: Batch size B of the problem.
    """

    def __init__(self, problem: Problem, x: Values) -> None:
        self._cached = problem.cached_values
        self._values: dict[str, Any] = {**problem.data, **x}
        self.batch: int = next(iter(problem.variables.values())).shape[0]

    def __getitem__(self, name: str) -> Any:
        """Return the variable, data or cached value `name`.

        A cached value is computed on first read and kept.
        """
        if name not in self._values:
            cached = self._cached[name]
            self._values[name] = cached.fn(*(self[read] for read in cached.reads))
        return self._values[name]

    def args(self, reads: tuple[str, ...]) -> list[Any]:
        """Return the values of `reads`, in order.

        Args:
            reads: Names of variables, data or cached values.

        Returns:
            The value of each name.
        """
        return [self[read] for read in reads]


def active_terms(problem: Problem) -> list[Term]:
    """Return the terms whose weight is not the number 0.

    The weight is the one after the problem's overrides.
    """
    out = []
    for term in problem.terms.values():
        weight = weight_of(problem, term)
        if isinstance(weight, torch.Tensor) or weight != 0.0:
            out.append(term)
    return out


def weight_of(problem: Problem, term: Term) -> float | torch.Tensor:
    """Return the weight of `term` under the problem's overrides."""
    return problem.weights.get(term.name, term.weight)


def zero_loss(problem: Problem) -> torch.Tensor:
    """Return (B,) zeros in the dtype and on the device of the first variable."""
    first = next(iter(problem.variables.values()))
    return first.new_zeros(first.shape[0])


def depends(problem: Problem, reads: tuple[str, ...]) -> set[str]:
    """Return the variables that `reads` depend on, following cached values.

    Args:
        reads: Names of variables, data or cached values.

    Returns:
        The names of the variables.
    """
    out: set[str] = set()
    for read in reads:
        if read in problem.variables:
            out.add(read)
        elif read in problem.cached_values:
            out |= depends(problem, problem.cached_values[read].reads)
    return out


def term_output(
    term: Term, evaluation: Evaluation, info: dict[str, dict[str, Any]] | None = None
) -> torch.Tensor:
    """Evaluate one term and check the shape of its value.

    A term that returns `(value, info)` puts its `info` dict in `info[term.name]`,
    with each tensor detached.

    Args:
        info: Collects the `info` dict of each term, or None to drop them.

    Returns:
        (B,) value of a scalar term, or (B, ...) value of another term, with at least
        one axis after B.

    Raises:
        ShapeError: A value of another shape.
    """
    value = term.fn(*evaluation.args(term.reads))
    if isinstance(value, tuple):
        value, extra = value
        if info is not None:
            info[term.name] = {
                key: v.detach() if isinstance(v, torch.Tensor) else v
                for key, v in extra.items()
            }

    # A shape check only, with no value read, so every evaluation keeps it.
    wrong_rank = value.ndim != 1 if term.kind == "scalar" else value.ndim < 2
    if wrong_rank or value.shape[0] != evaluation.batch:
        expected = (
            "(B,)"
            if term.kind == "scalar"
            else "(B, ...) with at least one axis after B"
        )

        raise ShapeError(
            f"{term.kind} term {term.name!r} returned shape {tuple(value.shape)}; "
            f"it must be {expected}, "
            f"B={evaluation.batch}"
        )
    return value


def weighted(
    problem: Problem,
    term: Term,
    evaluation: Evaluation,
    info: dict[str, dict[str, Any]] | None = None,
) -> torch.Tensor:
    """Weight the value of one term.

    A residual is multiplied by the square root of its weight, and a scalar or a
    constraint term by its weight.

    Args:
        info: Collects the `info` dict of each term, or None to drop them.

    Returns:
        The weighted value, in the shape of the term's value.

    Raises:
        ShapeError: A value of a wrong shape (`term_output`), or a tensor weight whose
            number of axes is not 0, that of the value or that of the value without
            its batch axis.
    """
    value = term_output(term, evaluation, info)
    weight = weight_of(problem, term)

    # A tensor weight has no axis, or as many axes as the value with or without its
    # batch axis.
    if isinstance(weight, torch.Tensor) and weight.ndim not in (
        0,
        value.ndim - 1,
        value.ndim,
    ):
        raise ShapeError(
            f"weight of {term.name!r} has shape {tuple(weight.shape)} "
            f"but the term returns {tuple(value.shape)}; "
            f"give the weight that shape, with or without the batch axis"
        )

    if term.kind != "residual":
        return value * weight
    return value * (weight.sqrt() if isinstance(weight, torch.Tensor) else weight**0.5)


def residual_loss(term: Term, weighted_value: torch.Tensor) -> torch.Tensor:
    """Return the (B,) loss of a weighted residual.

    The loss is half its squared norm, or the robust kernel over its last axis.

    Args:
        weighted_value: (B, ..., m) weighted residual.

    Returns:
        (B,) loss.
    """
    if term.kernel is None:
        return 0.5 * weighted_value.square().flatten(1).sum(-1)

    # Kept as one statement, as in `irls`: no name holds the (B, ...) squared norms
    # and their kernel values past it.
    return (
        term.kernel.rho(weighted_value.square().sum(-1))
        .reshape(weighted_value.shape[0], -1)
        .sum(-1)
    )


def irls(term: Term, weighted_value: torch.Tensor) -> torch.Tensor | float:
    """Return the square root of the robust weight of each group.

    Args:
        weighted_value: (B, ..., m) weighted residual.

    Returns:
        (B, ..., 1) square roots, which broadcast to the residual, or 1.0 when the
        term has no kernel.
    """
    if term.kernel is None:
        return 1.0

    # Kept as one statement: no name holds the (B, ...) squared norms past it.
    return (
        term.kernel.weight(weighted_value.detach().square().sum(-1))
        .sqrt()
        .unsqueeze(-1)
    )


def evaluate(
    problem: Problem, x: Values | None = None
) -> tuple[torch.Tensor, dict[str, torch.Tensor], dict[str, dict[str, Any]]]:
    """Evaluate the loss of a problem, term by term.

    Args:
        x: (B, *event) tensor of each variable, by name, or None for the problem's
            variables.

    Returns:
        The (B,) total loss, the (B,) loss of every active cost term by name, and the
        `info` dict of each term that returns one, by name.
    """
    evaluation = Evaluation(problem, checked_values(problem, x))
    terms: dict[str, torch.Tensor] = {}
    info: dict[str, dict[str, Any]] = {}
    for term in active_terms(problem):
        if term.kind in CONSTRAINTS:
            continue
        value = weighted(problem, term, evaluation, info)
        terms[term.name] = (
            value if term.kind == "scalar" else residual_loss(term, value)
        )

    total = sum(terms.values(), start=zero_loss(problem))
    return total, terms, info


def residuals(problem: Problem, x: Values | None = None) -> dict[str, torch.Tensor]:
    """Return the unweighted output of every active residual term.

    Args:
        x: (B, *event) tensor of each variable, by name, or None for the problem's
            variables.

    Returns:
        (B, m) output of each active residual term, by name.
    """
    evaluation = Evaluation(problem, checked_values(problem, x))
    return {
        t.name: term_output(t, evaluation)
        for t in active_terms(problem)
        if t.kind == "residual"
    }


__all__ = [
    "CONSTRAINTS",
    "Evaluation",
    "active_terms",
    "checked_values",
    "depends",
    "evaluate",
    "irls",
    "residual_loss",
    "residuals",
    "term_output",
    "weight_of",
    "weighted",
    "zero_loss",
]
