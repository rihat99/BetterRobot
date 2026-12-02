"""Optimization problems over named tensors, with terms as plain functions.

A `Problem` holds named tensors, cached intermediates and cost terms written as plain
functions. A variable is a tensor (B, *event), and the B problems of a batch are
independent. A term is a function whose positional parameter names are the variables,
data tensors or cached values it reads. `Problem.loss` is an ordinary differentiable
(B,) tensor, so any `torch.optim` loop can minimize it. `Problem.linearize` gives
Gauss-Newton and LM their normal equations from the same terms.
"""

from __future__ import annotations

import copy
import functools
import inspect
from collections.abc import Callable, Mapping
from dataclasses import KW_ONLY, dataclass
from types import MappingProxyType
from typing import Any, final, override

import torch

from ..exceptions import (
    ArgumentError,
    DeviceMismatchError,
    DtypeMismatchError,
    ShapeError,
    UnknownNameError,
)
from .evaluation import CONSTRAINTS, Values, evaluate, residuals
from .kernels import RobustKernel
from .linear import ArrowNormal, BandedNormal, Normal
from .linearization import gradient, linearize, require_twice_differentiable
from .manifold import Euclidean, Manifold


@final
@dataclass(frozen=True)
class TermFn:
    """A term function bundled with the names it reads.

    It optionally carries an analytic Jacobian and a time window.
    `Problem.residual`, `scalar` and `cached` take a `TermFn` in place of a plain
    function.

    Attributes:
        fn: The term function. `fn(*reads)` returns the residual.
        reads: The names `fn` reads.
        jacobian: Optional analytic Jacobian. `jacobian(*reads)` returns
            `{variable: (B, m, n)}`: one block per variable, in that variable's
            tangent coordinates, with the chain rule through any cached value
            already applied.
        window: Optional window that declares a time-local term (see
            `Problem.residual`).
    """

    fn: Callable[..., torch.Tensor]
    reads: tuple[str, ...]
    _: KW_ONLY
    jacobian: Callable[..., dict[str, torch.Tensor]] | None = None
    window: int | None = None


@final
@dataclass(frozen=True)
class Term:
    """One registered term, a cost or a constraint.

    Attributes:
        name: The name the term is registered under.
        fn: The term function.
        kind: "residual" or "scalar" (cost), "equality" or "inequality"
            (constraint).
        reads: The names `fn` reads.
        weight: The weight given at registration.
        kernel: The robust kernel of a residual term, or None.
        jacobian: The analytic Jacobian, or None for autodiff.
        window: Window of a time-local term: row t reads knots t .. t + window - 1.
        lower: Lower bound of a constraint term, `lower <= value`. None is no bound.
        upper: Upper bound of a constraint term, `value <= upper`. None is no bound.
    """

    name: str
    fn: Callable[..., torch.Tensor]
    _: KW_ONLY
    kind: str
    reads: tuple[str, ...]
    weight: float | torch.Tensor
    kernel: RobustKernel | None
    jacobian: Callable[..., dict[str, torch.Tensor]] | None
    window: int | None = None
    lower: float | torch.Tensor | None = None
    upper: float | torch.Tensor | None = None


def _require_row_weight(name: str, kind: str, weight: float | torch.Tensor) -> None:
    """Refuse a negative number as the weight of a term with rows.

    A residual's rows are scaled by the square root of its weight, and a constraint's
    row would turn around.
    """
    if kind != "scalar" and not isinstance(weight, torch.Tensor) and weight < 0:
        raise ArgumentError(
            f"{kind} term {name!r}: weight must be at least 0 "
            f"(0 switches the term off), got {weight}",
        )


@final
class Problem:
    """A batch of independent optimization problems over named tensors.

    A problem is read-only once built. Register cost terms with `residual` (least
    squares) or `scalar` (any (B,) loss), constraint terms with `equality`
    (`value = 0`) or `inequality` (`lower <= value <= upper`), and shared
    intermediates with `cached`. Then minimize with `solve` or `run`. The loss is that
    of the cost terms, and a problem with constraint terms is solved by
    `SequentialQP`. A term may return `(value, info)` to report diagnostics beside its
    value (see `evaluate`).

    Registration only adds new names to the problem it is called on. Everything else,
    and every field of a registered term, is fixed and read through read-only
    mappings. `with_` returns a new problem with other data, weights or frozen
    coordinates. That problem is sealed, like the views `run`, `solve_constrained` and
    `solve_layer` make and hand to callbacks: registering on it raises
    `ArgumentError`.

    Tensors are held by reference, never copied: the variables, data and bounds given
    here, the data and weight tensors given to `with_`, and everything a `with_`
    result shares with its parent, free masks included. The read-only mappings fix
    the names, not the values. A tensor edited in place changes every problem that
    holds it, so build a new problem or call `with_` instead.

    ```python
    problem = Problem({"x": torch.zeros(4, 2)}, data={"target": torch.randn(4, 2)})
    problem.residual("fit", lambda x, target: x - target)
    normal, loss = problem.linearize(problem.variables)  # Normal, (4,)
    ```

    Args:
        variables: Initial values, each (B, *event) with the same B.
        manifolds: The `Manifold` of each variable. A missing entry is `Euclidean`.
        bounds: (lower, upper) of each variable, broadcastable to the variable and
            enforced by clamping after every step.
        data: Tensors that terms read but that are not optimized (targets, network
            outputs).
        time: Names of variables shaped (B, T, *event) whose second axis is time.
            Terms registered with `window=` are time-local in these variables, which
            makes their Jacobians cheap. When every residual term is either
            time-local or reads no time variable, the normal equations are
            block-tridiagonal (`BandedNormal`), bordered by the variables without a
            time axis such as body shape or a camera (`ArrowNormal`), and solved in
            time linear in T.
        dense: Force dense normal equations (`Normal`) even when the banded form
            applies.

    Raises:
        ArgumentError: No variable, or a name used both as variable and data.
        ShapeError: A 0-d variable, or variables of different batch sizes.
        DtypeMismatchError: A variable that is not float32 or float64, or variables
            of different dtypes.
        DeviceMismatchError: Variables on different devices.
        UnknownNameError: A manifold, bound or time name that is no variable.
    """

    __slots__ = (
        "_variables",
        "_data",
        "_manifolds",
        "_bounds",
        "_time",
        "_dense",
        "_terms",
        "_weights",
        "_free",
        "_cached",
        "_keyword_defaults",
        "_sealed",
        "_slices",
        "_tangent_dim",
    )

    def __init__(
        self,
        variables: Mapping[str, torch.Tensor],
        *,
        manifolds: Mapping[str, Manifold] | None = None,
        bounds: Mapping[str, tuple[torch.Tensor, torch.Tensor]] | None = None,
        data: Mapping[str, Any] | None = None,
        time: tuple[str, ...] = (),
        dense: bool = False,
    ) -> None:
        if not variables:
            raise ArgumentError("a Problem needs at least one variable")

        # Every variable is a float tensor (B, *event), and all share B, dtype and
        # device.
        for name, value in variables.items():
            if value.ndim == 0:
                raise ShapeError(
                    f"variable {name!r} is 0-d; a variable is (B, *event) with a "
                    "leading batch axis",
                )

            if value.dtype not in (torch.float32, torch.float64):
                raise DtypeMismatchError(
                    f"variable {name!r} has dtype {value.dtype}, not float32 or "
                    "float64; pass it as .float() or .double()",
                )

        batch_sizes = {name: value.shape[0] for name, value in variables.items()}
        if len(set(batch_sizes.values())) != 1:
            raise ShapeError(
                f"variables must share the leading batch size, got {batch_sizes}"
            )

        dtypes = {name: value.dtype for name, value in variables.items()}
        if len(set(dtypes.values())) != 1:
            raise DtypeMismatchError(
                f"variables must share one dtype, got {dtypes}; pass them all in one "
                "dtype",
            )

        devices = {name: value.device for name, value in variables.items()}
        if len(set(devices.values())) != 1:
            raise DeviceMismatchError(
                f"variables must share one device, got {devices}; move them to one "
                "device",
            )

        self._variables: dict[str, torch.Tensor] = dict(variables)
        self._data: dict[str, Any] = dict(data or {})
        clash = set(self._variables) & set(self._data)
        if clash:
            raise ArgumentError(
                f"names used both as variable and data: {sorted(clash)}"
            )

        self._manifolds: dict[str, Manifold] = {
            name: Euclidean() for name in self._variables
        }
        self._manifolds.update(self._known_variables(manifolds))
        self._bounds = dict(self._known_variables(bounds))
        self._time = tuple(self._known_variables(dict.fromkeys(time)))
        self._dense = dense

        # The registries, which registration only adds names to.
        self._terms: dict[str, Term] = {}
        self._weights: dict[str, float | torch.Tensor] = {}
        self._free: dict[str, torch.Tensor] | None = None
        self._cached: dict[str, TermFn] = {}
        # "term 'fit'" or "cached value 'c'" -> the keyword-only parameters whose
        # default it keeps, which no later name may match. Rebound, never changed in
        # place, so the copies _copy makes keep their own.
        self._keyword_defaults: dict[str, tuple[str, ...]] = {}
        self._sealed = False

        # The slice of each variable in the stacked tangent vector.
        self._slices: dict[str, slice] = {}
        offset = 0
        for name, value in self._variables.items():
            size = self._manifolds[name].tangent_dim(value)
            self._slices[name] = slice(offset, offset + size)
            offset += size
        self._tangent_dim = offset

    @override
    def __repr__(self) -> str:
        first = next(iter(self._variables.values()))
        dtype = str(first.dtype).removeprefix("torch.")
        variables = list(self._variables)
        return (
            f"Problem(B={first.shape[0]}, N={self._tangent_dim}, {variables=}, "
            f"{len(self._terms)} terms, {dtype}, {first.device})"
        )

    # ── read-only fields ────────────────────────────────────────────────

    @property
    def variables(self) -> Mapping[str, torch.Tensor]:
        """Initial values {name: (B, *event)}."""
        return MappingProxyType(self._variables)

    @property
    def data(self) -> Mapping[str, Any]:
        """Tensors the terms read and the solvers never change.

        `with_(data=)` adds or replaces entries.
        """
        return MappingProxyType(self._data)

    @property
    def manifolds(self) -> Mapping[str, Manifold]:
        """The `Manifold` of every variable."""
        return MappingProxyType(self._manifolds)

    @property
    def bounds(self) -> Mapping[str, tuple[torch.Tensor, torch.Tensor]]:
        """Box bounds `{variable: (lower, upper)}` on the ambient tensor."""
        return MappingProxyType(self._bounds)

    @property
    def time(self) -> tuple[str, ...]:
        """Names of the variables whose second axis is time."""
        return self._time

    @property
    def dense(self) -> bool:
        """Whether the normal equations are dense where the banded form applies."""
        return self._dense

    @property
    def terms(self) -> Mapping[str, Term]:
        """Registered terms by name, in registration order."""
        return MappingProxyType(self._terms)

    @property
    def cached_values(self) -> Mapping[str, TermFn]:
        """Registered cached values by name, in registration order.

        Each is the function and the names it reads.
        """
        return MappingProxyType(self._cached)

    @property
    def weights(self) -> Mapping[str, float | torch.Tensor]:
        """Weight overrides by term name, set by `with_(weights=)`.

        Each is a float, or a tensor (), (m,) or (B, m) for a residual of width m, ()
        or (B,) for a scalar term.
        """
        return MappingProxyType(self._weights)

    @property
    def free(self) -> Mapping[str, torch.Tensor] | None:
        """Free-coordinate masks by variable in tangent coordinates, or None.

        Each mask is (N_variable,) or (B, N_variable).
        """
        return None if self._free is None else MappingProxyType(self._free)

    @property
    def tangent_dim(self) -> int:
        """Length N of the stacked tangent vector of all variables."""
        return self._tangent_dim

    # ── registration ────────────────────────────────────────────────────

    def cached(
        self,
        fn: Callable[..., Any] | TermFn,
        *,
        name: str | None = None,
        reads: tuple[str, ...] | None = None,
    ) -> str:
        """Register a value shared by terms, computed at most once per evaluation.

        Usable as a decorator. Terms read the value by its name.

        Args:
            fn: The function, or a `TermFn` that brings its own `reads`.
            name: The name, by default the function name. A `functools.partial`,
                which has no `__name__`, needs `name=`.
            reads: The names `fn` reads, by default as for `residual`.

        Returns:
            The name of the cached value.

        Raises:
            ArgumentError: A `functools.partial` without `name=`.
        """
        if isinstance(fn, TermFn):
            fn, reads = fn.fn, reads if reads is not None else fn.reads
        if not name and isinstance(fn, functools.partial):
            raise ArgumentError(
                f"Problem.cached needs name= for {fn!r}: a functools.partial has no "
                "__name__ to name it by",
            )

        name = name or fn.__name__
        self._require_unsealed(name)
        self._require_new_name(name)
        reads, keyword_defaults = self._resolve_reads(name, fn, reads)
        self._cached[name] = TermFn(fn=fn, reads=reads)
        if keyword_defaults:
            self._keyword_defaults = {
                **self._keyword_defaults,
                f"cached value {name!r}": keyword_defaults,
            }
        return name

    def residual(
        self,
        name: str,
        fn: Callable[..., torch.Tensor] | TermFn,
        *,
        weight: float | torch.Tensor = 1.0,
        kernel: RobustKernel | None = None,
        reads: tuple[str, ...] | None = None,
        jacobian: Callable[..., dict[str, torch.Tensor]] | None = None,
        window: int | None = None,
    ) -> None:
        """Add a least-squares term.

        Its loss is `½ · weight · Σ r²`. With a `kernel` the last axis is one robust
        group, and the loss is `Σ kernel.rho(weight · ‖r‖²)` over the other axes.

        `reads` defaults to the positional parameter names of `fn`, which gets them by
        position, so a keyword-only parameter is no read. Left to that default, a
        keyword that `functools.partial` binds keeps its value, and any other
        keyword-only parameter raises `ArgumentError`. It raises without a default at
        once, and with one when its name is a variable, data entry or cached value,
        here or when that name is added later (`cached`, `with_(data=)`). Make it
        positional to read it, or bind it with `functools.partial` to fix it.

        `window=k` declares a time-local term: the output is (B, T - k + 1, m), and
        row t depends only on knots t .. t + k - 1 of the time variables (k=1 for a
        per-knot term, 2 for velocities, 3 for accelerations). Its autodiff Jacobian
        then costs k · m backward passes instead of one per row. An analytic
        `jacobian` returns blocks (B, T - k + 1, m, k, n) per time variable and
        (B, T - k + 1, m, n) per variable without a time axis. The declaration is
        trusted: a row that reads outside its window gives a wrong Jacobian, which
        `check_jacobian` finds.

        Without `jacobian`, the columns of a variable without a time axis come from a
        derivative of a backward pass. So registration runs the term once at the
        problem's variables and raises `ArgumentError` when a custom
        `autograd.Function` on their path has a backward that autograd cannot
        differentiate (it runs under `torch.no_grad`, detaches its result or is
        `once_differentiable`). It also raises when a custom backward on that path
        returns zeros built without the incoming gradient, such as a rounding op's:
        give such a term an analytic `jacobian`. A `torch.compile`d function in a
        time-local term without `jacobian` raises torch's `RuntimeError` at the first
        linearization, whose batched backward passes it cannot run.

        Args:
            name: The name of the term.
            fn: The term function, `fn(...) -> (B, ..., k)`, or a `TermFn`, which
                brings its own `reads`, `jacobian` and `window`. A keyword given
                here replaces the bundle's.
            weight: A number, or a tensor of the output's shape with or without the
                batch axis. A negative number is refused (`ArgumentError`), and a
                negative entry of a tensor is not checked.
            kernel: Optional robust kernel.
            reads: The names `fn` reads, by default its positional parameter names.
            jacobian: Optional analytic Jacobian. Without it the Jacobian comes from
                autodiff.
            window: The window k of a time-local term.
        """
        self._add(name, fn, "residual", weight, kernel, jacobian, reads, window)

    def scalar(
        self,
        name: str,
        fn: Callable[..., torch.Tensor] | TermFn,
        *,
        weight: float | torch.Tensor = 1.0,
        reads: tuple[str, ...] | None = None,
    ) -> None:
        """Add a term that is already a loss.

        First-order solvers minimize it like any other term. Gauss-Newton and LM only
        add its gradient, and its curvature is ignored.

        Args:
            name: The name of the term.
            fn: The term function, `fn(...) -> (B,)`, or a `TermFn`, which brings its
                `reads`. It may not carry a `jacobian` or a `window`.
            weight: A number, or a tensor () or (B,).
            reads: The names `fn` reads, as for `residual`.
        """
        self._add(name, fn, "scalar", weight, None, None, reads, None)

    def equality(
        self,
        name: str,
        fn: Callable[..., torch.Tensor] | TermFn,
        *,
        weight: float | torch.Tensor = 1.0,
        reads: tuple[str, ...] | None = None,
        jacobian: Callable[..., dict[str, torch.Tensor]] | None = None,
    ) -> None:
        """Add the constraint `fn(...) = 0`, with one row per entry of the output.

        A constraint term is no part of the loss. `SequentialQP` holds its rows at
        every step.

        Args:
            name: The name of the term.
            fn: The term function, `fn(...) -> (B, ..., k)`, or a `TermFn`, which
                brings its own `reads` and `jacobian` and may not carry a `window`.
            weight: A positive number, or a tensor of the output's shape (with or
                without the batch axis) without a negative entry. It scales the rows:
                where the rows of a step cannot all hold, a row's violation counts
                `weight` times. The number 0 switches the term off, as for a cost
                term, and an entry 0 of a tensor switches its row off. A negative
                number is refused (`ArgumentError`). A negative entry of a tensor is
                not checked, since that would read its values back, and turns its row
                around. Rows whose weighted Jacobian entries are a hundredth or less
                (against variables in natural units) can give way where they could
                hold, by `solve_qp`'s elastic cap: scale such a term up.
            reads: The names `fn` reads, as for `residual`.
            jacobian: Optional analytic Jacobian, as for `residual`.
        """
        self._add(name, fn, "equality", weight, None, jacobian, reads, None, 0.0, 0.0)

    def inequality(
        self,
        name: str,
        fn: Callable[..., torch.Tensor] | TermFn,
        *,
        lower: float | torch.Tensor | None = None,
        upper: float | torch.Tensor | None = None,
        weight: float | torch.Tensor = 1.0,
        reads: tuple[str, ...] | None = None,
        jacobian: Callable[..., dict[str, torch.Tensor]] | None = None,
    ) -> None:
        """Add the constraint `lower <= fn(...) <= upper`, with one row per entry.

        The function is the one a cost term would take:
        `inequality("clear", terms.self_clearance(..., hinge=False), upper=0.0)` holds
        `margin - distance <= 0` with the residual and Jacobian that the hinged cost
        is made of.

        Args:
            name: The name of the term.
            fn: The term function, `fn(...) -> (B, ..., k)`, or a `TermFn`, as for
                `equality`.
            lower: A number or a tensor of the output's shape (with or without the
                batch axis), in the output's unit. None leaves that side open.
            upper: Like `lower`. At least one side is given.
            weight: A positive number, or a (B, ..., k) or (..., k) tensor, as for
                `equality`.
            reads: The names `fn` reads, as for `equality`.
            jacobian: Optional analytic Jacobian, as for `equality`.

        Raises:
            ArgumentError: Neither `lower` nor `upper` is given.
        """
        if lower is None and upper is None:
            raise ArgumentError(
                f"inequality term {name!r} needs a bound: give lower=, upper= or both"
            )
        self._add(
            name, fn, "inequality", weight, None, jacobian, reads, None, lower, upper
        )

    def with_(
        self,
        *,
        data: Mapping[str, Any] | None = None,
        weights: Mapping[str, float | torch.Tensor] | None = None,
        free: Mapping[str, torch.Tensor] | None = None,
    ) -> Problem:
        """Return a new problem with other data, weights or frozen coordinates.

        This problem is left as it was. The new problem is sealed: register every term
        before calling `with_`.

        Args:
            data: Entries to add, or to replace those of the same name. A new name
                may not be a variable, a cached value or a keyword-only parameter
                whose default a term keeps (`residual`).
            weights: Weight overrides by term name. `weights[name] = 0` switches a
                term off.
            free: A bool mask over the tangent coordinates of a variable, (n,) or
                (B, n), by variable name. Unlisted variables stay free. For a time
                variable the mask may cover one knot, and it is then repeated over
                time.

        Returns:
            The new, sealed problem.

        Raises:
            ArgumentError: A new data name already in use, or a negative number as
                the weight of a term with rows.
            UnknownNameError: A weight of an unknown term, or a mask of an unknown
                variable.
            ShapeError: A mask that covers neither the variable nor one knot of it.
        """
        problem = self._copy()

        if data is not None:
            for name in data:
                if name not in self._data:
                    self._require_new_name(name)
            problem._data = {**self._data, **data}

        if weights is not None:
            for name, weight in weights.items():
                if name not in self._terms:
                    raise UnknownNameError("term", name, valid=list(self._terms))
                _require_row_weight(name, self._terms[name].kind, weight)
            problem._weights = {**self._weights, **weights}

        # A mask of one knot is repeated over the knots of a time variable.
        if free is not None:
            problem._free = {}
            for name, mask in self._known_variables(free).items():
                span = self._slices[name]
                size = span.stop - span.start
                knots = self._variables[name].shape[1] if name in self._time else 1
                if mask.shape[-1] * knots != size and mask.shape[-1] != size:
                    raise ShapeError(
                        f"free mask of {name!r} has {mask.shape[-1]} entries, "
                        f"expected {size}",
                    )

                problem._free[name] = mask.repeat(
                    *([1] * (mask.ndim - 1)), size // mask.shape[-1]
                )
        return problem

    # ── evaluation ──────────────────────────────────────────────────────

    def evaluate(
        self, x: Values | None = None
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor], dict[str, dict[str, Any]]]:
        """Evaluate the loss, the loss of each term and their diagnostics at once.

        A term may return `(value, info)` instead of `value`: `info` is a dict of
        diagnostics (counts, inlier ratios) kept beside the loss and never
        differentiated. Its tensors are detached.

        Args:
            x: Variable values {name: (B, *event)}, by default the problem's
                variables.

        Returns:
            `(loss, terms, info)`. `loss` is the (B,) total, differentiable with
            respect to `x` and the sum of `terms` in registration order. `terms` is
            the (B,) weighted loss of every active term, by name. `info` holds the
            info of the active terms that returned one, by name.
        """
        return evaluate(self, x)

    def loss(self, x: Values | None = None) -> torch.Tensor:
        """Compute the total loss per batch element, differentiable w.r.t. `x`.

        Args:
            x: Variable values {name: (B, *event)}, by default the problem's
                variables.

        Returns:
            (B,) loss.
        """
        return evaluate(self, x)[0]

    def residuals(self, x: Values | None = None) -> dict[str, torch.Tensor]:
        """Return the unweighted output of every active residual term by name.

        Args:
            x: Variable values {name: (B, *event)}, by default the problem's
                variables.

        Returns:
            (B, m) output of each term.
        """
        return residuals(self, x)

    def linearize(
        self, x: Values | None = None
    ) -> tuple[Normal | BandedNormal | ArrowNormal, torch.Tensor]:
        """Build the Gauss-Newton normal equations and the loss at `x`.

        All terms without an analytic Jacobian are differentiated together in one
        traced evaluation, so cached values are computed once and their dependence on
        the variables is kept. Robust kernels enter as iteratively reweighted least
        squares.

        Args:
            x: Variable values {name: (B, *event)}, by default the problem's
                variables.

        Returns:
            The normal equations (a `Normal`, `BandedNormal` or `ArrowNormal`) and
            the (B,) loss.
        """
        return linearize(self, x)[:2]

    def gradient(
        self, x: Values | None = None, *, create_graph: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        """Compute the loss, its gradient and the loss of each term at once.

        Args:
            x: Variable values {name: (B, *event)}, by default the problem's
                variables.
            create_graph: Keep the gradient differentiable w.r.t. data tensors.

        Returns:
            The (B,) loss, its (B, N) gradient in tangent coordinates (frozen
            coordinates zeroed) and the detached (B,) loss of every active term, by
            name.
        """
        return gradient(self, x, create_graph=create_graph)

    # ── stepping ────────────────────────────────────────────────────────

    def retract(self, x: Values, delta: torch.Tensor) -> dict[str, torch.Tensor]:
        """Step every variable along a tangent vector and clamp it to its bounds.

        Args:
            x: Variable values {name: (B, *event)}.
            delta: (B, N) stacked tangent step.

        Returns:
            The stepped values, each variable (B, *event).
        """
        return self._clamp(
            {
                name: self._manifolds[name].retract(value, delta[:, self._slices[name]])
                for name, value in x.items()
            }
        )

    def project(self, x: Values) -> dict[str, torch.Tensor]:
        """Map ambient tensors back onto their manifolds and bounds.

        Args:
            x: Variable values {name: (B, *event)}.

        Returns:
            The projected values, each variable (B, *event).
        """
        return self._clamp(
            {name: self._manifolds[name].project(value) for name, value in x.items()}
        )

    def step_bounds(self, x: Values) -> tuple[torch.Tensor, torch.Tensor] | None:
        """Return the allowed tangent step at `x`, or None without bounds.

        Args:
            x: Variable values {name: (B, *event)}.

        Returns:
            (B, N) lower and (B, N) upper bound of the step.
        """
        if not self._bounds:
            return None

        first = next(iter(x.values()))
        lower = first.new_full((first.shape[0], self._tangent_dim), -float("inf"))
        upper = first.new_full((first.shape[0], self._tangent_dim), float("inf"))
        for name, (low, high) in self._bounds.items():
            lower[:, self._slices[name]], upper[:, self._slices[name]] = (
                self._manifolds[name].tangent_bounds(x[name], lower=low, upper=high)
            )
        return lower, upper

    def slices(self) -> dict[str, slice]:
        """Return the position of each variable in the stacked tangent vector."""
        return dict(self._slices)

    # ── internals ───────────────────────────────────────────────────────

    def _add(
        self,
        name: str,
        fn: Callable[..., torch.Tensor] | TermFn,
        kind: str,
        weight: float | torch.Tensor,
        kernel: RobustKernel | None,
        jacobian: Callable[..., dict[str, torch.Tensor]] | None,
        reads: tuple[str, ...] | None,
        window: int | None,
        lower: float | torch.Tensor | None = None,
        upper: float | torch.Tensor | None = None,
    ) -> None:
        """Register a term of `kind`.

        A keyword given to the public method replaces the `TermFn` bundle's.
        """
        if isinstance(fn, TermFn):
            reads = reads if reads is not None else fn.reads
            jacobian = jacobian if jacobian is not None else fn.jacobian
            window = window if window is not None else fn.window
            fn = fn.fn

        # scalar and the constraint kinds take no such keyword, so a jacobian or
        # window here came with the bundle.
        if kind == "scalar" and (jacobian is not None or window is not None):
            raise ArgumentError(
                f"scalar term {name!r}: a scalar term takes no jacobian or window"
            )
        if kind in CONSTRAINTS and window is not None:
            raise ArgumentError(
                f"{kind} term {name!r}: a constraint term takes no window"
            )

        _require_row_weight(name, kind, weight)
        self._require_unsealed(name)
        if name in self._terms:
            raise ArgumentError(f"a term named {name!r} already exists")

        reads, keyword_defaults = self._resolve_reads(name, fn, reads)

        term = Term(
            name,
            fn,
            kind=kind,
            reads=reads,
            weight=weight,
            kernel=kernel,
            jacobian=jacobian,
            window=window,
            lower=lower,
            upper=upper,
        )

        # The autodiff columns of a time-local term come from a derivative of a
        # backward pass, so its path must be twice differentiable.
        if window is not None and jacobian is None:
            require_twice_differentiable(self, term)
        self._terms[name] = term
        if keyword_defaults:
            self._keyword_defaults = {
                **self._keyword_defaults,
                f"{kind} term {name!r}": keyword_defaults,
            }

    def _copy(self) -> Problem:
        """Return a sealed problem that shares this one's tensors.

        The copy has registries of its own.
        """
        problem = copy.copy(self)
        problem._terms, problem._cached = dict(self._terms), dict(self._cached)
        problem._sealed = True
        return problem

    def _require_unsealed(self, name: str) -> None:
        if self._sealed:
            raise ArgumentError(
                f"cannot register {name!r}: this problem was made by with_ (or by run, "
                "solve_constrained or solve_layer for a callback) and is sealed; "
                "register every term on the problem before solving it or deriving it "
                "with with_, and change data, weights or free masks with with_"
            )

    def _require_new_name(self, name: str) -> None:
        if name in self._variables or name in self._data or name in self._cached:
            raise ArgumentError(
                f"name {name!r} is already used by a variable, data tensor or cached "
                "value",
            )

        keeping = [
            owner
            for owner, defaults in self._keyword_defaults.items()
            if name in defaults
        ]
        if keeping:
            raise ArgumentError(
                f"name {name!r} would never be read by {', '.join(keeping)}: each "
                f"keeps the default of its keyword-only parameter {name!r} (a term's "
                "reads are passed by position); make the parameter positional to read "
                "it, or bind it with functools.partial to fix its value"
            )

    def _resolve_reads(
        self, name: str, fn: Callable[..., Any], reads: tuple[str, ...] | None
    ) -> tuple[tuple[str, ...], tuple[str, ...]]:
        """Return the names `fn` reads and the keyword defaults it keeps.

        The second tuple names the keyword-only parameters whose default `fn` keeps
        when `reads` is None.
        """
        known = [*self._variables, *self._data, *self._cached]
        keyword_defaults: tuple[str, ...] = ()
        if reads is None:
            # A term is called with its reads by position, so a keyword-only parameter
            # is no read: one without a default could never be filled, and one with a
            # default named like an entry would silently not read it.
            parameters = inspect.signature(fn).parameters.values()
            keyword_only = [
                parameter
                for parameter in parameters
                if parameter.kind is inspect.Parameter.KEYWORD_ONLY
            ]

            unfilled = [
                parameter.name
                for parameter in keyword_only
                if parameter.default is inspect.Parameter.empty
            ]
            if unfilled:
                raise ArgumentError(
                    f"{name!r} has the keyword-only parameters {unfilled}, and a "
                    "term's reads are passed by position; make them positional (a "
                    "functools.partial binds keywords after the parameters the term "
                    "reads)"
                )

            # A keyword that functools.partial binds is filled; the callable is the
            # one whose signature inspect reported.
            unwrapped = inspect.unwrap(fn)
            bound = (
                unwrapped.keywords if isinstance(unwrapped, functools.partial) else {}
            )
            keyword_defaults = tuple(
                parameter.name
                for parameter in keyword_only
                if parameter.name not in bound
            )

            shadowed = [default for default in keyword_defaults if default in known]
            if shadowed:
                raise ArgumentError(
                    f"{name!r} keeps the default of its keyword-only parameters "
                    f"{shadowed}, which are variable, data or cached value names it "
                    "would never read (a term's reads are passed by position); make "
                    "them positional to read them, or bind them with "
                    "functools.partial to fix their value"
                )

            reads = tuple(
                parameter.name
                for parameter in parameters
                if parameter.kind is not inspect.Parameter.KEYWORD_ONLY
            )

        for read in reads:
            if read not in known:
                error = UnknownNameError(
                    "variable, data or cached value", read, valid=known
                )
                error.add_note(
                    f"{name!r} reads it; register cached values before the terms that "
                    "read them"
                )
                raise error
        return tuple(reads), keyword_defaults

    def _known_variables(self, mapping: Mapping[str, Any] | None) -> Mapping[str, Any]:
        mapping = mapping or {}
        for name in mapping:
            if name not in self._variables:
                raise UnknownNameError("variable", name, valid=list(self._variables))
        return mapping

    def _clamp(self, x: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        for name, (lower, upper) in self._bounds.items():
            x[name] = torch.minimum(torch.maximum(x[name], lower), upper)
        return x


__all__ = ["Problem", "Term", "TermFn"]
