"""Optimization over named tensors, with terms that are plain functions.

The solvers are `torch.optim`, Gauss-Newton, Levenberg-Marquardt (LM) and sequential
QP.

A `Problem` holds variables, each a named tensor (B, *event). The B problems of a batch
are independent. A term is a plain function whose positional parameter names are the
variables, `data` tensors or `cached` values it reads. `TermFn` bundles a function with
its reads, an analytic `jacobian` or a time `window`. A problem is read-only once
built: registering a term adds a name, and `with_` returns a new problem with other
data, weights or free masks. `Problem.equality` and `Problem.inequality` register
constraint terms, which are rows of a step and never part of the loss.

`Problem.loss` is an ordinary differentiable (B,) tensor, so any `torch.optim`
optimizer can minimize it (`TorchOptim`). `Problem.linearize` builds the Gauss-Newton
normal equations from the same terms. They are a `Normal` (dense), a `BandedNormal`
(block-tridiagonal, for trajectories declared with `Problem(time=...)`) or an
`ArrowNormal` (banded, bordered by variables shared over time), and all three solve
the same way.

The solvers (`LevenbergMarquardt`, `GaussNewton`, `LBFGS`, `SequentialQP`) are
`init(problem, x) -> State` and `step(problem, state) -> State`. `SequentialQP`, the
one that holds constraint terms, makes each step a quadratic program of `solve_qp`.
`track` takes one such step per call (differential inverse kinematics). `solve` runs
one solver, and `run` chains `Phase`s with weight overrides and frozen coordinates.
`solve_layer` makes the solution differentiable w.r.t. the data, and
`solve_constrained` adds hard constraints (augmented Lagrangian). `check_jacobian`
tests every analytic `jacobian` and `window` against autodiff. Robust kernels
(`Huber`, `Cauchy`, ...) down-weight outliers.

This package imports torch and `better_robot.exceptions` only (its errors are the
library's error tree) and knows nothing about robots. Robot terms live in
`better_robot.terms`.

```python
import torch
from better_robot.optim import LevenbergMarquardt, Problem, solve

problem = Problem({"x": torch.zeros(4, 2)}, data={"target": torch.randn(4, 2)})
problem.residual("fit", lambda x, target: x - target)
result = solve(problem, LevenbergMarquardt(), iterations=20)  # result.x["x"]: (4, 2)
```
"""

from __future__ import annotations

from .kernels import Cauchy, GemanMcClure, Huber, RobustKernel, Tukey
from .constrained import solve_constrained
from .linear import ArrowNormal, BandedNormal, Normal
from .manifold import Euclidean, Manifold
from .phases import Phase, Result, run, solve, solve_layer
from .linearization import check_jacobian
from .problem import Problem, Term, TermFn
from .qp import QPSolution, solve_qp
from .solvers import (
    LBFGS,
    GaussNewton,
    LevenbergMarquardt,
    SequentialQP,
    Solver,
    State,
    TorchOptim,
    track,
)

__all__ = [
    "ArrowNormal",
    "BandedNormal",
    "Cauchy",
    "Euclidean",
    "GaussNewton",
    "GemanMcClure",
    "Huber",
    "LBFGS",
    "LevenbergMarquardt",
    "Manifold",
    "Normal",
    "Phase",
    "Problem",
    "QPSolution",
    "Result",
    "RobustKernel",
    "SequentialQP",
    "Solver",
    "State",
    "Term",
    "TermFn",
    "TorchOptim",
    "Tukey",
    "check_jacobian",
    "run",
    "solve",
    "solve_constrained",
    "solve_layer",
    "solve_qp",
    "track",
]
