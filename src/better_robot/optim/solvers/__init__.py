"""Solvers, one module per solver.

A solver is `init(problem, x) -> State` and `step(problem, state) -> State`.

Every tensor in `State` is batch-first. A step computes all batch elements and keeps
the old value where an element is done or its step was rejected, so shapes never
change. `step` itself reads no tensor back to Python, except the `LBFGS` line search.
It reads one flag per trial, to stop once every problem has its step, and
`stop_search=False` runs every trial instead. `base` holds `Solver`, `State` and the
rules more than one solver follows. A solver module holds what is its own.
"""

from __future__ import annotations

from .base import DIAGNOSTICS, Solver, State
from .gauss_newton import GaussNewton
from .lbfgs import LBFGS
from .levenberg_marquardt import LevenbergMarquardt
from .sequential_qp import SequentialQP, track
from .torch_optim import TorchOptim

__all__ = [
    "DIAGNOSTICS",
    "LBFGS",
    "GaussNewton",
    "LevenbergMarquardt",
    "SequentialQP",
    "Solver",
    "State",
    "TorchOptim",
    "track",
]
