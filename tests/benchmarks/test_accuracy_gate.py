"""``benchmarks/run.py``'s accuracy gate: a measured value outside its bound fails the run, and so does one that is not
a finite number, which compares false with every bound."""

from __future__ import annotations

import json
import math
import runpy
from pathlib import Path

RUN = runpy.run_path(str(Path(__file__).resolve().parents[2] / "benchmarks" / "run.py"), run_name="accuracy_gate")


def test_a_measured_value_that_is_not_finite_is_a_problem() -> None:
    """Every field of every bounded row set to NaN, then to inf, is one problem each; it passed as within bounds."""
    bounds = json.loads(RUN["ACCURACY"].read_text())
    for value in (math.nan, math.inf):
        rows = [{"row": key, **dict.fromkeys(fields, value)} for key, fields in bounds.items()]
        problems = RUN["accuracy_problems"](rows)
        assert len(problems) == sum(len(fields) for fields in bounds.values()), problems
        assert all(problem.endswith(f"{value} is not finite") for problem in problems), problems
