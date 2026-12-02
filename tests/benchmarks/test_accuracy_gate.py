"""The accuracy gate of `benchmarks/run.py` fails on each bad value.

A measured value outside its bound fails the run. So does a value that is not a finite
number, which compares false with every bound, and a row with bounds that the run did
not measure.
"""

from __future__ import annotations

import json
import math
import runpy
from pathlib import Path

RUN = runpy.run_path(
    str(Path(__file__).resolve().parents[2] / "benchmarks" / "run.py"),
    run_name="accuracy_gate",
)


def test_a_measured_value_that_is_not_finite_is_a_problem() -> None:
    """Each bounded field set to NaN, then to inf, is one not-finite problem.

    Every field of every bounded row counts once. Such a value passed as within bounds.
    """
    bounds = json.loads(RUN["ACCURACY"].read_text())
    for value in (math.nan, math.inf):
        rows = [
            {"row": key, **dict.fromkeys(fields, value)}
            for key, fields in bounds.items()
        ]
        problems = RUN["accuracy_problems"](rows, selected=None)

        assert len(problems) == sum(len(fields) for fields in bounds.values()), problems
        assert all(
            problem.endswith(f"{value} is not finite") for problem in problems
        ), problems


def test_a_row_with_bounds_that_a_full_run_did_not_measure_is_a_problem() -> None:
    """A run names every bounded row that it selected but did not measure.

    This is what `check_thresholds` does for counters. A full run (`selected=None`)
    names every bounded row it did not measure, and a run of `--rows` only the selected
    ones. Such a row was skipped in every run.
    """
    keys = list(json.loads(RUN["ACCURACY"].read_text()))
    accuracy_problems = RUN["accuracy_problems"]

    assert accuracy_problems([], selected=None) == [
        f"{key}: has accuracy bounds but was not measured" for key in keys
    ]
    assert (
        accuracy_problems([], selected={keys[0], "fk_joints/panda/B1"})
        == accuracy_problems([], selected=None)[:1]
    )
    assert accuracy_problems([], selected=set()) == []
