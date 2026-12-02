"""One test over a table of cases, whose assertion names each failed case.

Every case runs. A sweep over every public object or page is one test, not one test id
per case, so the suite's count tracks its behaviours. The failure message still lists
every offender by name.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable

import pytest


def failures[Case](check: Callable[[Case], object], cases: Iterable[Case]) -> list[str]:
    """Run `check` on every case and describe each case on which it raises.

    A failure does not stop the rest. An empty table fails, as an empty parametrization
    does (`empty_parameter_set_mark` in `pyproject.toml`).

    Args:
        check: The check to run on one case. It raises when the case fails.
        cases: The table of cases.

    Returns:
        `"<case>: <error>"` for every case on which `check` raises, in order.
    """
    cases = list(cases)
    if not cases:
        pytest.fail("the table has no case, so the test checks nothing")

    found = []
    for case in cases:
        try:
            check(case)
        # Reported below, with every other case.
        except (Exception, pytest.fail.Exception) as error:  # noqa: BLE001
            found.append(f"{case}: {type(error).__name__}: {error}")
    return found
