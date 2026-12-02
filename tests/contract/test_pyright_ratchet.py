"""Pyright's errors in `src` are a shrink-only ratchet (E4, C-TEST-2).

No new error appears, and the count only falls. Today's errors sit in
`tests/contract/ratchets/pyright.json` (`"path::symbol rule"` to the count of errors
and the reason, `CAP` errors at most, today's total). The fix that clears an error
lowers its count or removes its entry, and lowers `CAP`. Pyright takes seconds, so the
full tier runs this and the fast tier does not.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from collections import Counter
from functools import cache
from pathlib import Path

import pytest

from ._ratchet_sites import REPO, compare, counts, site

pytestmark = pytest.mark.slow

RATCHET = Path(__file__).parent / "ratchets" / "pyright.json"
CAP = 44


@cache  # one pyright run serves both tests
def _sites() -> Counter[str]:
    """Run pyright on `src` and count its errors by ratchet key and rule."""
    command = [
        sys.executable,
        "-m",
        "pyright",
        "--outputjson",
        f"--pythonpath={sys.executable}",
        "src",
    ]
    # No "new version" line in the JSON.
    environment = {**os.environ, "PYRIGHT_PYTHON_IGNORE_WARNINGS": "1"}

    # Pyright exits 1 whenever it reports an error. The JSON on stdout is the result
    # either way.
    run = subprocess.run(
        command, cwd=REPO, capture_output=True, text=True, env=environment, check=False
    )
    report = json.loads(run.stdout)
    return Counter(
        f"{site(Path(error['file']), error['range']['start']['line'] + 1)} "
        f"{error.get('rule', 'error')}"
        for error in report["generalDiagnostics"]
        if error["severity"] == "error"
    )


def test_src_has_no_new_pyright_error() -> None:
    """Pyright reports no error beyond the ratchet, which holds at most `CAP`."""
    assert sum(counts(RATCHET).values()) <= CAP, (
        f"the pyright ratchet holds at most {CAP} errors"
    )
    over, _ = compare(RATCHET, _sites())
    assert over == [], f"`pyright src` reports new errors: {over}"


def test_pyright_ratchet_has_no_stale_entries() -> None:
    """No ratchet entry counts more errors than pyright reports.

    An error that is gone leaves the ratchet in the commit that fixes it.
    """
    _, under = compare(RATCHET, _sites())
    assert under == [], (
        "lower these counts in tests/contract/ratchets/pyright.json "
        f"(drop an entry at 0): {under}"
    )
