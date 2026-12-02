"""Ruff's contract rules with open sites in `src`, as shrink-only ratchets.

The rules are `N` (C-NAME-2; `pyproject.toml` turns N803 and N806 off in `lie`,
`spatial`, `kinematics` and `dynamics`, whose locals use monogram names, C-NAME-1),
`D1` without `D107` (C-DOC-1), `ANN001` (C-TEST-2) and `SLF001` (C-EXT-3). `SLF001`
also keeps every module off another object's private attributes, the no-probing rule
for `_` names. Open sites sit in `tests/contract/ratchets/ruff.json`
(`"path::symbol CODE"` to the count of sites and the reason). The ratchet only
shrinks, and the fix that clears a site lowers its count or removes its entry. The
rules run here on `src` only, not in `select` in `pyproject.toml`, which lints the
tests and examples too. `PERMANENT` holds the sites that are design, not debt (key to
its count and the reason), such as `optim`'s matrix of the normal equations `H`
(C-NAME-1). A site beyond its count is new.
"""

from __future__ import annotations

import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

from ._ratchet_sites import REPO, compare, site

CODES = "N,D1,ANN001,SLF001"
RATCHET = Path(__file__).parent / "ratchets" / "ruff.json"

# The state's world geometry does not use this side door. The model memo keeps it by
# design: a plan or value is derived by the package that uses it, which `model` may
# not import (edge table), and stored through the memo's one writer.
MODEL_MEMO = (
    "kinematics and dynamics fill the model's memo through its one writer, "
    "Model._plan / Model._value"
)

# Private names shared inside one module or one class. optim's rule is that a private
# name is used only by the module that defines it
# (`tests/optim/test_problem.py::test_each_private_name_is_used_only_by_the_module_that_defines_it`).  # noqa: E501, W505
SAME_MODULE = (
    "ArrowNormal factors and reorders its time band through the BandedNormal it "
    "holds, a class of its module"
)
SAME_CLASS = (
    "a Problem method fills the private registries of the copy it made "
    "(copy.copy(self)), a Problem"
)
NORMAL_MATRIX = (
    "the matrix of the normal equations, H (H_a, H_b: two of them), as its math "
    "writes it; C-NAME-1"
)
PERMANENT: dict[str, tuple[int, str]] = {
    "src/better_robot/dynamics/_world.py::dynamics_plan SLF001": (1, MODEL_MEMO),
    "src/better_robot/dynamics/_world.py::world_kinematics SLF001": (1, MODEL_MEMO),
    "src/better_robot/kinematics/_fk.py::joint_map SLF001": (1, MODEL_MEMO),
    "src/better_robot/kinematics/_fk.py::world_frames SLF001": (1, MODEL_MEMO),
    "src/better_robot/kinematics/_plans.py::fk_plan SLF001": (1, MODEL_MEMO),
    "src/better_robot/kinematics/_plans.py::jacobian_plan SLF001": (1, MODEL_MEMO),
    "src/better_robot/kinematics/configuration.py::manifold_plan SLF001": (
        1,
        MODEL_MEMO,
    ),
    "src/better_robot/kinematics/configuration.py::mimic_plan SLF001": (1, MODEL_MEMO),
    "src/better_robot/optim/linear.py::ArrowNormal.masked SLF001": (1, SAME_MODULE),
    "src/better_robot/optim/linear.py::ArrowNormal.predicted_decrease SLF001": (
        1,
        SAME_MODULE,
    ),
    "src/better_robot/optim/linear.py::ArrowNormal.solve SLF001": (4, SAME_MODULE),
    "src/better_robot/optim/linear.py::Normal.masked N806": (1, NORMAL_MATRIX),
    "src/better_robot/optim/linearization.py::check_jacobian N806": (2, NORMAL_MATRIX),
    "src/better_robot/optim/problem.py::Problem._copy SLF001": (3, SAME_CLASS),
    "src/better_robot/optim/problem.py::Problem.with_ SLF001": (4, SAME_CLASS),
}


def _sites() -> Counter[str]:
    """Count the findings of ruff's contract rules in `src` by key and code."""
    command = [
        sys.executable,
        "-m",
        "ruff",
        "check",
        "src",
        f"--select={CODES}",
        "--output-format=json",
        "--exit-zero",
    ]

    run = subprocess.run(command, cwd=REPO, capture_output=True, text=True, check=True)
    findings = json.loads(run.stdout)
    return Counter(
        f"{site(Path(finding['filename']), finding['location']['row'])} "
        f"{finding['code']}"
        for finding in findings
    )


def _open_sites() -> Counter[str]:
    """Count ruff's sites less the `PERMANENT` ones.

    The sites of a permanent key beyond its count stay.
    """
    return _sites() - Counter({key: count for key, (count, _) in PERMANENT.items()})


def test_src_breaks_no_ruff_contract_rule_anew() -> None:
    """No ruff contract rule has more open sites than the ratchet allows.

    A new site fails: a descriptive name (N), a docstring (D1), an annotation
    (ANN001), no other object's private attribute (SLF001).
    """
    over, _ = compare(RATCHET, _open_sites())
    assert over == [], f"`ruff check src --select {CODES}` reports new sites: {over}"


def test_ruff_ratchet_has_no_stale_entries() -> None:
    """No ratchet or `PERMANENT` entry counts more sites than ruff finds.

    A site that passes now leaves the ratchet, or `PERMANENT`, in the commit that
    fixes it.
    """
    found = _sites()
    _, under = compare(RATCHET, _open_sites())
    gone = [
        f"{key}: {found[key]} (permanent {count})"
        for key, (count, _) in PERMANENT.items()
        if found[key] < count
    ]

    assert under == [], (
        "lower these counts in tests/contract/ratchets/ruff.json "
        f"(drop an entry at 0): {under}"
    )
    assert gone == [], f"lower these counts in PERMANENT (drop an entry at 0): {gone}"
