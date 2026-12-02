"""The CPU counters of the hot entry points never grow (principle 5.8).

`benchmarks/run.py --counters-only` measures on CPU, for every counter row its
docstring lists, the graph breaks, recompiles, top-level operators and host-syncing
operators. It compares them with `benchmarks/thresholds/torch-<version>.json`. It
exits 1 when a counter is above its threshold, a row has no threshold, or the
installed torch has no thresholds file. The same run checks the solver rows' accuracy
against `benchmarks/thresholds/accuracy.json`. It runs in a child process with the
internal checks off: they add host syncs and operators, and the switch is read once,
at import. Marked `slow` (about a minute).

Each hot path, the list `tools/hot_path_lint.py` watches and contract 09 names, has
counter rows in every thresholds file, so no hot path goes ungated.
"""

from __future__ import annotations

import json
import os
import runpy
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]

# tools/ is scripts, not a package.
LINT = runpy.run_path(str(REPO / "tools" / "hot_path_lint.py"))

# Contract 09's hot paths, each with the counter rows (row-id prefixes in
# benchmarks/run.py) whose calls run it.
HOT_PATH_ROWS = {
    # Forward kinematics composes every joint transform through `lie`.
    "lie": {"fk_joints"},
    "kinematics": {"fk_joints", "jacobian"},
    "dynamics": {"rnea", "crba", "aba"},
    # The dynamics passes run the spatial algebra and inertias.
    "spatial": {"rnea", "crba", "aba"},
    # solve_ik evaluates the pose and limit terms.
    "terms": {"ik"},
    # solve_ik runs the Levenberg-Marquardt step.
    "optim/solvers": {"ik"},
    # Every step linearizes the terms.
    "src/better_robot/optim/linearization.py": {"ik"},
    # Every step also solves the normal equations.
    "src/better_robot/optim/linear.py": {"ik"},
    # One cold solve_qp of seeded random programs.
    "src/better_robot/optim/qp.py": {"qp"},
}


@pytest.mark.slow
def test_cpu_counters_stay_within_their_thresholds(tmp_path: Path) -> None:
    """The CPU counter run of `benchmarks/run.py` exits 0.

    A grown counter fails: remove the new graph break, recompile, operator or host sync
    it names.
    """
    command = [
        sys.executable,
        str(REPO / "benchmarks" / "run.py"),
        "--counters-only",
        "--device",
        "cpu",
    ]
    command += ["--out", str(tmp_path / "counters.json")]
    env = {**os.environ, "BETTER_ROBOT_INTERNAL_CHECKS": "0"}

    completed = subprocess.run(
        command,
        cwd=REPO,
        env=env,
        capture_output=True,
        text=True,
        timeout=900,
        check=False,
    )

    assert completed.returncode == 0, (
        "a CPU counter is above its threshold, or a solver row's accuracy passed its "
        "bound: remove what caused it; a change that needs it, or that lowers a "
        "counter, rewrites benchmarks/thresholds/ on a clean commit in a commit of its "
        "own with a Why: line\n" + completed.stdout[-4000:] + completed.stderr[-2000:]
    )


def test_each_hot_path_of_contract_09_has_counter_rows() -> None:
    """Every hot path has counter rows in every thresholds file.

    A hot path without a counter row is ungated: add its row to `benchmarks/run.py`
    and to the thresholds.
    """
    # test_hot_path_lint.py keeps contract 09 equal to the lint's watched paths.
    watched = {*LINT["WATCHED_DIRS"], *LINT["WATCHED_FILES"]}
    assert watched == set(HOT_PATH_ROWS), (
        f"the hot paths are {sorted(watched)}: map each in HOT_PATH_ROWS to its rows"
    )

    thresholds = sorted((REPO / "benchmarks" / "thresholds").glob("torch-*.json"))
    assert thresholds, "benchmarks/thresholds/ holds no thresholds file"

    for path in thresholds:
        rows = {
            row["row"].split("/")[0] for row in json.loads(path.read_text())["rows"]
        }
        missing = {
            hot_path: sorted(names - rows)
            for hot_path, names in HOT_PATH_ROWS.items()
            if names - rows
        }
        assert not missing, (
            f"{path.name}: hot paths without their counter rows: {missing}"
        )
