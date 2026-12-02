"""No probing in `src` (principles 4.2).

No `getattr(x, "literal", ...)`, no `hasattr` and no `except AttributeError`: a typed
adapter reads attributes directly and fails loudly. Another object's `_` attribute is
ruff's `SLF001`, which `tests/contract/test_ruff_ratchets.py` checks.
"""

from __future__ import annotations

import ast
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
SRC = REPO / "src" / "better_robot"


def _probes(file: Path) -> set[str]:
    """Find every probe in one source file.

    A probe is a literal-name `getattr`, a `hasattr` or an `except AttributeError`.

    Returns:
        The `path::symbol` of each probe in `file`.
    """
    found: set[str] = set()

    def visit(node: ast.AST, owner: str) -> None:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            owner = node.name

        # A call of hasattr, or of getattr with a literal attribute name.
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and (
                node.func.id == "hasattr"
                or (
                    node.func.id == "getattr"
                    and len(node.args) > 1
                    and isinstance(node.args[1], ast.Constant)
                )
            )
        ):
            found.add(f"{file.relative_to(REPO).as_posix()}::{owner}")

        # An except clause that catches AttributeError, alone or in a tuple.
        if isinstance(node, ast.ExceptHandler) and node.type is not None:
            caught = node.type.elts if isinstance(node.type, ast.Tuple) else [node.type]
            if any(
                isinstance(name, ast.Name) and name.id == "AttributeError"
                for name in caught
            ):
                found.add(f"{file.relative_to(REPO).as_posix()}::{owner}")

        for child in ast.iter_child_nodes(node):
            visit(child, owner)

    visit(ast.parse(file.read_text()), "<module>")
    return found


def test_src_probes_nowhere() -> None:
    sites = sorted(site for file in SRC.rglob("*.py") for site in _probes(file))
    assert sites == [], (
        f"read the attribute directly and let a missing one fail: {sites}"
    )
