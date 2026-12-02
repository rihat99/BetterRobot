"""The `path::symbol` key of a linter finding, and the check of a counted ratchet.

A counted ratchet (`tests/contract/ratchets/*.json`) maps a key to
`{"count": n, "reason": ...}`: `n` open sites under that key, so a second site inside
a listed symbol fails (principle 6.1). This module compares the sites found with it.
"""

from __future__ import annotations

import ast
import json
from collections.abc import Mapping
from functools import cache
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


@cache
def _scopes(path: Path) -> tuple[tuple[int, int, str], ...]:
    """List every class and function in `path`, outer before inner.

    Returns:
        `(first line, last line, dotted name)` of each class and function.
    """
    scopes: list[tuple[int, int, str]] = []

    def visit(node: ast.AST, prefix: str) -> None:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                name = prefix + child.name
                scopes.append((child.lineno, child.end_lineno or child.lineno, name))
                visit(child, name + ".")
            else:
                visit(child, prefix)

    visit(ast.parse(path.read_text()), "")
    return tuple(scopes)


def site(path: Path, line: int) -> str:
    """Return the ratchet key of one line of a source file.

    Args:
        path: The source file.
        line: The line number, counted from 1.

    Returns:
        `<path from the repository root>::<innermost class or function holding line>`,
        with `<module>` for a line outside any.
    """
    names = [
        name for first, last, name in _scopes(path.resolve()) if first <= line <= last
    ]
    relative = path.resolve().relative_to(REPO).as_posix()
    return f"{relative}::{names[-1] if names else '<module>'}"


def counts(ratchet: Path) -> dict[str, int]:
    """Map each key of a counted ratchet file to its count of open sites."""
    return {
        key: entry["count"] for key, entry in json.loads(ratchet.read_text()).items()
    }


def compare(ratchet: Path, found: Mapping[str, int]) -> tuple[list[str], list[str]]:
    """Compare the sites found with what the counted ratchet file `ratchet` allows.

    Args:
        ratchet: The counted ratchet file.
        found: The count of sites found, keyed like the ratchet.

    Returns:
        `(over, under)`, each sorted and each entry `"key: found (ratchet n)"`. `over`
        holds the keys with more sites than the ratchet allows (new sites to fix).
        `under` holds the keys with fewer (lower or drop the entry with the fix).
    """
    allowed = counts(ratchet)
    over = [
        f"{key}: {found[key]} (ratchet {allowed.get(key, 0)})"
        for key in found
        if found[key] > allowed.get(key, 0)
    ]
    under = [
        f"{key}: {found.get(key, 0)} (ratchet {allowed[key]})"
        for key in allowed
        if found.get(key, 0) < allowed[key]
    ]
    return sorted(over), sorted(under)
