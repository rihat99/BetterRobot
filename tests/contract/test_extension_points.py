"""C-EXT: every extension point is a base class or a plain function.

So `src/better_robot` defines no `register_*` function and no module-level mutable
registry, a module-level dict, list or set that a function of the module writes into.
C-EXT-7: the normal equations come from a sink, whose `add`/`finish` seam every sink
shares.
"""

from __future__ import annotations

import ast
import inspect
from pathlib import Path

from better_robot import optim
from better_robot.optim import linear

REPO = Path(__file__).resolve().parents[2]
SRC = REPO / "src" / "better_robot"
MUTATORS = {"append", "extend", "insert", "add", "update", "setdefault", "pop", "clear"}


def _module_mutables(tree: ast.Module) -> set[str]:
    """Find the module-level names bound to a new dict, list or set.

    The value is a display (a comprehension included) or a `dict`, `list` or `set`
    constructor call.
    """
    names: set[str] = set()

    for node in tree.body:
        targets = (
            node.targets
            if isinstance(node, ast.Assign)
            else [node.target]
            if isinstance(node, ast.AnnAssign)
            else []
        )
        value = node.value if isinstance(node, (ast.Assign, ast.AnnAssign)) else None

        literal = isinstance(
            value,
            (ast.Dict, ast.List, ast.Set, ast.DictComp, ast.ListComp, ast.SetComp),
        )
        constructor = (
            isinstance(value, ast.Call)
            and isinstance(value.func, ast.Name)
            and value.func.id in {"dict", "list", "set"}
        )
        if literal or constructor:
            names.update(
                target.id for target in targets if isinstance(target, ast.Name)
            )
    return names


def _registries(file: Path) -> list[str]:
    """Find the registries of one source file.

    A registry is a `register_*` function or a write into a module-level mutable from
    inside a function.

    Returns:
        The `path::symbol` of each one.
    """
    tree = ast.parse(file.read_text())
    mutables = _module_mutables(tree)
    found: list[str] = []

    def visit(node: ast.AST, owner: str) -> None:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            owner = node.name
            if node.name.startswith("register_"):
                found.append(f"{file.relative_to(REPO).as_posix()}::{node.name}")

        # An item assignment into a module-level mutable, or a call of one of its
        # mutating methods.
        written = (
            isinstance(node, ast.Assign)
            and any(
                isinstance(t, ast.Subscript)
                and isinstance(t.value, ast.Name)
                and t.value.id in mutables
                for t in node.targets
            )
        ) or (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr in MUTATORS
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id in mutables
        )
        if written and owner != "<module>":
            found.append(f"{file.relative_to(REPO).as_posix()}::{owner}")

        for child in ast.iter_child_nodes(node):
            visit(child, owner)

    visit(tree, "<module>")
    return found


def test_src_defines_no_registry() -> None:
    """No source file defines a `register_*` function or a mutable registry."""
    found = sorted({site for file in SRC.rglob("*.py") for site in _registries(file)})
    assert found == [], (
        "a registry or register_* function; extend through a base class or a plain "
        f"function: {found}"
    )


def test_normal_equations_come_from_a_sink() -> None:
    """C-EXT-7: sinks share one seam, and only `linear.py` builds a normal.

    Every `*Sink` has `add(columns_a, columns_b, values, *, shared)` and `finish(g)`
    returning a public normal with `solve`, `restrict` and `predicted_decrease`. No
    optim module but `linear.py` builds a normal.
    """
    sinks = [
        value
        for name, value in vars(linear).items()
        if name.endswith("Sink") and inspect.isclass(value)
    ]
    assert sinks

    for sink in sinks:
        parameters = inspect.signature(sink.add).parameters
        assert list(parameters) == [
            "self",
            "columns_a",
            "columns_b",
            "values",
            "shared",
        ], sink
        assert parameters["shared"].kind is inspect.Parameter.KEYWORD_ONLY, sink
        assert list(inspect.signature(sink.finish).parameters) == ["self", "g"], sink

        normal = getattr(optim, inspect.signature(sink.finish).return_annotation)
        assert all(
            callable(getattr(normal, method, None))
            for method in ("solve", "restrict", "predicted_decrease")
        )

    # A call of a normal's constructor in any optim module but linear.py.
    normals = {"Normal", "BandedNormal", "ArrowNormal"}
    built = [
        f"{path.name}: {node.func.id}"
        for path in sorted((SRC / "optim").rglob("*.py"))
        if path.name != "linear.py"
        for node in ast.walk(ast.parse(path.read_text()))
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id in normals
    ]
    assert not built, f"normal equations built outside a sink: {built}"
