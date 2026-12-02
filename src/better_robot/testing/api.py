"""The public API of a package as data.

This module holds every path that a package's `__all__` tree lists, one line describing
each, the snapshot those lines are kept in, and the naming rules the tree follows.

The tree is the package, each name its `__all__` lists, the listed modules recursively,
and the public members of each listed class. Those members are the class's own
attributes without a leading underscore. A name listed at two paths
(`better_robot.Model` and `better_robot.model.Model`) appears under both.

The contract sweeps of both libraries walk `public_objects`. Their snapshot tests
compare `public_api` with `tests/contract/public_api.json` through
`snapshot_differences`, and `python -m better_robot.testing.api_snapshot` writes,
checks and diffs that file. `naming_problems` checks three naming rules of chapter 3
over the tree (3.4, 3.5, 3.8), which its docstring lists.
"""

from __future__ import annotations

import importlib
import inspect
import json
import re
from collections import defaultdict
from collections.abc import Collection
from pathlib import Path
from types import ModuleType

_BANNED_MODULES = {"utils", "common", "misc", "helpers"}


def public_objects(package: str) -> dict[str, object]:
    """Map each dotted path of the `__all__` tree to the object it names.

    The package itself is included. The paths come in walk order: a module before what
    it lists, a class before its members.

    Args:
        package: An importable package, such as "better_robot". Every module it lists
            has an `__all__`.

    Returns:
        The object at each path.
    """
    module = importlib.import_module(package)
    found: dict[str, object] = {package: module}
    _walk(module, package, found)
    return found


def public_api(package: str) -> dict[str, str]:
    """Describe each path of the package's `__all__` tree in one line.

    The result is the snapshot that the API tools compare.

    Args:
        package: An importable package.

    Returns:
        The line of each path. It is one of `"module"`,
        `"class(<bases>)<constructor signature>"` (no signature when the constructor
        is a builtin's), `"function(<signature>)"` (a method's signature starts at
        `self`), `"staticmethod(...)"`, `"classmethod(...)"`, `"property"` or
        `"value: <type name>"`.
    """
    return {path: _describe(value) for path, value in public_objects(package).items()}


def snapshot_differences(package: str, snapshot: Path) -> list[str]:
    """List the differences from a snapshot file to the package as it is now.

    Args:
        package: An importable package.
        snapshot: A `public_api` written as JSON.

    Returns:
        Lines `- path: old`, `+ path: new` and `~ path: old -> new`, sorted by path.
        The list is empty when the two match.
    """
    old = json.loads(snapshot.read_text())
    new = public_api(package)

    lines = [f"- {path}: {old[path]}" for path in old.keys() - new.keys()]
    lines += [f"+ {path}: {new[path]}" for path in new.keys() - old.keys()]
    lines += [
        f"~ {path}: {old[path]} -> {new[path]}"
        for path in old.keys() & new.keys()
        if old[path] != new[path]
    ]
    return sorted(lines, key=lambda line: line[2:])


def naming_problems(
    package: str, *, acronyms: Collection[str], ignore: Collection[str] = ()
) -> list[str]:
    """List the breaks of three naming rules in the package's `__all__` tree.

    - 3.4, one name per thing: no public class or function is listed under two names,
      or bound by a listed module under a name other than its own
      (`kinematics.State = KinematicState`, listed or not).
    - 3.5: each of `acronyms` is written in capitals inside a class name (`IRModel`,
      never `IrModel`).
    - 3.8: no module of the package is named `utils`, `common`, `misc` or `helpers`.

    Args:
        package: An importable package.
        acronyms: The acronyms that rule 3.5 checks.
        ignore: Last names of paths that are not a second name. Such a path is a field
            whose value is a class, such as a format's `classic_type`.

    Returns:
        One line per break, each with its fix.
    """
    # 3.4: one object listed under two names.
    tree = public_objects(package)
    listed = {
        path: value
        for path, value in tree.items()
        if (inspect.isclass(value) or inspect.isfunction(value))
        and path.rsplit(".", 1)[-1] not in ignore
    }

    names: defaultdict[int, set[str]] = defaultdict(set)
    for path, value in listed.items():
        names[id(value)].add(path.rsplit(".", 1)[-1])
    problems = [
        f"{' and '.join(sorted(found))}: one object, two public names; "
        "keep one (principle 3.4)"
        for found in names.values()
        if len(found) > 1
    ]

    # 3.4: a listed module binds a class or function under another name.
    problems += sorted(
        f"{path}.{name} = {value.__name__}: a second name of a public object; "
        "remove it (principle 3.4)"
        for path, module in tree.items()
        if inspect.ismodule(module)
        for name, value in vars(module).items()
        if not name.startswith("_")
        and (inspect.isclass(value) or inspect.isfunction(value))
        and value.__module__.startswith(package)
        and value.__name__ != name
    )

    # 3.5: an acronym inside a class name is written in capitals.
    for value in {id(value): value for value in listed.values()}.values():
        for acronym in acronyms if inspect.isclass(value) else ():
            # An acronym word starts with a capital and ends at the next capital or the
            # end of the name.
            for match in re.finditer(
                rf"(?=({acronym}))", value.__name__, flags=re.IGNORECASE
            ):
                end = match.start() + len(match[1])
                text = match[1]

                if (
                    text[0].isupper()
                    and (end == len(value.__name__) or value.__name__[end].isupper())
                    and text != acronym
                ):
                    problems.append(
                        f"{value.__name__}: write {acronym} (principle 3.5)"
                    )

    # 3.8: no module named for a grab bag.
    package_module = importlib.import_module(package)
    source = Path(inspect.getfile(package_module)).parent
    problems += sorted(
        f"{path.relative_to(source).as_posix()}: "
        "name the module after what it computes (principle 3.8)"
        for path in source.rglob("*")
        if (path.suffix == ".py" or path.is_dir())
        and path.stem.removeprefix("_") in _BANNED_MODULES
    )
    return problems


def _walk(module: ModuleType, prefix: str, found: dict[str, object]) -> None:
    """Add each path that `module` lists, recursively, to `found`."""
    for name in module.__all__:
        path = f"{prefix}.{name}"
        value = getattr(module, name)
        found[path] = value

        # A listed module recurses, and a listed class adds its public members.
        if inspect.ismodule(value):
            _walk(value, path, found)
        elif inspect.isclass(value):
            members = {
                f"{path}.{member}": item
                for member, item in vars(value).items()
                if member[0] != "_"
            }
            found.update(members)


def _describe(value: object) -> str:
    """Return the snapshot line of one public object."""
    if inspect.ismodule(value):
        return "module"
    if isinstance(value, property):
        return "property"
    if isinstance(value, staticmethod | classmethod):
        return f"{type(value).__name__}{inspect.signature(value.__func__)}"

    if inspect.isclass(value):
        bases = ", ".join(base.__qualname__ for base in value.__bases__)
        # A class whose constructor is a builtin's (an exception, a Protocol) has no
        # Python signature to show.
        constructor = (
            inspect.signature(value) if inspect.isfunction(value.__init__) else ""
        )
        return f"class({bases}){constructor}"

    if inspect.isfunction(value):
        return f"function{inspect.signature(value)}"
    return f"value: {type(value).__name__}"
