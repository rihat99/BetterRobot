"""C-API-2: a public callable takes at most two positional arguments.

Principle 2.3. Every function, class constructor and public method that the `__all__`
tree lists (`better_robot.testing.public_objects`, each object once) is inspected.
Parameters after the second must be keyword-only, and an identifier argument after
`(model, state)` of a kinematics or dynamics function is never positional.
`PERMANENT` holds the reasoned exceptions (`path` to its positional count and the
reason). `tests/contract/ratchets/keyword_only.json` holds the violations whose fix
waits for a decision of its own (`path` to its positional count and the reason). It
only shrinks. A listed callable may not take one more positional parameter than its
entry says.
"""

from __future__ import annotations

import inspect
from collections.abc import Callable
from pathlib import Path

from better_robot.testing import public_objects
from tests.support.cases import failures

from ._ratchet_sites import counts

MAX_POSITIONAL = 2
PERMANENT: dict[str, tuple[int, str]] = {
    "better_robot.kinematics.integrate": (
        3,
        "the call integrate(model, q, v) reads as the step q (+) v",
    ),
    "better_robot.kinematics.difference": (
        3,
        "the call difference(model, q0, q1) reads as q1 (-) q0",
    ),
}
ALLOWED: dict[str, int] = {
    **{path: count for path, (count, _) in PERMANENT.items()},
    **counts(Path(__file__).parent / "ratchets" / "keyword_only.json"),
}
ID_PARAMETERS = {
    "frame",
    "joint",
    "body",
    "frame_id",
    "joint_id",
    "body_id",
    "frames",
    "joints",
}


def _callables() -> dict[str, Callable[..., object]]:
    """Collect each public function, class and method once.

    A class stands for its constructor. Each callable sits under the first path that
    lists it.
    """
    found: dict[int, tuple[str, Callable[..., object]]] = {}
    for path, listed in public_objects("better_robot").items():
        value = (
            listed.__func__
            if isinstance(listed, staticmethod | classmethod)
            else listed
        )
        if inspect.isfunction(value) or (
            inspect.isclass(value) and inspect.isfunction(value.__init__)
        ):
            found.setdefault(id(value), (path, value))

    return dict(found.values())


def _positional_count(function: Callable[..., object]) -> int:
    """Count the parameters of `function` that a caller may pass by position.

    A leading `self` or `cls` does not count.
    """
    parameters = list(inspect.signature(function).parameters.values())
    if parameters and parameters[0].name in {"self", "cls"}:
        parameters = parameters[1:]
    return sum(
        parameter.kind in (parameter.POSITIONAL_ONLY, parameter.POSITIONAL_OR_KEYWORD)
        for parameter in parameters
    )


CALLABLES = _callables()


def _check_keyword_only(path: str) -> None:
    """Check that the callable at `path` takes no extra positional parameter."""
    count = _positional_count(CALLABLES[path])
    allowed = ALLOWED.get(path, MAX_POSITIONAL)
    assert count <= allowed, (
        f"takes {count} positional parameters; make the ones after the second "
        "keyword-only (`*`, or `kw_only=True` on a dataclass)"
    )


def test_public_callables_are_keyword_only_after_their_second_argument() -> None:
    """No public callable takes more positional parameters than allowed."""
    failed = failures(_check_keyword_only, sorted(CALLABLES))
    assert not failed, "\n".join(failed)


def test_exceptions_and_ratchet_name_only_violations() -> None:
    """Each allowed entry names a callable with exactly its positional count.

    A fixed entry leaves the ratchet with its fix. A permanent exception exists while
    its callable does, with the positional count its entry states.
    """
    stale = sorted(
        f"{path}: entry {allowed}, found "
        f"{_positional_count(CALLABLES[path]) if path in CALLABLES else 'no callable'}"
        for path, allowed in ALLOWED.items()
        if path not in CALLABLES or _positional_count(CALLABLES[path]) != allowed
    )
    assert stale == []


def test_kinematics_and_dynamics_identifiers_are_keyword_only() -> None:
    """Kinematics and dynamics identifier parameters are keyword-only.

    Identifier arguments of a package-level function are never positional, so call
    sites name them.
    """
    offenders = [
        f"{path}({parameter.name})"
        for path, function in CALLABLES.items()
        if path.startswith(("better_robot.kinematics.", "better_robot.dynamics."))
        and path.count(".") == 2
        for parameter in inspect.signature(function).parameters.values()
        if parameter.name in ID_PARAMETERS and parameter.kind != parameter.KEYWORD_ONLY
    ]
    assert offenders == []
