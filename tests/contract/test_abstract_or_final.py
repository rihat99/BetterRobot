"""C-EXT-2: every class in `src` is abstract or `@final`.

The exceptions are the entries of the ratchet
`tests/contract/ratchets/abstract_or_final.json` (classes whose design is still open;
it only shrinks). Every exported joint kind is a frozen dataclass under `JointModel`.
"""

from __future__ import annotations

import dataclasses
import importlib
import inspect
import json
import pkgutil
from pathlib import Path

import better_robot
from better_robot.model import joints
from better_robot.model.joints import JointModel
from tests.support.cases import failures

RATCHET = Path(__file__).resolve().parent / "ratchets" / "abstract_or_final.json"


def _classes() -> list[tuple[str, type]]:
    """List every class defined under `better_robot`, by qualified name.

    Exception classes are left out, since they are never final.
    """
    found: dict[str, type] = {}
    for _, name, _ in pkgutil.walk_packages(better_robot.__path__, "better_robot."):
        module = importlib.import_module(name)
        for attribute, value in vars(module).items():
            if (
                inspect.isclass(value)
                and value.__module__ == name
                and not issubclass(value, BaseException)
            ):
                found[f"{name}.{attribute}"] = value
    return sorted(found.items())


def _undecided(cls: type) -> bool:
    """Return whether `cls` is neither abstract nor final."""
    return not (inspect.isabstract(cls) or getattr(cls, "__final__", False))


def test_every_class_is_abstract_or_final() -> None:
    """Every class is abstract or final, or the ratchet lists it."""
    ratchet = json.loads(RATCHET.read_text())
    classes = dict(_classes())

    def check(qualname: str) -> None:
        assert not _undecided(classes[qualname]) or qualname in ratchet, (
            "neither abstract nor @final"
        )

    failed = failures(check, classes)
    assert not failed, "\n".join(failed)


def test_ratchet_names_only_undecided_classes() -> None:
    """Every ratchet entry names a class that exists and is still undecided.

    An entry whose class is gone or decided leaves with the change that decided it.
    """
    undecided = {qualname for qualname, cls in _classes() if _undecided(cls)}
    stale = sorted(set(json.loads(RATCHET.read_text())) - undecided)
    assert stale == [], f"drop from the ratchet: {stale}"


def _check_kind(name: str) -> None:
    """Check that joint kind `name` is a frozen, concrete `JointModel`.

    The kind must also carry `nq`, `nv`, `manifold` and `axis`, as attributes or as
    fields.
    """
    cls = getattr(joints, name)
    assert issubclass(cls, JointModel) and not inspect.isabstract(cls), name
    assert dataclasses.is_dataclass(cls) and cls.__dataclass_params__.frozen, name
    for attribute in ("nq", "nv", "manifold", "axis"):
        assert hasattr(cls, attribute) or attribute in {
            field.name for field in dataclasses.fields(cls)
        }, attribute


def test_exported_kinds_are_frozen_joint_models() -> None:
    """Every exported joint kind is a frozen dataclass under `JointModel`."""
    kinds = [name for name in joints.__all__ if name != "JointModel"]
    failed = failures(_check_kind, kinds)
    assert not failed, "\n".join(failed)
