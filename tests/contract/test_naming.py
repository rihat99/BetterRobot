"""Field names of `Model` and `KinematicState` tell their shape and type.

C-NAME-2, principle 3.3. A tensor field is plural exactly when its documented shape
has an axis over named things (`njoints`, `nframes`, `nbodies`, `J`, `V`). A tuple
field holds one entry per joint, body or frame, so it is plural. A field of integer
indices ends in `_ids`, and a `_ids` field holds integers.

The shapes are read from three forms: a row of the class docstring's field table, an
entry of its `Attributes` block, and a `#:` comment on the field's own line.
"""

from __future__ import annotations

import dataclasses
import inspect
import re

import pytest
import torch

from better_robot.kinematics import KinematicState
from better_robot.model import Model

from ._docstring_attributes import docstring_attributes

ENTITY_AXES = re.compile(r"\b(njoints|nframes|nbodies|J|V)\b")
COORDINATE_FIELDS = {
    name: (
        "the width and start of each joint's slice of q or v, not ids of joints, "
        "bodies or frames"
    )
    for name in (
        "nqs",
        "nvs",
        "idx_qs",
        "idx_vs",
        "nqs_full",
        "nvs_full",
        "idx_qs_full",
        "idx_vs_full",
    )
}


def _public_fields(cls: type) -> dict[str, str]:
    """Map each public dataclass field to its annotation."""
    return {
        field.name: str(field.type)
        for field in dataclasses.fields(cls)
        if not field.name.startswith("_")
    }


def _documented_shapes(cls: type) -> dict[str, str]:
    """Map each field to the text that documents it.

    The text is the rest of its docstring table row (`| ``a``, `b` | ... |`), its
    `Attributes` entry with the wrapped lines joined, or its `#:` comment.
    """
    shapes: dict[str, str] = {}

    # A table row names its fields in its first cell, in backticks.
    for row in (inspect.getdoc(cls) or "").splitlines():
        cells = row.split("|")
        if len(cells) > 3:
            for name in re.findall(r"`(\w+)`", cells[1]):
                shapes[name] = "|".join(cells[2:])
    shapes |= docstring_attributes(cls)

    # A `#:` comment on the field's own line, read from the class source.
    for line in inspect.getsource(cls).splitlines():
        match = re.match(r"\s+(\w+):[^#]*#:(.*)", line)
        if match:
            shapes[match.group(1)] = match.group(2)
    return shapes


def _is_plural(name: str) -> bool:
    """Return whether the head noun of `name` ends in `s`.

    `_full` qualifies a field (`nqs_full`) and is not its noun.
    """
    return name.removesuffix("_full").rsplit("_", 1)[-1].endswith("s")


@pytest.mark.parametrize("cls", [Model, KinematicState], ids=lambda cls: cls.__name__)
def test_a_field_is_plural_exactly_when_it_has_an_axis_over_named_things(
    cls: type,
) -> None:
    """A field is plural exactly when it holds one entry per named thing."""
    shapes = _documented_shapes(cls)

    wrong = []
    for name, annotation in _public_fields(cls).items():
        if annotation.startswith("tuple["):
            if not _is_plural(name):
                wrong.append(
                    f"{name}: one entry per joint, body or frame, but singular"
                )
        elif "Tensor" in annotation:
            assert name in shapes, f"{cls.__name__}.{name}: no documented shape"
            if bool(ENTITY_AXES.search(shapes[name])) != _is_plural(name):
                wrong.append(f"{name}: shape {shapes[name].strip()!r}")

    assert not wrong, (
        f"{cls.__name__} names whose number does not match the shape:\n  "
        + "\n  ".join(wrong)
    )


@pytest.mark.parametrize("cls", [Model, KinematicState], ids=lambda cls: cls.__name__)
def test_integer_index_fields_end_in_ids_and_ids_fields_hold_integers(
    cls: type,
) -> None:
    """Integer index fields end in `_ids`, and `_ids` fields hold integers.

    The coordinate fields of `COORDINATE_FIELDS` hold integers that are not ids.
    """
    fields = _public_fields(cls)

    integers = {
        name for name, annotation in fields.items() if annotation == "tuple[int, ...]"
    }
    assert (
        sorted(
            integers
            - COORDINATE_FIELDS.keys()
            - {name for name in integers if name.endswith("_ids")}
        )
        == []
    )

    assert (
        sorted(
            name for name in fields if name.endswith("_ids") and name not in integers
        )
        == []
    )


@dataclasses.dataclass(frozen=True)
class _TableForm:
    """Fields in a docstring table.

    | field | shape |
    |---|---|
    | ``joint_poses``, `frame_poses` | ``(B..., njoints, 7)`` |
    """

    joint_poses: torch.Tensor
    frame_poses: torch.Tensor


@dataclasses.dataclass(frozen=True)
class _CommentForm:
    """Fields with trailing comments."""

    q: torch.Tensor  #: ``(B..., nq)`` configuration.


@dataclasses.dataclass(frozen=True)
class _AttributesForm:
    """Fields in a Google block.

    Attributes:
        q: (B..., nq) configuration.
        joint_transforms: (B..., njoints, 3, 4) world transform of every
            joint.
    """

    q: torch.Tensor
    joint_transforms: torch.Tensor


def test_shapes_are_read_from_a_table_row_an_attributes_entry_and_a_comment() -> None:
    """The shape reader reads the table, `Attributes` and comment forms."""
    assert _documented_shapes(_TableForm) == {
        "joint_poses": " ``(B..., njoints, 7)`` |",
        "frame_poses": " ``(B..., njoints, 7)`` |",
    }
    assert _documented_shapes(_CommentForm) == {"q": " ``(B..., nq)`` configuration."}
    assert _documented_shapes(_AttributesForm) == {
        "q": "(B..., nq) configuration.",
        "joint_transforms": "(B..., njoints, 3, 4) world transform of every joint.",
    }
