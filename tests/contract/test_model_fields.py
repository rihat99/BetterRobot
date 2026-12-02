"""`Model` is one flat frozen record.

The class docstring is the field contract: every dataclass field appears there as
static or tensor, the tensor fields hold tensors and the static ones do not, no field
is geometry, and no property forwards to a part (there are no parts). A field's kind
is the `static` or `tensor` cell of its table row or, in an `Attributes` block,
whether its entry opens with a shape: a tensor field's does, a static field's does
not.
"""

from __future__ import annotations

import ast
import dataclasses
import inspect
import re

import pytest
import torch

from better_robot import load
from better_robot.model import Model
from tests.support.robots import panda_urdf

from ._docstring_attributes import docstring_attributes


def _documented_fields(cls: type = Model) -> dict[str, str]:
    """Map each field to `"static"` or `"tensor"`, from the class docstring.

    The kind is the cell of the field's table row, or in an `Attributes` entry
    `"tensor"` exactly when the entry opens with a shape (`(nq,)`, in backticks or
    not).
    """
    table = {
        name: "tensor" if re.match(r"`?\(", entry) else "static"
        for name, entry in docstring_attributes(cls).items()
    }

    for line in inspect.getdoc(cls).splitlines():
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        if len(cells) != 3 or not (
            cells[1] == "tensor" or cells[1].startswith("static")
        ):
            continue
        for name in re.findall(r"`(\w+)`", cells[0]):
            table[name] = "tensor" if cells[1] == "tensor" else "static"
    return table


class _TableForm:
    """Fields in a docstring table.

    | field | kind | shape / type |
    |---|---|---|
    | ``name`` | static | ``str`` |
    | `gravity` | tensor | `(6,)` |
    """


class _AttributesForm:
    """Fields in a Google block.

    Attributes:
        name: Name of the robot.
        gravity: (6,) spatial gravity
            `[linear, angular]`.
        q_neutral: `(nq,)` neutral configuration.
    """


def test_kinds_are_read_from_a_table_row_or_an_attributes_entry() -> None:
    """The kind reader reads both the table form and the `Attributes` form."""
    assert _documented_fields(_TableForm) == {"name": "static", "gravity": "tensor"}
    assert _documented_fields(_AttributesForm) == {
        "name": "static",
        "gravity": "tensor",
        "q_neutral": "tensor",
    }


@pytest.fixture(scope="module")
def panda() -> Model:
    """The Panda model, loaded once for the module."""
    return load(panda_urdf())


def test_every_field_is_in_the_docstring_table_with_its_kind(panda: Model) -> None:
    """Each init field of `Model` is documented with the kind of its value."""
    documented = _documented_fields()
    assert set(documented) == {f.name for f in dataclasses.fields(Model) if f.init}

    for name, kind in documented.items():
        assert isinstance(getattr(panda, name), torch.Tensor) == (kind == "tensor"), (
            name
        )


def test_no_field_is_geometry(panda: Model) -> None:
    """No `Model` field is named for geometry or holds a dataclass.

    Meshes and shapes live outside the model.
    """
    names = {f.name for f in dataclasses.fields(Model)}
    assert not {
        name
        for name in names
        if any(word in name for word in ("geom", "mesh", "visual", "collision"))
    }
    assert not any(dataclasses.is_dataclass(getattr(panda, name)) for name in names)


def test_properties_derive_and_never_forward() -> None:
    """No `Model` property forwards to an attribute of a non-tensor field.

    A property body `return self.<a>.<b>` is only allowed when `<a>` is a tensor field
    (`dtype`, `device`).
    """
    tensor_fields = {
        name for name, kind in _documented_fields().items() if kind == "tensor"
    }

    for node in ast.walk(ast.parse(inspect.getsource(Model))):
        is_property = isinstance(node, ast.FunctionDef) and any(
            isinstance(decorator, ast.Name) and decorator.id == "property"
            for decorator in node.decorator_list
        )
        if not is_property:
            continue

        # Drop the docstring.
        body = [
            statement for statement in node.body if not isinstance(statement, ast.Expr)
        ]
        if len(body) == 1 and isinstance(body[0], ast.Return):
            value = body[0].value
            if isinstance(value, ast.Attribute) and isinstance(
                value.value, ast.Attribute
            ):
                assert value.value.attr in tensor_fields, (
                    f"forwarding property {node.name}"
                )
