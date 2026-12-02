"""Load a robot description into a `Model`, in two stages anyone can split.

`parse(path)` reads a URDF or MJCF file into the editable `IRModel`.
`build_model(ir)` turns an IR, parsed or written with `ModelBuilder`, into the frozen
`Model`, and `load(path)` is both. `load_geometry(path, model)` reads the shapes of
the same description.
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Literal

import torch

from ..exceptions import ModelError
from ..model.geometry import AttachedShape, Geometry
from ..model.joints import JointModel
from ..model.model import Model
from .model_from_ir import build_model
from .builder import ModelBuilder
from .ir import (
    IRBody,
    IRFrame,
    IRJoint,
    IRModel,
    IRShape,
)
from .parser_mjcf import parse_mjcf
from .parser_urdf import parse_urdf


def _parser(path: str | Path, format: str | None) -> Callable[[str | Path], IRModel]:
    """Return the parser of `path`, by the explicit `format` or by its suffix.

    The suffix is `.urdf`, or `.xml` or `.mjcf`.
    """
    suffix = format if format is not None else Path(path).suffix.lstrip(".").lower()
    if suffix == "urdf":
        return parse_urdf
    if suffix in ("mjcf", "xml"):
        return parse_mjcf
    raise ModelError(
        f"{path}: no parser for the format {suffix!r}; "
        "pass format='urdf' or format='mjcf'"
    )


def parse(
    path: str | Path, *, format: Literal["urdf", "mjcf"] | None = None
) -> IRModel:
    """Read the editable `IRModel` of the description at `path`.

    The parser is that of the suffix of `path`, or of `format`. Composition lives on
    the IR: parse several files, merge or edit their `bodies`, `joints` and `frames`,
    then `build_model(ir)`.

    Args:
        path: The description file.
        format: The format, read from the suffix when None.

    Raises:
        ModelError: An unknown suffix.
    """
    return _parser(path, format)(path)


def load(
    path: str | Path,
    *,
    format: Literal["urdf", "mjcf"] | None = None,
    root_joint: JointModel | None = None,
    device: torch.device | None = None,
    dtype: torch.dtype = torch.float32,
) -> Model:
    """Load the frozen `Model` of the description at `path`.

    This is `build_model(parse(path, format=format), ...)`. An MJCF file loads as its
    passive rigid tree (bodies, joints, inertias, limits, damping, armature, geoms,
    sites, gravity). Actuators, tendons, sensors, contact settings, joint springs and
    `frictionloss`, keyframes, cameras, lights and materials are ignored by rule.

    Args:
        path: The description file.
        format: The format, read from the suffix when None.
        root_joint: Replaces the joint that holds the root body under the universe.
            `JointFreeFlyer()` makes the base float. Without it, the root body keeps
            the description's own root joint, or a `JointFixed`.
        device: Where the model's tensors are built, like `model.to(...)` after
            loading.
        dtype: The precision of the model's tensors, like `model.to(...)` after
            loading.

    Raises:
        ModelError: A feature of the tree that the model cannot express (a cone
            limit, a non-linear or non-joint `<equality>`, two joint equalities on
            one `joint1`). Every `ModelError` names the file, including those that
            `build_model` raises.
    """
    ir = parse(path, format=format)

    # build_model does not know the file, so its errors gain the path here.
    try:
        return build_model(ir, root_joint=root_joint, device=device, dtype=dtype)
    except ModelError as error:
        raise ModelError(f"{path}: {error}") from error


def build_geometry(ir: IRModel, model: Model) -> Geometry:
    """Attach the shapes of `ir` by body id to `model`.

    Args:
        ir: The description whose shapes to attach.
        model: The model whose bodies carry the shapes.

    Returns:
        The `Geometry` of the attached shapes.

    Raises:
        UnknownNameError: A body that `model` lacks.
    """
    shapes = tuple(
        AttachedShape(
            body=model.body_id(shape.body),
            shape=shape.shape,
            collision=shape.collision,
        )
        for shape in ir.shapes
    )
    return Geometry(shapes=shapes)


def load_geometry(path: str | Path, model: Model) -> Geometry:
    """Load the `Geometry` of the description at `path` for `model`.

    Args:
        path: The description file.
        model: The model that `load(path)` built.
    """
    return build_geometry(parse(path), model)


__all__ = [
    "load",
    "parse",
    "parse_urdf",
    "parse_mjcf",
    "build_model",
    "build_geometry",
    "load_geometry",
    "ModelBuilder",
    "IRModel",
    "IRBody",
    "IRJoint",
    "IRFrame",
    "IRShape",
]
