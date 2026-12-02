"""`Geometry`: the shapes attached to a robot's bodies.

The geometry is a value beside `Model`. A shape record carries its own placement and
colour. `AttachedShape` fixes it to a body of the model and says whether it is
collision geometry. `Geometry` is the tuple of those. `io.build_geometry` and
`io.load_geometry` build one, and `viewer.RobotVisual` draws one. Nothing here holds
a tensor: a placement is a plain 7-tuple, so every record is a hashable value and a
consumer packs the tensors it needs.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import final, override

# `[tx, ty, tz, qx, qy, qz, qw]` of a shape in its body's joint frame.
Pose = tuple[float, float, float, float, float, float, float]

# `(red, green, blue, alpha)` in `[0, 1]`.
Color = tuple[float, float, float, float]


@final
@dataclass(frozen=True, kw_only=True)
class Sphere:
    """A sphere of `radius` centred at `placement`."""

    radius: float
    placement: Pose
    color: Color | None = None


@final
@dataclass(frozen=True, kw_only=True)
class Box:
    """A box of full extents `size` `(x, y, z)` centred at `placement`."""

    size: tuple[float, float, float]
    placement: Pose
    color: Color | None = None


@final
@dataclass(frozen=True, kw_only=True)
class Cylinder:
    """A cylinder along the z axis of `placement`, centred there.

    It has radius `radius` and length `length`.
    """

    radius: float
    length: float
    placement: Pose
    color: Color | None = None


@final
@dataclass(frozen=True, kw_only=True)
class Capsule:
    """A cylinder with a hemisphere on each end.

    The cylinder has radius `radius` and length `length` along the z axis of
    `placement`.
    """

    radius: float
    length: float
    placement: Pose
    color: Color | None = None


@final
@dataclass(frozen=True, kw_only=True)
class Mesh:
    """A mesh file, scaled per axis.

    `uri` names the file as the description wrote it: a path or `package://...`.
    """

    uri: str
    scale: tuple[float, float, float]
    placement: Pose
    color: Color | None = None


# The shape records a `Geometry` holds.
Shape = Sphere | Box | Cylinder | Capsule | Mesh


@final
@dataclass(frozen=True, kw_only=True)
class AttachedShape:
    """A shape fixed to a body of the model.

    `shape` is fixed to the body with id `body`. It is collision geometry, or display
    only with `collision=False`.
    """

    body: int
    shape: Shape
    collision: bool


@final
@dataclass(frozen=True)
class Geometry:
    """The shapes attached to a robot's bodies, in description order."""

    shapes: tuple[AttachedShape, ...]

    @override
    def __repr__(self) -> str:
        collision = sum(shape.collision for shape in self.shapes)
        return f"Geometry({len(self.shapes)} shapes, {collision} for collision)"
