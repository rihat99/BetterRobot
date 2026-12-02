"""URDF parser: a typed adapter over the locked `yourdfpy`.

`yourdfpy` reads the XML into plain records (`Robot`, `Link`, `Joint`, `Visual`,
`Collision`), and this module reads those records by direct attribute access. So a
yourdfpy upgrade that renames an attribute fails here with an `AttributeError`, and
never silently with a default. Every failure a file can cause is a `ModelError` naming
the file and the element. Mesh files are never opened: a mesh geometry keeps the
`filename` the file wrote, and the viewer resolves it.

A joint axis is normalised here, because a file may carry one of any length, and the
joint kinds accept unit axes only. A planar joint moves in the xy plane of its frame,
as in Pinocchio, whatever the URDF default axis (x) says, and an `<axis>` other than z
raises. The free-flyer root is not added here:
`build_model(root_joint=JointFreeFlyer())` adds it. `yourdfpy` is imported here only.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING
from xml.etree import ElementTree

import numpy as np
import torch

from ..exceptions import ModelError
from ..lie import so3
from ..model.geometry import Box, Color, Cylinder, Mesh, Pose, Shape, Sphere
from ..model.joints import (
    JointFixed,
    JointFreeFlyer,
    JointModel,
    JointPlanar,
    JointPrismatic,
    JointRevolute,
    JointRevoluteUnbounded,
)
from .ir import IRBody, IRJoint, IRModel, IRShape

if TYPE_CHECKING:
    import yourdfpy

# URDF joint `type` to the joint kind: the types without an axis, and the three scalar
# types with their unit axis.
_KINDS = {"fixed": JointFixed, "floating": JointFreeFlyer, "planar": JointPlanar}
_AXIS_KINDS = {
    "revolute": JointRevolute,
    "continuous": JointRevoluteUnbounded,
    "prismatic": JointPrismatic,
}


def _pose(origin: np.ndarray | None) -> torch.Tensor:
    """Convert a URDF `<origin>` to one pose (7,) `[t, qx, qy, qz, qw]`.

    The origin is a (4, 4) matrix, or None for identity.
    """
    if origin is None:
        return torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0], dtype=torch.float64)
    matrix = torch.tensor(origin, dtype=torch.float64)
    return torch.cat([matrix[:3, 3], so3.from_matrix_raw(matrix[:3, :3])])


def _placement(origin: np.ndarray | None) -> Pose:
    """Convert a URDF `<origin>` to a shape placement."""
    tx, ty, tz, qx, qy, qz, qw = _pose(origin).tolist()
    return tx, ty, tz, qx, qy, qz, qw


def _color(
    material: yourdfpy.Material | None, materials: dict[str, yourdfpy.Material]
) -> Color | None:
    """Return the RGBA of a visual's material.

    The colour is inline, else that of the robot-level `<material>` of that name, else
    None.
    """
    if material is None:
        return None
    if material.color is None:
        material = materials.get(material.name)
        if material is None or material.color is None:
            return None
    red, green, blue, alpha = (float(value) for value in material.color.rgba)
    return red, green, blue, alpha


def _shape(
    geometry: yourdfpy.Geometry,
    origin: np.ndarray | None,
    color: Color | None,
    element: str,
) -> Shape:
    """Convert one `<visual>` or `<collision>` geometry in the link frame.

    yourdfpy rejects any shape other than a sphere, box, cylinder or mesh.
    """
    placement = _placement(origin)
    if geometry.sphere is not None:
        return Sphere(
            radius=float(geometry.sphere.radius), placement=placement, color=color
        )
    if geometry.box is not None:
        x, y, z = (float(value) for value in geometry.box.size)
        return Box(size=(x, y, z), placement=placement, color=color)
    if geometry.cylinder is not None:
        radius = float(geometry.cylinder.radius)
        length = float(geometry.cylinder.length)
        return Cylinder(radius=radius, length=length, placement=placement, color=color)

    # Any other geometry is a mesh.
    if geometry.mesh.filename is None:
        raise ModelError(f"{element}: <mesh> has no filename")
    scale = geometry.mesh.scale  # None, one float for all axes, or (3,)
    x, y, z = (
        (1.0, 1.0, 1.0)
        if scale is None
        else (float(value) for value in np.broadcast_to(scale, (3,)))
    )
    return Mesh(
        uri=geometry.mesh.filename, scale=(x, y, z), placement=placement, color=color
    )


def _shapes(
    link: yourdfpy.Link, materials: dict[str, yourdfpy.Material], path: Path
) -> list[IRShape]:
    """Return the `<visual>` and `<collision>` shapes of `link`, in file order.

    The visual shapes are for display only.
    """
    element = f"{path}: <link name={link.name!r}>"
    visuals = [
        IRShape(
            body=link.name,
            shape=_shape(v.geometry, v.origin, _color(v.material, materials), element),
            collision=False,
        )
        for v in link.visuals
    ]

    collisions = [
        IRShape(
            body=link.name,
            shape=_shape(c.geometry, c.origin, None, element),
            collision=True,
        )
        for c in link.collisions
    ]
    return visuals + collisions


def _body(link: yourdfpy.Link) -> IRBody:
    """Convert a `<link>` to an IR body.

    The body has the mass, the centre of mass and the inertia in the link frame.
    """
    inertial = link.inertial
    mass = 0.0 if inertial is None or inertial.mass is None else float(inertial.mass)
    origin = (
        np.eye(4) if inertial is None or inertial.origin is None else inertial.origin
    )
    inertia = (
        np.zeros((3, 3))
        if inertial is None or inertial.inertia is None
        else np.asarray(inertial.inertia, dtype=np.float64)
    )

    # The file gives the inertia in the inertial frame. The IR wants it in the link
    # frame, about the centre of mass.
    rotation = origin[:3, :3]
    return IRBody(
        name=link.name,
        mass=mass,
        com=torch.tensor(origin[:3, 3], dtype=torch.float64),
        inertia=torch.tensor(rotation @ inertia @ rotation.T, dtype=torch.float64),
    )


def _kind(joint: yourdfpy.Joint, element: str, *, axis_written: bool) -> JointModel:
    """Return the kind of a `<joint>` from its `type`.

    A revolute, continuous or prismatic joint takes its unit `<axis>`. A planar joint
    moves in the xy plane of its frame, as Pinocchio's does, so an `<axis>` it writes
    must be z.
    """
    if (
        joint.type == "planar"
        and axis_written
        and _unit_axis(joint, element) != (0.0, 0.0, 1.0)
    ):
        raise ModelError(
            f"{element}: a planar joint moves in the xy plane of its frame; "
            'write <axis xyz="0 0 1"/> or none, '
            f"not {joint.axis.tolist()}, and turn the joint <origin> "
            "to bring the plane there"
        )

    if joint.type in _KINDS:
        return _KINDS[joint.type]()
    if joint.type not in _AXIS_KINDS:
        raise ModelError(
            f"{element}: type {joint.type!r} is not one of "
            f"{sorted(_KINDS | _AXIS_KINDS)}"
        )
    return _AXIS_KINDS[joint.type](axis=_unit_axis(joint, element))


def _unit_axis(joint: yourdfpy.Joint, element: str) -> tuple[float, float, float]:
    """Return the `<axis>` of a `<joint>` normalised to unit length."""
    axis = np.asarray(joint.axis, dtype=np.float64)
    if axis.shape != (3,):
        raise ModelError(
            f'{element}: <axis> has {axis.size} components; write xyz="x y z"'
        )

    norm = float(np.linalg.norm(axis))
    if norm == 0.0:
        raise ModelError(f"{element}: <axis> is zero")
    x, y, z = (axis / norm).tolist()
    return x, y, z


def _joint(
    joint: yourdfpy.Joint, links: set[str], path: Path, *, axis_written: bool
) -> IRJoint:
    """Convert a `<joint>` to an IR joint.

    Its type, its axis and its parent and child links are checked here.
    """
    element = f"{path}: <joint name={joint.name!r}>"
    kind = _kind(joint, element, axis_written=axis_written)
    for role, link in (("parent", joint.parent), ("child", joint.child)):
        if link not in links:
            raise ModelError(
                f"{element}: {role} link {link!r} is not a <link> of the file"
            )

    limit = joint.limit
    dynamics = joint.dynamics
    mimic = joint.mimic
    lower, upper, velocity, effort = (
        (None, None, None, None)
        if limit is None
        else (limit.lower, limit.upper, limit.velocity, limit.effort)
    )

    # yourdfpy 0.0.60 keeps the <dynamics> attributes as the strings it read (its other
    # numbers are floats).
    damping = 0.0 if dynamics is None else float(dynamics.damping or 0.0)
    source, multiplier, offset = (
        (None, 1.0, 0.0)
        if mimic is None
        else (
            mimic.joint,
            1.0 if mimic.multiplier is None else mimic.multiplier,
            0.0 if mimic.offset is None else mimic.offset,
        )
    )

    return IRJoint(
        name=joint.name,
        parent_body=joint.parent,
        child_body=joint.child,
        joint=kind,
        origin=_pose(joint.origin),
        lower=lower,
        upper=upper,
        velocity_limit=velocity,
        effort_limit=effort,
        damping=damping,
        mimic_source=source,
        mimic_multiplier=multiplier,
        mimic_offset=offset,
    )


def parse_urdf(path: str | Path) -> IRModel:
    """Parse a URDF file into an `IRModel`.

    Args:
        path: The URDF file.

    Raises:
        ModelError: Any failure the file causes, naming the file and the element at
            fault.
    """
    # Imported here: 0.5 s of import (it pulls trimesh), paid by the loader only.
    import yourdfpy  # noqa: PLC0415

    path = Path(path)
    if not path.is_file():
        raise ModelError(f"{path}: no such file")

    # yourdfpy recovers a broken file silently (a truncated one loads part of the
    # robot), so a strict parse comes first.
    try:
        document = ElementTree.parse(path)
    except ElementTree.ParseError as exc:
        raise ModelError(
            f"{path}: not well-formed XML at line {exc.position[0]}: {exc}"
        ) from exc

    try:
        urdf = yourdfpy.URDF.load(
            str(path),
            build_scene_graph=False,
            build_collision_scene_graph=False,
            load_meshes=False,
            load_collision_meshes=False,
        )
    except (yourdfpy.URDFError, SyntaxError, TypeError, ValueError, IndexError) as exc:
        # yourdfpy 0.0.60 fails on a broken robot with whatever builtin its parse
        # stumbles on: TypeError for no <robot> element or a <visual> without
        # <geometry>, ValueError for an unknown tag such as <capsule>, IndexError for an
        # empty <geometry>. Malformed XML never gets here: the strict parse above
        # rejects it.
        raise ModelError(f"{path}: {exc}") from exc

    # Every link and every joint has a name of its own.
    robot = urdf.robot
    for tag, names in (
        ("link", [link.name for link in robot.links]),
        ("joint", [joint.name for joint in robot.joints]),
    ):
        repeated = sorted({name for name in names if names.count(name) > 1})
        if repeated:
            raise ModelError(
                f"{path}: two <{tag}> elements are named {repeated[0]!r}; rename one"
            )

    materials = {material.name: material for material in robot.materials}
    bodies = [_body(link) for link in robot.links]
    shapes = [shape for link in robot.links for shape in _shapes(link, materials, path)]
    links = {link.name for link in robot.links}

    # yourdfpy fills a missing <axis> with x, so whether a joint wrote one is read from
    # the document's <robot> children, the joints yourdfpy reads.
    written = {
        joint.get("name")
        for joint in document.getroot().findall("joint")
        if joint.find("axis") is not None
    }
    joints = [
        _joint(joint, links, path, axis_written=joint.name in written)
        for joint in robot.joints
    ]
    return IRModel(name=robot.name, bodies=bodies, joints=joints, shapes=shapes)
