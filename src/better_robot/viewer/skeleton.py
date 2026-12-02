"""The abstract skeleton of a robot, and its layout from a `Model`.

`SkeletonRecipe` says how the skeleton is drawn, and `build_skeleton` turns a `Model`
into blocks. A skeleton is drawn from three unit meshes (a cylinder, a ball and a
chamfered box), each instanced many times.

`build_skeleton` solves the layout once, at the neutral configuration. Sizes come from
the robot's extent and the mass each joint carries. Each joint kind has one glyph: a
drum for a revolute joint, a sleeve and rail for a prismatic one, a ball for a
spherical one, a thin plate for a planar one, a block for a translation and a cube for
a free-flyer. With `glyphs="ball"` it is instead one ball per cluster of close joints.
Rods or sticks whose ends follow the glyphs join them into a stick figure.

Close joints never overlap. A drum slides along its own axis until it clears its
neighbours, and shrinks only when no slide does. So every axis line stays exact, and
joints that share a point (a hip, a waist, a knuckle) come out as a short stack of
separate drums. Every block is rigid in one joint frame or follows two anchors, so
`Skeleton.place` poses a step with one pose composition per block.

Nothing here imports viser: the robot visual sends the arrays. Poses are
[tx, ty, tz, qx, qy, qz, qw].
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from numbers import Real
from typing import Literal, final

import numpy as np
import torch

from ..collision import RobotSpheres
from ..exceptions import ArgumentError, UnknownNameError
from ..kinematics import forward_kinematics
from ..lie import se3, so3
from ..model import (
    Box,
    Capsule,
    Cylinder,
    Geometry,
    JointFixed,
    JointFreeFlyer,
    JointHelical,
    JointPlanar,
    JointPrismatic,
    JointRevolute,
    JointRevoluteUnbounded,
    JointSpherical,
    JointTranslation,
    Mesh,
    Model,
    Sphere,
)
from .layer import from_z
from .theme import RGB, Theme

# A joint axis within 35 degrees of its limb twists the limb.
_TWIST = float(np.cos(np.radians(35.0)))

# The glyph radius in metres of a joint that carries 1 kg. It grows with the cube root
# of the mass.
_CARRY = 0.026

# Half length of a drum over its radius.
_HALF = 0.8

# Half length of a sleeve along its rail over the joint radius.
_SLEEVE = 0.6

# Radius of the plain marker of an unlisted joint kind over the joint radius.
_MARKER = 0.6

# A trunk's box pads its sphere centres by this share of their median radius.
_TRUNK_PAD = 0.7

# A second frame of a body is a ball of at most _HEAD_CAP of the body's smallest half
# extent, and of at least _HEAD_MIN of it: a smaller frame (a sensor) is no head.
_HEAD_CAP = 0.64
_HEAD_MIN = 0.3

# The smallest and the largest ball that ends a leaf, over the leaf joint's radius.
_TIP = (0.55, 0.7)

# A leaf glyph is at most _LEAF_CAP of the half thickness of the body it moves, and at
# least _LEAF_FLOOR of the reference radius: a thin placeholder shape is not a body.
_LEAF_CAP = 1.25
_LEAF_FLOOR = 0.2

# A glyph that cannot slide is at most this share of its shortest bone.
_FIXED_CAP = 0.4

# A glyph of its kind is at least this many reference radii: a wrist, an ankle, a knee
# reads as a motor.
_LOW = 0.65

# A glyph slides at most this many of its radii from its start, unless no size down to
# _KEEP clears there.
_REACH = 1.75

# A glyph keeps this share of its size while a slide of any length clears it.
_KEEP = 0.7

# The least share of its size a glyph shrinks to when nothing clears it nearer.
_LEAST = 0.1

# On rods, a drum is at most _SPACING of its shortest bone and at least _ROD rod
# radii, and a rod thins beside a smaller drum.
_SPACING = 0.35
_ROD = 2.5

_ARC = 24  # segments of a limit arc

_KINDS = {
    JointFixed: "fixed", JointRevolute: "revolute",
    JointRevoluteUnbounded: "revolute", JointHelical: "revolute",
    JointPrismatic: "prismatic", JointSpherical: "spherical",
    JointFreeFlyer: "free", JointPlanar: "planar", JointTranslation: "translation",
}  # fmt: skip

# Per joint kind, its blocks: (unit mesh, part, rigid in the parent group or in the
# child, scale over the radius). The planar plate lies in the joint's xy plane, thin
# along z.
_GLYPHS = {
    "revolute": (
        ("cylinders", "drum", True, (1.0, 1.0, 2 * _HALF)),
        ("cylinders", "face", True, (0.8, 0.8, 2.2 * _HALF)),
    ),
    "prismatic": (
        ("boxes", "sleeve", False, (1.6, 1.6, 2 * _SLEEVE)),
        ("cylinders", "rail", True, (0.5, 0.5, 4.4 * _HALF)),
    ),
    "spherical": (("balls", "ball", False, (1.0, 1.0, 1.0)),),
    "free": (("boxes", "base", False, (1.5, 1.5, 1.5)),),
    "planar": (("boxes", "plate", False, (2.0, 2.0, 0.4)),),
    "translation": (("boxes", "block", False, (1.2, 1.2, 1.2)),),
    "other": (("balls", "marker", False, (1.0, 1.0, 1.0)),),
}  # fmt: skip

_Shade = Literal["joint", "face", "body", "bone", "stick"]

# The shade each part of the skeleton takes from the robot's hue: light rods, mid
# drums, dark drum faces. A `head` (the ball of a head over its trunk, where the
# glyphs are drawn) and a `cap` (the round end of the rod that ends a chain) take the
# rods' shade: no ball but a spherical joint's reads as a joint. A `knob` (the small
# ball that ends a chain of balls, or their head) takes the shade of the balls but
# draws no joint.
_ROLE: dict[str, _Shade] = {
    "drum": "joint", "sleeve": "joint", "ball": "joint", "knob": "joint",
    "plate": "joint", "block": "joint",
    "face": "face", "marker": "face", "base": "face",
    "rod": "bone", "rail": "bone", "head": "bone", "cap": "bone",
    "stick": "stick",
}  # fmt: skip

_MESHES = ("cylinders", "balls", "boxes")

# The blocks that draw a joint; a free base is no motor.
_JOINT_PARTS = ("drum", "face", "sleeve", "ball", "plate", "block", "marker")


@final
@dataclass(frozen=True, kw_only=True)
class SkeletonRecipe:
    """How a robot's skeleton is drawn.

    `MEDIUM` (the defaults) and `MINIMAL` are the two presets.

    Attributes:
        glyphs: "kind" draws one glyph per joint kind, joined by rods. "ball" draws
            one ball per cluster of close joints, joined by sticks: a stick figure.
            With `bodies=True` the sticks of the figure run on from the last joint
            of a chain to the end of its body (to a small ball there with "ball",
            else to a round cap of the rod's width), and its trunks draw only their
            heads, as balls.
        bones: Radius of a rod or stick over the reference glyph radius; 0 draws
            none.
        limits: If True, draw the limit arc of each bounded revolute joint, with a
            tick at the current angle (`glyphs="kind"`).
        cluster: Joints closer than `cluster` times the robot's size share one ball
            (`glyphs="ball"`). A glyph of its kind is always its joint's own.
        twists: If False, draw no glyph for a lone joint whose axis runs along its
            limb; the rod runs through.
        sides: If True, tint the left side of the robot lighter and the right side
            darker.
        size: Multiplier of every glyph radius.
        joint_size: Multiplier of a joint's glyph radius, by joint name. It applies
            after the layout's size rules, so it changes that glyph only. 0 hides the
            glyph and the rods run on through its place, and the glyphs after it keep
            their size. The factor wins over the layout's narrowing towards the tips,
            so above 1 a glyph may be wider than the one before it. A ball of
            `glyphs="ball"` takes the mean factor of the joints it stands for.
        joint_radius: Radius in metres of every joint's glyph, or of the joints
            named, in place of the layout's size rules. A glyph of its kind keeps it
            where it meets another, and `joint_size` still multiplies it. None keeps
            the layout's sizes.
        bodies: If True, lay the sticks along the robot's bodies: two or more child
            joints hang from a hub (a left and right pair from a bar), a chain runs
            on to the end of its last body and a trunk shows its head. If False, join
            each joint to its parent joint and stop at the last joint of a chain: the
            plain joint tree.
        color: Colour of a joint's glyph, by joint name, in place of the robot's
            hue.
        growth: Pair `(low, high)` of finite factors, 0 < low <= high, of a glyph's
            radius at the bottom and at the top of the value range over its own,
            with joint values shown as size (`RobotVisual(values_as="size")`). Only
            the glyph changes size: the rods and sticks keep the thickness of the
            skeleton without values.
    """

    glyphs: Literal["kind", "ball"] = "kind"
    bones: float = 0.35
    limits: bool = False
    cluster: float = 0.0
    twists: bool = True
    sides: bool = False
    size: float = 0.7
    joint_size: Mapping[str, float] = field(default_factory=dict)
    joint_radius: float | Mapping[str, float] | None = None
    bodies: bool = True
    color: Mapping[str, RGB] = field(default_factory=dict)
    growth: tuple[float, float] = (1.0, 2.0)

    def __post_init__(self) -> None:
        """Raise `ArgumentError` for an unknown `glyphs` word or a bad size.

        A size is bad when it is out of range or not finite.
        """
        if self.glyphs not in ("kind", "ball"):
            raise ArgumentError(f"glyphs must be 'kind' or 'ball', got {self.glyphs!r}")

        if (
            not all(
                math.isfinite(value)
                for value in (
                    self.bones,
                    self.cluster,
                    self.size,
                    *self.joint_size.values(),
                )
            )
            or self.bones < 0.0
            or self.cluster < 0.0
            or self.size <= 0.0
            or min(self.joint_size.values(), default=0.0) < 0.0
        ):
            raise ArgumentError(
                "bones, cluster and joint_size must be finite and at least 0, size "
                f"finite and above 0, got bones={self.bones}, "
                f"cluster={self.cluster}, size={self.size}, "
                f"joint_size={dict(self.joint_size)}"
            )

        radii = (
            self.joint_radius.values()
            if isinstance(self.joint_radius, Mapping)
            else (self.joint_radius,)
        )
        if self.joint_radius is not None and not all(
            isinstance(r, Real) and 0.0 < r < math.inf for r in radii
        ):
            raise ArgumentError(
                "joint_radius must be a finite radius above 0 or a mapping of them, "
                f"got {self.joint_radius!r}"
            )

        ends = self.growth
        real = (
            isinstance(ends, tuple)
            and len(ends) == 2
            and all(isinstance(end, Real) for end in ends)
        )
        if not (real and 0.0 < ends[0] <= ends[1] < math.inf):
            raise ArgumentError(
                "growth must be a pair (low, high) of finite factors, "
                f"0 < low <= high, got {ends!r}"
            )


MEDIUM = SkeletonRecipe()
MINIMAL = SkeletonRecipe(
    glyphs="ball", bones=0.42, cluster=0.06, twists=False, size=0.62
)


@final
@dataclass(frozen=True)
class Blocks:
    """N instances of one unit mesh.

    Instance i is rigid in the frame of joint `body[i]` at `local[i]`, with per-axis
    `scale[i]`. A moving instance (`anchors[i, 0] >= 0`) instead sits midway between
    two anchors of its `Skeleton`. A moving cylinder also points from the first to the
    second and takes their distance as its length.

    Attributes:
        body: (N,) joint index.
        local: (N, 7) pose in that joint's frame.
        scale: (N, 3) per-axis scale.
        anchors: (N, 2) anchor indices, -1 for a rigid instance.
        owner: (N,) the joint a block draws or belongs to.
        part: A key of `_ROLE` per instance.
        side: (N,) +1 left, -1 right, 0 neither or sides off.
        color: The recipe's colour for the instance, if any.
    """

    body: np.ndarray
    local: np.ndarray
    scale: np.ndarray
    anchors: np.ndarray
    owner: np.ndarray
    part: tuple[str, ...]
    side: np.ndarray
    color: tuple[RGB | None, ...]

    def __len__(self) -> int:
        """Return the number of instances."""
        return len(self.part)


@final
@dataclass(frozen=True)
class Skeleton:
    """The blocks of one robot under one recipe.

    `build_skeleton` makes it, and `place` poses it.

    Attributes:
        scale: The robot's size, the diagonal of the box of its joint origins at
            neutral.
        radius: The reference glyph radius.
        radii: (njoints,) radius each joint's glyph is sized by, before
            `joint_size`. A fixed joint's is that of the joint its body is welded to,
            and the universe's is the reference.
        blocks: The blocks per unit mesh: "cylinders", "balls" and "boxes", in that
            order.
        points_body: (P,) the joint each anchor point is rigid in.
        points_local: (P, 3) anchor points in the frame of their joint.
        weights: (K, P) weights: anchor k is the weighted mean of the points.
        line_body: (L,) the joint each segment of the limit arcs and ticks is rigid
            in.
        line_local: (L, 2, 3) end points of those segments in the frame of their
            joint.
        slides: The glyphs the layout moved, by joint name, in metres along the
            joint's own axis.
        shrinks: The glyphs the layout shrank, by joint name, as a factor in [0, 1].
            0 means that no glyph fits.
    """

    scale: float
    radius: float
    radii: np.ndarray
    blocks: Mapping[str, Blocks]
    points_body: np.ndarray
    points_local: np.ndarray
    weights: np.ndarray
    line_body: np.ndarray
    line_local: np.ndarray
    slides: Mapping[str, float]
    shrinks: Mapping[str, float]

    def place(
        self, joint_poses: np.ndarray
    ) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        """Return the world poses and scales of every block.

        Args:
            joint_poses: (..., njoints, 7) world pose of each joint.

        Returns:
            `{mesh: (poses, scales)}` for the meshes "cylinders", "balls" and
            "boxes". `poses` is (..., N, 7). `scales` is (N, 3), or (..., N, 3) for
            the cylinders of a skeleton with moving sticks, whose lengths follow the
            pose.
        """
        poses = torch.from_numpy(np.ascontiguousarray(joint_poses))

        # The anchors that moving blocks sit between, each a weighted mean of points.
        anchors = None
        if len(self.weights):
            local = torch.from_numpy(self.points_local).to(poses.dtype)
            points = se3.act(poses[..., self.points_body, :], local).numpy()
            anchors = self.weights.astype(points.dtype) @ points  # (..., K, 3)

        # One composition for every block.
        body = np.concatenate([blocks.body for blocks in self.blocks.values()])
        block_locals = np.concatenate([blocks.local for blocks in self.blocks.values()])
        local = torch.from_numpy(block_locals).to(poses.dtype)
        every = se3.compose(poses[..., body, :], local).numpy()

        # Split the poses per mesh, and move each moving block between its anchors. A
        # moving cylinder points from one anchor to the other and takes their
        # distance as its length.
        placed = {}
        first = 0
        for name, blocks in self.blocks.items():
            world = every[..., first : first + len(blocks), :]
            first = first + len(blocks)
            scale = blocks.scale
            moving = blocks.anchors[:, 0] >= 0

            if anchors is not None and moving.any():
                start = anchors[..., blocks.anchors[moving, 0], :]
                end = anchors[..., blocks.anchors[moving, 1], :]
                world[..., moving, :3] = (start + end) / 2
                if name == "cylinders":
                    world[..., moving, 3:] = from_z(end - start)
                    broadcast = np.broadcast_to(scale, (*world.shape[:-1], 3))
                    scale = broadcast.astype(world.dtype)
                    scale[..., moving, 2] = np.linalg.norm(end - start, axis=-1)
            placed[name] = (world, scale)

        return placed

    def lines(self, joint_poses: np.ndarray) -> np.ndarray:
        """Return the world end points of the limit arcs and ticks.

        Args:
            joint_poses: (..., njoints, 7) world pose of each joint.

        Returns:
            (..., L, 2, 3) end points of each segment.
        """
        poses = torch.from_numpy(np.ascontiguousarray(joint_poses))
        local = torch.from_numpy(self.line_local).to(poses.dtype)
        return se3.act(poses[..., self.line_body, None, :], local).numpy()

    def glyphs(self, mesh: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return the blocks of one unit mesh that draw joints.

        A glyph of its kind (a drum and its faces, a sleeve, a ball, a plate, a block,
        a marker) stands for its joint, and a ball of `glyphs="ball"` for every joint
        of its cluster. A stick or rod, a rail, a head, a knob, a cap and the cube of a
        free base draw no joint.

        Args:
            mesh: "cylinders", "balls" or "boxes".

        Returns:
            `(rows, joints, faces)`: the (n,) rows of those blocks in the mesh, an
            (n, njoints) bool array of the joints each stands for, and an (n,) bool
            array that marks the blocks in the dark shade of a drum's faces.
        """
        blocks = self.blocks[mesh]
        njoints = len(self.radii)
        rows = np.array(
            [i for i, part in enumerate(blocks.part) if part in _JOINT_PARTS],
            dtype=np.int64,
        )

        joints = np.zeros((len(rows), njoints), dtype=bool)
        for k, i in enumerate(rows):
            # A ball of a cluster sits at the mean of its joints' origins.
            anchor = blocks.anchors[i, 0]
            joints[k] = (
                self.weights[anchor, :njoints] > 0.0
                if anchor >= 0
                else np.arange(njoints) == blocks.owner[i]
            )

        faces = np.array([_ROLE[blocks.part[i]] == "face" for i in rows], dtype=bool)
        return rows, joints, faces

    def colors(self, hue: RGB, theme: Theme) -> dict[str, np.ndarray]:
        """Return the colour of every block.

        A block takes `theme.shade` of `hue` for its part and side, or the recipe's
        colour for it. A drum face takes the shade of that colour.

        Args:
            hue: The robot's colour.

        Returns:
            (N, 3) colours in [0, 1] per unit mesh name.
        """
        colors = {}
        for name, blocks in self.blocks.items():
            rows = np.zeros((len(blocks), 3), dtype=np.float32)
            for i, (part, side, own) in enumerate(
                zip(blocks.part, blocks.side, blocks.color, strict=True)
            ):
                role = _ROLE[part]
                if own is None:
                    rows[i] = theme.shade(hue, role, side=int(side))
                else:
                    rows[i] = theme.shade(own, role) if role == "face" else own
            colors[name] = rows

        return colors


def build_skeleton(
    model: Model,
    recipe: SkeletonRecipe,
    *,
    spheres: RobotSpheres | None = None,
    geometry: Geometry | None = None,
    mesh_vertices: Callable[[int, Mesh], np.ndarray | None] | None = None,
) -> Skeleton:
    """Lay out the skeleton of a model under a recipe.

    The layout comes from one forward-kinematics pass at `q_neutral`. Leaf glyphs,
    heads and the ends of chains are sized from the first source a body has: the
    collision shapes of `geometry`, the `spheres` on its frames, its inertia.

    Args:
        spheres: Collision spheres on the model's frames, or None.
        geometry: Collision shapes of the bodies, or None.
        mesh_vertices: Called as `mesh_vertices(body, mesh)`, it returns the (V, 3)
            vertices of a mesh's file, or None to leave the mesh out. A mesh of
            `geometry` counts only through it.

    Raises:
        UnknownNameError: A joint name of `recipe` that the model does not have.
    """
    given = recipe.joint_radius
    for name in (
        *recipe.joint_size,
        *recipe.color,
        *(given if isinstance(given, Mapping) else ()),
    ):
        if name not in model.joint_names:
            raise UnknownNameError("joint", name, valid=model.joint_names)

    tree = _tree(model)
    clouds = _clouds(tree, spheres, geometry, mesh_vertices)
    sized = _sizes(tree, recipe, clouds)
    tree = _leaf_caps(sized, clouds, kind=recipe.glyphs == "kind")

    factor = {j: recipe.joint_size.get(model.joint_names[j], 1.0) for j in tree.glyphs}
    rows = _Rows(tree, recipe)
    if recipe.glyphs == "ball":
        tree = _given(tree, recipe)
        _stick_figure(tree, recipe, rows, clouds, factor=factor)
        return rows.pack(slides={}, shrinks={}, radii=tree.radius)

    # On rods, a row of close drums (a wrist) keeps rod between them.
    spaced = {j: _SPACING * min(tree.bones(j), default=np.inf) for j in tree.glyphs}
    least = _ROD * recipe.bones * tree.reference
    radius = {
        j: r if tree.kind[j] != "revolute" else max(min(r, spaced[j]), min(r, least))
        for j, r in tree.radius.items()
    }
    tree = _given(replace(tree, radius=radius), recipe)

    # joint_size scales a glyph after the size rules, so the glyphs after it keep
    # theirs.
    drawn = replace(tree, radius={j: factor[j] * tree.radius[j] for j in tree.glyphs})
    hidden = {j for j in tree.glyphs if _mimic(tree, j) or drawn.radius[j] <= 0.0}
    if not recipe.twists:
        hidden |= {
            j
            for j, after in tree.children.items()
            if j and len(after) == 1 and _twists(tree, j, after)
        }

    # Slide and shrink the glyphs apart. A given radius is drawn as given, also where
    # glyphs meet.
    slide, shrink = _solve(drawn, hidden, clouds)
    if given is not None:
        named = given if isinstance(given, Mapping) else model.joint_names
        shrink = {
            j: 1.0 if model.joint_names[j] in named else k for j, k in shrink.items()
        }
    reach = {
        j: 0.0 if j in hidden else shrink[j] * drawn.radius[j] for j in tree.glyphs
    }
    # The end of a chain is sized by this radius, which is never 0.
    ends = {j: max(shrink[j], _LEAST) * tree.radius[j] for j in tree.glyphs}

    _stick_figure(
        tree, recipe, rows, clouds, factor=factor, glyphs=(slide, reach, ends)
    )
    return rows.pack(
        slides={model.joint_names[j]: s for j, s in slide.items() if abs(s) > 1e-9},
        shrinks={model.joint_names[j]: k for j, k in shrink.items() if k < 1.0},
        radii=ends,
    )


# ------------------------------------------------------------------- numpy helpers


def _numpy(tensor: torch.Tensor) -> np.ndarray:
    return tensor.detach().cpu().numpy().astype(np.float64)


def _matrix(quaternion: np.ndarray) -> np.ndarray:
    """Return the (..., 3, 3) rotation matrices of (..., 4) xyzw quaternions.

    This is `so3.to_matrix` on numpy arrays.
    """
    quaternions = torch.from_numpy(np.ascontiguousarray(quaternion, dtype=np.float64))
    return so3.to_matrix(quaternions).numpy()


# An oriented box: centre (3,), rotation (3, 3), half extents (3,).
_OrientedBox = tuple[np.ndarray, np.ndarray, np.ndarray]


def _gaps(
    centers: np.ndarray,
    rotation: np.ndarray,
    half: np.ndarray,
    others: Sequence[_OrientedBox],
) -> np.ndarray:
    """Return the gap from each placement of an oriented box to the others.

    The gap is to the nearest of `others`, by the 15-axis separating-axis test:
    positive is clear space, negative the penetration depth. With no other box the
    gap is infinite.

    Args:
        centers: (C, 3) candidate centres of the box.
        rotation: (3, 3) rotation of the box.
        half: (3,) half extents of the box.

    Returns:
        (C,) signed gaps.
    """
    if not others:
        return np.full(len(centers), np.inf)

    # The 15 axes per other box: the 3 of each box and their 9 cross products.
    other_centers, other_rotations, other_halves = (
        np.stack(column) for column in zip(*others, strict=True)
    )
    own = np.broadcast_to(rotation.T, (len(others), 3, 3))
    theirs = np.swapaxes(other_rotations, 1, 2)
    products = np.cross(own[:, :, None, :], theirs[:, None, :, :])
    cross = products.reshape(len(others), 9, 3)
    axes = np.concatenate([own, theirs, cross], axis=1)  # (M, 15, 3)
    norm = np.linalg.norm(axes, axis=2, keepdims=True)
    axes = axes / np.where(norm > 1e-9, norm, 1.0)

    # Along each axis, the distance of the centres beyond the reach of both boxes.
    own_reach = np.abs(axes @ rotation) @ half
    other_reach = np.einsum("mki,mi->mk", np.abs(axes @ other_rotations), other_halves)
    reach = own_reach + other_reach
    offset = other_centers[None] - centers[:, None]  # (C, M, 3)
    gap = np.abs(np.einsum("cmi,mki->cmk", offset, axes)) - reach[None]
    # A cross product of parallel edges separates nothing.
    gap = np.where(norm[None, :, :, 0] > 1e-9, gap, -np.inf)

    # The widest gap separates a pair, and the nearest other box counts.
    return gap.max(axis=2).min(axis=1)


# --------------------------------------------------------- the tree and its sizes


@final
@dataclass(frozen=True)
class _Tree:
    """The joint tree, neutral poses and sizes that every layout stage reads.

    A rigid group is a moving joint plus the bodies welded to it by fixed joints.
    Group 0 is the world, and what is rigid in group g is rigid in joint g's frame
    (the universe's for the world, also for a joint that hangs from the world
    itself).

    Attributes:
        model: The robot.
        kind: A value of `_KINDS`, or "other", per joint.
        anchor: The group of each joint.
        root: Per joint, the joint under the universe on its path: the root body it
            hangs from.
        glyphs: The moving joints.
        group: The parent group of each glyph.
        children: The glyphs whose parent group is g, per group g.
        origin: (njoints, 3) joint origins at neutral.
        rotation: (njoints, 3, 3) joint rotations at neutral.
        neutral: (njoints, 7) joint poses at neutral.
        axis: The world axis at neutral of each revolute or prismatic glyph.
        scale: The robot's size.
        reference: The reference glyph radius.
        radius: The radius of each glyph.
    """

    model: Model
    kind: tuple[str, ...]
    anchor: tuple[int, ...]
    root: tuple[int, ...]
    glyphs: tuple[int, ...]
    group: Mapping[int, int]
    children: Mapping[int, tuple[int, ...]]
    origin: np.ndarray
    rotation: np.ndarray
    neutral: np.ndarray
    axis: Mapping[int, np.ndarray]
    scale: float
    reference: float
    radius: Mapping[int, float]

    def bones(self, joint: int) -> list[float]:
        """Return the distances from a glyph to its parent and child glyphs.

        Distances under 1 % of the robot's size are ignored.
        """
        ends = (
            *((self.group[joint],) if self.group[joint] else ()),
            *self.children[joint],
        )
        lengths = [
            float(np.linalg.norm(self.origin[joint] - self.origin[i])) for i in ends
        ]
        return [length for length in lengths if length > 0.01 * self.scale]


def _tree(model: Model) -> _Tree:
    """Build the tree of a model at `q_neutral`, without its sizes yet.

    `_sizes` adds them.
    """
    njoints = model.njoints
    parents = model.parent_joint_ids
    kind = ("fixed", *(_KINDS.get(type(joint), "other") for joint in model.joints[1:]))

    # The rigid group and the root body of each joint, parents first.
    anchor = [0] * njoints
    root = [0] * njoints
    for j in range(1, njoints):
        anchor[j] = j if kind[j] != "fixed" else anchor[parents[j]]
        root[j] = j if parents[j] == 0 else root[parents[j]]
    glyphs = tuple(j for j in range(1, njoints) if kind[j] != "fixed")
    group = {j: anchor[parents[j]] for j in glyphs}
    children = {g: tuple(j for j in glyphs if group[j] == g) for g in (0, *glyphs)}

    # The neutral poses, and the world axis of each revolute or prismatic glyph.
    with torch.no_grad():
        neutral = _numpy(forward_kinematics(model, model.q_neutral).joint_poses)
    origin = neutral[:, :3]
    rotation = _matrix(neutral[:, 3:])
    axis = {
        j: rotation[j] @ np.array(model.joints[j].axis)
        for j in glyphs
        if kind[j] in ("revolute", "prismatic")
    }

    # No sizes yet: `_sizes` adds them.
    return _Tree(
        model,
        kind,
        tuple(anchor),
        tuple(root),
        glyphs,
        group,
        children,
        origin,
        rotation,
        neutral,
        axis,
        0.0,
        0.0,
        {},
    )


def _sizes(
    tree: _Tree, recipe: SkeletonRecipe, clouds: Mapping[int, list[_Cloud]]
) -> _Tree:
    """Return `tree` with the sizes of `recipe`.

    The robot's size is the diagonal of the box of its joint origins. When they span
    nothing (one moving joint, joints that share a point, a lone floating body), the
    box also takes in the `clouds` and the solid box of each rigid group's inertia.
    Only a robot with none of those is 1 m. The reference radius is a third of the
    mean bone, kept between 2 % and 3 % of the size.

    A joint's radius grows with the mass it carries, as an actuator does: 26 mm times
    the cube root of the mass of its subtree in kg (a 1 kg forearm 26 mm, a 10 kg leg
    56 mm, a 50 g finger 10 mm). It is kept under 1.2 reference radii, so a wrist is
    smaller than its elbow, a finger than its wrist, a chain narrows towards its tips
    and mirror sides match. A robot without mass takes the reference.

    A ball of `glyphs="ball"` is at least 0.5 reference radii. A glyph of its kind is
    at least 0.65 of them and 2.5 rod radii (0.875 of them), so a wrist, an ankle or
    a knee reads as a motor at the distance of the whole robot. A joint inside a
    chain that carries grams (a finger of a hand on an arm) is at most twice its mass
    size instead, and a leaf at least half a reference radius (`_leaf_caps` caps it
    by its body). Both times `size`. A glyph that cannot slide is no thicker than 0.4
    of its shortest bone. Every style shares the reference, so a small robot's balls
    are as small for it as a large robot's.
    """
    model, origin, glyphs, group = tree.model, tree.origin, tree.glyphs, tree.group

    # The robot's size, from its joint origins, or also from its clouds and inertia
    # boxes when the origins span nothing.
    points = [origin[1:] if model.njoints > 1 else origin]
    if np.ptp(points[0], axis=0).max() <= 1e-9:
        for cloud in (cloud for found in clouds.values() for cloud in found):
            pad = 0.0 if cloud.radii is None else cloud.radii[:, None]
            points += [
                cloud.origin + cloud.points @ cloud.rotation.T + sign * pad
                for sign in (-1.0, 1.0)
            ]
        for solid in filter(None, (_inertia(tree, g) for g in (0, *glyphs))):
            mass, center, total = solid
            half = _solid(mass, np.diag(total))
            points.append(np.stack([center - half, center + half]))

    extent = np.concatenate(points)
    widths = np.ptp(extent, axis=0)
    scale = float(np.linalg.norm(widths))
    scale = scale if scale > 1e-9 else 1.0  # nothing to measure: a unit robot

    # The reference radius, from the bones between glyphs.
    spans = [
        float(np.linalg.norm(origin[j] - origin[group[j]])) for j in glyphs if group[j]
    ]
    spans = [span for span in spans if span > 0.01 * scale]
    reference = (
        float(np.clip(np.mean(spans) / 3.0, 0.02 * scale, 0.03 * scale))
        if spans
        else 0.03 * scale
    )
    tree = replace(tree, scale=scale, reference=reference * recipe.size)
    kind = tree.kind

    # Per joint, the mass of its subtree.
    carried = _numpy(model.body_inertias)[:, 0].copy()
    for j in range(model.njoints - 1, 0, -1):
        carried[model.parent_joint_ids[j]] += carried[j]

    # Each glyph's radius from the mass it carries, between its floor and its cap.
    radius = {}
    floor = max(_LOW, _ROD * recipe.bones)
    for j in glyphs:
        own = (
            _CARRY * np.cbrt(carried[j])
            if carried[0] > 0.0 and kind[j] != "free"
            else reference
        )

        low = 0.5
        if recipe.glyphs == "kind":
            low = max(
                0.0 if tree.children[j] else 0.5, min(floor, 2.0 * own / reference)
            )
        radius[j] = recipe.size * float(np.clip(own, low * reference, 1.2 * reference))
        radius[j] *= _MARKER if kind[j] == "other" else 1.0

        # A glyph that cannot slide is capped by its shortest bone.
        if kind[j] in ("spherical", "planar", "translation", "other") and tree.bones(j):
            radius[j] = min(radius[j], _FIXED_CAP * min(tree.bones(j)))
    return replace(tree, radius=radius)


def _given(tree: _Tree, recipe: SkeletonRecipe) -> _Tree:
    """Return `tree` with the radii of `recipe.joint_radius`.

    They take the place of the layout's radii.
    """
    given = recipe.joint_radius
    names = tree.model.joint_names
    if given is None:
        return tree
    sized = given if isinstance(given, Mapping) else dict.fromkeys(names, given)
    radius = {j: float(sized.get(names[j], r)) for j, r in tree.radius.items()}
    return replace(tree, radius=radius)


def _leaf_caps(tree: _Tree, clouds: Mapping[int, list[_Cloud]], *, kind: bool) -> _Tree:
    """Return `tree` with each leaf glyph no thicker than the body it moves.

    A leaf glyph is at most 1.25 times the median radius of the spheres it carries.
    Without spheres, a glyph of its kind (`kind=True`) is at most 1.25 times the
    middle half extent of its collision points in its own frame. The cap is never
    under 0.2 reference radii (Tiago's actuated finger joints carry 2 mm placeholder
    boxes).
    """
    radius = dict(tree.radius)
    for j in tree.glyphs:
        if tree.children[j] or j not in clouds:
            continue

        radii = [cloud.radii for cloud in clouds[j] if cloud.radii is not None]
        if radii:
            size = float(np.median(np.concatenate(radii)))
        elif not kind:  # a ball is capped by spheres only
            continue
        else:
            # The middle half extent of the collision points in the joint's frame.
            points = np.concatenate(
                [cloud.origin + cloud.points @ cloud.rotation.T for cloud in clouds[j]]
            )
            extents = np.sort(
                np.ptp((points - tree.origin[j]) @ tree.rotation[j], axis=0)
            )
            size = float(extents[1]) / 2

        radius[j] = min(radius[j], max(_LEAF_CAP * size, _LEAF_FLOOR * tree.reference))
    return replace(tree, radius=radius)


def _mimic(tree: _Tree, joint: int) -> bool:
    """Return whether `joint` is a revolute mimic joint.

    A mimic joint moves as its source does and has no motor of its own, so it draws
    no glyph (a gripper's linkage). A mimic slider keeps its sleeve: two fingers that
    close on each other read as a pair.
    """
    return (
        tree.kind[joint] == "revolute" and tree.model.mimic_source_ids[joint] != joint
    )


def _twists(tree: _Tree, joint: int, after: Sequence[int]) -> bool:
    """Return whether revolute `joint` twists its limb.

    It does when a joint comes before it and its axis is within 35 degrees of the
    line from that joint to the mean of the joints `after` it. With no joint after
    it there is no limb and no twist.
    """
    before = tree.group[joint]
    if tree.kind[joint] != "revolute" or not before or not after:
        return False
    limb = tree.origin[list(after)].mean(axis=0) - tree.origin[before]
    along = abs(float(tree.axis[joint] @ limb))
    length = max(float(np.linalg.norm(limb)), 1e-12)
    return along > _TWIST * length


# -------------------------------------------------------------- slide, then shrink


def _solve(
    tree: _Tree, hidden: set[int], clouds: Mapping[int, list[_Cloud]]
) -> tuple[dict[int, float], dict[int, float]]:
    """Slide and shrink every glyph so that neighbours do not overlap.

    A glyph slides along its own axis. A sleeve of a prismatic leaf starts over the
    middle of the leaf's geometry along its axis, and on the same side of the
    joint's zero place when the geometry is: a finger rides on its own carriage, and
    two fingers that close on each other have their carriages meet there.

    One deterministic pass places the glyphs. Joints with a child joint come first,
    those that cannot slide sideways (`across`) before the others, each in index
    order. Leaf joints come last, in the same order. A glyph gives way to those
    placed before it, so a proximal glyph keeps its place and a leaf gives way to
    every joint with a child.

    A glyph is tested against every placed glyph closer to it than the sum of their
    sizes (each with room to slide). These are the glyphs of its rigid groups
    (parent, siblings, children), where the clearance holds for every configuration,
    and any other, where it holds at neutral (a hip's yaw two hops from its pitch, a
    waist beside a hip, a finger beside its neighbour). The cube of a free base is
    placed as a glyph that cannot slide: the drums of a waist on it slide clear of
    it.

    Returns:
        `(slide, shrink)`: per glyph, its slide along its own axis and its shrink
        factor.
    """
    origin = tree.origin
    solid = [j for j in tree.glyphs if j not in hidden]
    # Each glyph's frame as placed.
    frame = {
        j: _matrix(from_z(tree.axis[j])) if j in tree.axis else tree.rotation[j]
        for j in solid
    }
    slide = {j: 0.0 for j in tree.glyphs}
    shrink = {j: 1.0 for j in tree.glyphs}

    # The start of each glyph. A drum on a twist joint starts with its far face on
    # the joint: a collar on the limb.
    for j in solid:
        limb = origin[j] - (
            origin[tree.group[j]] if tree.group[j] else origin[tree.root[j]]
        )
        # On its parent: away from its children.
        if np.linalg.norm(limb) <= tree.radius[j] and tree.children[j]:
            limb = origin[list(tree.children[j])].mean(axis=0) - origin[j]

        length = float(np.linalg.norm(limb))
        along = (
            float(tree.axis[j] @ limb) / length
            if tree.kind[j] == "revolute" and length > 0.01 * tree.scale
            else 0.0
        )
        if abs(along) > _TWIST:
            slide[j] = -np.sign(along) * _HALF * tree.radius[j]

        # A sleeve of a prismatic leaf starts over the middle of its geometry.
        if tree.kind[j] == "prismatic" and not tree.children[j] and clouds.get(j):
            reach = np.concatenate(
                [
                    (c.origin + c.points @ c.rotation.T - origin[j]) @ tree.axis[j]
                    for c in clouds[j]
                ]
            )
            slide[j] = float(reach.min() + reach.max()) / 2
            # A finger on one side of its zero place: its sleeve stays there too.
            if reach.min() * reach.max() >= 0.0:
                slide[j] = float(np.sign(slide[j])) * max(
                    abs(slide[j]), (_SLEEVE + 0.05) * tree.radius[j]
                )

    def box(j: int) -> _OrientedBox:
        """Return the oriented box of glyph `j` as it is placed now."""
        center = origin[j] + slide[j] * tree.axis[j] if j in tree.axis else origin[j]
        return center, frame[j], _half(tree, j, shrink[j] * tree.radius[j])

    # The size of each glyph, with room to slide.
    size = {
        j: 2.5 * float(np.linalg.norm(_half(tree, j, tree.radius[j]))) for j in solid
    }
    placed: list[int] = []

    def across(j: int) -> bool:
        """Return whether glyph `j` cannot slide sideways.

        It cannot when it lies on the root body's mid (x-z) plane with its axis
        across that plane.
        """
        root = tree.rotation[tree.root[j]]
        middle = (
            abs(float((origin[j] - origin[tree.root[j]]) @ root[:, 1]))
            < 0.02 * tree.scale
        )
        return (
            j in tree.axis and middle and abs(float(tree.axis[j] @ root[:, 1])) > _TWIST
        )

    # Place each glyph against the placed glyphs near it.
    for j in sorted(solid, key=lambda j: (not tree.children[j], not across(j), j)):
        boxes = {i: box(i) for i in placed}
        hard = [
            b
            for i, b in boxes.items()
            if np.linalg.norm(b[0] - origin[j]) < abs(slide[j]) + size[j] + size[i]
        ]
        if hard:
            slide[j], shrink[j] = _fit(tree, j, slide[j], frame[j], hard)
        placed.append(j)
    return slide, shrink


def _half(tree: _Tree, joint: int, reach: float) -> np.ndarray:
    """Return the half extents of the box around a glyph of radius `reach`.

    The box is that of a drum with its faces or a sleeve along z, of a free base's
    cube, or else of a ball.
    """
    along = _SLEEVE if tree.kind[joint] == "prismatic" else 1.1 * _HALF
    if joint not in tree.axis:
        return reach * np.full(3, 0.75 if tree.kind[joint] == "free" else 1.0)
    return reach * np.array([1.0, 1.0, along])


def _fit(
    tree: _Tree,
    joint: int,
    base: float,
    frame: np.ndarray,
    others: Sequence[_OrientedBox],
) -> tuple[float, float]:
    """Return the slide and shrink of one glyph against its placed neighbours.

    Candidates step a quarter of the half length away from `base`, alternating
    sides, first the side away from the root body (so left and right come out as
    mirror images), until just past the half diagonal of the widest neighbour. The
    first one clear of every box of `others` by 0.1 radius and no farther than 1.75
    radii from `base` wins (the glyph stays by its joint). With none, the glyph
    shrinks by 0.85 and tries again, down to 0.7 of its size.

    Then the farther candidates count as well, from the full size down to 0.7, and
    only when none clears there, down to a tenth: a glyph slides rather than shrinks
    under 0.7. A glyph that clears at no size down to a tenth is not drawn (shrink
    0: a hand whose finger joints sit 7 mm apart). A ball or a marker has the one
    candidate and only shrinks.
    """
    radius, origin, axis = tree.radius[joint], tree.origin[joint], tree.axis.get(joint)

    # The side away from the root body comes first.
    sign = 1.0
    if axis is not None:
        away = float((origin - tree.origin[tree.root[joint]]) @ axis)
        # Level with the root: the axis's largest component in the root frame.
        if abs(away) < 1e-6 * tree.scale:
            in_root = np.round(tree.rotation[tree.root[joint]].T @ axis, 6)
            away = float(in_root[np.abs(in_root).argmax()])
        sign = 1.0 if away >= 0.0 else -1.0

    # Three rounds: the near candidates down to _KEEP, every candidate down to _KEEP,
    # then every candidate down to _LEAST.
    for reach, least in ((_REACH * radius, _KEEP), (np.inf, _KEEP), (np.inf, _LEAST)):
        shrink = 1.0
        while True:
            half = _half(tree, joint, shrink * radius)
            offsets = [0.0]

            if axis is not None:
                step = 0.25 * half[2]
                distance = half[2] + max(
                    float(np.linalg.norm(other[2])) for other in others
                )
                steps = int(1.25 * distance / step)
                offsets += [
                    side * m * step
                    for m in range(1, steps + 1)
                    for side in (sign, -sign)
                ]

            candidates = base * shrink + np.array(offsets)
            centers = origin + candidates[:, None] * (
                axis if axis is not None else np.zeros(3)
            )
            gaps = _gaps(centers, frame, half, others)
            spaced = gaps >= 0.1 * shrink * radius
            close = np.abs(candidates - base * shrink) <= reach
            clear = spaced & close

            if clear.any():
                return float(candidates[np.argmax(clear)]), shrink
            if shrink <= least:
                break
            shrink = max(least, 0.85 * shrink)
    return base, 0.0  # nothing clears: no glyph


# ----------------------------------------------------------- the bodies' geometry


@final
@dataclass(frozen=True)
class _Cloud:
    """The geometry of one frame.

    Attributes:
        joint: The joint the frame is rigid in.
        rotation: (3, 3) rotation of the frame, in the world at neutral.
        origin: (3,) origin of the frame, in the world at neutral.
        points: (n, 3) points in the frame.
        radii: (n,) radius of each point for a sphere set, or None when the points
            lie on the surface.
    """

    joint: int
    rotation: np.ndarray
    origin: np.ndarray
    points: np.ndarray
    radii: np.ndarray | None


# A head: the joint it is rigid in, and its centre (world, at neutral).
_Head = tuple[int, np.ndarray]


def _clouds(
    tree: _Tree,
    spheres: RobotSpheres | None,
    geometry: Geometry | None,
    mesh_vertices: Callable[[int, Mesh], np.ndarray | None] | None,
) -> dict[int, list[_Cloud]]:
    """Collect, per rigid group, the geometry that sizes its glyphs.

    The geometry sizes the group's leaf glyph, head and chain end. It is the group's
    collision shapes, else its sphere set. A sphere set is an overlay first: the look
    of a body with collision shapes does not change with it.
    """
    model = tree.model
    found: dict[int, list[_Cloud]] = {}

    # The points of the collision shapes, per body, in the body's frame.
    shapes: dict[int, list[np.ndarray]] = {}
    for attached in geometry.shapes if geometry is not None else ():
        points = (
            _shape_points(attached.body, attached.shape, mesh_vertices)
            if attached.collision
            else None
        )
        if points is not None:
            placement = np.array(attached.shape.placement)
            shapes.setdefault(attached.body, []).append(
                points @ _matrix(placement[3:]).T + placement[:3]
            )

    for joint, parts in shapes.items():
        cloud = _Cloud(
            joint, tree.rotation[joint], tree.origin[joint], np.concatenate(parts), None
        )
        found.setdefault(tree.anchor[joint], []).append(cloud)

    # The sphere sets, for the groups without collision shapes.
    if spheres is not None:
        frame_ids = spheres.frame_ids.cpu().numpy()
        offsets = _numpy(spheres.offsets)
        radii = _numpy(spheres.radii)
        placements = _numpy(model.frame_placements)
        shaped = set(found)

        for f in np.unique(frame_ids):
            joint = model.frame_parent_joint_ids[f]
            placement = placements[f]
            mask = frame_ids == f
            if tree.anchor[joint] in shaped:
                continue
            rotation = tree.rotation[joint] @ _matrix(placement[3:])
            origin = tree.origin[joint] + tree.rotation[joint] @ placement[:3]
            cloud = _Cloud(joint, rotation, origin, offsets[mask], radii[mask])
            found.setdefault(tree.anchor[joint], []).append(cloud)
    return found


def _shape_points(
    body: int,
    shape: object,
    mesh_vertices: Callable[[int, Mesh], np.ndarray | None] | None,
) -> np.ndarray | None:
    """Return points on the surface of a shape, in the shape's own frame.

    Returns:
        (n, 3) points, or None for a mesh without `mesh_vertices` or whose vertices
        it does not give.
    """
    if isinstance(shape, Box):
        corners = np.array(
            [[x, y, z] for x in (-0.5, 0.5) for y in (-0.5, 0.5) for z in (-0.5, 0.5)]
        )
        return corners * shape.size

    if isinstance(shape, Sphere):
        return np.concatenate([np.eye(3), -np.eye(3)]) * shape.radius

    # A ring of 8 points at each end of the axis, and the two tips on the axis. A
    # capsule's tips reach one radius further.
    if isinstance(shape, (Cylinder, Capsule)):
        angles = np.linspace(0.0, 2.0 * np.pi, 8, endpoint=False)
        circle = np.stack([np.cos(angles), np.sin(angles), np.zeros(8)], axis=1)
        ring = circle * shape.radius
        top = shape.length / 2 + (shape.radius if isinstance(shape, Capsule) else 0.0)
        tip = np.array([[0.0, 0.0, top]])

        return np.concatenate(
            [
                ring + [0.0, 0.0, shape.length / 2],
                ring - [0.0, 0.0, shape.length / 2],
                tip,
                -tip,
            ]
        )

    if isinstance(shape, Mesh) and mesh_vertices is not None:
        vertices = mesh_vertices(body, shape)
        return (
            None
            if vertices is None
            else np.asarray(vertices, dtype=np.float64) * shape.scale
        )
    return None


def _inertia(tree: _Tree, group: int) -> tuple[float, np.ndarray, np.ndarray] | None:
    """Return the mass, centre of mass and inertia of a rigid group.

    Returns:
        `(mass, center, inertia)`: the mass, the (3,) centre of mass in the world at
        neutral, and the (3, 3) world-aligned inertia about it. None without mass.
    """
    inertias = _numpy(tree.model.body_inertias)
    bodies = [
        b
        for b in range(1, tree.model.nbodies)
        if tree.anchor[b] == group and inertias[b, 0] > 0.0
    ]
    if not bodies:
        return None

    mass = float(inertias[bodies, 0].sum())
    centers = {b: tree.origin[b] + tree.rotation[b] @ inertias[b, 1:4] for b in bodies}
    center = np.sum([inertias[b, 0] * centers[b] for b in bodies], axis=0) / mass

    # Each body's inertia turned into the world, moved to the group's centre of mass
    # by the parallel-axis theorem.
    total = np.zeros((3, 3))
    for b in bodies:
        xx, yy, zz, xy, xz, yz = inertias[b, 4:]
        own = (
            tree.rotation[b]
            @ np.array([[xx, xy, xz], [xy, yy, yz], [xz, yz, zz]])
            @ tree.rotation[b].T
        )

        arm = centers[b] - center
        shift = inertias[b, 0] * (float(arm @ arm) * np.eye(3) - np.outer(arm, arm))
        total += own + shift
    return mass, center, total


def _solid(mass: float, moments: np.ndarray) -> np.ndarray:
    """Return the (3,) half sides of the uniform solid box of a mass.

    The box's moments of inertia about its axes are `moments` (3,).
    """
    sides_squared = np.maximum(6.0 * (moments.sum() - 2.0 * moments) / mass, 0.0)
    return np.sqrt(sides_squared) / 2


def _crowns(
    tree: _Tree, clouds: Mapping[int, list[_Cloud]], heads: Mapping[int, _Head]
) -> dict[int, int]:
    """Find the leaf groups that are heads, with the first joint of each neck.

    Of each trunk (the root, or two or more child joints) without a head in `heads`,
    the head is the end of a chain of at most two joints from it (a neck's pan and
    tilt). The first joint of that chain is above every other joint but the trunk's
    own along the root body's z, and its geometry is round (no more than twice as
    long as wide): a Talos, an Atlas, a Tiago.

    Returns:
        The first joint of the neck, per head leaf.
    """
    crowned = {}
    for g in (0, *tree.glyphs):
        if g in heads or not (
            g == 0
            or (tree.group[g] == 0 and tree.kind[g] == "free")
            or len(tree.children[g]) > 1
        ):
            continue

        height = tree.origin @ tree.rotation[tree.root[g]][:, 2]
        for first in tree.children[g]:
            chain = (first, *tree.children[first])
            leaf = chain[-1]
            others = [j for j in tree.glyphs if j not in (g, *chain)]
            if (
                len(chain) > 2
                or tree.children[leaf]
                or not clouds.get(leaf)
                or tree.kind[first] == "free"
            ):
                continue

            if height[first] <= max((height[j] for j in others), default=-np.inf):
                continue

            # The leaf's geometry, in the leaf's frame, must be round.
            points = (
                np.concatenate(
                    [c.origin + c.points @ c.rotation.T for c in clouds[leaf]]
                )
                @ tree.rotation[leaf]
            )
            long, wide = np.sort(np.ptp(points, axis=0))[:0:-1]
            if long <= 2.0 * wide:
                crowned[leaf] = first
    return crowned


def _head(
    tree: _Tree, recipe: SkeletonRecipe, group: int, clouds: Sequence[_Cloud]
) -> _Head | None:
    """Find the head of trunk `group`, if it has one.

    A trunk is a floating root, or a joint with two or more child joints.

    The bulkiest frame is the body: a box, axis-aligned in that frame around its
    points and padded by 0.7 of their median radius. The floating root's box takes in
    the solid box of its inertia, so a stand-in shape does not leave the legs without
    a pelvis (an H1's 5 cm sphere). The box of a moving body reaches its child joints'
    origins: a chest spans its shoulders (an H1, whose torso shape is a small block).

    One other frame may be the head: the bulkiest that sits outside the body, is round
    (no more than twice as long as wide) and at least 0.3 of the body's smallest half
    extent, and no wider than 0.64 of it. Sensors, antennas and columns are no head.
    A trunk without such a head whose frames rise above its body along the root
    body's z (an H1's cameras and lidar) has a head over the body, midway between its
    top and their mean.

    Beside the drums of `glyphs="kind"`, a head stands above every joint along the
    root body's z, its centre at least its radius over the top of its body. So a
    quadruped's snout or the lidar on its back, or a sensor on a pelvis or on a
    gripper's wrist, is no head there (among the balls of `glyphs="ball"` it is).
    """

    def bulk(cloud: _Cloud) -> float:
        """Return the sum of a sphere set's cubed radii, or the volume of a box."""
        return (
            float(np.sum(cloud.radii**3))
            if cloud.radii is not None
            else float(np.prod(np.ptp(cloud.points, axis=0)))
        )

    up = tree.rotation[tree.root[group]][:, 2]
    highest = max((float(tree.origin[j] @ up) for j in tree.glyphs), default=-np.inf)

    def rises(center: np.ndarray, radius: float, body: _OrientedBox) -> bool:
        """Return whether a head stands on its body, above every joint."""
        over = float((center - body[0]) @ up) - float(np.abs(body[1].T @ up) @ body[2])
        return recipe.glyphs == "ball" or (
            over >= radius and float(center @ up) > highest
        )

    # The bulkiest frame is the body, and the first later frame that passes is the
    # head.
    body: _OrientedBox | None = None
    root = tree.group[group] == 0 and tree.kind[group] == "free"
    for cloud in sorted(clouds, key=bulk, reverse=True):
        pad = (
            _TRUNK_PAD * float(np.median(cloud.radii))
            if cloud.radii is not None
            else 0.0
        )
        low = cloud.points.min(axis=0) - pad
        high = cloud.points.max(axis=0) + pad

        # A moving body reaches its branches.
        if body is None and not root:
            branches = tree.origin[list(tree.children[group])] - cloud.origin
            kids = branches @ cloud.rotation
            low = np.minimum(low, kids.min(axis=0))
            high = np.maximum(high, kids.max(axis=0))

        # The robot's own body takes in its inertia's box.
        solid = _inertia(tree, group) if body is None and root else None
        if solid is not None:
            middle = cloud.rotation.T @ (solid[1] - cloud.origin)
            half = _solid(
                solid[0], np.diag(cloud.rotation.T @ solid[2] @ cloud.rotation)
            )
            low = np.minimum(low, middle - half)
            high = np.maximum(high, middle + half)

        center = cloud.origin + cloud.rotation @ ((low + high) / 2)
        half = (high - low) / 2
        if body is None:
            body = (center, cloud.rotation, half)
            continue

        radius = min(float(np.median(half)), _HEAD_CAP * float(body[2].min()))
        # A frame inside the body's box, padded by half its radius, sits round a
        # joint and is no head.
        distance = np.abs(body[1].T @ (center - body[0]))
        inside = np.all(distance <= body[2] + 0.5 * radius)
        long, wide = np.sort(half)[:0:-1]
        small = radius < _HEAD_MIN * float(body[2].min()) or long > 2.0 * wide
        if not (inside or small or not rises(center, radius, body)):
            return cloud.joint, center
    if body is None:
        return None

    # Without such a frame, the frames of the group that rise above the body.
    placements = _numpy(tree.model.frame_placements)
    top = float(np.abs(body[1].T @ up) @ body[2])  # the body's half extent along up

    above = [
        where
        for f, joint in enumerate(tree.model.frame_parent_joint_ids)
        if tree.anchor[joint] == group
        and float(
            (
                (where := tree.origin[joint] + tree.rotation[joint] @ placements[f, :3])
                - body[0]
            )
            @ up
        )
        > top
    ]

    # Over the body, midway between its top and the frames: they mark the top of a
    # head, not its middle.
    center = (
        body[0] + up * (top + float((np.mean(above, axis=0) - body[0]) @ up)) / 2
        if above
        else body[0]
    )
    return (group, center) if above and rises(center, tree.reference, body) else None


def _extent(tree: _Tree, group: int, clouds: Sequence[_Cloud]) -> np.ndarray | None:
    """Return world points at neutral that span the body of leaf `group`.

    They are the points of its frames' geometry, else the joint and twice its centre
    of mass.

    Returns:
        (n, 3) points, or None without either.
    """
    if clouds:
        return np.concatenate(
            [cloud.origin + cloud.points @ cloud.rotation.T for cloud in clouds]
        )

    solid = _inertia(tree, group)
    return (
        None
        if solid is None
        else np.stack([tree.origin[group], 2.0 * solid[1] - tree.origin[group]])
    )


def _tip(tree: _Tree, group: int, clouds: Sequence[_Cloud]) -> tuple[np.ndarray, bool]:
    """Find where the body of leaf `group` ends, in the world at neutral.

    The end is the middle of the points of the leaf's geometry farthest from the
    joint (the sole of a paw, the end of a hand, a finger, a toe). The ball ends
    there, so a foot stands on the ground. Without geometry, the end is the leaf's
    frame farthest from the joint when that frame lies past the middle of the body its
    inertia spans (a foot, a tool tip), and the ball is centred on it. Else the end
    is the far end of that body. Both styles end a leaf here.

    Returns:
        `(end, centred)`: the (3,) end, and whether a ball that ends the body is
        centred there.
    """
    origin = tree.origin[group]
    model = tree.model

    # The leaf's frame farthest from the joint.
    placements = _numpy(model.frame_placements)
    frames = [
        tree.origin[joint] + tree.rotation[joint] @ placements[f, :3]
        for f, joint in enumerate(model.frame_parent_joint_ids)
        if tree.anchor[joint] == group
    ]
    frame = max(
        frames, key=lambda where: float(np.linalg.norm(where - origin)), default=origin
    )

    # The middle of the points farthest from the joint.
    points = _extent(tree, group, clouds)
    far = origin
    if points is not None:
        reach = np.linalg.norm(points - origin, axis=1)
        far = points[reach >= reach.max() - 0.01 * tree.scale].mean(axis=0)

    if not clouds and np.linalg.norm(frame - origin) > 0.5 * np.linalg.norm(
        far - origin
    ):
        return frame, True
    return far, False


# ---------------------------------------------------------- the blocks being built


@final
class _Rows:
    """The blocks of a skeleton while it is built.

    Placements are in the world at neutral, and `pack` moves them into joint frames
    at the end.
    """

    def __init__(self, tree: _Tree, recipe: SkeletonRecipe) -> None:
        self.tree, self.recipe = tree, recipe
        self.rows: dict[str, list[tuple]] = {mesh: [] for mesh in _MESHES}

        # Anchor points, each rigid in a joint; the first ones are the joint origins.
        self.points: list[tuple[int, np.ndarray]] = [
            (j, np.zeros(3)) for j in range(tree.model.njoints)
        ]
        # Per anchor, point index to weight.
        self.weights: list[Mapping[int, float]] = []
        self.where: list[np.ndarray] = []  # per anchor, its place at neutral
        self.lines: list[tuple[int, np.ndarray, np.ndarray]] = []

    def add(
        self, mesh: str, part: str, body: int, center: np.ndarray,
        scale: Sequence[float] | np.ndarray, *, owner: int,
        rotation: np.ndarray | None = None, anchors: tuple[int, int] = (-1, -1),
    ) -> None:  # fmt: skip
        """Add one block of `part`.

        The block is rigid in joint `body` at `center` and `rotation`, or moves
        between `anchors`.

        Args:
            mesh: The unit mesh: "cylinders", "balls" or "boxes".
            center: (3,) centre in the world at neutral.
            scale: (3,) per-axis scale of the unit mesh.
            owner: The joint the block draws or belongs to.
            rotation: (3, 3) rotation in the world at neutral, or None for the
                identity.
            anchors: The two anchors a moving block sits between, or (-1, -1) for a
                rigid block.
        """
        tree = self.tree
        side = 0
        # Left is positive y of the root body, by more than 2 % of the robot.
        if self.recipe.sides:
            root = tree.root[owner]
            left = tree.rotation[root][:, 1]
            offset = float(left @ (tree.origin[owner] - tree.origin[root]))
            side = int(np.sign(offset)) if abs(offset) > 0.02 * tree.scale else 0

        # A recipe colours glyphs, never what joins them.
        named = part not in ("stick", "rod", "cap")
        color = self.recipe.color.get(tree.model.joint_names[owner]) if named else None
        rotation = np.eye(3) if rotation is None else rotation
        self.rows[mesh].append(
            (
                body,
                center,
                rotation,
                np.asarray(scale, dtype=np.float64),
                anchors,
                owner,
                part,
                side,
                color,
            )
        )

    def anchor(self, members: Mapping[int, float], where: np.ndarray) -> int:
        """Add an anchor at the weighted mean of some points.

        Args:
            members: The weight of each point, by point index.
            where: (3,) place of the anchor in the world at neutral.

        Returns:
            The index of the new anchor.
        """
        self.weights.append(members)
        self.where.append(where)
        return len(self.weights) - 1

    def point(self, body: int, where: np.ndarray) -> int:
        """Add an anchor rigid in joint `body` at `where` (world, at neutral).

        Returns:
            The index of the new anchor.
        """
        local = self.tree.rotation[body].T @ (where - self.tree.origin[body])
        self.points.append((body, local))
        return self.anchor({len(self.points) - 1: 1.0}, where)

    def stick(
        self, start: int, end: int, radius: float, owner: int, *, part: str = "stick"
    ) -> None:
        """Add a cylinder that follows anchors `start` and `end`.

        Nothing is added when the anchors coincide at neutral or `radius` is 0.
        """
        if np.linalg.norm(self.where[end] - self.where[start]) > 1e-6 and radius > 0.0:
            center = (self.where[start] + self.where[end]) / 2

            self.add(
                "cylinders",
                part,
                self.tree.root[owner],
                center,
                (radius, radius, 1.0),
                owner=owner,
                anchors=(start, end),
            )

    def pack(
        self,
        *,
        slides: Mapping[str, float],
        shrinks: Mapping[str, float],
        radii: Mapping[int, float],
    ) -> Skeleton:
        """Finish the `Skeleton`, with every world placement in its joint's frame.

        Args:
            slides: The `Skeleton.slides`.
            shrinks: The `Skeleton.shrinks`.
            radii: The radius of each glyph, by joint.
        """
        tree = self.tree

        # The blocks of each unit mesh, moved from the world into their joints'
        # frames.
        packed = {}
        for mesh, rows in self.rows.items():
            body = np.array([row[0] for row in rows], dtype=np.int64)
            world = np.zeros((len(rows), 7))
            if rows:
                world[:, :3] = np.stack([row[1] for row in rows])
                rotations = torch.from_numpy(np.stack([row[2] for row in rows]))
                world[:, 3:] = so3.from_matrix(rotations).numpy()

            inverse = se3.inverse(torch.from_numpy(tree.neutral[body]))
            local_poses = se3.compose(inverse, torch.from_numpy(world)).numpy()
            scales = np.array([row[3] for row in rows]).reshape(len(rows), 3)
            anchor_rows = np.array([row[4] for row in rows], dtype=np.int64)
            anchor_pairs = anchor_rows.reshape(len(rows), 2)

            packed[mesh] = Blocks(
                body=body,
                local=local_poses,
                scale=scales,
                anchors=anchor_pairs,
                owner=np.array([row[5] for row in rows], dtype=np.int64),
                part=tuple(row[6] for row in rows),
                side=np.array([row[7] for row in rows], dtype=np.int64),
                color=tuple(row[8] for row in rows),
            )

        # The weights of each anchor over the points.
        weights = np.zeros((len(self.weights), len(self.points)))
        for k, members in enumerate(self.weights):
            weights[k, list(members)] = list(members.values())

        # The limit arcs and ticks, in their joints' frames.
        line_local = np.zeros((len(self.lines), 2, 3))
        for i, (body, start, end) in enumerate(self.lines):
            ends = np.stack([start, end]) - tree.origin[body]
            line_local[i] = ends @ tree.rotation[body]

        return Skeleton(
            scale=tree.scale,
            radius=tree.reference,
            radii=np.array([radii.get(group, tree.reference) for group in tree.anchor]),
            blocks=packed,
            points_body=np.array([body for body, _ in self.points], dtype=np.int64),
            points_local=np.stack([local for _, local in self.points]),
            weights=weights,
            line_body=np.array([body for body, _, _ in self.lines], dtype=np.int64),
            line_local=line_local,
            slides=slides,
            shrinks=shrinks,
        )


# ---------------------------------------------------------- a glyph per joint kind


def _placed(
    tree: _Tree, slide: Mapping[int, float]
) -> tuple[dict[int, np.ndarray], dict[int, np.ndarray]]:
    """Return the centre and rotation of every glyph.

    A glyph is slid along its joint's axis and takes the axis as its z.

    Returns:
        `(center, frame)`: the (3,) centre in the world at neutral and the (3, 3)
        rotation of each glyph.
    """
    center = {
        j: tree.origin[j] + slide[j] * tree.axis[j]
        if j in tree.axis
        else tree.origin[j]
        for j in tree.glyphs
    }

    frame = {
        j: _matrix(from_z(tree.axis[j])) if j in tree.axis else tree.rotation[j]
        for j in tree.glyphs
    }
    return center, frame


def _glyph(
    tree: _Tree,
    recipe: SkeletonRecipe,
    rows: _Rows,
    joint: int,
    center: np.ndarray,
    frame: np.ndarray,
    reach: float,
) -> None:
    """Add the blocks of the glyph of `joint`'s kind, and its limit arc.

    The glyph sits at `center` and `frame` with radius `reach`, and a `reach` of 0
    adds nothing. The limit arc is added when `recipe` draws limits.
    """
    for mesh, part, in_parent, scale in (
        _GLYPHS[tree.kind[joint]] if reach > 0.0 else ()
    ):
        place = center
        size = reach * np.array(scale)
        travel = _travel(tree, joint) if part == "rail" else None
        # The rail spans where the sleeve can be, so it never leaves its parent.
        if travel is not None:
            place, size[2] = (
                center + sum(travel) / 2 * tree.axis[joint],
                travel[1] - travel[0],
            )

        body = tree.group[joint] if in_parent else joint
        rows.add(mesh, part, body, place, size, rotation=frame, owner=joint)

    if (
        reach > 0.0
        and recipe.limits
        and isinstance(tree.model.joints[joint], JointRevolute)
        and joint in tree.axis
    ):
        _limit_arc(tree, rows, joint, center, reach)


def _travel(tree: _Tree, joint: int) -> tuple[float, float] | None:
    """Return how far a prismatic joint moves from its neutral place.

    A mimic joint moves as its source does, times its multiplier.

    Returns:
        `(lowest, highest)` along the joint's axis, or None without two finite
        limits.
    """
    model = tree.model
    source = tree.model.mimic_source_ids[joint]
    index = model.idx_qs[source]
    lower = float(model.lower_position_limit[index])
    upper = float(model.upper_position_limit[index])
    if not np.isfinite(lower) or not np.isfinite(upper) or upper <= lower:
        return None

    ends = model.mimic_multipliers[joint] * (
        np.array([lower, upper]) - float(model.q_neutral[index])
    )
    return float(ends.min()), float(ends.max())


def _limit_arc(
    tree: _Tree, rows: _Rows, joint: int, center: np.ndarray, radius: float
) -> None:
    """Add the limit arc of a bounded revolute joint and a tick at its angle.

    The arc runs from the lower to the upper limit, rigid in the parent. The tick
    marks the current angle, rigid in the child.
    """
    model = tree.model
    if model.nqs[joint] != 1:  # a mimic joint has no limits of its own
        return
    index = model.idx_qs[joint]
    lower = float(model.lower_position_limit[index])
    upper = float(model.upper_position_limit[index])
    if not 0.0 < upper - lower < 2.0 * np.pi:
        return

    frame = _matrix(from_z(tree.axis[joint]))
    zero = float(model.q_neutral[index])  # the tick's angle at neutral

    def spoke(angle: float, reach: float) -> np.ndarray:
        """Return the point `reach` radii from the centre at `angle`, from neutral."""
        return center + reach * radius * (
            np.cos(angle - zero) * frame[:, 0] + np.sin(angle - zero) * frame[:, 1]
        )

    # The arc in the parent's frame, and the tick in the joint's own.
    angles = np.linspace(lower, upper, _ARC + 1)
    parent = tree.group[joint]
    rows.lines += [
        (parent, spoke(a, 1.15), spoke(b, 1.15))
        for a, b in zip(angles[:-1], angles[1:], strict=True)
    ]
    rows.lines.append((joint, spoke(zero, 1.0), spoke(zero, 1.3)))


# -------------------------------------------------------------- a ball per cluster


def _clusters(
    tree: _Tree, recipe: SkeletonRecipe
) -> tuple[dict[int, list[int]], dict[int, int], set[int]]:
    """Group close joints into clusters.

    Two joints share a cluster when they are parent and child, or siblings, and
    closer than `cluster` times the robot's size. A joint drawn as a glyph of its kind
    is a cluster of its own. With `twists=False` a lone twist joint is not drawn.

    Returns:
        `(members, cluster, skipped)`: the members of each cluster, the cluster of
        each glyph, and the clusters not drawn.
    """
    # Union-find: each joint joins its parent and its earlier siblings when close.
    label = {j: j for j in tree.glyphs}
    close = recipe.cluster * tree.scale if recipe.glyphs == "ball" else 0.0

    def find(j: int) -> int:
        """Return the label of the cluster of joint `j`."""
        while label[j] != j:
            j = label[j]
        return j

    for j in tree.glyphs:
        siblings = [i for i in tree.children[tree.group[j]] if i < j]
        for i in (*siblings, *((tree.group[j],) if tree.group[j] else ())):
            if np.linalg.norm(tree.origin[j] - tree.origin[i]) < close:
                label[find(j)] = find(i)
    cluster = {j: find(j) for j in tree.glyphs}
    members: dict[int, list[int]] = {}
    for j in tree.glyphs:
        members.setdefault(cluster[j], []).append(j)

    # A lone joint with one ball after it is not drawn when it twists its limb.
    lone = (
        []
        if recipe.twists
        else [c for c, joints in members.items() if len(joints) == 1]
    )
    one = {
        c: tree.children[c]
        for c in lone
        if len({cluster[j] for j in tree.children[c]}) == 1
    }
    return members, cluster, {c for c, after in one.items() if _twists(tree, c, after)}


def _stick_figure(
    tree: _Tree, recipe: SkeletonRecipe, rows: _Rows,
    clouds: Mapping[int, list[_Cloud]], *, factor: Mapping[int, float],
    glyphs: tuple[
        Mapping[int, float], Mapping[int, float], Mapping[int, float]
    ] | None = None,
) -> None:  # fmt: skip
    """Add sticks between the joints, and a ball per cluster of close joints.

    A ball sits at the mean of its member origins at every step. The cluster of a
    free-flyer root is rigid in the root body and drawn as a cube. A ball is at most
    0.4 of its shortest stick, and a stick is never thicker than the balls it joins
    (a rod beside glyphs: than 1 / 2.5 of them).

    A leaf joint gets a stick on to the end of its body (`_knob`) and a small ball
    there, rigid in its frame: a foot stands on the ground, a hand and a finger have
    their length. A trunk's head (`_heads`) is a ball as small as a joint's on a
    stick from the trunk. Neither is drawn without `recipe.bodies`. Then a ball takes
    the mean `factor` (`joint_size`) of its joints. A ball of factor 0, or of mimic
    joints only (`_mimic`), is not drawn, and its sticks keep their thickness.

    With `glyphs`, each joint is its own cluster and draws the glyph of its kind
    instead of a ball, its sticks meeting at the glyph's centre. A chain ends in a
    round cap of its last rod's width, and a head is a `head` in the rods' shade, as
    no ball beside the drums may read as a joint.

    Args:
        factor: The `joint_size` factor of each glyph.
        glyphs: The slide, drawn radius and undrawn radius of every joint, from
            `build_skeleton`, or None for balls.
    """
    members, cluster, skipped = _clusters(tree, recipe)
    radius, share, anchor, base = {}, {}, {}, {}
    center, frame = _placed(tree, glyphs[0]) if glyphs is not None else ({}, {})

    # The anchor, radius and factor of each drawn cluster.
    for c, joints in members.items():
        if c in skipped:
            continue
        where = center[c] if glyphs is not None else tree.origin[joints].mean(axis=0)
        radius[c] = (
            glyphs[2][c]
            if glyphs is not None
            else float(np.mean([tree.radius[j] for j in joints]))
        )
        share[c] = (
            0.0
            if all(_mimic(tree, j) for j in joints)
            else float(np.mean([factor[j] for j in joints]))
        )

        floating = [j for j in joints if tree.kind[j] == "free" and tree.group[j] == 0]
        if floating:
            base[c] = floating[0]
        # A glyph's centre lies on its joint's axis.
        rigid = c if glyphs is not None else base.get(c)
        anchor[c] = (
            rows.anchor({j: 1.0 / len(joints) for j in joints}, where)
            if rigid is None
            else rows.point(rigid, where)
        )

    # Beside drums a head is pale: a ball there is no joint.
    tip = "knob" if glyphs is None else "head"
    heads = _heads(tree, recipe, rows, clouds, part=tip) if recipe.bodies else {}
    crowned = _crowns(tree, clouds, heads) if recipe.bodies else {}
    sticks = _sticks(
        tree,
        rows,
        heads,
        members=members,
        cluster=cluster,
        anchor=anchor,
        bodies=recipe.bodies,
    )

    # A ball is at most _FIXED_CAP of its shortest stick. A glyph is sized by the
    # slide rule instead.
    ends: dict[int, list[float]] = {}
    for start, end, _ in sticks if glyphs is None else ():
        length = float(np.linalg.norm(rows.where[end] - rows.where[start]))
        for a in (start, end) if length > 0.01 * tree.scale else ():
            ends.setdefault(a, []).append(length)
    drawn = {
        anchor[c]: min(radius[c], _FIXED_CAP * min(ends.get(anchor[c], [np.inf])))
        for c in radius
    }

    # A stick on to the end of each leaf's body.
    capped: set[int] = set()

    for j in (j for j in tree.glyphs if not tree.children[j] and recipe.bodies):
        a = anchor[cluster[j]]
        knob = _knob(
            tree,
            recipe,
            rows,
            j,
            clouds.get(j, []),
            start=a,
            radius=drawn[a],
            part=tip,
            head=j in crowned,
        )

        capped |= (
            {end for _, end, _ in knob}
            if glyphs is not None and j not in crowned
            else set()
        )
        sticks += knob

    # The ball or glyph of each cluster.
    ball = {
        anchor[c]: glyphs[1][c] if glyphs is not None else share[c] * drawn[anchor[c]]
        for c in radius
    }
    for c, a in anchor.items():
        if glyphs is not None:
            _glyph(tree, recipe, rows, c, center[c], frame[c], ball[a])
        elif ball[a] > 0.0:
            _ball(tree, rows, a, ball[a], members[c][0], base.get(c))

    # The sticks. Between glyphs a stick is a rod, in the pale bone shade.
    part = "stick" if glyphs is None else "rod"
    for start, end, owner in sticks:
        balls = [
            ball[a] / (1.0 if glyphs is None else _ROD)
            for a in (start, end)
            if ball.get(a, 0.0) > 0.0
        ]
        side = min([recipe.bones * tree.reference, *balls])
        rows.stick(start, end, side, owner, part=part)
        # The rod that ends a chain beside drums ends round, in a cap no wider than
        # itself.
        if end in capped:
            rows.add(
                "balls", "cap", owner, rows.where[end], (side, side, side), owner=owner
            )


def _ball(
    tree: _Tree, rows: _Rows, anchor: int, radius: float, joint: int, base: int | None
) -> None:
    """Add the ball of a cluster, or the cube of its floating root.

    The ball of `radius` sits at `anchor`, for the cluster of `joint`. With `base`,
    the floating root, a cube rigid in the root body takes its place.
    """
    if base is None:
        rows.add(
            "balls",
            "ball",
            tree.root[joint],
            rows.where[anchor],
            (radius,) * 3,
            owner=joint,
            anchors=(anchor, anchor),
        )
    else:
        side = (1.7 * radius,) * 3
        rows.add(
            "boxes",
            "base",
            base,
            rows.where[anchor],
            side,
            rotation=tree.rotation[base],
            owner=joint,
        )


def _heads(
    tree: _Tree,
    recipe: SkeletonRecipe,
    rows: _Rows,
    clouds: Mapping[int, list[_Cloud]],
    *,
    part: str,
) -> dict[int, _Head]:
    """Add the head of each trunk, a ball of `part` as small as a joint's.

    A head is what `_head` finds: a second frame outside the body.

    Returns:
        The head of each trunk group.
    """
    heads = {}
    for g in tree.glyphs:
        # A trunk: a floating root, or two or more child joints.
        floating = tree.group[g] == 0 and tree.kind[g] == "free"
        if floating or len(tree.children[g]) >= 2:
            head = _head(tree, recipe, g, clouds.get(g, []))
            if head is not None:
                heads[g] = head

    for g, (body, center) in heads.items():
        rows.add("balls", part, body, center, np.full(3, tree.reference), owner=g)
    return heads


def _mirrored(tree: _Tree, joint: int, other: int) -> bool:
    """Return whether the origins of two joints mirror each other.

    They mirror across the root body's x-z plane: left and right, each more than 2 %
    of the robot off it, within 2 % of the robot.
    """
    root = tree.root[joint]
    a, b = (
        (tree.origin[j] - tree.origin[root]) @ tree.rotation[root]
        for j in (joint, other)
    )
    side = 0.02 * tree.scale
    return abs(a[1]) > side and bool(np.linalg.norm(a * [1.0, -1.0, 1.0] - b) < side)


def _knob(
    tree: _Tree, recipe: SkeletonRecipe, rows: _Rows, group: int,
    clouds: Sequence[_Cloud], *, start: int, radius: float, part: str, head: bool,
) -> list[tuple[int, int, int]]:  # fmt: skip
    """Add the stick on to the end of leaf `group`'s body, and its end ball.

    The stick runs from the leaf's ball (anchor `start`, drawn radius `radius`) to
    the end of its body (`_tip`). The stick and the small ball of `part` that ends it
    are rigid in the leaf's frame. Nothing is added when the end is inside the
    leaf's ball.

    The ball's radius is 0.55 of the leaf's ball, or less to stay clear of it, and at
    least 1.25 times the stick's. A `head`'s is a ball of the reference radius in the
    middle of its body. A `part` other than "knob" (the glyphs beside the rods) adds
    no ball but a head: the stick stops a stick's radius short of the end, where
    `_stick_figure` rounds it with a cap.

    Returns:
        The stick as `(start, end anchor, group)` in a list, or an empty list. The
        ball is added, not returned.
    """
    end, centred = _tip(tree, group, clouds)
    # A head sits in the middle of its body.
    if head:
        offsets = _extent(tree, group, clouds) - tree.origin[group]
        points = offsets @ tree.rotation[group]
        end = tree.origin[group] + tree.rotation[group] @ (
            (points.min(axis=0) + points.max(axis=0)) / 2
        )

    toward = end - rows.where[start]
    length = float(np.linalg.norm(toward))
    if length <= radius:
        return []

    # Clear of the leaf's ball: no blob round a short finger.
    clear = min(_TIP[0] * radius, (length - radius) / 2.0)
    ball = (
        tree.reference
        if head
        else max(1.25 * min(recipe.bones * tree.reference, radius), clear)
    )
    # Without a knob or a head, the radius is the cap's.
    ball = (
        ball if head or part == "knob" else min(recipe.bones * tree.reference, radius)
    )

    # A surface end: the ball ends there.
    end = end if centred or head else end - ball * toward / length
    if ball > 0.0 and (head or part == "knob"):  # a knob, wider than its stick
        rows.add("balls", part, group, end, (ball, ball, ball), owner=group)
    return [(start, rows.point(group, end), group)]


def _sticks(
    tree: _Tree, rows: _Rows, heads: Mapping[int, _Head], *,
    members: Mapping[int, list[int]], cluster: Mapping[int, int],
    anchor: Mapping[int, int], bodies: bool,
) -> list[tuple[int, int, int]]:  # fmt: skip
    """Lay out the sticks of the stick figure.

    Each ball hangs from the ball of the nearest drawn group above it. A group with
    two or more balls below it joins them through a hub that is rigid in the group,
    the mean of its child joints. A left and right pair of them hangs from a bar
    whose middle joins the hub, so a quadruped has a spine and two shoulder bars and
    a pelvis a hip bar, not a star of sticks from the hub. A fixed base gets a cube at
    the root body's origin and a stick up to each first ball. A head hangs from its
    group's hub, else from its group's ball. Without `bodies` no group has a hub:
    its balls hang from its own.

    Returns:
        The sticks, each as `(anchor, anchor, joint whose side tints it)`.
    """
    origin = tree.origin

    def above(joint: int) -> int:
        """Return the first joint from `joint` up whose cluster is drawn, or 0.

        A twist that is not drawn is passed: the stick runs through.
        """
        while joint and cluster[joint] not in anchor:
            joint = tree.group[joint]
        return joint

    # The clusters that hang from each drawn group.
    below: dict[int, list[int]] = {}
    for c in anchor:
        parent = above(tree.group[members[c][0]])
        below.setdefault(parent, []).append(c)

    sticks = []
    bases = {}
    hubs = {}
    for group, kids in below.items():
        own = cluster[group] if group else -1
        first = {c: members[c][0] for c in kids if c != own}

        # Below the world: a fixed base's cube, and a stick up to each first ball.
        for c, joint in first.items() if group == 0 else ():
            root = tree.root[joint]
            if root != joint and root not in bases:
                bases[root] = rows.point(root, origin[root])
                side = 1.7 * tree.reference
                rows.add(
                    "boxes",
                    "base",
                    root,
                    origin[root],
                    (side, side, side),
                    rotation=tree.rotation[root],
                    owner=root,
                )

            # Else the first joint moves the root body itself: nothing is below it.
            if root != joint:
                sticks.append((bases[root], anchor[c], joint))

        # Two or more balls below a group hang from its hub, and a mirror pair of
        # them from a bar: hips, shoulders.
        if group and len(first) >= 2 and bodies:
            where = np.mean([origin[joint] for joint in first.values()], axis=0)
            hub = hubs[group] = rows.point(group, where)
            sticks.append((anchor[own], hub, group))

            bars: dict[frozenset[int], int] = {}
            for c, joint in first.items():
                twin = next(
                    (d for d in first if d != c and _mirrored(tree, joint, first[d])),
                    None,
                )
                if twin is None:
                    sticks.append((hub, anchor[c], joint))
                    continue

                pair = frozenset((c, twin))
                if pair not in bars:
                    middle = (rows.where[anchor[c]] + rows.where[anchor[twin]]) / 2
                    bars[pair] = rows.point(group, middle)
                    sticks.append((hub, bars[pair], group))
                sticks.append((bars[pair], anchor[c], joint))
        elif group:
            sticks += [(anchor[own], anchor[c], joint) for c, joint in first.items()]

    # A head hangs from its trunk's hub.
    for group, (body, center) in heads.items():
        start = hubs[group] if group in hubs else anchor[cluster[above(group)]]
        sticks.append((start, rows.point(body, center), group))
    return sticks


# ----------------------------------------------------------- the three unit meshes


def unit_cylinder(sides: int = 48) -> tuple[np.ndarray, np.ndarray]:
    """Build a closed cylinder of radius 1 along z, from -0.5 to 0.5.

    The caps have their own ring of vertices, so the rim stays sharp under smooth
    shading.

    Args:
        sides: Number of vertices around the axis.

    Returns:
        `(vertices, faces)`: (V, 3) vertices and (F, 3) triangles.
    """
    angles = np.linspace(0.0, 2.0 * np.pi, sides, endpoint=False)
    ring = np.stack([np.cos(angles), np.sin(angles)], axis=1)
    low = np.concatenate([ring, np.full((sides, 1), -0.5)], axis=1)
    high = np.concatenate([ring, np.full((sides, 1), 0.5)], axis=1)
    vertices = np.concatenate(
        [low, high, low, high, [[0.0, 0.0, -0.5], [0.0, 0.0, 0.5]]]
    )

    # Two triangles per quad of the side, then a fan around the centre of each cap.
    i = np.arange(sides)
    j = (i + 1) % sides
    faces = np.concatenate(
        [
            np.stack([i, j, sides + j], axis=1),
            np.stack([i, sides + j, sides + i], axis=1),
            np.stack([np.full(sides, 4 * sides), 2 * sides + j, 2 * sides + i], axis=1),
            np.stack(
                [np.full(sides, 4 * sides + 1), 3 * sides + i, 3 * sides + j], axis=1
            ),
        ]
    )
    return vertices.astype(np.float32), faces.astype(np.uint32)


def unit_ball(rings: int = 16, sides: int = 32) -> tuple[np.ndarray, np.ndarray]:
    """Build a sphere of radius 1 as `rings` bands of `sides` quads.

    Args:
        rings: Number of bands from pole to pole.
        sides: Number of quads around each band.

    Returns:
        `(vertices, faces)`: (V, 3) vertices and (F, 3) triangles.
    """
    polar = np.linspace(0.0, np.pi, rings + 1)[1:-1, None]
    turn = np.linspace(0.0, 2.0 * np.pi, sides, endpoint=False)[None, :]
    grid = np.stack(
        [
            np.sin(polar) * np.cos(turn),
            np.sin(polar) * np.sin(turn),
            np.cos(polar) * np.ones_like(turn),
        ],
        axis=-1,
    )
    vertices = np.concatenate(
        [grid.reshape(-1, 3), [[0.0, 0.0, 1.0], [0.0, 0.0, -1.0]]]
    )

    # A fan at each pole, and two triangles per quad between them.
    top = len(vertices) - 2
    bottom = len(vertices) - 1
    i = np.arange(sides)
    j = (i + 1) % sides

    faces = [np.stack([np.full(sides, top), i, j], axis=1)]
    for ring in range(rings - 2):
        a = ring * sides
        b = (ring + 1) * sides
        faces += [
            np.stack([a + i, b + i, b + j], axis=1),
            np.stack([a + i, b + j, a + j], axis=1),
        ]
    last = (rings - 2) * sides
    faces.append(np.stack([np.full(sides, bottom), last + j, last + i], axis=1))
    return vertices.astype(np.float32), np.concatenate(faces).astype(np.uint32)


def unit_box(chamfer: float = 0.12) -> tuple[np.ndarray, np.ndarray]:
    """Build a unit cube with chamfered edges and corners, for flat shading.

    Each corner is inset by `chamfer` along two of its three axes, which gives three
    vertices per corner. Their convex hull has six square faces, twelve edge strips
    and eight corner triangles.

    Args:
        chamfer: The inset of each corner vertex.

    Returns:
        `(vertices, faces)`: (24, 3) vertices and (44, 3) triangles.
    """
    corners = np.array(
        [[x, y, z] for x in (-0.5, 0.5) for y in (-0.5, 0.5) for z in (-0.5, 0.5)]
    )
    # Per vertex, the axis that stays on the cube's face.
    kept = np.eye(3, dtype=bool)[None]
    chamfered = np.where(
        kept, corners[:, None, :], corners[:, None, :] * (1.0 - 2.0 * chamfer)
    )
    vertices = chamfered.reshape(24, 3)

    # One face per outward direction (6 faces, 12 edges, 8 corners): the vertices
    # farthest along it, sorted by angle around it into a fan.
    faces = []
    for normal in np.ndindex(3, 3, 3):
        direction = np.array(normal, dtype=np.float64) - 1.0
        if not direction.any():
            continue
        height = vertices @ direction
        ring = np.flatnonzero(height > height.max() - 1e-9)

        across = np.cross(
            direction, [1.0, 0.0, 0.0] if abs(direction[0]) < 0.5 else [0.0, 1.0, 0.0]
        )
        spread = vertices[ring] - vertices[ring].mean(axis=0)
        angles = np.arctan2(spread @ np.cross(direction, across), spread @ across)
        ring = ring[np.argsort(angles)]
        faces += [(ring[0], ring[k], ring[k + 1]) for k in range(1, len(ring) - 1)]
    return vertices.astype(np.float32), np.array(faces, dtype=np.uint32)
