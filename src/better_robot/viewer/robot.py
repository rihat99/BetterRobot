"""One robot in the viewer, as its meshes or as a skeleton.

`RobotVisual` draws a robot in one of three styles, with a collision overlay and
frames on top.

```python
import better_robot as br
from better_robot.viewer import RobotVisual, Viewer

model = br.load("panda.urdf")
viewer = Viewer()
robot = viewer.add(RobotVisual(model, style="medium"))
robot.update(model.q_neutral)  # a new configuration, or a clip (T, nq) of as many steps
viewer.serve()
```

The visual runs forward kinematics once per `q` it is given. Its parts receive numpy
arrays and never touch the model again. The skeleton's layout is
`src/better_robot/viewer/skeleton.py`.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable, Sequence
from contextlib import nullcontext
from dataclasses import KW_ONLY, dataclass
from numbers import Real
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, cast, final, override

import numpy as np
import torch

from ..collision import RobotSpheres
from ..exceptions import ArgumentError, ModelError, ShapeError
from ..kinematics import forward_kinematics
from ..lie import se3, so3
from ..model.geometry import Box, Cylinder, Geometry, Mesh, Sphere
from ..model.joints import JointFixed
from ._extras import needs_extra
from .layer import Bounds, Layer
from .layers.frames import FramesLayer
from .layers.mesh import MeshSpec, RigidMeshLayer, SpheresLayer
from .layers.skinned import SkinnedMeshLayer
from .sidebar import Sidebar
from .skeleton import (
    MEDIUM,
    MINIMAL,
    Skeleton,
    SkeletonRecipe,
    build_skeleton,
    unit_ball,
    unit_box,
    unit_cylinder,
)
from .theme import LIGHT, RGB, Theme, linear_uint8, unit_numbers

if TYPE_CHECKING:
    from ..model.model import Model


# --------------------------------------------------------------------- the robot visual

Style = Literal["meshes", "minimal", "medium"]

_STYLES = ("meshes", "minimal", "medium")
_SKELETONS = _STYLES[1:]

# Length and thickness of a frame's axes, over the glyph radius of the joint it hangs
# on.
_TRIAD = (2.0, 0.05)

# Over the meshes the triads grow by this factor. A link's mesh reaches about twice
# its joint's medium glyph radius (G1 median 2.1), which hid them. On the skeletons
# they keep their size, one radius out of the drum.
_TRIAD_OVER_MESHES = 1.75

# Directions in which `bounds` keeps a collision mesh's furthest vertex. A box round
# a turned foot stood a Cassie 8 cm off the ground, these vertices within a few
# millimetres of the mesh's lowest point.
_AROUND = unit_ball(8, 16)[0].astype(np.float64)

# The collision glass stands this share of the robot's size off its shapes: clear of
# the meshes.
_GLASS = 0.002


@final
@dataclass(frozen=True)
class Skin:
    """A skinned surface over a model's joints.

    Attributes:
        vertices: (V, 3) surface in the world at `bind`.
        faces: (F, 3) triangles of the surface.
        weights: (V, njoints) skin weights.
        bind: (nq,) configuration of the rest surface, `None` for `q_neutral`.
    """

    vertices: np.ndarray
    faces: np.ndarray
    _: KW_ONLY
    weights: np.ndarray
    bind: np.ndarray | None = None

    @override
    def __repr__(self) -> str:
        return (
            f"Skin(V={len(self.vertices)}, F={len(self.faces)}, "
            f"njoints={self.weights.shape[-1]})"
        )


@final
class _Blocks(Layer):
    """The nodes of one skeleton.

    There is a batched node per unit mesh in use and a line node for limit arcs. With
    `values` (T, njoints), a step also colours the joint glyphs, one write of colours
    to each node that holds one (`_paint`). With `sized`, it instead scales them from
    `low` to `high` times their size, the ends of `growth`, one write of scales
    (`_grown`).
    """

    def __init__(
        self, name: str, skeleton: Skeleton, poses: np.ndarray, hue: RGB,
        theme: Theme, *, opacity: float, values: np.ndarray | None,
        value_range: tuple[float, float], sized: bool, growth: tuple[float, float],
    ) -> None:  # fmt: skip
        super().__init__(name, poses.shape[0])
        self.skeleton, self.poses, self.hue, self.theme = skeleton, poses, hue, theme
        self.values, self.value_range, self.sized = values, value_range, sized
        self.growth = growth
        self._store_opacity(opacity)

        self._nodes: dict[str, Any] = {}
        self._lines: Any = None
        self._step = 0

        # Per node: the colours of its blocks without values, and its glyphs (_shade).
        self._colors: dict[str, np.ndarray] = {}
        self._ends: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}

    @override
    def build(self, scene: Any, root: str) -> None:
        meshes = {
            "cylinders": unit_cylinder(),
            "balls": unit_ball(),
            "boxes": unit_box(),
        }
        colors = self._shade()

        # A batched node per unit mesh in use: viser's take no zero instances.
        for mesh, (world, scale) in self.skeleton.place(self.poses[0]).items():
            if len(world):
                vertices, faces = meshes[mesh]
                node = scene.add_batched_meshes_simple(
                    f"{root}/{mesh}", vertices, faces,
                    batched_wxyzs=world[:, [6, 3, 4, 5]],
                    batched_positions=world[:, :3],
                    batched_scales=scale.astype(np.float32),
                    batched_colors=linear_uint8(colors[mesh]), lod="off",
                    flat_shading=mesh == "boxes", **self._surface(),
                )  # fmt: skip
                self._nodes[mesh] = self._track(node)

        # One line node for the limit arcs.
        if len(self.skeleton.line_body):
            points = self.skeleton.lines(self.poses[0])
            color = linear_uint8(self.theme.shade(self.hue, "face"))
            lines = scene.add_line_segments(
                f"{root}/limits", points, color, thickness=2.5, thickness_units="screen"
            )
            self._lines = self._track(lines)

    @override
    def set_step(self, step: int) -> None:
        self._step = step
        values = None if self.values is None else self.values[step]

        # Place the blocks, and resize the sized glyphs and the sticks that stretch.
        for mesh, (world, scale) in self.skeleton.place(self.poses[step]).items():
            if mesh in self._nodes:
                self._nodes[mesh].batched_positions = world[:, :3]
                self._nodes[mesh].batched_wxyzs = world[:, [6, 3, 4, 5]]
                if self.sized and mesh in self._ends:
                    self._nodes[mesh].batched_scales = self._grown(mesh, scale, values)
                elif (
                    mesh == "cylinders"
                    and (self.skeleton.blocks[mesh].anchors[:, 0] >= 0).any()
                ):
                    self._nodes[mesh].batched_scales = scale.astype(np.float32)

        if self._lines is not None:
            self._lines.points = self.skeleton.lines(self.poses[step])
        if values is not None and not self.sized:
            self._paint(values)

    def _shade(self) -> dict[str, np.ndarray]:
        """Compute the colours of every block in the shades of the hue.

        Also keep, per unit mesh, its glyphs: their rows, the joints each stands for,
        and the colours of the two ends of the theme's ramp in each one's shade. A drum
        face is darker, as the recipe's colour of a glyph is.

        Returns:
            Per unit mesh, the (N, 3) colours of its blocks.
        """
        self._colors, self._ends = self.skeleton.colors(self.hue, self.theme), {}
        ramp = np.array(self.theme.ramp, dtype=np.float32)  # (2, 3)
        dark = np.array(
            [self.theme.shade(end, "face") for end in self.theme.ramp], dtype=np.float32
        )

        for mesh in self._colors:
            rows, joints, faces = self.skeleton.glyphs(mesh)
            if len(rows):
                ends = np.where(faces[:, None, None], dark, ramp)  # (n, 2, 3)
                self._ends[mesh] = (rows, joints, ends)
        return self._colors

    def _paint(self, values: np.ndarray) -> None:
        """Colour each glyph by its joint's value.

        A ball of the minimal skeleton takes the value of the largest magnitude among
        its joints. A glyph without a value (NaN) keeps its colour.

        Args:
            values: (njoints,) value of each joint at the step.
        """
        for mesh, (rows, _, ends) in self._ends.items():
            share, valued = self._shares(mesh, values)
            colors = self._colors[mesh].copy()
            colors[rows[valued]] = ends[valued, 0] + share[valued] * (
                ends[valued, 1] - ends[valued, 0]
            )
            self._nodes[mesh].batched_colors = linear_uint8(colors)

    def _grown(
        self, mesh: str, scale: np.ndarray, values: np.ndarray | None
    ) -> np.ndarray:
        """Return the (N, 3) scales of the blocks of `mesh` at a step.

        Each glyph goes from `low` times its size at the low end of the value range to
        `high` times it at the high end (`growth`), by the value `_paint` would colour
        it by.
        """
        nblocks = len(self.skeleton.blocks[mesh])
        grown = np.array(np.broadcast_to(scale, (nblocks, 3)), dtype=np.float32)
        if values is not None:
            rows = self._ends[mesh][0]
            share, valued = self._shares(mesh, values)
            low, high = self.growth
            grown[rows[valued]] *= low + (high - low) * share[valued]
        return grown

    def _shares(self, mesh: str, values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return where the value of each glyph of `mesh` lies in the value range.

        Returns:
            (n, 1) place of each glyph's value in the value range, in [0, 1], and (n,)
            whether the glyph has a value.
        """
        low, high = self.value_range
        rows, joints, _ = self._ends[mesh]

        # Each glyph takes the value of the largest magnitude among its joints.
        picked = np.where(joints, values, np.nan)  # (n, njoints)
        glyphs = np.arange(len(rows))
        magnitudes = np.nan_to_num(np.abs(picked), nan=-1.0)
        picked = picked[glyphs, magnitudes.argmax(axis=1)]

        share = np.clip((picked - low) / (high - low), 0.0, 1.0)
        return share[:, None], ~np.isnan(picked)

    @override
    def set_opacity(self, opacity: float) -> None:
        # The limit arcs are lines: they stay as they are.
        self._fade(opacity, list(self._nodes.values()))

    def recolor(self, hue: RGB, theme: Theme) -> None:
        """Draw the blocks in `theme`'s shades of `hue`.

        The glyphs with values take colours of the theme's ramp.
        """
        self.hue, self.theme = hue, theme
        colors = self._shade()
        for mesh, node in self._nodes.items():
            node.batched_colors = linear_uint8(colors[mesh])
        if self._lines is not None:
            self._lines.colors = linear_uint8(theme.shade(hue, "face"))
        if self.values is not None and not self.sized:
            self._paint(self.values[self._step])


@final
class RobotVisual(Layer):
    """A robot `model` at the configurations `q`, shown in one of three styles.

    "meshes" draws the visual shapes of `geometry` or the `skin`. Mesh files are found
    under `root`, the description file or its folder, and under each folder above it.
    "minimal" and "medium" draw the skeleton of the recipes `minimal` and `medium`.
    `style=None` is "meshes" when there is something to show as meshes, else "medium".

    `collision` overlays the `spheres`, or without them the collision shapes of
    `geometry`, as a pale glass shell over any style. `frames` draws a triad per moving
    joint (`True`) or per frame given, by id or name. A triad is sized by its joint's
    glyph, and larger over the meshes, which would hide it.

    Every part is built the first time it is shown, not while the robot is hidden.
    `set_style`, `set_collision` and `set_frames` switch them while the viewer runs.
    The sidebar gets the same three controls, shared by every robot in the viewer. A
    switch from code moves the control and leaves the other robots as they are. A
    robot added later keeps its own state and moves the controls to it (`style`,
    `collision` and `frames` read it).

    Args:
        q: (nq,) configuration or (T, nq) clip. `None` is `model.q_neutral`.
        name: The layer's name, by default the model's name.
        hue: The robot's colour. `None` takes the first of the theme's hues that no
            other robot of the viewer is drawn in (`hue`).
        opacity: In (0, 1], draws every style see-through, a ghost of the robot beside
            or over another (`set_opacity` changes it). Below 1 it casts and catches
            no shadow, a mesh file with its own colours or texture keeps them at that
            opacity, and the overlay and the triads keep their own look.
        joint_values: (T, njoints) or (njoints,) values that colour the joint glyphs
            of the skeleton styles at each step through the theme's `ramp` over
            `value_range`, such as a joint's load (`set_joint_values`). With
            `values_as="size"` they size the glyphs instead.

    Raises:
        ShapeError: A `hue` that is not three numbers, a `q` that is not (nq,) or
            (T, nq), or `joint_values` that `set_joint_values` refuses.
        ArgumentError: A `hue` outside [0, 1], a `style` the robot cannot show, or a
            `joint_values`, `collision` or `frames` that its setter refuses.
        UnknownNameError: A name in `frames` that the model lacks.
    """

    def __init__(
        self,
        model: Model,
        q: torch.Tensor | np.ndarray | None = None,
        *,
        name: str | None = None,
        geometry: Geometry | None = None,
        root: str | Path | None = None,
        spheres: RobotSpheres | None = None,
        skin: Skin | None = None,
        style: Style | None = None,
        minimal: SkeletonRecipe = MINIMAL,
        medium: SkeletonRecipe = MEDIUM,
        hue: RGB | None = None,
        opacity: float = 1.0,
        joint_values: torch.Tensor | np.ndarray | None = None,
        value_range: tuple[float, float] = (0.0, 1.0),
        values_as: Literal["color", "size"] = "color",
        collision: bool = False,
        frames: bool | Sequence[int | str] = False,
        tags: Sequence[str] = (),
    ) -> None:
        if hue is not None and np.shape(hue) != (3,):
            raise ShapeError(f"hue must be an RGB triple, got {hue!r}")
        if hue is not None and not unit_numbers(hue):
            raise ArgumentError(f"hue must be three numbers in [0, 1], got {hue!r}")

        self.model, self.geometry, self.spheres, self.skin = (
            model,
            geometry,
            spheres,
            skin,
        )
        self.q, self._poses = self._solve(q)
        super().__init__(name or model.name, self._poses.shape[0], tags=tags)
        self._store_opacity(opacity)

        self._root_folder = None if root is None else Path(root)
        self._recipes = {"minimal": minimal, "medium": medium}
        self._skeletons: dict[str, Skeleton] = {}

        # What bounds needs that no step changes, made the first time it is asked.
        self._fit: _Fit | None = None

        # The trimesh of each mesh file by its uri, read once: a theme or style switch
        # reuses it.
        self._meshes: dict[str, Any] = {}

        # The styles: "meshes" needs a geometry with visual shapes or a skin.
        visual = geometry is not None and any(
            not attached.collision for attached in geometry.shapes
        )
        self.styles: tuple[Style, ...] = (
            _STYLES if visual or skin is not None else _SKELETONS
        )

        self.style: Style = style or ("meshes" if "meshes" in self.styles else "medium")
        if self.style not in self.styles:
            raise ArgumentError(
                f"style must be one of {list(self.styles)} for robot {self.name!r}, "
                f"got {self.style!r}; 'meshes' needs a geometry with visual shapes or "
                "a skin"
            )

        self._has_collision = spheres is not None or (
            geometry is not None
            and any(attached.collision for attached in geometry.shapes)
        )
        self._collision = False

        # The triads shown now (every moving joint, or frame ids), and the last set
        # shown, which the frames part draws once built.
        self._frames: bool | tuple[int, ...] = False
        self._triads: bool | tuple[int, ...] = False

        self._hue, self._index = hue, None
        self._theme: Theme = LIGHT  # until the viewer applies its own
        self._scene: Any = None
        self._path = ""
        self._step = 0

        # Per part, its frame node and its layers.
        self._parts: dict[str, tuple[Any, list[Layer]]] = {}

        self.joint_values: np.ndarray | None = None
        self.value_range = (0.0, 1.0)
        self.values_as: Literal["color", "size"] = "color"
        self.set_joint_values(
            joint_values, value_range=value_range, values_as=values_as
        )
        self.set_collision(collision)
        self.set_frames(frames)

    # ------------------------------------------------------------- the configurations

    def _solve(
        self, q: torch.Tensor | np.ndarray | None
    ) -> tuple[torch.Tensor, np.ndarray]:
        """Run one forward-kinematics pass over `q`.

        Returns:
            `q` as a (T, nq) detached copy, and the (T, njoints, 7) joint poses as a
            float32 numpy array.

        Raises:
            ShapeError: A `q` that is not (nq,) or (T, nq).
        """
        model = self.model
        q = (
            model.q_neutral
            if q is None
            else torch.as_tensor(
                q, dtype=model.q_neutral.dtype, device=model.q_neutral.device
            )
        )
        if q.ndim not in (1, 2) or q.shape[-1] != model.nq:
            raise ShapeError(
                f"q must be (nq,) or (T, nq) with nq = {model.nq}, got {tuple(q.shape)}"
            )

        # A copy: neither the caller's tensor nor its graph.
        q = (q[None] if q.ndim == 1 else q).detach().clone()
        with torch.no_grad():
            poses = forward_kinematics(model, q).joint_poses
        return q, np.ascontiguousarray(poses.cpu().numpy(), dtype=np.float32)

    def update(self, q: torch.Tensor | np.ndarray) -> None:
        """Show the configurations `q`.

        One forward-kinematics pass runs, then the shown parts are redrawn. A clip of
        another length is a new visual (`Viewer.replace`).

        Args:
            q: (T, nq) clip with the T the visual was made with, or (nq,) for every
                step.

        Raises:
            ShapeError: A `q` of another shape, or a clip of another length.
        """
        # One configuration for every step, as joint_values (njoints,) is.
        every = np.ndim(q) == 1
        q, poses = self._solve(q)
        if every:
            q = q.expand(self.nsteps, -1).clone()
        elif poses.shape[0] != self.nsteps:
            raise ShapeError(
                f"q must be (nq,) for every step or keep the {self.nsteps} steps of "
                f"robot {self.name!r}, got {poses.shape[0]}"
            )

        with self._lock():
            self.q = q
            self._poses[...] = poses  # the parts read this array
            for part in ("collision", "frames"):
                if part in self._parts:
                    self._derive(part, self._parts[part][1][0])
            if self.viewer is not None:
                self.redraw()
            elif self._scene is not None:
                self.set_step(self._step)

    def set_joint_values(
        self,
        values: torch.Tensor | np.ndarray | None,
        *,
        value_range: tuple[float, float] | None = None,
        values_as: Literal["color", "size"] | None = None,
    ) -> None:
        """Colour the joint glyphs of the skeleton styles by a value per joint.

        There is one value per model joint and step, such as each joint's load
        `|tau| / effort limit`. The joints run in model order with joint 0, the
        universe, as `Skin` weights do. `value_range` maps a value onto the theme's
        `ramp`, from its first colour at `low` to its second at `high`, and clamped
        beyond.

        A drum takes the colour and its faces a darker shade of it. A ball of the
        minimal stick figure takes the value of the largest magnitude among the joints
        it stands for. A NaN value, the universe, a free base and the joints without a
        glyph keep the robot's colours. The "meshes" style draws no joint, so it shows
        no value. A step costs one more write, of the colours, to each skeleton node
        that holds a glyph.

        (T, njoints) float32 values are kept without a copy (`joint_values`): an edit
        in place and `redraw()` show it. (njoints,) values hold for every step of any
        clip, kept as a read-only (T, njoints) view of them.

        `values_as="size"` shows the values as the glyphs' size instead, in the robot's
        colours. A glyph goes from the first factor of the recipe's `growth` times its
        size at `low` to the second at `high` (1 and 2 by default). A step then costs
        one write of scales to each node that holds a glyph.

        Args:
            values: (T, njoints) values, T the visual's, or (njoints,) values for every
                step. `None` takes the values away.
            value_range: (low, high) that maps onto the ramp. `None` keeps the range
                in use.
            values_as: "color" shows the values as colours, "size" as sizes. `None`
                keeps the way in use.

        Raises:
            ShapeError: Values of another shape, or a `value_range` that is not a
                pair.
            ArgumentError: A `values_as` other than these, values that are not numbers
                (strings), or a `value_range` that is not two finite numbers, low below
                high.
        """
        if value_range is not None:
            if np.shape(value_range) != (2,):
                raise ShapeError(
                    f"value_range must be two numbers (low, high), got {value_range!r}"
                )

            # Real numbers only: float() would read a string.
            low, high = value_range
            real = isinstance(low, Real) and isinstance(high, Real)
            if not (real and np.isfinite(low) and np.isfinite(high) and low < high):
                raise ArgumentError(
                    "value_range must be two finite numbers, low below high, "
                    f"got {value_range!r}"
                )
            value_range = (float(low), float(high))

        if values is not None:
            values = np.asarray(
                values.detach().cpu() if isinstance(values, torch.Tensor) else values
            )
            # Numbers only: numpy would read "0.5" as a number.
            if values.dtype.kind not in "biuf":
                raise ArgumentError(
                    f"joint_values must be numbers, got {values.dtype} values"
                )

            # One row for every step is a read-only view, not T copies.
            values = values.astype(np.float32, copy=False)
            row = values.shape == (self.model.njoints,)
            values = (
                np.broadcast_to(values, (self.nsteps, values.shape[0]))
                if row
                else np.ascontiguousarray(values)
            )

            if values.shape != (self.nsteps, self.model.njoints):
                raise ShapeError(
                    f"joint_values must be (njoints,) = ({self.model.njoints},) "
                    "for every step or (T, njoints) = "
                    f"({self.nsteps}, {self.model.njoints}) for robot {self.name!r}, "
                    "one value per model joint (the universe included) and step, "
                    f"got {values.shape}"
                )

        with self._lock():
            if values_as is not None:
                self._show_values_as(values_as)
            self.joint_values = values
            self.value_range = self.value_range if value_range is None else value_range

            # Hand the values to the built skeleton styles, then redraw the step.
            for part in _SKELETONS:
                if part in self._parts:
                    blocks = self._blocks(part)
                    blocks.values, blocks.value_range = values, self.value_range
                    if values is None:
                        blocks.recolor(self.hue, self._theme)

            if self.viewer is not None:
                self.redraw()
            elif self._scene is not None:
                self.set_step(self._step)

    def _show_values_as(self, values_as: Literal["color", "size"]) -> None:
        """Show the joint values as `values_as`.

        A change drops the skeleton styles, which are built again when shown.
        """
        if values_as not in ("color", "size"):
            raise ArgumentError(
                f"values_as must be 'color' or 'size', got {values_as!r}"
            )
        if values_as != self.values_as:
            self.values_as = values_as
            for part in _SKELETONS:
                self._drop(part)
            self._apply()

    def _lock(self) -> Any:
        return self.viewer.lock if self.viewer is not None else nullcontext()

    # ---------------------------------------------------------------------- the parts

    def _shown(self) -> tuple[str, ...]:
        return (
            self.style,
            *(("collision",) if self._collision else ()),
            *(("frames",) if self._frames else ()),
        )

    def _blocks(self, part: str) -> _Blocks:
        """Return the layer of the built skeleton style `part`."""
        return cast("_Blocks", self._parts[part][1][0])

    def _skeleton(self, part: str) -> Skeleton:
        if part not in self._skeletons:
            self._skeletons[part] = build_skeleton(
                self.model,
                self._recipes[part],
                spheres=self.spheres,
                geometry=self.geometry,
                mesh_vertices=self._vertices,
            )
        return self._skeletons[part]

    def _vertices(self, body: int, mesh: Mesh) -> np.ndarray | None:
        """Read the (V, 3) vertices of the mesh file of `mesh`, before its scale.

        `mesh` is a collision mesh on `body`, and a skeleton sizes the body by them. A
        file that `_mesh` cannot read gives `None` and a warning, and the skeleton sizes
        the body without it. A skeleton does not need the file, while the collision
        overlay, which draws it, raises.
        """
        try:
            return np.asarray(self._mesh(body, mesh).vertices)
        except ModelError as error:
            # Python's default filter shows it once, however many skeletons and steps
            # read the file.
            warnings.warn(
                f"{error}; the skeleton sizes body {body} without it, from its other "
                "shapes, spheres or inertia",
                stacklevel=2,
            )
            return None

    def _mesh(self, body: int, mesh: Mesh) -> Any:
        """Return the `trimesh.Trimesh` of the mesh file of `mesh` on `body`.

        The mesh is before its scale, and read once per visual.

        Raises:
            ModelError: The file is not found, does not load or has no faces. The
                message names the body and the file.
        """
        if mesh.uri not in self._meshes:
            self._meshes[mesh.uri] = _read_mesh(body, mesh.uri, self._root_folder)
        return self._meshes[mesh.uri]

    @property
    def hue(self) -> RGB:
        """The colour the robot is drawn in.

        It is the `hue` the robot was given, else its theme's hue for it: the first one
        no other robot of its viewer is drawn in when it was added.
        """
        return self._hue if self._hue is not None else self._theme.hue(self._index or 0)

    def _make(self, part: str) -> list[Layer]:
        """Make the layers of `part`, not yet built."""
        if part in _SKELETONS:
            return [
                _Blocks(
                    part, self._skeleton(part), self._poses, self.hue, self._theme,
                    opacity=self.opacity, values=self.joint_values,
                    value_range=self.value_range, sized=self.values_as == "size",
                    growth=self._recipes[part].growth,
                )
            ]  # fmt: skip

        if part == "meshes" and self.skin is not None:
            bind = self._solve(self.skin.bind)[1][0]
            return [
                SkinnedMeshLayer(
                    part, self.skin.vertices, faces=self.skin.faces,
                    weights=self.skin.weights, bind_poses=bind,
                    bone_poses=self._poses,
                    color=self._theme.shade(self.hue, "body"), opacity=self.opacity,
                )
            ]  # fmt: skip

        # A triad reaches one glyph radius out of its joint's drum: a finger's is a
        # finger's size.
        if part == "frames":
            joints = self._triad_joints()
            poses = np.zeros((self.nsteps, len(joints), 7), np.float32)
            scales = self._skeleton("medium").radii[joints] * (
                _TRIAD_OVER_MESHES if self.style == "meshes" else 1.0
            )
            layer = FramesLayer(
                part, poses, axes_length=_TRIAD[0], axes_radius=_TRIAD[1], scales=scales
            )
            return [self._derive(part, layer)]

        if part == "collision" and self.spheres is not None:
            radii = self.spheres.radii.detach().cpu().numpy()
            centers = np.zeros((self.nsteps, len(radii), 3), np.float32)
            theme = self._theme
            layer = SpheresLayer(
                part,
                centers,
                radii=radii,
                colors=theme.collision,
                opacity=theme.collision_opacity,
            )
            return [self._derive(part, layer)]

        # The shapes of the geometry: the visual ones, or the collision ones.
        shapes = self.geometry.shapes if self.geometry is not None else ()
        collision = part == "collision"
        color = (
            self._theme.collision if collision else self._theme.shade(self.hue, "body")
        )

        # viser has no depth offset. Glass on a surface it shares with the meshes (the
        # same file, or a hull that meets it) would show stripes of each in turn, so it
        # stands a little off along its normals.
        margin = _GLASS * self._skeleton("medium").scale if collision else 0.0

        specs = [
            _shape_spec(
                attached.body,
                attached.shape,
                self._mesh,
                color,
                own_colors=not collision,
                margin=margin,
            )
            for attached in shapes
            if attached.collision == collision
        ]

        opacity = self._theme.collision_opacity if collision else self.opacity
        return [RigidMeshLayer(part, specs, body_poses=self._poses, opacity=opacity)]

    def _triad_joints(self) -> list[int]:
        """Return the joint each triad of the frames part hangs on.

        These are every moving joint, or each frame's parent joint.
        """
        if self._triads is True:
            return self._moving()
        return [self.model.frame_parent_joint_ids[f] for f in self._triads or ()]

    def _moving(self) -> list[int]:
        return [
            j
            for j in range(1, self.model.njoints)
            if not isinstance(self.model.joints[j], JointFixed)
        ]

    def _derive(self, part: str, layer: Any) -> Any:
        """Fill the `frames` or sphere `collision` layer from the joint poses."""
        model, poses = self.model, torch.from_numpy(self._poses)

        if part == "frames":
            # The set the node was built for, also while it is hidden.
            if self._triads is True:
                layer.poses[...] = self._poses[:, self._moving()]
            else:
                ids = list(self._triads or ())
                parents = self._triad_joints()
                world = se3.compose(
                    poses[:, parents], model.frame_placements[ids].to(poses)
                )
                layer.poses[...] = world.numpy()
        elif self.spheres is not None:
            layer.centers[...] = _centers(model, self.spheres, poses)

        return layer

    def _drop(self, part: str) -> None:
        """Remove the nodes of `part`, built again the next time it is shown."""
        if part in self._parts:
            frame, layers = self._parts.pop(part)
            for layer in layers:
                layer.dispose()
            frame.remove()

    def _apply(self) -> None:
        """Build, show and hide the parts as they are switched.

        A part shown for the first time is built. The parts' frames are shown and
        hidden, and a part that turns visible gets the step. A hidden robot builds
        nothing: a part switched on while it is hidden is built when it is shown.
        """
        if self._scene is None:
            return

        with self._lock():
            # Build the shown parts that have no nodes yet.
            for part in self._shown() if self._visible else ():
                if part not in self._parts:
                    frame = self._scene.add_frame(
                        f"{self._path}/{part}", show_axes=False
                    )
                    layers = self._make(part)
                    for layer in layers:
                        layer.build(self._scene, f"{self._path}/{part}")
                    self._parts[part] = (frame, layers)
                    frame.visible = False  # so that the loop below pushes its step

            # Show and hide the frames. A part that turns visible gets the step first.
            for part, (frame, layers) in self._parts.items():
                show = self._visible and part in self._shown()
                if show and not frame.visible:
                    for layer in layers:
                        layer.set_step(self._step)
                if frame.visible != show:
                    frame.visible = show

    def set_style(self, style: Style) -> None:
        """Show the robot as `style`.

        The first use of a style builds its nodes, later ones only show them.

        Args:
            style: "meshes", "minimal" or "medium", one of `styles`.

        Raises:
            ArgumentError: A style the robot cannot show.
        """
        if style not in self.styles:
            raise ArgumentError(
                f"style must be one of {list(self.styles)} for robot {self.name!r}, "
                f"got {style!r}"
            )

        # The triads over the meshes are larger: another size is another node.
        with self._lock():
            if (style == "meshes") != (self.style == "meshes"):
                self._drop("frames")
            self.style = style
            self._apply()
        self._show("Style", style)

    # The switch is the main operand, so it is positional.
    def set_collision(self, visible: bool) -> None:  # noqa: FBT001
        """Show or hide the collision overlay.

        The overlay is the spheres, or the collision shapes of the geometry.

        Raises:
            ArgumentError: A `visible` that is not a bool, or `True` for a robot with
                no spheres and no collision shapes.
        """
        if not isinstance(visible, bool):
            raise ArgumentError(f"collision must be True or False, got {visible!r}")
        if visible and not self._has_collision:
            raise ArgumentError(
                f"robot {self.name!r} has no spheres and no collision shapes to overlay"
            )
        self._collision = visible
        self._apply()
        self._show("Collision", visible)

    # The switch is the main operand, so it is positional.
    def set_frames(self, frames: bool | Sequence[int | str]) -> None:  # noqa: FBT001
        """Draw a triad per moving joint, per frame given, or none.

        Args:
            frames: `True` for every moving joint, a sequence of frame ids or names,
                or `False` for none.

        Raises:
            ArgumentError: A string for `frames`, or a frame id out of range.
            UnknownNameError: A frame name the model lacks (from `Model.frame_id`).
        """
        # A string is a sequence of one-letter names.
        if isinstance(frames, str):
            raise ArgumentError(
                "frames must be True, False or a sequence of frame ids or names, "
                f"got {frames!r}"
            )
        chosen = (
            frames
            if isinstance(frames, bool)
            else tuple(self.model.frame_id(frame) for frame in frames)
        )

        # The playback thread must not push a step to the node being dropped. Another
        # set of frames is another node.
        with self._lock():
            if chosen and chosen != self._triads:
                self._drop("frames")
                self._triads = chosen
            self._frames = chosen
            self._apply()
        self._show("Frames", bool(chosen))

    @property
    def collision(self) -> bool:
        """Whether the collision overlay is shown; `set_collision` switches it."""
        return self._collision

    @property
    def frames(self) -> bool | tuple[int, ...]:
        """The triads shown.

        `False`, `True` for every moving joint, or the frame ids. `set_frames` sets
        them.
        """
        return self._frames

    @override
    def set_opacity(self, opacity: float) -> None:
        """Draw every style at `opacity` in (0, 1], where 1 is opaque.

        The change is live and holds in the styles built later. The collision overlay
        and the triads keep their own look.
        """
        with self._lock():
            self._store_opacity(opacity)
            for part, (_, layers) in self._parts.items():
                for layer in layers if part in _STYLES else ():
                    layer.set_opacity(opacity)

    def _show(self, label: str, value: Any) -> None:
        """Move the shared control of the Robot section to what code set.

        Every robot shares the control, and no robot's callback runs.
        """
        if self.viewer is not None:
            self.viewer.sidebar.set_value("Robot", label, value=value)

    # --------------------------------------------------------------- the Layer contract

    @override
    def build(self, scene: Any, root: str) -> None:
        self._scene, self._path, self._parts = scene, root, {}
        self._apply()

    @override
    def set_step(self, step: int) -> None:
        self._step = step
        for part in self._shown():
            for layer in self._parts[part][1] if part in self._parts else ():
                layer.set_step(step)

    @override
    def build_gui(self, sidebar: Sidebar) -> None:
        # The dropdown is shared: another robot may have a style this one lacks.
        def style(value: str) -> None:
            if value in self.styles:
                self.set_style(value)  # type: ignore[arg-type]

        # A robot that joins controls another robot made keeps its own state and moves
        # them to it, as code does.
        sidebar.dropdown(
            "Robot", "Style", options=self.styles, value=self.style, on_change=style
        )
        sidebar.set_value("Robot", "Style", value=self.style)

        if self._has_collision:
            sidebar.checkbox(
                "Robot",
                "Collision",
                value=self._collision,
                on_change=self.set_collision,
            )
            sidebar.set_value("Robot", "Collision", value=self._collision)

        sidebar.checkbox(
            "Robot",
            "Frames",
            value=bool(self._frames),
            on_change=lambda on: self.set_frames(on and (self._triads or True)),
        )
        sidebar.set_value("Robot", "Frames", value=bool(self._frames))

    @override
    def apply_theme(self, theme: Theme) -> None:
        # Take the first hue no other robot has: a robot that replaces one takes its
        # hue back.
        if self._index is None:
            others = self.viewer.layers if self.viewer is not None else ()
            taken = {
                layer.hue
                for layer in others
                if isinstance(layer, RobotVisual) and layer is not self
            }
            free = [k for k in range(len(theme.hues)) if theme.hue(k) not in taken]
            self._index = free[0] if free else len(taken)

        # Keep the old theme's mesh and overlay colours for the check below, then take
        # the new theme. The skeletons recolour in place.
        body = self._theme.shade(self.hue, "body")
        overlay = (self._theme.collision, self._theme.collision_opacity)
        self._theme = theme
        for part in _SKELETONS:
            if part in self._parts:
                self._blocks(part).recolor(self.hue, theme)

        # The meshes and the overlay take their colours when they are built, so a
        # part whose colours changed is dropped and built again.
        stale = {
            "meshes": body != theme.shade(self.hue, "body"),
            "collision": overlay != (theme.collision, theme.collision_opacity),
        }
        for part, old in stale.items():
            if old:
                self._drop(part)
        self._apply()

    @override
    def bounds(self, step: int) -> Bounds | None:
        """Return the robot's extent at a step in any style, as boxes.

        There is a box per joint (a point), per collision sphere and per collision
        shape that is not a mesh (each exact), and per extreme vertex of a collision
        mesh (a point, `_AROUND`). There is one per block of the medium skeleton on a
        rigid body without one of those, and one per bone of the `skin` that carries
        vertices (`SkinnedMeshLayer.bounds`: no vertex is skinned). A sole or a foot
        with such a shape gives the lowest point to stand a robot on.

        Returns:
            (N, 3) low corners and (N, 3) high corners of the boxes.
        """
        model, poses = self.model, torch.from_numpy(self._poses[step])
        fit = self._fit = self._fit or self._fitted()

        # Every joint but the universe, unless it is all there is.
        joints = self._poses[step, min(1, model.njoints - 1) :, :3]
        lows, highs = [joints], [joints]

        # Each collision sphere, exact.
        if self.spheres is not None:
            centers = _centers(model, self.spheres, poses)
            lows.append(centers - fit.radii)
            highs.append(centers + fit.radii)

        # The shapes that are not meshes, each box exact: the half extents along the
        # shape's own axes, a round side's half length along its z and its radius
        # across it, and the radius of a ball swept round it.
        if fit.bodies:
            world = se3.compose(
                poses[fit.bodies], fit.placements.to(poses.dtype)
            ).numpy()
            axes = _axes(world)
            axis = axes[:, 2]  # each shape's own z
            sizes = fit.sizes.astype(world.dtype)

            reach = np.einsum("nk,nkc->nc", sizes[:, :3], axes) + sizes[:, 3:4] * axis
            reach += (
                sizes[:, 4:5] * np.sqrt(np.clip(1.0 - axis**2, 0.0, None))
                + sizes[:, 5:]
            )
            lows.append(world[:, :3] - reach)
            highs.append(world[:, :3] + reach)

        # The extreme vertices of the collision meshes, each a point.
        if len(fit.points):
            points = se3.act(
                poses[fit.point_bodies], fit.points.to(poses.dtype)
            ).numpy()
            lows.append(points)
            highs.append(points)

        # The blocks of the medium skeleton on the bodies nothing above covers, each
        # as its world box.
        for mesh, (world, scale) in fit.skeleton.place(self._poses[step]).items():
            keep = fit.keep[mesh]
            half = (scale * _HALF_EXTENT[mesh])[keep]
            reach = np.einsum("nk,nkc->nc", half, _axes(world[keep]))
            lows.append(world[keep, :3] - reach)
            highs.append(world[keep, :3] + reach)

        # A skin's layer always has its boxes per bone.
        if fit.skin is not None:
            low, high = cast("Bounds", fit.skin.bounds(step))
            lows.append(low)
            highs.append(high)
        return np.concatenate(lows), np.concatenate(highs)

    def _fitted(self) -> _Fit:
        """Collect what `bounds` reads that no step changes.

        These are the sphere radii, the shapes that are not meshes, the extreme
        vertices of the meshes, which blocks of the medium skeleton sit on a body that
        neither covers, and the skin's boxes per bone.
        """
        model = self.model

        # The joint each body is welded to.
        anchor = list(range(model.njoints))
        for j in range(1, model.njoints):
            anchor[j] = (
                anchor[model.parent_joint_ids[j]]
                if isinstance(model.joints[j], JointFixed)
                else j
            )

        # The spheres, and the bodies they cover.
        covered, radii = set(), np.zeros((0, 1))
        if self.spheres is not None:
            radii = self.spheres.radii.detach().cpu().numpy()[:, None]
            covered |= {
                anchor[model.frame_parent_joint_ids[f]]
                for f in self.spheres.frame_ids.tolist()
            }

        # The collision shapes.
        shapes = (
            [shape for shape in self.geometry.shapes if shape.collision]
            if self.geometry is not None
            else []
        )

        # A mesh's vertices that reach furthest along _AROUND, in its body's frame. A
        # file that does not read gives none: it warned.
        points, point_bodies = [], []
        for body, mesh in ((attached.body, attached.shape) for attached in shapes):
            if (
                isinstance(mesh, Mesh)
                and (found := self._vertices(body, mesh)) is not None
            ):
                found = found * mesh.scale
                furthest = np.unique((found @ _AROUND.T).argmax(axis=0))
                found = torch.from_numpy(found[furthest])
                placement = torch.tensor(mesh.placement, dtype=found.dtype)
                points.append(se3.act(placement, found))
                point_bodies += [body] * len(found)

        # The shapes that are not meshes, and the bodies they and the points cover.
        shapes = [
            attached for attached in shapes if not isinstance(attached.shape, Mesh)
        ]
        shape_bodies = {anchor[attached.body] for attached in shapes}
        covered |= shape_bodies | {anchor[body] for body in point_bodies}
        skeleton = self._skeleton("medium")

        # The skin's layer, never built: its boxes per bone follow the joint poses that
        # update writes.
        skin = None
        if self.skin is not None:
            skin = SkinnedMeshLayer(
                "skin", self.skin.vertices, faces=self.skin.faces,
                weights=self.skin.weights,
                bind_poses=self._solve(self.skin.bind)[1][0], bone_poses=self._poses,
            )  # fmt: skip

        return _Fit(
            radii=radii,
            bodies=[attached.body for attached in shapes],
            placements=torch.tensor(
                [attached.shape.placement for attached in shapes], dtype=torch.float64
            ),
            sizes=np.array(
                [_sizes(attached.shape) for attached in shapes], dtype=np.float64
            ).reshape(-1, 6),
            points=(
                torch.cat(points) if points else torch.zeros(0, 3, dtype=torch.float64)
            ),
            point_bodies=point_bodies,
            skeleton=skeleton,
            keep={
                mesh: np.array(
                    [anchor[body] not in covered for body in blocks.body], dtype=bool
                )
                for mesh, blocks in skeleton.blocks.items()
            },
            skin=skin,
        )

    # The switch is the main operand, so it is positional.
    @override
    def set_visible(self, visible: bool) -> None:  # noqa: FBT001
        """Show or hide the robot.

        Shown, it is caught up to its viewer's step, as `Viewer.set_visible` does.
        """
        super().set_visible(visible)
        self._apply()
        if visible:
            self.redraw()

    @override
    def dispose(self) -> None:
        for part in list(self._parts):
            self._drop(part)
        self._scene = None
        super().dispose()


# --------------------------------------------------------------------------- mesh files


def load_meshes(
    geometry: Geometry, *, root: str | Path | None = None, collision: bool = False
) -> list[MeshSpec]:
    """Load the display or collision shapes of `geometry` as arrays.

    This is for code that needs a robot's surface without a viewer. Mesh files are
    found as `RobotVisual(root=)` finds them, under `root` and each folder above it.
    Primitives are tessellated. `RigidMeshLayer(name, specs, body_poses=)` draws the
    result.

    Args:
        geometry: The shapes to load.
        root: The description file or its folder, `None` for the working directory.
        collision: `True` loads the collision shapes instead of the display shapes.

    Returns:
        One `MeshSpec` per shape, in description order. Each spec holds `vertices`
        (V, 3) (float32, scaled) in the shape's own frame, `faces` (F, 3), the `body`
        (a joint id: the body hangs on that joint's frame) and `origin`, the shape's
        (7,) placement in that frame. So `se3.act(origin, vertices)` gives the
        vertices in the body's frame.

    Raises:
        ModelError: A file that is not found, does not load or has no faces. The
            message names the body and the file.
        ArgumentError: A `geometry` that is not a `Geometry`, or a `collision` that
            is not a bool.
    """
    if not isinstance(geometry, Geometry):
        raise ArgumentError(
            "load_meshes takes a Geometry (io.load_geometry), "
            f"got {type(geometry).__name__}"
        )
    if not isinstance(collision, bool):
        raise ArgumentError(f"collision must be True or False, got {collision!r}")

    # Each file is read once, however many shapes name it.
    folder = None if root is None else Path(root)
    read: dict[str, Any] = {}

    def load(body: int, mesh: Mesh) -> Any:
        if mesh.uri not in read:
            read[mesh.uri] = _read_mesh(body, mesh.uri, folder)
        return read[mesh.uri]

    return [
        _shape_spec(
            attached.body, attached.shape, load, MeshSpec.color, own_colors=True
        )
        for attached in geometry.shapes
        if attached.collision == collision
    ]


def _read_mesh(body: int, uri: str, root: Path | None) -> Any:
    """Read the `trimesh.Trimesh` of the mesh file `uri` on `body`.

    The mesh is before its scale. `_mesh_file` finds the file.

    Raises:
        ModelError: The file is not found, does not load or has no faces. The message
            names the body and the file.
    """
    with needs_extra("meshes"):
        import trimesh  # noqa: PLC0415 - optional dependency, imported at the boundary

    path = _mesh_file(body, uri, root)
    try:
        loaded = trimesh.load(path, force="mesh")
    # trimesh raises many loader-specific errors.
    except Exception as exc:  # noqa: BLE001
        raise ModelError(f"body {body}: mesh {uri!r} does not load: {exc}") from exc
    if not isinstance(loaded, trimesh.Trimesh) or loaded.faces.shape[0] == 0:
        raise ModelError(f"body {body}: mesh {uri!r} has no faces")
    return loaded


def _mesh_file(body: int, uri: str, root: Path | None) -> Path:
    """Find the file a mesh `uri` names.

    An absolute path is taken as written. Otherwise the file is under `root` (a
    description file or its folder) or a folder above it.
    `package://<package>/<path>` is tried with and without its package folder.

    Raises:
        ModelError: No such file under `root` or a folder above it.
    """
    path = Path(uri.removeprefix("package://"))
    if path.is_absolute():
        return path

    # The path as written, and without its package folder.
    relative = [
        path,
        *(
            [Path(*path.parts[1:])]
            if uri.startswith("package://") and len(path.parts) > 1
            else []
        ),
    ]

    # Search the start folder and each folder above it.
    start = (
        Path.cwd()
        if root is None
        else (root if root.is_dir() else root.parent).resolve()
    )
    folders = [start, *start.parents]
    for folder in folders:
        for candidate in relative:
            if (folder / candidate).is_file():
                return folder / candidate

    raise ModelError(
        f"body {body}: mesh {uri!r} is not a file under {start} or a folder above "
        "it; pass root=, the description file"
    )


def _centers(model: Model, spheres: RobotSpheres, poses: torch.Tensor) -> np.ndarray:
    """Place the centres of `spheres` in the world at the joint poses.

    Args:
        poses: (..., njoints, 7) joint poses.

    Returns:
        (..., S, 3) world centres.
    """
    ids = spheres.frame_ids.tolist()
    parents = [model.frame_parent_joint_ids[f] for f in ids]
    frames = se3.compose(poses[..., parents, :], model.frame_placements[ids].to(poses))
    centers = se3.act(frames, spheres.offsets.to(poses))
    return centers.numpy()


def _axes(world: np.ndarray) -> np.ndarray:
    """Return the absolute world components of each pose's axes.

    Args:
        world: (N, 7) poses.

    Returns:
        (N, 3, 3) axes: row k holds the absolute world components of axis k.
    """
    rotations = torch.from_numpy(world[:, None, 3:])
    eye = torch.from_numpy(np.eye(3, dtype=world.dtype))
    axes = so3.act(rotations, eye).numpy()
    return np.abs(axes)


# Per unit mesh, its half extent along x, y and z over its scale, read off the mesh.
_HALF_EXTENT = {
    mesh: np.abs(unit()[0]).max(axis=0)
    for mesh, unit in (
        ("cylinders", unit_cylinder),
        ("balls", unit_ball),
        ("boxes", unit_box),
    )
}


@final
@dataclass(frozen=True)
class _Fit:
    """What `RobotVisual.bounds` reads that no step changes.

    Attributes:
        radii: (S, 1) radius of each collision sphere.
        bodies: The body of each collision shape that is not a mesh.
        placements: (P, 7) placement of each such shape on its body.
        sizes: (P, 6) what each such shape's world box needs (`_sizes`).
        points: (K, 3) extreme vertices of the collision meshes, each in its body's
            frame.
        point_bodies: The body of each extreme vertex, K entries.
        skeleton: The medium skeleton.
        keep: Per unit mesh, an (N,) mask of the blocks on a body that no sphere or
            shape covers.
        skin: The skin's layer, never built, for its boxes per bone.
    """

    radii: np.ndarray
    bodies: list[int]
    placements: torch.Tensor
    sizes: np.ndarray
    points: torch.Tensor
    point_bodies: list[int]
    skeleton: Skeleton
    keep: dict[str, np.ndarray]
    skin: SkinnedMeshLayer | None


def _sizes(shape: Any) -> list[float]:
    """Return what the world box of a primitive needs.

    These are its half extents (3), the half length and radius of a round side along
    its z, and the radius of a ball swept round it.
    """
    if isinstance(shape, Box):
        return [*(np.asarray(shape.size, dtype=np.float64) / 2.0), 0.0, 0.0, 0.0]
    if isinstance(shape, Sphere):
        return [0.0, 0.0, 0.0, 0.0, 0.0, shape.radius]
    if isinstance(shape, Cylinder):
        return [0.0, 0.0, 0.0, shape.length / 2.0, shape.radius, 0.0]

    # A capsule: a ball swept along a segment.
    return [0.0, 0.0, 0.0, shape.length / 2.0, 0.0, shape.radius]


def _shape_spec(
    body: int,
    shape: Any,
    load: Callable[[int, Mesh], Any],
    color: RGB,
    *,
    own_colors: bool,
    margin: float = 0.0,
) -> MeshSpec:
    """Make a `MeshSpec` of one shape.

    A mesh file's trimesh comes from `load` (`RobotVisual._mesh`), and trimesh
    tessellates a primitive. Each vertex moves `margin` metres out along its normal.
    """
    with needs_extra("meshes"):
        import trimesh  # noqa: PLC0415 - optional dependency, imported at the boundary
        from trimesh.visual.material import empty_material  # noqa: PLC0415

    source = None
    if isinstance(shape, Mesh):
        # A copy: the loaded one stays unscaled for the next shape that names its file.
        mesh = load(body, shape).copy()
        mesh.apply_scale(shape.scale)

        # A texture or more than one vertex or face colour: the mesh keeps its own
        # look, but not trimesh's grey stand-in for a missing material file (black).
        visual = mesh.visual
        kind = None if visual is None else visual.kind
        textured = kind == "texture" and hash(visual.material) != hash(empty_material())
        colors = (
            visual.vertex_colors
            if kind == "vertex"
            else visual.face_colors
            if kind == "face"
            else None
        )
        varied = textured or (
            colors is not None and len(np.unique(np.asarray(colors), axis=0)) > 1
        )
        source = mesh if own_colors and varied else None
    elif isinstance(shape, Box):
        mesh = trimesh.creation.box(extents=shape.size)
    elif isinstance(shape, Cylinder):
        mesh = trimesh.creation.cylinder(radius=shape.radius, height=shape.length)
    elif isinstance(shape, Sphere):
        mesh = trimesh.creation.icosphere(subdivisions=2, radius=shape.radius)
    else:
        mesh = trimesh.creation.capsule(radius=shape.radius, height=shape.length)

    own = shape.color[:3] if own_colors and shape.color is not None else color
    vertices = mesh.vertices + margin * mesh.vertex_normals if margin else mesh.vertices
    return MeshSpec(
        np.asarray(vertices, dtype=np.float32),
        np.asarray(mesh.faces, dtype=np.uint32), body=body,
        origin=np.asarray(shape.placement, dtype=np.float32), color=own,
        trimesh=source,
    )  # fmt: skip
