"""The `Layer` base class: one visual fed by preloaded (T, ...) arrays.

A layer is drawn under one scene node.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from numbers import Real
from typing import Any, TYPE_CHECKING, override

import numpy as np
import torch

from ..exceptions import ArgumentError, ShapeError
from ..lie import so3

if TYPE_CHECKING:
    from .sidebar import Sidebar
    from .theme import Theme
    from .viewer import Viewer

Bounds = tuple[np.ndarray, np.ndarray]


def as_frames(
    array: np.ndarray | object,
    event_ndim: int,
    *,
    name: str = "array",
    width: int | None = None,
) -> np.ndarray:
    """Promote an array to (T, ...) float32.

    A static array, with no leading time axis, becomes T = 1. A C-contiguous float32
    array comes back without a copy (a view, for static input), so a layer shares the
    caller's memory. Any other input is converted once.

    Args:
        array: (T, ...) array, or one step of it.
        event_ndim: Number of trailing axes of one step, such as 2 for (J, 3) joints.
        name: Name of the argument, for the error message.
        width: Size of the last axis, when given.

    Returns:
        (T, ...) C-contiguous float32 array.

    Raises:
        ShapeError: A wrong shape, naming the argument `name`.
    """
    out = np.asarray(array, dtype=np.float32)
    if out.ndim == event_ndim:
        out = out[None]

    if out.ndim != event_ndim + 1 or (width is not None and out.shape[-1] != width):
        last = "" if width is None else f" with a last axis of {width}"
        raise ShapeError(
            f"{name} must have {event_ndim} or {event_ndim + 1} axes{last}, "
            f"got shape {out.shape}"
        )
    return np.ascontiguousarray(out)


def as_tags(tags: str | Sequence[str]) -> tuple[str, ...]:
    """Return `tags` as a tuple of names, where a string is one tag."""
    return (tags,) if isinstance(tags, str) else tuple(tags)


def box(points: np.ndarray) -> Bounds | None:
    """Return the world box of points, or None when there is no point.

    Args:
        points: (..., 3) points.

    Returns:
        `(lo, hi)`, each (3,), or None.
    """
    flat = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    if not len(flat):
        return None
    return flat.min(axis=0), flat.max(axis=0)


def from_z(direction: np.ndarray) -> np.ndarray:
    """Return the shortest-arc rotations that take +z onto each direction.

    A zero direction gives the identity, and one opposite +z a half turn about x. The
    rotations come from `so3.exp`.

    Args:
        direction: (..., 3) directions.

    Returns:
        (..., 4) `xyzw` rotations.
    """
    # Unit directions. A zero direction becomes +z, which gives the identity.
    unit = torch.from_numpy(np.asarray(direction, dtype=np.float64))
    norm = torch.linalg.norm(unit, dim=-1, keepdim=True)
    unit = torch.where(
        norm > 1e-12, unit / norm.clamp_min(1e-12), unit.new_tensor([0.0, 0.0, 1.0])
    )

    # The axis z x unit has the sine of the angle as length. A direction along +z or
    # -z turns about x.
    turn = torch.stack(
        [-unit[..., 1], unit[..., 0], torch.zeros_like(unit[..., 0])], dim=-1
    )
    sine = torch.linalg.norm(turn, dim=-1, keepdim=True)
    axis = torch.where(
        sine > 1e-9, turn / sine.clamp_min(1e-9), unit.new_tensor([1.0, 0.0, 0.0])
    )
    return so3.exp(axis * torch.atan2(sine, unit[..., 2:])).numpy()


def as_triangles(faces: np.ndarray, *, vertices: int) -> np.ndarray:
    """Return faces as contiguous uint32 indices into the vertices.

    Args:
        faces: (F, 3) vertex indices of triangles.
        vertices: Number of vertices.

    Returns:
        (F, 3) contiguous uint32 indices.

    Raises:
        ShapeError: Faces of another shape.
        ArgumentError: An index outside [0, vertices), which the browser would draw
            from garbage.
    """
    index = np.asarray(faces)
    if index.ndim != 2 or index.shape[1] != 3:
        raise ShapeError(
            f"faces must be (F, 3) vertex indices of triangles, got {index.shape}"
        )

    if index.size and (np.min(index) < 0 or np.max(index) >= vertices):
        raise ArgumentError(
            f"faces must index the {vertices} vertices, from 0 to {vertices - 1}; "
            f"got {np.min(index)} to {np.max(index)}"
        )
    return np.ascontiguousarray(index, dtype=np.uint32)


class Layer(ABC):
    """Base class for everything the viewer draws.

    A layer owns its preloaded arrays and the viser handles it creates in `build`. The
    viewer calls `set_step(k)` to write slice `k` into those handles. A static layer has
    `nsteps == 1` and is pushed once.

    The arrays are the layer's float32 (T, ...) attributes (`PointsLayer.points`,
    `FramesLayer.poses`, ...), `SpheresLayer.radii` and `FramesLayer.scales`, read at
    each push. Edit one in place and call `redraw` (or `Viewer.show()`) to update the
    scene. A skin's rest arrays and a chart's `series` are sent once, at `build`. An
    input that already is a C-contiguous float32 array is that attribute, with no copy,
    which keeps a big cloud single. Any other input (a strided view too) is converted
    once, so edit the attribute.

    Handles registered with `_track` get the default `set_visible` and `dispose`.
    `visible` and `set_visible` are the one way to read and switch a layer, and an
    override of `set_visible` or `dispose` calls the base method.

    `tags` name the groups the layer belongs to (default: its name). The first is its
    scene parent `/<tag>/<name>`, and `Viewer.remove`, `set_visible` and `set_pose`
    address every layer of a tag. Subclasses implement `build` and `set_step`.
    `build_gui`, `apply_theme`, `bounds` and, for a layer that draws surfaces,
    `set_opacity` are optional. `scene` is viser's `SceneApi` or the stand-in of
    `testing.FakeServer`, typed `Any` because only `viewer.py` imports viser.

    Attributes:
        valid: (nsteps,) or (nsteps, N) bool per-sample validity, set by
            `Viewer.add(valid=...)`. The (nsteps,) form hides the whole layer on
            invalid samples, and the (nsteps, N) form hides single elements. None
            means always shown.
        viewer: The viewer the layer is in, set by `Viewer.add` and cleared by
            `Viewer.remove`. `redraw` goes through it.
        opacity: Opacity in (0, 1] (1 is opaque) of the surfaces a mesh layer draws.
            `set_opacity` changes it.
    """

    valid: np.ndarray | None = None
    viewer: Viewer | None = None
    # Set by a layer that hides single elements, and read through `elements`.
    _elements: int | None = None
    opacity: float = 1.0

    def __init__(
        self, name: str, nsteps: int = 1, *, tags: str | Sequence[str] = ()
    ) -> None:
        if nsteps < 1:
            raise ArgumentError(
                f"layer {name!r}: nsteps must be at least 1, got {nsteps}"
            )
        self.name = name
        self.nsteps = nsteps
        self.tags = as_tags(tags) or (name,)
        self._handles: list[Any] = []
        self._visible = True

    @override
    def __repr__(self) -> str:
        return (
            f"{type(self).__name__}({self.name!r}, nsteps={self.nsteps}, "
            f"visible={self.visible})"
        )

    @property
    def visible(self) -> bool:
        """Whether the layer is switched on.

        `Viewer.set_visible` switches it and catches it up to the current step.
        """
        return self._visible

    @property
    def elements(self) -> int | None:
        """Number N of the elements that a (nsteps, N) `valid` hides one by one.

        It is None when the layer draws no such elements.
        """
        return self._elements

    @abstractmethod
    def build(self, scene: Any, root: str) -> None:
        """Create the scene nodes under `root`.

        Args:
            scene: viser's `SceneApi`, or the stand-in of `testing.FakeServer`.
            root: A viser scene path, such as `/panda/robot`.
        """

    @abstractmethod
    def set_step(self, step: int) -> None:
        """Write step `step` into the existing handles.

        Args:
            step: Sample index, already clamped to `nsteps - 1`.
        """

    def build_gui(self, sidebar: Sidebar) -> None:
        """Add the layer's controls to the viewer's `Sidebar`.

        The default adds none. Controls are shared by `(section, label)`: two layers
        asking for the same one drive it together, and a control goes when the last
        layer that asked for it is removed.
        """

    def apply_theme(self, theme: Theme) -> None:
        """Adopt the viewer's `Theme`.

        The viewer calls it before `build` and again on `Viewer.set_theme`. The default
        does nothing.
        """

    def bounds(self, step: int) -> Bounds | None:
        """Return the box of what the layer draws at `step`, for `Viewer.aim`.

        The box is in the frame of the layer's first tag, which is the world unless
        `Viewer.set_pose` placed the tag. A layer of thin, spread-out parts may return
        one box per part: `aim` frames the corners of every box, and one box round a
        robot is twice what the robot covers on screen. None (the default) keeps the
        layer out of the framing, as for the ground grid. The automatic aim of
        `Viewer.add` reads a sample again only after `redraw`, `Viewer.show()` or
        `Viewer.set_visible`, the pushes that follow an edit of the arrays.

        Args:
            step: Sample index.

        Returns:
            `(lo, hi)`, each (3,) for one box or (N, 3) for one box per part, or None.
        """
        return None

    def redraw(self) -> None:
        """Push the layer's current step to the scene again, after an array edit.

        This is a live update. It does nothing before the layer is added to a viewer.
        While hidden it pushes nothing, but the automatic aim reads its boxes again.
        """
        if self.viewer is not None:
            self.viewer.redraw(self)

    # The switch is the main operand, so it stays positional.
    def set_visible(self, visible: bool) -> None:  # noqa: FBT001
        """Show or hide every tracked handle."""
        self._visible = visible
        for handle in self._handles:
            handle.visible = visible

    def set_opacity(self, opacity: float) -> None:
        """Draw the layer's surfaces at `opacity`, live and after a rebuild.

        The mesh layers implement it. A layer without surfaces (points, frames, lines,
        the grid, a panel) raises.

        Args:
            opacity: Opacity in (0, 1], where 1 is opaque.

        Raises:
            ArgumentError: A layer without surfaces.
        """
        raise ArgumentError(
            f"{type(self).__name__} {self.name!r} draws no surface to fade; "
            "set_opacity is for meshes"
        )

    def dispose(self) -> None:
        """Remove every tracked handle from the scene, the last tracked first.

        A child node goes before its parent, which would take it along, and viser warns
        of a node removed twice.
        """
        for handle in reversed(self._handles):
            handle.remove()
        self._handles.clear()

    def _track(self, handle: Any) -> Any:
        self._handles.append(handle)
        return handle

    def _store_opacity(self, opacity: float) -> None:
        """Keep `opacity` once it is in (0, 1].

        This is the one check of the constructors and `set_opacity`.

        Raises:
            ArgumentError: An opacity that is not a real number in (0, 1].
        """
        # A string is no number, though float() reads one.
        if not isinstance(opacity, Real) or not 0.0 < opacity <= 1.0:
            raise ArgumentError(f"opacity must be in (0, 1], got {opacity!r}")
        self.opacity = float(opacity)

    def _surface(self) -> dict[str, Any]:
        """Return the settings a mesh node is drawn with at the layer's `opacity`.

        They are viser's `opacity`, and no shadow cast or caught by a see-through
        surface. The shadow map ignores opacity: a glass at 0.2 would throw a solid
        shadow and wear the shadows of what it holds.
        """
        solid = self.opacity >= 1.0
        return {
            "opacity": None if solid else self.opacity,
            "cast_shadow": solid,
            "receive_shadow": solid,
        }

    def _fade(self, opacity: float, surfaces: list[Any] | None = None) -> None:
        """Set the opacity of a mesh layer, as its `set_opacity` does.

        It keeps `opacity` and writes `_surface` to `surfaces`, or to every tracked
        handle when `surfaces` is None.
        """
        self._store_opacity(opacity)
        for handle in self._handles if surfaces is None else surfaces:
            for key, value in self._surface().items():
                setattr(handle, key, value)
