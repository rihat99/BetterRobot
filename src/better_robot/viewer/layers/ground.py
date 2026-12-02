"""The `GroundLayer`: a static reference grid."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, TYPE_CHECKING, final, override

import numpy as np

from ...exceptions import ArgumentError
from ..layer import Layer, from_z
from ..theme import LIGHT, RGB, rgb_ints

if TYPE_CHECKING:
    from ..theme import Theme

# The grid without edges fades out over this distance from the camera, in metres, at
# this strength.
_FADE_DISTANCE, _FADE_STRENGTH = 15.0, 1.5


@final
class GroundLayer(Layer):
    """Grid in a plane, with `cell_size` cells and a line every `section_size`.

    The grid sits at `height` along the plane's normal. Shadows fall on it at the
    theme's `shadow` opacity. The three colours default to the theme's `grid` (the fill
    to its cell colour) and follow `Viewer.set_theme`.

    Args:
        name: Name of the layer.
        size: None (the default) draws a grid without edges that fades out with the
            distance from the camera. A number draws a square `size` metres wide.
        height: Offset of the grid along the plane's normal.
        cell_size: Size of a cell.
        section_size: Distance between two section lines.
        plane: "xy", "xz" or "yz". None (the default) follows the viewer's theme,
            also through `Viewer.set_theme`: "xy" for a z-up theme, "xz" for y-up,
            "yz" for x-up. Pass it explicitly to override, or when the layer is
            rendered without a `Viewer`.
        origin: (3,) point the grid is centred on before `height` moves it along the
            normal.
        normal: (3,) normal of the plane the grid tilts to (a fitted floor),
            replacing `plane`.
        fill: Opacity of a solid `fill_color` plane under the lines. 0 (the default)
            draws lines only.
        cell_color: Colour of the cell lines.
        section_color: Colour of the section lines.
        fill_color: Colour of the fill.

    Raises:
        ArgumentError: Another `plane`, or a zero `normal`.
    """

    def __init__(
        self,
        name: str = "ground",
        *,
        size: float | None = None,
        height: float = 0.0,
        cell_size: float = 0.25,
        section_size: float = 1.0,
        plane: str | None = None,
        origin: Sequence[float] | None = None,
        normal: Sequence[float] | None = None,
        fill: float = 0.0,
        cell_color: RGB | None = None,
        section_color: RGB | None = None,
        fill_color: RGB | None = None,
    ) -> None:
        super().__init__(name, 1)
        if plane not in (None, "xy", "xz", "yz"):
            raise ArgumentError(
                "plane must be 'xy', 'xz', 'yz' or None (follow the theme's up axis), "
                f"got {plane!r}"
            )
        if (
            normal is not None
            and not np.linalg.norm(np.asarray(normal, dtype=np.float64).reshape(3))
            > 0.0
        ):
            raise ArgumentError(f"normal must be a non-zero 3-vector, got {normal!r}")

        self.size = size
        self.height = height
        self.cell_size = cell_size
        self.section_size = section_size
        self.plane = plane
        self.origin = origin
        self.normal = normal
        self.fill = fill
        self.cell_color = cell_color
        self.section_color = section_color
        self.fill_color = fill_color

        self._colors = (
            cell_color or LIGHT.grid[0],
            section_color or LIGHT.grid[1],
            fill_color or LIGHT.grid[0],
        )
        self._shadow = LIGHT.shadow
        # The plane square to the theme's up axis, which `plane=None` draws in.
        self._up_plane = "xy"
        self._grid: Any = None
        # (scene, root) of the last build, to rebuild in another plane.
        self._built: tuple[Any, str] | None = None

    @override
    def apply_theme(self, theme: Theme) -> None:
        up_plane = {"z": "xy", "y": "xz", "x": "yz"}[theme.up[-1]]
        moved = (
            self.plane is None and self.normal is None and up_plane != self._up_plane
        )
        self._up_plane = up_plane

        self._colors = (
            self.cell_color or theme.grid[0],
            self.section_color or theme.grid[1],
            self.fill_color or theme.grid[0],
        )
        self._shadow = theme.shadow

        # viser sets a grid's plane when it makes it, so a new plane takes a new grid.
        if self._built is not None and moved:
            self.dispose()
            self.build(*self._built)
            if not self.visible:
                Layer.set_visible(self, False)
        elif self._grid is not None:
            self._grid.cell_color = rgb_ints(self._colors[0])
            self._grid.section_color = rgb_ints(self._colors[1])
            self._grid.plane_color = rgb_ints(self._colors[2])
            self._grid.shadow_opacity = theme.shadow

    @override
    def build(self, scene: Any, root: str) -> None:
        self._built = (scene, root)
        if self.normal is None:
            plane = self.plane or self._up_plane
            normals = {
                "xy": (0.0, 0.0, 1.0),
                "xz": (0.0, 1.0, 0.0),
                "yz": (1.0, 0.0, 0.0),
            }
            axis = np.array(normals[plane])
            wxyz = np.array([1.0, 0.0, 0.0, 0.0])
        else:
            # The grid's own normal is +z. The shortest turn of +z onto `normal`, in
            # viser's scalar-first order, tilts it.
            plane = "xy"
            axis = np.asarray(self.normal, dtype=np.float64).reshape(3)
            axis = axis / np.linalg.norm(axis)
            wxyz = from_z(axis)[[3, 0, 1, 2]]

        origin = (
            np.zeros(3)
            if self.origin is None
            else np.asarray(self.origin, dtype=np.float64).reshape(3)
        )

        self._grid = self._track(
            scene.add_grid(
                f"{root}/grid",
                # viser scales the plane of a grid without edges by
                # `1 + fade_distance`: it needs a real size too.
                width=self.size or _FADE_DISTANCE,
                height=self.size or _FADE_DISTANCE,
                infinite_grid=self.size is None,
                fade_distance=_FADE_DISTANCE,
                fade_strength=_FADE_STRENGTH,
                shadow_opacity=self._shadow,
                plane=plane,
                cell_size=self.cell_size,
                section_size=self.section_size,
                cell_color=rgb_ints(self._colors[0]),
                section_color=rgb_ints(self._colors[1]),
                plane_color=rgb_ints(self._colors[2]),
                plane_opacity=self.fill,
                wxyz=tuple(float(c) for c in wxyz),
                position=tuple(float(c) for c in origin + self.height * axis),
            )
        )

    @override
    def set_step(self, step: int) -> None:
        pass
