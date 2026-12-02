"""The `LinesLayer`: line segments, static or per step.

Examples are trajectories, skeleton wires and a frustum's edges.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, final, override

import numpy as np

from ...exceptions import ShapeError
from ..layer import Bounds, Layer, as_frames, box
from ..theme import LIGHT, RGB, Theme, linear_uint8, step_colors


@final
class LinesLayer(Layer):
    """Line segments drawn `width` pixels wide.

    Args:
        name: Name of the layer.
        points: (T, N, 2, 3) segments as (start, end), or static (N, 2, 3).
        colors: One RGB, (N, 3) one per segment, or (T, N, 3) per step. None draws
            them in the theme's `text` colour, dark on the light theme and light on
            the dark one.
        width: Line width in pixels.
        tags: The groups the layer belongs to, by default its name.

    Raises:
        ShapeError: Points or colours of another shape.
    """

    def __init__(
        self,
        name: str,
        points: np.ndarray,
        *,
        colors: np.ndarray | RGB | None = None,
        width: float = 2.0,
        tags: str | Sequence[str] = (),
    ) -> None:
        self.points = as_frames(points, 3, name="points")
        if self.points.shape[2:] != (2, 3):
            raise ShapeError(
                "points must be (N, 2, 3) or (T, N, 2, 3) segments, "
                f"got {self.points.shape}"
            )

        super().__init__(name, self.points.shape[0], tags=tags)
        n_segments = self.points.shape[1]

        # uint8 (N, 3) or (T, N, 3) colours. None follows the theme.
        self._colors = (
            None
            if colors is None
            else step_colors(colors, self.points.shape[:2], convert=linear_uint8)
        )
        self.width = width
        # The theme's text colour, set by `apply_theme`.
        self._ink = linear_uint8(LIGHT.text, (n_segments,))
        self._lines: Any = None

    @override
    def apply_theme(self, theme: Theme) -> None:
        self._ink = linear_uint8(theme.text, (self.points.shape[1],))
        if self._colors is None and self._lines is not None:
            self._lines.colors = self._segment_colors(0)

    @override
    def build(self, scene: Any, root: str) -> None:
        self._lines = self._track(
            scene.add_line_segments(
                f"{root}/lines",
                self.points[0],
                self._segment_colors(0),
                thickness=self.width,
                thickness_units="screen",
            )
        )

    @override
    def bounds(self, step: int) -> Bounds | None:
        return box(self.points[step])

    @override
    def set_step(self, step: int) -> None:
        self._lines.points = self.points[step]
        if self._colors is not None and self._colors.ndim == 3:
            self._lines.colors = self._segment_colors(step)

    def _segment_colors(self, step: int) -> np.ndarray:
        """Return the colours of both ends of each segment at `step`.

        Returns:
            (N, 2, 3) uint8 colours, as viser takes them.
        """
        colors = (
            self._ink
            if self._colors is None
            else self._colors
            if self._colors.ndim == 2
            else self._colors[step]
        )
        return np.repeat(colors[:, None], 2, axis=1)
