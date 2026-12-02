"""The `PointsLayer`: a point cloud, static or per step, fixed or ragged."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, final, override

import numpy as np

from ...exceptions import ShapeError
from ..layer import Bounds, Layer, as_frames, box
from ..theme import RGB, rgb_uint8, step_colors


@final
class PointsLayer(Layer):
    """A point cloud with one RGB, (N, 3) or (T, N, 3) colours.

    A list of (N_t, 3) arrays, one per step, is a cloud whose size changes (ragged),
    with one RGB or a list of (N_t, 3) colours. It is padded to the largest step with
    copies of the step's first point, which draw nothing new, and a step without points
    hides the cloud.

    Args:
        name: Name of the layer.
        points: (T, N, 3) points, static (N, 3), or a list of (N_t, 3) arrays.
        colors: One RGB, (N, 3) or (T, N, 3) colours, or a list of (N_t, 3) colours
            for a ragged cloud.
        point_size: Size of a point, as viser takes it.
        point_shape: viser's shape of a point, such as "circle".

    Attributes:
        counts: (T,) number of points of each step of a ragged cloud, or None for an
            array.

    Raises:
        ShapeError: Points or colours of another shape.
    """

    def __init__(
        self,
        name: str,
        points: np.ndarray | Sequence[np.ndarray],
        *,
        colors: np.ndarray | RGB | Sequence[np.ndarray] = (0.25, 0.25, 0.25),
        point_size: float = 0.01,
        point_shape: str = "circle",
    ) -> None:
        self.counts: np.ndarray | None = None
        if isinstance(points, (list, tuple)) and all(
            np.ndim(step) == 2 for step in points
        ):
            points, colors, self.counts = _pad(points, colors)

        self.points = as_frames(points, 2, name="points", width=3)
        super().__init__(name, self.points.shape[0])
        self._colors = step_colors(colors, self.points.shape[:2], convert=rgb_uint8)
        self.point_size = point_size
        self.point_shape = point_shape
        self._cloud: Any = None

    @override
    def build(self, scene: Any, root: str) -> None:
        colors = self._colors if self._colors.ndim == 2 else self._colors[0]

        self._cloud = self._track(
            scene.add_point_cloud(
                f"{root}/points",
                self.points[0],
                colors=colors,
                point_size=self.point_size,
                point_shape=self.point_shape,
                precision="float32",
            )
        )

    @override
    def bounds(self, step: int) -> Bounds | None:
        return box(
            self.points[step]
            if self.counts is None
            else self.points[step, : self.counts[step]]
        )

    def set_point_size(self, point_size: float) -> None:
        """Draw the points at `point_size`, live and after a rebuild."""
        self.point_size = point_size
        if self._cloud is not None:
            self._cloud.point_size = point_size

    @override
    def set_step(self, step: int) -> None:
        self._cloud.points = self.points[step]
        if self._colors.ndim == 3:
            self._cloud.colors = self._colors[step]
        if self.counts is not None:
            self._cloud.visible = self.visible and bool(self.counts[step] > 0)


def _pad(
    steps: Sequence[np.ndarray], colors: np.ndarray | RGB | Sequence[np.ndarray]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pad a ragged cloud to the largest N, repeating each step's first point.

    Args:
        steps: (N_t, 3) points of each step.
        colors: One RGB, or (N_t, 3) colours of each step.

    Returns:
        `(points, colors, counts)`: (T, N, 3) points, the colours as one RGB or
        (T, N, 3), and the (T,) count of points of each step.

    Raises:
        ShapeError: Ragged colours that do not match the points.
    """
    counts = np.array([len(step) for step in steps])

    ragged = (
        [np.asarray(c) for c in colors]
        if isinstance(colors, (list, tuple)) and np.ndim(colors[0]) == 2
        else None
    )
    if ragged is not None and [len(step) for step in ragged] != [
        len(step) for step in steps
    ]:
        raise ShapeError(
            "ragged colors must hold one (N_t, 3) array per step, "
            "as many rows as that step's points"
        )

    # (T, N): the row of the step that each padded point copies.
    largest = int(counts.max(initial=0))
    columns = np.arange(max(1, largest))
    rows = np.where(columns < counts[:, None], columns, 0)

    def padded(arrays: Sequence[np.ndarray]) -> np.ndarray:
        out = np.zeros((len(arrays), len(columns), 3), dtype=np.float32)
        for step, array in enumerate(arrays):
            if len(array):
                # Kept as one statement, so a step's float32 copy is freed once
                # written.
                out[step] = np.asarray(array, dtype=np.float32).reshape(-1, 3)[
                    rows[step]
                ]
        return out

    return (
        padded(steps),
        padded(ragged) if ragged is not None else np.asarray(colors, np.float32),
        counts,
    )
