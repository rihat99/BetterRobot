"""The `ArrowsLayer`: forces, contacts or axes as viser's solid arrows."""

from __future__ import annotations

from typing import Any, final, override

import numpy as np

from ...exceptions import ShapeError
from ..layer import Bounds, Layer, as_frames, box
from ..theme import RGB, linear_uint8, step_colors


@final
class ArrowsLayer(Layer):
    """Arrows from origins along scaled vectors, drawn by viser's `add_arrows`.

    An arrow is a cylinder shaft of `shaft_radius` and a cone head of `head_radius` and
    `head_length`, in metres and the same for every arrow. An arrow shorter than
    `head_length` is all head. An arrow is drawn only when its scaled length exceeds
    `min_length` and a (T, N) `valid` of `Viewer.add` keeps it. The others are left out
    of the step, so use zero vectors for inactive contacts. `vectors` keeps the arrays
    as given, and `scale` is applied at each push.

    Args:
        name: Name of the layer.
        origins: (T, N, 3) tails of the arrows, or static (N, 3).
        vectors: (T, N, 3) arrows before `scale`, or static (N, 3).
        scale: Factor that `vectors` is drawn at.
        colors: One RGB, (N, 3), or (T, N, 3) per step.
        shaft_radius: Radius of the shaft, in metres.
        head_radius: Radius of the head, in metres.
        head_length: Length of the head, in metres.
        min_length: Scaled length an arrow must exceed to be drawn.

    Raises:
        ShapeError: Origins, vectors or colours of another shape, or origins and
            vectors of different shapes.
    """

    def __init__(
        self,
        name: str,
        origins: np.ndarray,
        *,
        vectors: np.ndarray,
        scale: float = 1.0,
        colors: np.ndarray | RGB = (0.90, 0.25, 0.20),
        shaft_radius: float = 0.006,
        head_radius: float = 0.016,
        head_length: float = 0.04,
        min_length: float = 1e-6,
    ) -> None:
        self.origins = as_frames(origins, 2, name="origins", width=3)
        self.vectors = as_frames(vectors, 2, name="vectors", width=3)
        self.scale = float(scale)
        if self.origins.shape != self.vectors.shape:
            raise ShapeError(
                "origins and vectors must have the same shape, "
                f"got {self.origins.shape} and {self.vectors.shape}"
            )

        super().__init__(name, self.origins.shape[0])
        self.shaft_radius, self.head_radius, self.head_length = (
            shaft_radius,
            head_radius,
            head_length,
        )
        self.min_length = min_length
        self._elements = self.origins.shape[1]
        self._colors = step_colors(colors, self.origins.shape[:2], convert=linear_uint8)
        self._arrows: Any = None

    @override
    def build(self, scene: Any, root: str) -> None:
        points, colors = self._shown(0)

        self._arrows = self._track(
            scene.add_arrows(
                f"{root}/arrows",
                points,
                colors,
                shaft_radius=self.shaft_radius,
                head_radius=self.head_radius,
                head_length=self.head_length,
            )
        )

    @override
    def set_step(self, step: int) -> None:
        # The count of arrows shown changes from step to step, so the colours go with
        # the points.
        self._arrows.points, self._arrows.colors = self._shown(step)

    @override
    def bounds(self, step: int) -> Bounds | None:
        origins = self.origins[step]
        tips = self.origins[step] + self.vectors[step] * np.float32(self.scale)
        if self.valid is not None and self.valid.ndim == 2:
            origins, tips = origins[self.valid[step]], tips[self.valid[step]]
        return box(np.concatenate([origins, tips]))

    def _shown(self, step: int) -> tuple[np.ndarray, np.ndarray]:
        """Return the arrows drawn at `step`.

        The arrows not longer than `min_length`, and the ones a (T, N) `valid` marks
        invalid, are left out.

        Returns:
            `(points, colors)`: (M, 2, 3) points as (tail, tip), and (M, 3) uint8
            colours.
        """
        origins = self.origins[step]
        vectors = self.vectors[step] * np.float32(self.scale)

        shown = np.linalg.norm(vectors, axis=-1) > self.min_length
        if self.valid is not None and self.valid.ndim == 2:
            shown &= self.valid[step]

        colors = self._colors if self._colors.ndim == 2 else self._colors[step]
        points = np.stack([origins[shown], origins[shown] + vectors[shown]], axis=1)
        return points, colors[shown]
