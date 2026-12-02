"""The `ImagePanel`: an image in the sidebar that follows the current step."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, TYPE_CHECKING, final, override

import numpy as np

from ...exceptions import ArgumentError, ShapeError
from ..layer import Layer

if TYPE_CHECKING:
    from ..sidebar import Sidebar


@final
class ImagePanel(Layer):
    """Sidebar image per step, such as the input video.

    A callable is evaluated only when its step is shown (decoding video frames on
    demand) and needs `nsteps`. The panel lives in the GUI like `PlotPanel`.
    `Viewer.add(..., times=...)` syncs a video recorded at another rate.

    Args:
        name: Name of the layer and label of the image.
        images: (T, H, W, 3) uint8 images, one (H, W, 3) image, or a callable
            `step -> image`.
        nsteps: Number of steps, needed for a callable `images`.
        format: Transport encoding, "jpeg" or "png".

    Raises:
        ArgumentError: A callable `images` without `nsteps`.
        ShapeError: Images of another shape.
    """

    def __init__(
        self,
        name: str,
        images: np.ndarray | Callable[[int], np.ndarray],
        *,
        nsteps: int | None = None,
        format: str = "jpeg",
    ) -> None:
        if callable(images):
            if nsteps is None:
                raise ArgumentError(
                    "a callable `images` needs `nsteps`: "
                    "pass ImagePanel(name, images, nsteps=T)"
                )
        else:
            images = np.asarray(images)
            images = images[None] if images.ndim == 3 else images

            if images.ndim != 4:
                raise ShapeError(
                    "images must be (H, W, 3) or (T, H, W, 3), "
                    f"got shape {images.shape}"
                )
            nsteps = len(images)

        super().__init__(name, nsteps)
        self._images = images
        self.format = format
        self._image: Any = None

    def image_at(self, step: int) -> np.ndarray:
        """Return the (H, W, 3) image shown at `step`."""
        return self._images(step) if callable(self._images) else self._images[step]

    @override
    def build(self, scene: Any, root: str) -> None:
        pass

    @override
    def build_gui(self, sidebar: Sidebar) -> None:
        with sidebar.section("Images"):
            image = sidebar.gui.add_image(
                self.image_at(0), label=self.name, format=self.format
            )
        self._image = self._track(image)

    @override
    def set_step(self, step: int) -> None:
        self._image.image = self.image_at(step)
