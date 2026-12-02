"""The `Theme`: the one source of the viewer's colours and backdrop.

Every layer and app on a viewer shares it.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Literal, final, override

import numpy as np

from ..exceptions import ArgumentError, ShapeError

RGB = tuple[float, float, float]
# The words viser's set_up_direction takes.
_UP_AXES = ("+x", "-x", "+y", "-y", "+z", "-z")
_SIDEBAR_WIDTHS = ("small", "medium", "large")  # viser's control_width
# How far `shade` mixes a hue towards black (negative) or white (positive) per role.
_SHADE_MIX = {"joint": -0.10, "face": -0.32, "body": 0.0, "bone": 0.45, "stick": 0.10}
# How far `shade` first mixes the hue of a part on the left (1) or the right (-1) side,
# the same way.
_SIDE_MIX = {1: 0.35, 0: 0.0, -1: -0.25}


def _srgb(red: int, green: int, blue: int) -> RGB:
    """Return an sRGB colour given in 0-255 as a [0, 1] triple.

    Every colour of the viewer takes that form.
    """
    return red / 255.0, green / 255.0, blue / 255.0


def unit_numbers(colors: object) -> bool:
    """Return whether `colors` holds only numbers in [0, 1].

    Every colour of the viewer is such: no string, no NaN.
    """
    values = np.asarray(colors)
    return values.dtype.kind in "biuf" and bool(
        ((values >= 0.0) & (values <= 1.0)).all()
    )


def rgb_uint8(color: np.ndarray | RGB, shape: tuple[int, ...] = ()) -> np.ndarray:
    """Convert colours in [0, 1] to uint8, broadcasting a single colour.

    Args:
        color: (..., 3) colours in [0, 1], or one RGB triple.
        shape: Element shape the result must have, or () for the shape of `color`.

    Returns:
        (*shape, 3) uint8 colours.

    Raises:
        ShapeError: A colour that is not an RGB triple, or a count other than `shape`.
    """
    out = np.asarray(color, dtype=np.float32)
    if out.shape == (3,) and shape:
        out = np.broadcast_to(out, (*shape, 3))

    if out.shape[-1:] != (3,) or (shape and out.shape != (*shape, 3)):
        expected = (
            f"one RGB or {(*shape, 3)}, one per element"
            if shape
            else "RGB triples (..., 3)"
        )
        raise ShapeError(f"colors must be {expected}, got shape {np.shape(color)}")

    return (np.clip(out, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)


def linear_uint8(color: np.ndarray | RGB, shape: tuple[int, ...] = ()) -> np.ndarray:
    """Convert colours to uint8 for the viser calls that read them as linear.

    It is `rgb_uint8` for the per-instance colours of batched meshes and arrows, and
    the per-vertex ones of line segments and of a glTF. The sRGB curve is undone here,
    so that the colour drawn is the one given, as for a plain mesh's `color`. A point
    cloud is drawn as given and takes `rgb_uint8`. In 8 bits the darkest values land
    up to 6 levels off (sRGB 8 is drawn as 13).

    Args:
        color: (..., 3) sRGB colours in [0, 1], or one RGB triple.
        shape: Element shape the result must have, as for `rgb_uint8`.

    Returns:
        (*shape, 3) uint8 linear colours.

    Raises:
        ShapeError: As for `rgb_uint8`.
    """
    srgb = rgb_uint8(color, shape) / 255.0
    linear = np.where(srgb <= 0.04045, srgb / 12.92, ((srgb + 0.055) / 1.055) ** 2.4)
    return (linear * 255.0 + 0.5).astype(np.uint8)


def step_colors(
    colors: np.ndarray | RGB | Sequence[np.ndarray],
    shape: tuple[int, ...],
    *,
    convert: Callable[[np.ndarray, tuple[int, ...]], np.ndarray],
) -> np.ndarray:
    """Return the uint8 colours of (T, N) elements, the same or per step.

    One RGB or (N, 3) colours give (N, 3), the same at every step. Per-step (T, N, 3)
    colours give (T, N, 3), and step t reads `colors[t]` when `ndim == 3`.

    Args:
        colors: One RGB, (N, 3) or (T, N, 3) colours in [0, 1].
        shape: `(T, N)`, the number of steps and of elements.
        convert: `rgb_uint8` or `linear_uint8`, as the viser call reads the colour.

    Returns:
        (N, 3) or (T, N, 3) uint8 colours.

    Raises:
        ShapeError: Colours of another shape.
    """
    given = np.asarray(colors, dtype=np.float32)
    if given.ndim <= 2:
        return convert(given, shape[1:])

    if given.shape != (*shape, 3):
        raise ShapeError(
            f"per-step colors must be (T, N, 3) = {(*shape, 3)}, got {given.shape}"
        )
    return convert(given, shape)


def rgb_ints(color: RGB) -> tuple[int, int, int]:
    """Return one colour in [0, 1] as three ints in 0-255.

    A property of viser's theme or grid takes this form, because an array would reach
    the browser as bytes.
    """
    red, green, blue = rgb_uint8(color).tolist()
    return red, green, blue


@final
@dataclass(frozen=True, kw_only=True)
class Theme:
    """Colours and the up axis of a viewer.

    Every colour is RGB in [0, 1], as every layer takes it. `shade` derives a part's
    colour from a hue. `apply(server)` sends all of it to a viser server, and
    `Viewer.set_theme` applies it again with the layers.

    Attributes:
        dark: Whether the theme is dark, which turns on viser's dark mode.
        backdrop: The page's vertical gradient, (top, bottom).
        grid: Colours of the ground's cell and section lines.
        shadow: Opacity of shadows on the ground.
        up: The up axis, a signed axis such as "+z".
        hues: The robots' colours in the order robots are added (`hue(k)`).
        accent: Colour of the GUI and the tools.
        collision: Colour of the collision overlay.
        collision_opacity: Opacity of the collision overlay.
        text: Colour of labels, and the default ink of lines and camera frustums.
        ramp: Colours of the low and the high end of a joint value's range
            (`RobotVisual(joint_values=)`), blended between them.
        sidebar_width: viser's width of the sidebar, "small", "medium" or "large" (a
            dense application's panel).
    """

    dark: bool = False
    # A white robot needs a grey ground.
    backdrop: tuple[RGB, RGB] = (_srgb(246, 246, 248), _srgb(226, 227, 232))
    grid: tuple[RGB, RGB] = (_srgb(218, 219, 224), _srgb(204, 206, 212))
    shadow: float = 0.22
    up: str = "+z"
    hues: tuple[RGB, ...] = (
        _srgb(116, 190, 140),  # green
        # A darker or redder orange turns brown in its own shade.
        _srgb(245, 166, 92),  # orange
        _srgb(104, 152, 222),  # blue
        _srgb(162, 138, 212),  # purple
        _srgb(96, 184, 192),  # teal
        _srgb(224, 128, 150),  # rose
        _srgb(146, 150, 158),  # graphite
    )
    accent: RGB = _srgb(72, 124, 200)
    # A quiet grey glass: the skeleton under the overlay stays the subject.
    collision: RGB = _srgb(140, 150, 165)
    collision_opacity: float = 0.18
    text: RGB = _srgb(40, 42, 48)
    # A quiet steel up to a warm orange.
    ramp: tuple[RGB, RGB] = (_srgb(190, 198, 210), _srgb(242, 126, 44))
    sidebar_width: Literal["small", "medium", "large"] = "medium"

    @override
    def __repr__(self) -> str:
        return f"Theme(dark={self.dark}, up={self.up!r})"

    def __post_init__(self) -> None:
        """Check `up`, `sidebar_width`, `hues` and `ramp`.

        Raises:
            ArgumentError: An `up` that names no signed axis such as "+z", a
                `sidebar_width` that is not one of viser's three, empty `hues`, or a
                `ramp` with a number outside [0, 1].
            ShapeError: A `ramp` that is not two RGB colours.
        """
        if self.up not in _UP_AXES:
            raise ArgumentError(f"up must be one of {list(_UP_AXES)}, got {self.up!r}")
        if self.sidebar_width not in _SIDEBAR_WIDTHS:
            raise ArgumentError(
                f"sidebar_width must be one of {list(_SIDEBAR_WIDTHS)}, "
                f"got {self.sidebar_width!r}"
            )
        if not self.hues:
            raise ArgumentError("hues must hold at least one colour")

        if np.shape(self.ramp) != (2, 3):
            raise ShapeError(
                f"ramp must be two RGB colours (low, high), got {self.ramp!r:.80}"
            )
        if not unit_numbers(self.ramp):
            raise ArgumentError(
                f"ramp must be two colours of numbers in [0, 1], got {self.ramp!r:.80}"
            )

    @property
    def up_vector(self) -> tuple[float, float, float]:
        """`up` as a unit vector, such as (0, 1, 0) for "+y"."""
        sign = -1.0 if self.up.startswith("-") else 1.0
        axis = "xyz".index(self.up[-1])
        x, y, z = (sign if index == axis else 0.0 for index in range(3))
        return x, y, z

    def hue(self, index: int) -> RGB:
        """Return the colour of the `index`-th robot, `hues[index % len(hues)]`."""
        return self.hues[index % len(self.hues)]

    def shade(
        self,
        hue: RGB,
        role: Literal["joint", "face", "body", "bone", "stick"],
        *,
        side: int = 0,
    ) -> RGB:
        """Return `hue` as a part of `role` draws it.

        - `joint`: 10 % towards black.
        - `face`: 32 % towards black (drum faces).
        - `body`: the hue itself (meshes).
        - `bone`: 45 % towards white (the rods of the medium skeleton).
        - `stick`: 10 % towards white (the sticks of the minimal skeleton).

        A part on the left (`side=1`) takes the hue 35 % towards white first, and one on
        the right (`side=-1`) 25 % towards black (`SkeletonRecipe(sides=True)`).

        Args:
            hue: The RGB colour of a robot, in [0, 1].
            role: The part's role, one of the five above.
            side: 1 for a part on the left, -1 on the right, 0 for neither.

        Raises:
            ArgumentError: Another `role` or `side`.
            ShapeError: A `hue` that is not three numbers.
        """
        if role not in _SHADE_MIX or side not in _SIDE_MIX:
            raise ArgumentError(
                f"role must be one of {list(_SHADE_MIX)} and side -1, 0 or 1, "
                f"got {role!r}, {side!r}"
            )
        if np.shape(hue) != (3,):
            raise ShapeError(f"hue must be an RGB triple, got {hue!r}")

        red, green, blue = hue
        for mix in (_SIDE_MIX[side], _SHADE_MIX[role]):
            target = 1.0 if mix > 0.0 else 0.0
            red, green, blue = (
                channel + abs(mix) * (target - channel)
                for channel in (red, green, blue)
            )
        return red, green, blue

    def apply(self, server: Any) -> None:
        """Send the theme to a viser server.

        It sends the GUI colours and width, the up axis and the backdrop gradient. It
        adds no light: viser's default lights and environment map light the scene.
        """
        server.gui.configure_theme(
            dark_mode=self.dark,
            brand_color=rgb_ints(self.accent),
            control_width=self.sidebar_width,
            show_logo=False,
            show_share_button=False,
        )
        server.gui.main_panel.dock_right()

        scene = server.scene
        scene.set_up_direction(self.up)

        # The backdrop: a vertical gradient of 256 rows from top to bottom, 2 columns
        # wide.
        ramp = np.linspace(0.0, 1.0, 256, dtype=np.float32)[:, None, None]
        top = np.asarray(self.backdrop[0], np.float32)
        bottom = np.asarray(self.backdrop[1], np.float32)
        gradient = rgb_uint8((1.0 - ramp) * top + ramp * bottom)
        scene.set_background_image(
            np.repeat(gradient, 2, axis=1),
            format="png",
        )


LIGHT = Theme()
DARK = Theme(
    dark=True,
    backdrop=(_srgb(44, 45, 50), _srgb(22, 22, 25)),
    grid=(_srgb(58, 59, 64), _srgb(86, 88, 95)),
    shadow=0.45,
    # A pale glass: a darker or denser grey turns to smoke that dims what it holds.
    collision=_srgb(236, 239, 245),
    collision_opacity=0.16,
    text=_srgb(228, 229, 233),
)
