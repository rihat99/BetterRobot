"""`FakeServer`: the shipped stand-in for `viser.ViserServer`.

It opens no sockets and imports no viser. Each viser call the viewer makes, and each
GUI call of an app built on it (BetterHuman's studio: dropdowns, text and number
fields, markdown), is declared here by name with viser's parameter names and defaults.
Those are the parameters those callers pass, and the full test tier binds every method
against viser's.

Each call returns a `FakeHandle` that records the call's arguments and later attribute
writes, and a control reads back the value it was given. So
`Viewer(server=FakeServer())` builds, pushes and tears down a scene in a test or an
example's `--check` run, and the test reads what the browser would have received. Any
other call raises `AttributeError`.
"""

from __future__ import annotations

import contextlib
from collections.abc import Callable, Iterator, Sequence
from types import SimpleNamespace
from typing import Any, Literal, final, override


_IDENTITY = (1.0, 0.0, 0.0, 0.0)
_ORIGIN = (0.0, 0.0, 0.0)


def _sent(value: Any) -> Any:
    """Return what viser holds of `value` once it is sent.

    That is a copy of a numpy array, told by its type's name as the stand-in imports no
    numpy, and anything else as given.
    """
    return value.copy() if type(value).__name__ == "ndarray" else value


def _differs(old: Any, new: Any) -> bool:
    """Tell whether writing `new` over `old` is a change.

    viser makes the same test before it runs a control's callbacks.
    """
    try:
        return bool(old != new)
    except (TypeError, ValueError):
        # As on viser, a comparison that fails counts as a change.
        return True


@final
class FakeHandle:
    """One viser handle.

    Attribute writes are kept (`writes`, and `(name, attribute)` in the scene's `log`),
    and so are the names of the methods called on it (`calls`). An array is copied when
    it is sent, at the call or a write, as viser serialises it then. A later edit of the
    sender's array reaches the handle only through another write. A write after
    `remove()` raises `AttributeError`, as viser refuses it (with a `RuntimeError`) and
    a frozen dataclass refuses any write.

    `fire(event)` plays the browser: it calls every callback that `on_update` or
    `on_click` registered. A write of `value` that changes it calls them at once too, as
    viser does for a value set from code (the event's `client` is `None`).

    Attributes:
        scene: The scene whose `log` records the writes, or `None` for a handle
            outside the scene, such as a control or a camera.
        kind: The name of the viser class the handle stands for.
        name: The node name or control label.
        props: The call's arguments.
        writes: The attribute names written, in order.
        calls: The names of the methods called on the handle, in order.
        callbacks: The callbacks that `on_update` or `on_click` registered.
        removed: Whether `remove()` was called.
    """

    scene: FakeScene | None
    kind: str
    name: str
    props: dict[str, Any]
    writes: list[str]
    calls: list[str]
    callbacks: list[Callable[[Any], None]]
    removed: bool

    def __init__(
        self,
        scene: FakeScene | None,
        kind: str,
        name: str,
        props: dict[str, Any],
        **state: Any,
    ) -> None:
        # Written through `__dict__` so that construction is not logged as attribute
        # writes.
        self.__dict__.update(
            scene=scene,
            kind=kind,
            name=name,
            props=props,
            writes=[],
            calls=[],
            callbacks=[],
            removed=False,
        )

        # What reads back as on viser, such as a node's `position` or a control's
        # `value`.
        self.__dict__.update(state)

    @override
    def __setattr__(self, key: str, value: Any) -> None:
        if self.removed:
            raise AttributeError(f"cannot assign {key!r}: this {self.kind} was removed")

        changed = key == "value" and _differs(self.__dict__.get("value"), value)
        self.__dict__[key] = _sent(value)
        self.writes.append(key)
        if self.scene is not None:
            self.scene.log.append((self.name, key))
        if changed:
            self.fire(SimpleNamespace(client_id=None, client=None, target=self))

    def __repr__(self) -> str:
        """One line: kind, name and whether it was removed."""
        return (
            f"FakeHandle({self.kind}, {self.name!r}"
            f"{', removed' if self.removed else ''})"
        )

    def remove(self) -> None:
        """Remove the node or control; later writes raise."""
        self.calls.append("remove")
        self.__dict__["removed"] = True
        if self.scene is not None:
            self.scene.log.append((self.name, "remove"))

    def on_update(self, func: Callable[[Any], None]) -> Callable[[Any], None]:
        """Register viser's change callback of a control or a transform gizmo."""
        self.calls.append("on_update")
        self.callbacks.append(func)
        return func

    def on_click(self, func: Callable[[Any], None]) -> Callable[[Any], None]:
        """Register viser's button callback."""
        self.calls.append("on_click")
        self.callbacks.append(func)
        return func

    def fire(self, event: Any = None) -> None:
        """Call every registered callback with `event`.

        The browser does so on a click, a drag or an edit.
        """
        for callback in self.callbacks:
            callback(event)

    def dock_right(self) -> None:
        """Dock a panel at the right edge, as viser places it.

        The main panel is `gui.main_panel`.
        """
        self.calls.append("dock_right")

    def __enter__(self) -> FakeHandle:
        """Enter a folder: the controls added inside it belong to it on viser."""
        self.calls.append("__enter__")
        return self

    def __exit__(self, *exc: object) -> None:
        """Leave the folder."""
        pass


@final
class FakeScene:
    """viser's `server.scene`.

    Every `add_*` returns a `FakeHandle` kept in `nodes`. `log` lists `(node, event)` in
    order. `pointers` lists `(event type, callback)` registered by `on_click` or
    `on_rect_select`.
    """

    def __init__(self) -> None:
        self.nodes: dict[str, FakeHandle] = {}
        self.log: list[tuple[str, str]] = []
        self.pointers: list[tuple[str, Callable[[Any], None]]] = []
        self.up_direction: Any = None
        self.background: Any = None  # the last background image

    def _node(self, kind: str, arguments: dict[str, Any]) -> FakeHandle:
        """Add a scene node from a method's `locals()`.

        Its position, orientation and visibility read back as on viser.
        """
        props = {key: _sent(value) for key, value in arguments.items() if key != "self"}
        state = {key: props[key] for key in ("position", "wxyz", "visible")}
        handle = FakeHandle(self, kind, props.pop("name"), props, **state)
        self.nodes[handle.name] = handle
        self.log.append((handle.name, "add"))
        return handle

    def add_frame(
        self,
        name: str,
        *,
        show_axes: bool = True,
        wxyz: Any = _IDENTITY,
        position: Any = _ORIGIN,
        visible: bool = True,
    ) -> FakeHandle:
        """Add viser's coordinate frame, a `FrameHandle`."""
        return self._node("FrameHandle", locals())

    def add_batched_axes(
        self,
        name: str,
        batched_wxyzs: Any,
        batched_positions: Any,
        batched_scales: Any = None,
        *,
        axes_length: float = 0.5,
        axes_radius: float = 0.025,
        wxyz: Any = _IDENTITY,
        position: Any = _ORIGIN,
        visible: bool = True,
    ) -> FakeHandle:
        """Add viser's batch of axes, one per pose, a `BatchedAxesHandle`."""
        return self._node("BatchedAxesHandle", locals())

    def add_arrows(
        self,
        name: str,
        points: Any,
        colors: Any,
        *,
        shaft_radius: float = 0.02,
        head_radius: float = 0.05,
        head_length: float = 0.1,
        wxyz: Any = _IDENTITY,
        position: Any = _ORIGIN,
        visible: bool = True,
    ) -> FakeHandle:
        """Add viser's solid arrows, an `ArrowsHandle`.

        Args:
            points: (N, 2, 3) tail and tip of each arrow.
        """
        return self._node("ArrowsHandle", locals())

    def add_batched_meshes_simple(
        self,
        name: str,
        vertices: Any,
        faces: Any,
        batched_wxyzs: Any,
        batched_positions: Any,
        *,
        batched_scales: Any = None,
        batched_colors: Any = (90, 200, 255),
        batched_opacities: Any = None,
        lod: Any = "auto",
        opacity: float | None = None,
        flat_shading: bool = False,
        cast_shadow: bool = True,
        receive_shadow: bool = True,
        wxyz: Any = _IDENTITY,
        position: Any = _ORIGIN,
        visible: bool = True,
    ) -> FakeHandle:
        """Add viser's instanced mesh, one copy per pose, a `BatchedMeshHandle`."""
        return self._node("BatchedMeshHandle", locals())

    def add_grid(
        self,
        name: str,
        *,
        width: float = 10.0,
        height: float = 10.0,
        plane: str = "xy",
        cell_color: Any = (200, 200, 200),
        cell_size: float = 0.5,
        section_color: Any = (140, 140, 140),
        section_size: float = 1.0,
        infinite_grid: bool = False,
        fade_distance: float = 100.0,
        fade_strength: float = 1.0,
        shadow_opacity: float = 0.125,
        plane_color: Any = (255, 255, 255),
        plane_opacity: float = 0.0,
        wxyz: Any = _IDENTITY,
        position: Any = _ORIGIN,
        visible: bool = True,
    ) -> FakeHandle:
        """Add viser's ground grid, a `GridHandle`."""
        return self._node("GridHandle", locals())

    def add_image(
        self,
        name: str,
        image: Any,
        render_width: float,
        render_height: float,
        *,
        format: str = "auto",  # noqa: A002 - viser's parameter name
        cast_shadow: bool = True,
        receive_shadow: bool | float = True,
        wxyz: Any = _IDENTITY,
        position: Any = _ORIGIN,
        visible: bool = True,
    ) -> FakeHandle:
        """Add viser's image placed in the scene, an `ImageHandle`.

        The image is `render_width` by `render_height` metres.
        """
        return self._node("ImageHandle", locals())

    def add_line_segments(
        self,
        name: str,
        points: Any,
        colors: Any,
        *,
        thickness: float = 0.01,
        thickness_units: str = "world",
        wxyz: Any = _IDENTITY,
        position: Any = _ORIGIN,
        visible: bool = True,
    ) -> FakeHandle:
        """Add viser's line segments, a `LineSegmentsHandle`.

        Args:
            points: (N, 2, 3) ends of each segment.
        """
        return self._node("LineSegmentsHandle", locals())

    def add_mesh_simple(
        self,
        name: str,
        vertices: Any,
        faces: Any,
        *,
        color: Any = (90, 200, 255),
        opacity: float | None = None,
        flat_shading: bool = False,
        cast_shadow: bool = True,
        receive_shadow: bool | float = True,
        wxyz: Any = _IDENTITY,
        position: Any = _ORIGIN,
        visible: bool = True,
    ) -> FakeHandle:
        """Add viser's mesh of vertices and faces, a `MeshHandle`."""
        return self._node("MeshHandle", locals())

    def add_mesh_skinned(
        self,
        name: str,
        vertices: Any,
        faces: Any,
        bone_wxyzs: Any,
        bone_positions: Any,
        skin_weights: Any,
        *,
        color: Any = (90, 200, 255),
        opacity: float | None = None,
        cast_shadow: bool = True,
        receive_shadow: bool | float = True,
        wxyz: Any = _IDENTITY,
        position: Any = _ORIGIN,
        visible: bool = True,
    ) -> FakeHandle:
        """Add viser's skinned mesh, a `MeshSkinnedHandle`.

        Its `bones` hold one handle per bone.
        """
        handle = self._node("MeshSkinnedHandle", locals())

        bones = tuple(
            FakeHandle(
                self,
                "MeshSkinnedBoneHandle",
                f"{name}/bone{index}",
                {},
                wxyz=bone_wxyz,
                position=bone_position,
            )
            for index, (bone_wxyz, bone_position) in enumerate(
                zip(bone_wxyzs, bone_positions, strict=True)
            )
        )

        handle.__dict__["bones"] = bones  # read-only on viser
        return handle

    def add_glb(
        self,
        name: str,
        glb_data: bytes,
        *,
        cast_shadow: bool = True,
        receive_shadow: bool | float = True,
        wxyz: Any = _IDENTITY,
        position: Any = _ORIGIN,
        visible: bool = True,
    ) -> FakeHandle:
        """Add viser's binary glTF asset, a `GlbHandle`."""
        return self._node("GlbHandle", locals())

    def add_point_cloud(
        self,
        name: str,
        points: Any,
        colors: Any,
        *,
        point_size: float = 0.1,
        point_shape: str = "square",
        precision: str = "float16",
        wxyz: Any = _IDENTITY,
        position: Any = _ORIGIN,
        visible: bool = True,
    ) -> FakeHandle:
        """Add viser's point cloud, a `PointCloudHandle`.

        Args:
            points: (N, 3) points.
        """
        return self._node("PointCloudHandle", locals())

    def add_transform_controls(
        self,
        name: str,
        *,
        scale: float = 1.0,
        disable_axes: bool = False,
        disable_sliders: bool = False,
        depth_test: bool = True,
        wxyz: Any = _IDENTITY,
        position: Any = _ORIGIN,
        visible: bool = True,
    ) -> FakeHandle:
        """Add viser's transform gizmo, a `TransformControlsHandle`."""
        return self._node("TransformControlsHandle", locals())

    def set_background_image(
        self,
        image: Any,
        format: str = "auto",  # noqa: A002 - viser's parameter name
    ) -> None:
        """Keep `image` in `background`."""
        self.background = image

    def set_up_direction(self, direction: Any) -> None:
        """Keep `direction` in `up_direction`."""
        self.up_direction = direction

    def on_click(
        self, modifier: Any = None
    ) -> Callable[[Callable[[Any], None]], Callable[[Any], None]]:
        """Register a scene click callback, as viser does.

        Returns:
            A decorator that adds `("click", callback)` to `pointers`.
        """
        return self._register("click")

    def on_rect_select(
        self, modifier: Any = None
    ) -> Callable[[Callable[[Any], None]], Callable[[Any], None]]:
        """Register a box-select callback, as viser does.

        Returns:
            A decorator that adds `("rect-select", callback)` to `pointers`.
        """
        return self._register("rect-select")

    def remove_click_callback(
        self, callback: Literal["all"] | Callable[[Any], None] = "all"
    ) -> None:
        """Remove that click callback, or every one.

        Nothing happens when none matches, as on viser.
        """
        self._unregister("click", callback)

    def remove_rect_select_callback(
        self, callback: Literal["all"] | Callable[[Any], None] = "all"
    ) -> None:
        """Remove that box-select callback, or every one.

        Nothing happens when none matches, as on viser.
        """
        self._unregister("rect-select", callback)

    def _register(
        self, event_type: str
    ) -> Callable[[Callable[[Any], None]], Callable[[Any], None]]:
        """Return a decorator that adds `(event_type, callback)` to `pointers`."""

        def register(callback: Callable[[Any], None]) -> Callable[[Any], None]:
            self.pointers.append((event_type, callback))
            return callback

        return register

    def _unregister(
        self, event_type: str, callback: Literal["all"] | Callable[[Any], None]
    ) -> None:
        """Drop the matching callbacks of `event_type`, or all of them for "all"."""
        self.pointers = [
            (kind, held)
            for kind, held in self.pointers
            if not (
                kind == event_type and (isinstance(callback, str) or held == callback)
            )
        ]


@final
class FakeGui:
    """viser's `server.gui`.

    Every `add_*` returns a `FakeHandle` kept in `controls`, and `control(label)` finds
    one.
    """

    def __init__(self) -> None:
        self.controls: list[FakeHandle] = []
        self.theme: dict[str, Any] = {}
        # Its placement calls go to its `calls`.
        self.main_panel = FakeHandle(None, "MainPanelHandle", "main_panel", {})

    def control(self, label: str) -> FakeHandle:
        """Return the first control named `label`."""
        return next(control for control in self.controls if control.name == label)

    def _control(
        self, kind: str, label: str, arguments: dict[str, Any], **state: Any
    ) -> FakeHandle:
        """Add a control from a method's `locals()`.

        Its value, order, label and visibility read back as on viser. `state` adds or
        replaces what reads back: a dropdown's first option as its value, a markdown's
        `content`.
        """
        props = {key: _sent(value) for key, value in arguments.items() if key != "self"}

        state = {
            "value": props.get("initial_value"),
            "order": props["order"],
            "label": label,
            **state,
        }
        handle = FakeHandle(None, kind, label, props, visible=props["visible"], **state)
        self.controls.append(handle)
        return handle

    def add_folder(
        self,
        label: str,
        *,
        order: float | None = None,
        expand_by_default: bool = True,
        visible: bool = True,
    ) -> FakeHandle:
        """Add viser's folder, a `GuiFolderHandle`.

        It is a context manager for the controls inside it.
        """
        return self._control("GuiFolderHandle", label, locals())

    def add_button(
        self, label: str, *, order: float | None = None, visible: bool = True
    ) -> FakeHandle:
        """Add viser's button, a `GuiButtonHandle`."""
        return self._control("GuiButtonHandle", label, locals())

    def add_checkbox(
        self,
        label: str,
        initial_value: bool,  # noqa: FBT001 - viser's signature
        *,
        order: float | None = None,
        visible: bool = True,
    ) -> FakeHandle:
        """Add viser's checkbox, a `GuiCheckboxHandle`.

        Its value starts at `initial_value`.
        """
        return self._control("GuiCheckboxHandle", label, locals())

    def add_slider(
        self,
        label: str,
        min: float,  # noqa: A002 - viser's parameter name
        max: float,  # noqa: A002 - viser's parameter name
        step: float,
        initial_value: float,
        *,
        disabled: bool = False,
        order: float | None = None,
        visible: bool = True,
    ) -> FakeHandle:
        """Add viser's slider, a `GuiSliderHandle`.

        Its value starts at `initial_value`.
        """
        return self._control("GuiSliderHandle", label, locals())

    def add_image(
        self,
        image: Any,
        *,
        label: str | None = None,
        format: str = "auto",  # noqa: A002 - viser's parameter name
        order: float | None = None,
        visible: bool = True,
    ) -> FakeHandle:
        """Add viser's image panel, a `GuiImageHandle`."""
        return self._control("GuiImageHandle", label or "image", locals())

    def add_uplot(
        self,
        data: Any,
        series: Any,
        *,
        scales: Any = None,
        legend: Any = None,
        aspect: float = 1.0,
        order: float | None = None,
        visible: bool = True,
    ) -> FakeHandle:
        """Add viser's uPlot chart, a `GuiUplotHandle`."""
        return self._control("GuiUplotHandle", "uplot", locals())

    def add_dropdown(
        self,
        label: str,
        options: Sequence[str],
        *,
        initial_value: str | None = None,
        disabled: bool = False,
        visible: bool = True,
        order: float | None = None,
    ) -> FakeHandle:
        """Add viser's dropdown, a `GuiDropdownHandle`.

        Its value starts at `initial_value`, else at the first option.
        """
        return self._control(
            "GuiDropdownHandle",
            label,
            locals(),
            value=options[0] if initial_value is None else initial_value,
            options=tuple(options),
        )

    def add_text(
        self,
        label: str,
        initial_value: str,
        *,
        visible: bool = True,
        order: float | None = None,
    ) -> FakeHandle:
        """Add viser's text field, a `GuiTextHandle`.

        Its value starts at `initial_value`.
        """
        return self._control("GuiTextHandle", label, locals())

    def add_number(
        self,
        label: str,
        initial_value: float,
        *,
        visible: bool = True,
        order: float | None = None,
    ) -> FakeHandle:
        """Add viser's number field, a `GuiNumberHandle`.

        Its value starts at `initial_value`.
        """
        return self._control("GuiNumberHandle", label, locals())

    def add_markdown(
        self, content: str, *, order: float | None = None, visible: bool = True
    ) -> FakeHandle:
        """Add viser's markdown panel, a `GuiMarkdownHandle`.

        Its `content` reads back.
        """
        return self._control("GuiMarkdownHandle", "markdown", locals(), content=content)

    def configure_theme(
        self,
        *,
        control_width: str = "medium",
        dark_mode: bool = False,
        show_logo: bool = True,
        show_share_button: bool = True,
        brand_color: Any = None,
    ) -> None:
        """Keep the theme's settings in `theme`."""
        self.theme = {key: value for key, value in locals().items() if key != "self"}


@final
class FakeClient:
    """viser's `ClientHandle` of one connected browser.

    It holds its `camera` and the `notifications` shown to it.
    """

    def __init__(self) -> None:
        self.camera = FakeHandle(None, "CameraHandle", "camera", {})
        self.notifications: list[dict[str, Any]] = []

    def __repr__(self) -> str:
        """One line: how many notifications it holds."""
        return f"FakeClient(notifications={len(self.notifications)})"

    def add_notification(
        self,
        title: str,
        body: str,
        *,
        with_close_button: bool = True,
        auto_close_seconds: float | None = None,
        color: Any = None,
    ) -> FakeHandle:
        """Keep the notification in `notifications`.

        Returns:
            A `NotificationHandle`.
        """
        self.notifications.append({"title": title, "body": body, "color": color})
        return FakeHandle(None, "NotificationHandle", title, {"body": body})


@final
class _FakeSerializer:
    """viser's scene serializer.

    `insert_sleep` runs per recorded frame, and `serialize` returns the bytes of a
    `.viser` file.
    """

    def __init__(self) -> None:
        self.sleeps: list[float] = []

    def insert_sleep(self, duration: float) -> None:
        """Record a pause of `duration` seconds between frames."""
        self.sleeps.append(duration)

    def serialize(self) -> bytes:
        """Return placeholder bytes that count the frames."""
        return f"fake viser scene, {len(self.sleeps)} frames".encode()


@final
class FakeServer:
    """A `viser.ViserServer` without sockets.

    It has `scene`, `gui`, `atomic()`, `port` (`get_host` is loopback), the camera of
    new clients, `get_scene_serializer`, and `sleep_forever` and `stop`, which return at
    once.
    """

    def __init__(self, port: int = 8080) -> None:
        self.scene = FakeScene()
        self.gui = FakeGui()
        self.atomic_blocks = 0
        self.port = port
        self.initial_camera = FakeHandle(
            None, "InitialCameraConfig", "initial_camera", {}
        )

        # The connected browsers by id, such as `FakeClient`s.
        self.clients: dict[int, Any] = {}
        self.stopped = False

    def __repr__(self) -> str:
        """One line: port and how many scene nodes and controls it holds."""
        return (
            f"FakeServer(port={self.port}, nodes={len(self.scene.nodes)}, "
            f"controls={len(self.gui.controls)})"
        )

    def get_host(self) -> str:
        """Return loopback, `127.0.0.1`. Nothing listens on it."""
        return "127.0.0.1"

    def get_port(self) -> int:
        """Return the port given at construction. Nothing listens on it."""
        return self.port

    def get_clients(self) -> dict[int, Any]:
        """Return a copy of `clients`, the connected browsers by id."""
        return dict(self.clients)

    def get_scene_serializer(self) -> _FakeSerializer:
        """Return a new serializer.

        It records each `insert_sleep` and serializes to placeholder bytes.
        """
        return _FakeSerializer()

    @contextlib.contextmanager
    def atomic(self) -> Iterator[None]:
        """Count the block in `atomic_blocks`.

        The updates inside it apply at once, as without it.
        """
        self.atomic_blocks += 1
        yield

    def sleep_forever(self) -> None:
        """Return at once: there is nothing to serve."""

    def stop(self) -> None:
        """Set `stopped`."""
        self.stopped = True
