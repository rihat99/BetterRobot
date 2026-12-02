"""The `Sidebar`: the viewer's controls in ordered sections.

Controls are shared by `(section, label)` and run under the viewer's lock.
"""

from __future__ import annotations

import threading
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any, TYPE_CHECKING, final, override

from ..exceptions import ArgumentError, BetterRobotError, UnknownNameError

if TYPE_CHECKING:
    from .layer import Layer

# Where the viewer's own sections sit. A section an application creates goes after
# Images, in creation order.
_ORDER = {
    "Timeline": 0.0,
    "Robot": 10.0,
    "Layers": 20.0,
    "Plots": 30.0,
    "Images": 35.0,
    "Info": 90.0,
}
_APPLICATION_ORDER = 40.0


@final
@dataclass
class _Control:
    """One shared control and the callbacks of the owners that asked for it.

    Attributes:
        handle: The viser GUI handle.
        value: The value the callbacks last applied. A failed change returns the
            control to it.
        callbacks: Pairs of owner and callback.
        quiet: True while the sidebar itself sets the value, so the callbacks stay out.
        offers: A dropdown's options, per owner that asked for them.
    """

    handle: Any
    value: Any
    callbacks: list[tuple[int, Callable[[Any], None]]] = field(default_factory=list)
    quiet: bool = False
    offers: dict[int, set[str]] = field(default_factory=dict)


@final
@dataclass
class _Section:
    """One section of the sidebar.

    Attributes:
        folder: The viser folder.
        owners: The owners that asked for the section.
    """

    folder: Any
    owners: set[int] = field(default_factory=set)


@final
class Sidebar:
    """The viewer's controls, in sections, shared by `(section, label)`.

    Sections are viser folders in a fixed order. A section appears with its first
    control: Timeline, Robot, Layers, Plots, Images, then the sections an application
    creates in creation order, Info last. `order` puts sections of its choice first.

    Asking again for a `(section, label)` that exists returns the same control and adds
    the callback to it, so one "Style" dropdown drives every robot. A control and its
    section go when the last layer that asked for them is removed.

    Every callback runs under the viewer's lock. A `BetterRobotError` raised in one
    becomes a red notification in the browser, and the control returns to its previous
    value. Any other exception propagates.

    `gui` is viser's GUI API, for what the sidebar does not make (a chart, an image).
    Add such a control inside `with sidebar.section(name):`.
    """

    def __init__(self, server: Any, lock: threading.RLock) -> None:
        self.gui = server.gui
        self._server = server
        self._lock = lock
        self._sections: dict[str, _Section] = {}
        self._controls: dict[tuple[str, str], _Control] = {}

        # Who asks for controls: id() of the layer whose build_gui runs, 0 for the
        # application.
        self._owner = 0
        # Application sections created so far: the order of the next one.
        self._created = 0
        # The places `order` gave, before every other section.
        self._first: dict[str, float] = {}

    @override
    def __repr__(self) -> str:
        return (
            f"Sidebar(sections={list(self._sections)}, controls={len(self._controls)})"
        )

    def section(self, name: str) -> Any:
        """Return the folder of section `name`, made on first use.

        The folder is made at its place in the order. It is a context manager for
        controls added through `gui`.
        """
        section = self._sections.get(name)
        if section is None:
            order = self._first.get(name, _ORDER.get(name))
            if order is None:
                order = _APPLICATION_ORDER + self._created
                self._created += 1
            section = self._sections[name] = _Section(
                self.gui.add_folder(name, order=order)
            )

        section.owners.add(self._owner)
        return section.folder

    def order(self, names: Sequence[str]) -> None:
        """Put the sections `names` first, in this order.

        The order holds now and whenever one of them is made again. The other sections
        keep their order after them.
        """
        with self._lock:
            self._first = {
                name: float(place - len(names)) for place, name in enumerate(names)
            }
            for name, place in self._first.items():
                if name in self._sections:
                    self._sections[name].folder.order = place

    def checkbox(
        self,
        section: str,
        label: str,
        *,
        value: bool,
        on_change: Callable[[bool], None],
    ) -> Any:
        """Add a checkbox that runs `on_change(value)` when it is switched."""
        return self._control(
            section,
            label,
            on_change,
            lambda: self.gui.add_checkbox(label, initial_value=value),
        )

    def dropdown(
        self,
        section: str,
        label: str,
        *,
        options: Sequence[str],
        value: str,
        on_change: Callable[[str], None],
    ) -> Any:
        """Add a dropdown of `options` that runs `on_change(option)` on a choice.

        A layer joining an existing dropdown adds the options it lacks. When a layer
        goes, so do the options no other offers. If the one shown is among them, the
        dropdown shows the first one left without running a callback: removing or
        replacing a layer never changes the others.
        """
        control = self._controls.get((section, label))
        if control is not None:
            missing = tuple(
                option for option in options if option not in control.handle.options
            )
            if missing:
                control.handle.options = (*control.handle.options, *missing)

        handle = self._control(
            section,
            label,
            on_change,
            lambda: self.gui.add_dropdown(
                label, options=tuple(options), initial_value=value
            ),
        )
        offers = self._controls[(section, label)].offers.setdefault(self._owner, set())
        offers.update(options)
        return handle

    def slider(
        self,
        section: str,
        label: str,
        *,
        low: float,
        high: float,
        step: float,
        value: float,
        on_change: Callable[[float], None],
    ) -> Any:
        """Add a slider from `low` to `high` in increments of `step`.

        `on_change(value)` runs as it moves.
        """
        return self._control(
            section,
            label,
            on_change,
            lambda: self.gui.add_slider(
                label, min=low, max=high, step=step, initial_value=value
            ),
        )

    def button(self, section: str, label: str, *, on_click: Callable[[], None]) -> Any:
        """Add a button that runs `on_click()` on each click."""
        return self._control(
            section,
            label,
            lambda _: on_click(),
            lambda: self.gui.add_button(label),
            click=True,
        )

    def set_value(self, section: str, label: str, *, value: Any) -> None:
        """Show `value` on the control `(section, label)` without its callbacks.

        A layer calls it when code changed the state its control shows. Nothing happens
        when there is no such control.
        """
        with self._lock:
            control = self._controls.get((section, label))
            if control is None or control.handle.value == value:
                return

            # viser runs a control's callbacks for a value set from code too.
            control.quiet = True
            try:
                control.handle.value = control.value = value
            finally:
                control.quiet = False

    def build(self, layer: Layer) -> None:
        """Run `layer.build_gui(self)`.

        The controls and sections it asks for count as the layer's, so that
        `remove(layer)` takes back exactly those.
        """
        self._owner = id(layer)
        try:
            layer.build_gui(self)
        finally:
            self._owner = 0

    def remove(self, target: str | Layer, label: str | None = None) -> None:
        """Remove a control, a whole section, or the callbacks of a layer.

        It removes the control `(target, label)`, the whole section `target` when
        `label` is None, or, when `target` is a layer, the callbacks it added. A control
        or section nobody else uses goes with them.

        Raises:
            UnknownNameError: A section or a control that does not exist.
        """
        with self._lock:
            if not isinstance(target, str):
                self._release(id(target))
                return

            if target not in self._sections:
                raise UnknownNameError("section", target, valid=list(self._sections))

            keys = [
                key
                for key in self._controls
                if key[0] == target and (label is None or key[1] == label)
            ]
            if label is not None and not keys:
                raise UnknownNameError(
                    "control",
                    label,
                    valid=[key[1] for key in self._controls if key[0] == target],
                )

            for key in keys:
                self._controls.pop(key).handle.remove()
            if label is None:
                self._sections.pop(target).folder.remove()

    def _release(self, owner: int) -> None:
        """Drop the callbacks and offers of `owner`, and what nobody else uses."""
        for key, control in list(self._controls.items()):
            control.callbacks = [
                (held, callback)
                for held, callback in control.callbacks
                if held != owner
            ]
            if not control.callbacks:
                self._controls.pop(key).handle.remove()
            elif control.offers.pop(owner, None) is not None:
                self._withdraw(control)

        for name, section in list(self._sections.items()):
            section.owners.discard(owner)
            if not section.owners and not any(key[0] == name for key in self._controls):
                self._sections.pop(name).folder.remove()

    def _withdraw(self, control: _Control) -> None:
        """Keep the options of a dropdown that its remaining owners offer.

        A choice that went moves quietly to the first one left (viser itself moves it on
        a server), so the layers that stay keep their state.
        """
        handle = control.handle
        kept = tuple(
            option
            for option in handle.options
            if any(option in offer for offer in control.offers.values())
        )
        if kept == tuple(handle.options):
            return

        control.quiet = True
        try:
            handle.options = kept
            if handle.value not in kept:
                handle.value = kept[0]
            control.value = handle.value
        finally:
            control.quiet = False

    def _control(
        self,
        section: str,
        label: str,
        callback: Callable[[Any], None],
        make: Callable[[], Any],
        *,
        click: bool = False,
    ) -> Any:
        if not label:
            raise ArgumentError("a sidebar control needs a label")

        control = self._controls.get((section, label))
        if control is None:
            with self.section(section):
                handle = make()
            control = self._controls[(section, label)] = _Control(
                handle, None if click else handle.value
            )
            register = handle.on_click if click else handle.on_update
            register(lambda event: self._run(control, event))
        else:
            self.section(section)

        control.callbacks.append((self._owner, callback))
        return control.handle

    def _run(self, control: _Control, event: Any) -> None:
        """Apply one change of `control`, running every callback under the lock.

        On a `BetterRobotError` the callbacks that ran see the previous value again, the
        control shows it and the browser shows the error.
        """
        with self._lock:
            if control.quiet:
                return

            value = control.handle.value
            done: list[Callable[[Any], None]] = []
            try:
                for _, callback in list(control.callbacks):
                    callback(value)
                    done.append(callback)
            except BetterRobotError as error:
                # Return the callbacks that ran, and the control, to the last value.
                if control.value is not None:
                    control.quiet = True
                    try:
                        for callback in done:
                            callback(control.value)
                        control.handle.value = control.value
                    finally:
                        control.quiet = False

                # Notify the client that made the change, or every client when the
                # change names none.
                client = None if event is None else event.client
                clients = (
                    [client]
                    if client is not None
                    else list(self._server.get_clients().values())
                )
                for each in clients:
                    each.add_notification(
                        control.handle.label,
                        str(error),
                        color="red",
                        auto_close_seconds=8.0,
                    )
                return

            control.value = value
