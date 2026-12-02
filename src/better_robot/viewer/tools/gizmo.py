"""`PoseGizmo`, a draggable SE(3) handle.

It reports poses in BetterRobot order, [x, y, z, qx, qy, qz, qw].
"""

from __future__ import annotations

import threading
from collections.abc import Callable
from typing import TYPE_CHECKING, final, override

import numpy as np

from ...exceptions import ShapeError

if TYPE_CHECKING:
    from ..viewer import Viewer


def _as_pose(pose: np.ndarray) -> np.ndarray:
    """Return `pose` as a float32 (7,) array.

    Raises:
        ShapeError: A `pose` of another shape.
    """
    pose = np.asarray(pose, dtype=np.float32)
    if pose.shape != (7,):
        raise ShapeError(
            f"pose must be (7,) = [x, y, z, qx, qy, qz, qw], got {pose.shape}"
        )
    return pose


@final
class PoseGizmo:
    """A draggable handle in the scene that reports its pose on drags.

    A pose is a (7,) array [x, y, z, qx, qy, qz, qw]. Tools are not layers: they hold
    the viewer and callbacks and sit outside the step loop.

    Callbacks run on one worker thread owned by the gizmo, never on viser's callback
    pool. A drag overwrites a single pending pose, and the worker handles only the
    newest one (latest wins), so a slow callback such as an IK solve never piles up
    behind the mouse. Releasing the handle (viser's end phase of `on_update`) queues
    a final call with the resting pose. `wait()` blocks until the worker is idle.

    A callback that raises stops the worker. Its traceback goes to
    `threading.excepthook` (printed by default), and every later `wait()` raises it.
    The worker is a daemon thread: it ends with `remove()` and never keeps the
    interpreter alive.

    Args:
        pose: (7,) initial pose of the handle.
        on_change: Called as `on_change(pose)` with the (7,) pose on drags, or None.
        scale: Handle size in metres (viser's default of 1 dwarfs a robot).
        translation: If False, leave only the rings that turn the pose, without the
            arrows and plane sliders that move it.
        on_top: If True, draw the handle in front of every mesh, for a joint inside a
            body.

    Raises:
        ShapeError: A `pose` that is not (7,), given here or set later.
    """

    def __init__(
        self,
        viewer: Viewer,
        name: str,
        *,
        pose: np.ndarray,
        on_change: Callable[[np.ndarray], None] | None = None,
        scale: float = 0.15,
        translation: bool = True,
        on_top: bool = False,
    ) -> None:
        pose = _as_pose(pose)
        self.name = name
        self.handle = viewer.server.scene.add_transform_controls(
            f"/tools/{name}",
            scale=scale,
            disable_sliders=not translation,
            disable_axes=not translation,
            depth_test=not on_top,
            position=pose[:3],
            wxyz=pose[[6, 3, 4, 5]],
        )

        self._callbacks: list[Callable[[np.ndarray], None]] = (
            [on_change] if on_change else []
        )
        self._condition = threading.Condition()
        self._pending: np.ndarray | None = None
        self._busy = False
        self._closed = False
        # What a callback raised; the worker stopped on it.
        self._error: BaseException | None = None

        self._worker = threading.Thread(
            target=self._run, name=f"gizmo:{name}", daemon=True
        )
        self._worker.start()
        # on_update also fires on the drag's end phase.
        self.handle.on_update(lambda _: self._submit())

    @override
    def __repr__(self) -> str:
        return f"PoseGizmo({self.name!r}, pose={np.round(self.pose, 3).tolist()})"

    @property
    def pose(self) -> np.ndarray:
        """The current (7,) pose, in [x, y, z, qx, qy, qz, qw] order."""
        wxyz = np.asarray(self.handle.wxyz, dtype=np.float32)
        position = np.asarray(self.handle.position, dtype=np.float32)
        return np.concatenate([position, wxyz[[1, 2, 3, 0]]])

    @pose.setter
    def pose(self, pose: np.ndarray) -> None:
        pose = _as_pose(pose)
        self.handle.position = pose[:3]
        self.handle.wxyz = pose[[6, 3, 4, 5]]

    def on_change(self, callback: Callable[[np.ndarray], None]) -> None:
        """Also call `callback` on drags, on the gizmo's worker thread.

        Args:
            callback: Called as `callback(pose)` with the (7,) pose.
        """
        self._callbacks.append(callback)

    def wait(self, timeout: float | None = None) -> bool:
        """Block until the worker is idle or the gizmo is removed.

        Idle means that no pose is pending or being handled.

        Args:
            timeout: Seconds to wait at most, or None to wait without a limit.

        Returns:
            False if `timeout` ran out, else True.

        Raises:
            BaseException: What a callback raised, on every call once the worker has
                stopped on it.
        """
        with self._condition:
            idle = self._condition.wait_for(
                lambda: not self._busy and (self._pending is None or self._closed),
                timeout,
            )
        if self._error is not None:
            raise self._error
        return idle

    def remove(self) -> None:
        """Remove the handle from the scene and stop the worker.

        A pending pose is dropped. A callback that is running finishes before `remove`
        returns, unless `remove` is called from a callback.
        """
        with self._condition:
            self._closed = True
            self._pending = None
            self._condition.notify_all()
        if threading.current_thread() is not self._worker:
            self._worker.join()
        self.handle.remove()

    def _submit(self) -> None:
        with self._condition:
            if not self._closed:
                self._pending = self.pose
                self._condition.notify_all()

    def _run(self) -> None:
        while True:
            # Take the newest pending pose, or end once the gizmo is removed.
            with self._condition:
                self._condition.wait_for(
                    lambda: self._pending is not None or self._closed
                )
                pose = self._pending
                # remove() clears the pending pose as it closes.
                if self._closed or pose is None:
                    return
                self._pending, self._busy = None, True

            # A callback that raises stops the worker, and wait() raises its error.
            try:
                for callback in self._callbacks:
                    callback(pose)
            except BaseException as error:
                with self._condition:
                    self._error, self._closed = error, True
                raise
            finally:
                with self._condition:
                    self._busy = False
                    self._condition.notify_all()
