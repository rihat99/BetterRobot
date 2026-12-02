"""Gizmo pose round trip and picking math."""

from __future__ import annotations

import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

from better_robot.viewer import PointsLayer
from better_robot.viewer.tools import (
    CameraFrustum,
    PoseGizmo,
    nearest_on_ray,
    project,
    ray_hit,
    vertices_in_rect,
    vertices_in_sphere,
)
from better_robot.viewer.viewer import Viewer

from better_robot.exceptions import ShapeError, UnknownNameError
from better_robot.testing import FakeServer


def test_gizmo_reports_poses_in_xyzw_order_and_fires_callbacks() -> None:
    server = FakeServer()
    viewer = Viewer(server=server)
    seen: list[np.ndarray] = []
    gizmo = PoseGizmo(
        viewer,
        "target",
        pose=[1.0, 2.0, 3.0, 0.0, 0.0, 1.0, 0.0],
        on_change=seen.append,
    )
    handle = server.scene.nodes["/tools/target"]
    np.testing.assert_allclose(handle.props["wxyz"], [0.0, 0.0, 0.0, 1.0])

    # A drag reaches the callback as an xyzw pose.
    handle.position = np.array([4.0, 5.0, 6.0])
    handle.wxyz = np.array([1.0, 0.0, 0.0, 0.0])
    handle.fire()
    assert gizmo.wait(timeout=5.0)
    np.testing.assert_allclose(seen[-1], [4.0, 5.0, 6.0, 0.0, 0.0, 0.0, 1.0])

    # A pose set from code reaches the handle as wxyz.
    gizmo.pose = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]
    np.testing.assert_allclose(handle.wxyz, [0.0, 1.0, 0.0, 0.0])

    # A pose of another shape is refused; the setter took any shape.
    with pytest.raises(ShapeError, match=r"pose must be \(7,\)"):
        gizmo.pose = [1.0, 2.0, 3.0]
    np.testing.assert_allclose(handle.position, [0.0, 0.0, 0.0])


def test_one_drag_reaches_the_gizmo_once() -> None:
    server = FakeServer()
    seen: list[np.ndarray] = []
    gizmo = PoseGizmo(
        Viewer(server=server),
        "once",
        pose=[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
        on_change=seen.append,
    )
    handle = server.scene.nodes["/tools/once"]
    handle.position, handle.wxyz = np.zeros(3), np.array([1.0, 0.0, 0.0, 0.0])

    # viser's on_update already fires on the drag's end phase.
    assert len(handle.callbacks) == 1
    handle.fire()
    assert gizmo.wait(timeout=5.0) and len(seen) == 1
    gizmo.remove()


def test_a_failing_gizmo_callback_stops_the_worker_and_raises_on_wait(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reported: list[BaseException] = []
    monkeypatch.setattr(
        threading, "excepthook", lambda hook: reported.append(hook.exc_value)
    )

    def broken(pose: np.ndarray) -> None:
        raise ArithmeticError("IK diverged")

    server = FakeServer()
    gizmo = PoseGizmo(
        Viewer(server=server),
        "target",
        pose=[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
        on_change=broken,
    )
    handle = server.scene.nodes["/tools/target"]
    handle.position, handle.wxyz = np.zeros(3), np.array([1.0, 0.0, 0.0, 0.0])
    handle.fire()

    # The gizmo stays stopped: every wait raises.
    for _ in range(2):
        with pytest.raises(ArithmeticError, match="IK diverged"):
            gizmo.wait(timeout=5.0)

    # The error is printed by the default hook, not swallowed.
    assert [type(error) for error in reported] == [ArithmeticError]


def test_remove_finishes_the_running_callback_drops_the_pending_pose_and_releases_waiters() -> (  # noqa: E501
    None
):
    server = FakeServer()
    running = threading.Event()
    release = threading.Event()
    calls = []

    def slow(pose: np.ndarray) -> None:
        running.set()
        release.wait(5.0)
        calls.append(pose)

    gizmo = PoseGizmo(
        Viewer(server=server),
        "removed",
        pose=[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
        on_change=slow,
    )
    handle = server.scene.nodes["/tools/removed"]
    handle.position, handle.wxyz = np.zeros(3), np.array([1.0, 0.0, 0.0, 0.0])

    # One callback runs, and a second pose waits behind it.
    handle.fire()
    assert running.wait(5.0)
    handle.fire()

    # A wait with no timeout returns once the gizmo is removed.
    waiter = threading.Thread(target=gizmo.wait, daemon=True)
    waiter.start()
    threading.Timer(0.1, release.set).start()
    gizmo.remove()

    # The running callback finished before remove returned; the pending pose was
    # dropped.
    assert len(calls) == 1
    waiter.join(5.0)
    assert not waiter.is_alive()

    # A late drag reaches no one.
    handle.fire()
    assert gizmo.wait(timeout=5.0) and len(calls) == 1
    assert not any(thread.name == "gizmo:removed" for thread in threading.enumerate())


def test_gizmo_drops_stale_poses_and_calls_back_off_the_caller_thread() -> None:
    server = FakeServer()
    viewer = Viewer(server=server)
    seen: list[tuple[np.ndarray, threading.Thread]] = []

    def slow(pose: np.ndarray) -> None:
        time.sleep(0.05)
        seen.append((pose, threading.current_thread()))

    gizmo = PoseGizmo(
        viewer, "target", pose=[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0], on_change=slow
    )
    handle = server.scene.nodes["/tools/target"]
    handle.wxyz = np.array([1.0, 0.0, 0.0, 0.0])

    # 50 drags reach the slow callback as a few poses, the last one among them.
    for step in range(50):
        handle.position = np.array([float(step), 0.0, 0.0])
        handle.fire()
    assert gizmo.wait(timeout=5.0)
    assert 1 <= len(seen) <= 4
    np.testing.assert_allclose(seen[-1][0][:3], [49.0, 0.0, 0.0])
    assert all(thread is not threading.main_thread() for _, thread in seen)
    gizmo.remove()


def test_ray_hit_sphere_and_rect_selection() -> None:
    vertices = np.array(
        [[0.0, 0.0, 1.0], [1.0, 0.0, 1.0], [0.0, 1.0, 1.0], [-5.0, 5.0, 5.0]]
    )
    faces = np.array([[0, 1, 2]])

    # A ray hits the triangle in front of its origin.
    hit = ray_hit(
        np.array([0.2, 0.2, -1.0]),
        np.array([0.0, 0.0, 1.0]),
        vertices=vertices,
        faces=faces,
    )
    assert hit is not None
    np.testing.assert_allclose(hit[0], [0.2, 0.2, 1.0])
    assert hit[1] == 0

    # A ray that starts past the triangle misses it.
    assert (
        ray_hit(
            np.array([0.2, 0.2, 2.0]),
            np.array([0.0, 0.0, 1.0]),
            vertices=vertices,
            faces=faces,
        )
        is None
    )

    # A sphere of radius 1.5 at the origin holds the first three vertices.
    assert vertices_in_sphere(vertices, np.zeros(3), radius=1.5).tolist() == [0, 1, 2]

    # Scale-free: a triangle of 5e-5 m edges (a fine scan mesh) is hit as its 1 m copy
    # is.
    small = ray_hit(
        np.array([1e-5, 1e-5, -1.0]),
        np.array([0.0, 0.0, 1.0]),
        vertices=5e-5 * vertices,
        faces=faces,
    )
    assert small is not None
    np.testing.assert_allclose(small[0], [1e-5, 1e-5, 5e-5])

    # A zero-area triangle is never hit.
    flat = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 1.0], [2.0, 0.0, 1.0]])
    assert (
        ray_hit(
            np.array([1.0, 0.0, -1.0]),
            np.array([0.0, 0.0, 1.0]),
            vertices=flat,
            faces=faces,
        )
        is None
    )

    # Camera at the origin looking down +z (identity orientation): the triangle sits in
    # front, the far vertex off-centre.
    camera = CameraFrustum(
        np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]), fov=np.pi / 2, aspect=1.0
    )
    screen, depth = project(vertices, camera)
    np.testing.assert_allclose(screen[0], [0.5, 0.5])
    np.testing.assert_allclose(screen[1], [1.0, 0.5])
    assert (depth > 0).all()

    # A marquee around the image centre selects the first three vertices only.
    assert vertices_in_rect(
        vertices, camera, rect_min=np.array([0.4, 0.4]), rect_max=np.array([1.0, 1.0])
    ).tolist() == [0, 1, 2]


def test_a_camera_frustum_is_a_pose_in_the_library_order_also_from_a_browser_camera() -> (  # noqa: E501
    None
):
    """A frustum from a browser camera holds its pose in the library order.

    viser's camera is scalar-first `wxyz`; the frustum holds
    `[x, y, z, qx, qy, qz, qw]` like every pose.
    """
    # The browser camera turns +z to +x.
    half = np.sqrt(0.5)
    browser = SimpleNamespace(
        position=(1.0, 2.0, 3.0), wxyz=(half, 0.0, half, 0.0), fov=1.0, aspect=1.5
    )
    camera = CameraFrustum.from_camera(browser)
    np.testing.assert_allclose(camera.pose, [1.0, 2.0, 3.0, 0.0, half, 0.0, half])

    # A point two metres straight ahead projects to the image centre.
    screen, depth = project(np.array([[3.0, 2.0, 3.0]]), camera)
    np.testing.assert_allclose(screen, [[0.5, 0.5]], atol=1e-12)
    np.testing.assert_allclose(depth, [2.0])

    assert repr(camera) == (
        "CameraFrustum(pose=[1.0, 2.0, 3.0, 0.0, 0.707, 0.0, 0.707], "
        "fov=1.000, aspect=1.500)"
    )
    with pytest.raises(ShapeError, match=r"pose must be \(7,\)"):
        CameraFrustum(np.zeros(4), fov=1.0, aspect=1.0)


def test_picking_on_a_placed_tag_takes_the_viewer_pose_of_that_tag() -> None:
    """Picking functions given a tag's viewer pose pick on the layer as drawn.

    A world click ray at vertex 0 as drawn, on a layer whose tag is turned a quarter
    about +z, picked vertex 1 from the layer's own arrays.
    """
    viewer = Viewer(server=FakeServer(), ground=False)
    turn = [0.0, 0.0, np.sin(np.pi / 4), np.cos(np.pi / 4)]
    cloud = PointsLayer("p", np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]))
    layer = viewer.add(cloud, pose=[0.0, 0.0, 0.0, *turn])
    pose = viewer.pose("p")
    np.testing.assert_allclose(pose, [0.0, 0.0, 0.0, *turn])

    # `drawn` is where vertex 0 appears in the world. Without the pose the ray picks
    # vertex 1, the bug's pick.
    drawn = np.array([0.0, 1.0, 0.0])
    origin = np.array([0.0, 1.0, 5.0])
    assert (
        nearest_on_ray(layer.points[0], origin, direction=drawn - origin, radius=0.05)
        == 1
    )

    # With the pose it picks vertex 0.
    assert (
        nearest_on_ray(
            layer.points[0], origin, direction=drawn - origin, radius=0.05, pose=pose
        )
        == 0
    )

    # A triangle on the plane x = 1 of the layer, drawn on the plane y = 1; a ray
    # along -y meets it only when placed. The hit is the point in the world.
    triangle = np.array([[1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [1.0, 0.0, 1.0]])
    faces = np.array([[0, 1, 2]])
    start = np.array([-0.5, 3.0, 0.2])
    down = np.array([0.0, -1.0, 0.0])
    assert ray_hit(start, down, vertices=triangle, faces=faces) is None
    hit = ray_hit(start, down, vertices=triangle, faces=faces, pose=pose)
    assert hit is not None and hit[1] == 0
    np.testing.assert_allclose(hit[0], [-0.5, 1.0, 0.2], atol=1e-12)

    assert vertices_in_sphere(
        layer.points[0], drawn, radius=0.1, pose=pose
    ).tolist() == [0]

    # A camera that looks at +z sees vertex 0 at the image centre.
    camera = CameraFrustum(
        np.array([0.0, 1.0, -2.0, 0.0, 0.0, 0.0, 1.0]), fov=np.pi / 4, aspect=1.0
    )
    screen = project(layer.points[0], camera, pose=pose)[0]
    np.testing.assert_allclose(screen[0], [0.5, 0.5], atol=1e-12)
    centre = np.array([0.45, 0.45]), np.array([0.55, 0.55])
    assert vertices_in_rect(
        layer.points[0], camera, rect_min=centre[0], rect_max=centre[1], pose=pose
    ).tolist() == [0]

    # A tag never placed has the identity pose.
    unplaced = PointsLayer("q", np.zeros((1, 3)))
    viewer.add(unplaced)
    np.testing.assert_allclose(viewer.pose("q"), [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0])

    with pytest.raises(UnknownNameError):
        viewer.pose("nowhere")
    with pytest.raises(ShapeError, match=r"pose must be \(7,\)"):
        nearest_on_ray(
            layer.points[0],
            origin,
            direction=drawn - origin,
            radius=0.05,
            pose=np.zeros(3),
        )
