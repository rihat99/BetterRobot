"""The stand-in server against viser.

Every method of `FakeServer` binds like viser's. Every attribute and method that the
viewer, or an app on it such as BetterHuman's studio, uses on a stand-in handle exists
on the viser class it stands for. A control reads back the value it was given.
"""

from __future__ import annotations

import inspect
from collections.abc import Callable
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import viser

import better_robot as br
from better_robot.testing import FakeServer
from better_robot.exceptions import ArgumentError
from better_robot.testing.fake_server import FakeClient, FakeGui, FakeScene
from better_robot.viewer import (
    DARK,
    ArrowsLayer,
    CameraLayer,
    FramesLayer,
    ImagePanel,
    LinesLayer,
    MeshLayer,
    MeshSpec,
    PlotPanel,
    PointsLayer,
    RigidMeshLayer,
    RobotVisual,
    SkeletonRecipe,
    SkinnedMeshLayer,
    SpheresLayer,
    Viewer,
)
from better_robot.viewer.tools import PoseGizmo
from tests.support.ports import free_port
from tests.support.robots import panda_urdf

# Methods that play the test or the browser, not viser: `control` finds a control, and
# `fire` sends an event.
STAND_IN_ONLY = {"control", "fire"}


def test_a_stand_in_handle_refuses_writes_after_remove() -> None:
    server = FakeServer()
    viewer = Viewer(server=server)
    viewer.add([PointsLayer("cloud", np.zeros((2, 4, 3)))], tags="a")
    cloud = server.scene.nodes["/a/cloud/points"]
    viewer.remove("a")
    with pytest.raises(
        AttributeError, match="'points': this PointCloudHandle was removed"
    ):
        cloud.points = np.ones((4, 3))


def test_a_stand_in_keeps_a_copy_of_each_array_it_is_sent_as_viser_does() -> None:
    """Editing a sent array changes the stand-in's node only at the next show.

    The stand-in kept the arrays it was sent by reference, so the array-rule test of
    test_core passed its points half with the push removed. viser serialises an array
    when it is sent.
    """
    server = FakeServer()
    viewer = Viewer(server=server, ground=False)
    cloud = viewer.add(PointsLayer("cloud", np.zeros((1, 4, 3), np.float32)))
    node = server.scene.nodes["/cloud/cloud/points"]

    # The layer's attribute: the array the add sent a slice of.
    cloud.points[0, :, 2] = 0.5
    assert (node.points[:, 2] == 0.0).all() and (
        node.props["points"][:, 2] == 0.0
    ).all()

    viewer.show()
    np.testing.assert_allclose(node.points[:, 2], 0.5)


def test_removing_a_pointer_callback_that_is_not_held_does_nothing_as_on_viser() -> (
    None
):
    scene = FakeServer().scene
    scene.on_click()(print)
    scene.on_rect_select()(repr)
    scene.remove_click_callback(repr)
    assert scene.pointers == [("click", print), ("rect-select", repr)]
    scene.remove_click_callback()
    assert scene.pointers == [("rect-select", repr)]


def test_a_value_set_from_code_runs_the_callbacks_as_on_viser() -> None:
    """Code setting a new value runs the callbacks with no client, as on viser.

    viser runs a control's callbacks at once when code sets a new value, with no
    client, and none for the value it holds. The stand-in ran none, which hid a
    `set_visible` that showed layers it was not asked to.
    """
    real = viser.ViserServer(host="127.0.0.1", port=free_port(), verbose=False)
    try:
        for gui in (real.gui, FakeServer().gui):
            calls: list[tuple[object, object]] = []
            box = gui.add_checkbox("Shown", initial_value=True)
            style = gui.add_dropdown(
                "Style", options=("meshes", "medium"), initial_value="meshes"
            )

            # Each callback records the value and the client it sees.
            for handle in (box, style):
                handle.on_update(
                    lambda event, handle=handle: calls.append(
                        (handle.value, event.client)
                    )
                )

            # The value a control holds runs no callback, and a new value runs them.
            box.value, style.value = True, "meshes"
            box.value, style.value = False, "medium"
            assert calls == [(False, None), ("medium", None)], type(gui).__name__
    finally:
        real.stop()


@pytest.mark.slow
@pytest.mark.parametrize(
    ("fake", "real"),
    [
        (FakeScene, viser.SceneApi),
        (FakeGui, viser.GuiApi),
        (FakeServer, viser.ViserServer),
        (FakeClient, viser.ClientHandle),
    ],
)
def test_every_stand_in_method_binds_like_viser(fake: type, real: type) -> None:
    methods = [
        name
        for name, member in vars(fake).items()
        if callable(member) and not name.startswith("_")
    ]
    assert methods

    for name in methods:
        if name in STAND_IN_ONLY:
            continue
        assert hasattr(real, name), (
            f"{fake.__name__}.{name} is not on viser's {real.__name__}"
        )
        _assert_binds_like(
            getattr(fake, name), getattr(real, name), f"{fake.__name__}.{name}"
        )


def test_the_stand_in_theme_takes_no_parameter_viser_deprecates() -> None:
    """The stand-in's configure_theme takes no control_layout parameter.

    `configure_theme(control_layout=)`, which viser 1.1 deprecates for the main panel's
    placement, stayed on the stand-in although the viewer never passes it.
    """
    assert "control_layout" not in inspect.signature(FakeGui.configure_theme).parameters


def _drive_the_sidebar(viewer: Viewer) -> None:
    """Drive each kind of sidebar control, and a refused change.

    A refused change turns into a notification: for every browser when code set the
    value, and for the one browser that made the choice otherwise.
    """

    def refuse(value: object) -> None:
        raise ArgumentError(f"cannot show {value}")

    sidebar, server = viewer.sidebar, viewer.server
    sidebar.dropdown(
        "Robot", "Style", options=("meshes", "medium"), value="meshes", on_change=refuse
    )
    sidebar.slider(
        "Robot", "Size", low=0.5, high=2.0, step=0.1, value=1.0, on_change=print
    )
    sidebar.checkbox("Robot", "Frames", value=False, on_change=print).value = True
    sidebar.button("Robot", "Reset", on_click=print).fire()

    # With a second browser, a value that code sets is refused: it goes back to
    # "meshes", and every browser shows a notification (the event has no client).
    style = server.gui.control("Style")
    server.clients[1] = FakeClient()
    style.value = "medium"
    assert (
        style.value == "meshes" and server.clients[0].notifications[0]["color"] == "red"
    )

    # Browser 1's choice, refused.
    style.fire(SimpleNamespace(client_id=1, client=server.clients[1], target=style))
    assert [len(client.notifications) for client in server.clients.values()] == [1, 2]

    # A robot joins the Robot section made above, and both its skeletons are built.
    model = br.load(panda_urdf())
    robot = RobotVisual(model, medium=SkeletonRecipe(limits=True), frames=True)
    viewer.add(robot).set_style("minimal")
    sidebar.remove("Robot")
    viewer.layers[1].redraw()
    viewer.set_theme(DARK)


def _assert_binds_like(
    fake: Callable[..., Any], real: Callable[..., Any], where: str
) -> None:
    """Assert each parameter of `fake` is one of `real`'s, with its default.

    A parameter that can be positional also sits at the same position.
    """
    # The parameters after self.
    fake_signature = inspect.signature(fake)
    ours = list(fake_signature.parameters.values())[1:]
    real_signature = inspect.signature(real)
    theirs = list(real_signature.parameters.values())[1:]
    by_name = {parameter.name: parameter for parameter in theirs}

    for index, parameter in enumerate(ours):
        twin = by_name.get(parameter.name)
        assert twin is not None, (
            f"{where}({parameter.name}=) is not a parameter of viser's"
        )
        assert parameter.default == twin.default, (
            f"{where}({parameter.name}=) default differs"
        )

        # A positional call must bind the same way.
        if parameter.kind is parameter.POSITIONAL_OR_KEYWORD:
            assert theirs[index] == twin, (
                f"{where}: {parameter.name} sits at another position"
            )


def test_the_controls_an_app_adds_read_back_their_initial_values() -> None:
    """Each control an app adds reads back its initial value.

    BetterHuman's studio builds its panel on these calls. A dropdown starts at its first
    option unless told otherwise, as on viser.
    """
    gui = FakeServer().gui

    assert gui.add_dropdown("Family", ("smpl", "mhr")).value == "smpl"
    assert (
        gui.add_dropdown(
            "Gender", ("neutral", "male"), initial_value="male", disabled=True
        ).value
        == "male"
    )

    assert (
        gui.add_slider(
            "LOD", min=0, max=2, step=1, initial_value=1, disabled=True
        ).value
        == 1
    )
    assert gui.add_text("Pose name", initial_value="pose").value == "pose"
    assert gui.add_number("Density", initial_value=985.0).value == 985.0
    assert gui.add_markdown("**smpl**").content == "**smpl**"


@pytest.mark.slow
def test_every_handle_attribute_and_method_the_viewer_uses_exists_on_viser() -> None:
    server = FakeServer()
    server.clients[0] = FakeClient()
    # The viewer's ground and the theme's backdrop are checked too.
    viewer = Viewer(server=server)

    # One layer of each kind over three steps.
    rng = np.random.default_rng(0)
    points = rng.normal(size=(3, 8, 3)).astype(np.float32)
    faces = np.array([[0, 1, 2], [2, 3, 4]])
    poses = np.tile(np.array([0, 0, 0, 0, 0, 0, 1.0], np.float32), (3, 4, 1))
    spec = MeshSpec(vertices=points[0], faces=faces, body=1, origin=poses[0, 0])
    layers = [
        PointsLayer("points", points),
        MeshLayer("mesh", points, faces=faces, opacity=0.5),
        RigidMeshLayer("rigid", [spec], body_poses=poses),
        FramesLayer("frames", poses),
        ArrowsLayer("arrows", points[:, :3], vectors=points[:, 3:6]),
        ArrowsLayer("solid", points[:, :3], vectors=points[:, 3:6], shaft_radius=0.01),
        SpheresLayer("spheres", points[:, :3], radii=np.full(3, 0.1)),
        SkinnedMeshLayer(
            "skinned",
            points[0],
            faces=faces,
            weights=rng.uniform(size=(8, 4)),
            bind_poses=poses[0],
            bone_poses=poses,
        ),
        CameraLayer(
            "camera",
            poses[:, 0],
            intrinsics=np.eye(3),
            size=(4, 4),
            image=np.zeros((3, 4, 4, 3), np.uint8),
        ),
        ImagePanel("image", np.zeros((3, 4, 4, 3), np.uint8)),
        PlotPanel("plot", rng.normal(size=(3, 2))),
        LinesLayer("lines", points.reshape(3, 4, 2, 3)),
        MeshLayer("painted", points[0], faces=faces, colors=rng.uniform(size=(8, 3))),
        MeshLayer("bands", points, faces=faces, colors=np.eye(3)[np.arange(8) % 2]),
        PointsLayer("ragged", [points[0], points[1, :2], points[2, :0]]),
    ]
    viewer.add(layers)
    viewer.add(
        [SpheresLayer("valid", points[:, :3], radii=np.full(3, 0.1))],
        tags="v",
        valid=np.ones((3, 3), bool),
    )

    # Play the layers: steps, opacity, visibility and a replacement.
    for step in range(3):
        viewer.show(step)
    for layer in (layers[1], layers[2], layers[6], layers[7]):
        layer.set_opacity(0.3)
    for layer in layers:
        viewer.set_visible(layer, False)
        viewer.set_visible(layer, True)
    viewer.replace(layers[0], PointsLayer("points2", points))

    _drive_the_sidebar(viewer)
    server.gui.control("Play").fire()
    server.gui.control("Step").fire()
    viewer.timeline.pause()
    gizmo = PoseGizmo(viewer, "target", pose=poses[0, 0])
    gizmo.pose = poses[1, 0]
    gizmo.remove()
    viewer.on_pointer("click", print)
    viewer.clear_pointer()
    viewer.aim()
    viewer.set_fps(10.0)
    viewer.remove("v")
    viewer.serve()

    # The GUI calls of an app built on the viewer (BetterHuman's studio).
    server.gui.add_dropdown(
        "Family", options=("smpl", "mhr"), initial_value="smpl"
    ).value = "mhr"
    server.gui.add_dropdown(
        "Gender", options=("neutral",), initial_value="neutral", disabled=True
    ).disabled = False
    server.gui.add_slider(
        "LOD", min=0, max=2, step=1, initial_value=0, disabled=False
    ).disabled = True
    server.gui.add_text("Pose name", initial_value="pose").value = "pose 2"
    server.gui.add_number("Density", initial_value=985.0).value = 1000.0
    server.gui.add_markdown("").content = "**smpl**"

    handles = [
        *server.scene.nodes.values(),
        *server.gui.controls,
        server.initial_camera,
        server.clients[0].camera,
    ]
    handles += [
        bone
        for handle in server.scene.nodes.values()
        for bone in handle.__dict__.get("bones", ())
    ]
    handles.append(server.gui.main_panel)

    # Each attribute written and each method called exists on viser's class.
    used = set()
    for handle in handles:
        real = getattr(viser, handle.kind)
        for attribute in handle.writes:
            used.add(f"{handle.kind}.{attribute}")
            assert any(
                attribute in vars(cls)
                or attribute in getattr(cls, "__annotations__", {})
                for cls in real.__mro__
            ), (
                f"the viewer writes {attribute!r} on a {handle.kind}, "
                "which viser's class lacks"
            )
        for method in handle.calls:
            used.add(f"{handle.kind}.{method}()")
            assert callable(getattr(real, method, None)), (
                f"the viewer calls {method}() on a {handle.kind}"
            )

    assert {
        "MeshSkinnedBoneHandle.wxyz",
        "GuiFolderHandle.__enter__()",
        "TransformControlsHandle.on_update()",
    } <= used
    assert "GuiMarkdownHandle.content" in used
    assert {"GuiDropdownHandle.disabled", "GuiSliderHandle.disabled"} <= used
