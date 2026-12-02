"""`parse_urdf` raises `ModelError` naming the file and the faulty element."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from better_robot.exceptions import ModelError
from better_robot.io import ModelBuilder, build_model, load, load_geometry
from better_robot.io.parser_urdf import parse_urdf
from better_robot.testing import FakeServer
from better_robot.viewer import RobotVisual, Viewer
from better_robot.model import JointRevolute

from tests.support.robots import panda_urdf

TWO_LINKS = '<robot name="r"><link name="base"/><link name="tip"/>{joint}</robot>'


def _write(tmp_path: Path, text: str) -> Path:
    """Write `text` to a URDF file under `tmp_path` and return its path."""
    path = tmp_path / "r.urdf"
    path.write_text(text)
    return path


def test_missing_file_names_the_path(tmp_path: Path) -> None:
    """A missing file raises `ModelError` that names its path."""
    path = tmp_path / "missing.urdf"

    with pytest.raises(ModelError, match=re.escape(str(path))):
        parse_urdf(path)


def test_empty_file_names_the_path(tmp_path: Path) -> None:
    """An empty file raises `ModelError` that names its path."""
    path = _write(tmp_path, "")

    with pytest.raises(ModelError, match=re.escape(str(path))):
        parse_urdf(path)


def test_unknown_parent_link_names_file_and_joint(tmp_path: Path) -> None:
    """An unknown parent link raises `ModelError` naming the file and joint."""
    joint = (
        '<joint name="j" type="fixed"><parent link="nowhere"/><child link="tip"/>'
        "</joint>"
    )
    path = _write(tmp_path, TWO_LINKS.format(joint=joint))

    with pytest.raises(
        ModelError, match=re.escape(f"{path}: <joint name='j'>: parent link 'nowhere'")
    ):
        parse_urdf(path)


def test_unknown_joint_type_names_file_and_joint(tmp_path: Path) -> None:
    """An unknown joint type raises `ModelError` that names the file and joint."""
    joint = (
        '<joint name="j" type="screw"><parent link="base"/><child link="tip"/></joint>'
    )
    path = _write(tmp_path, TWO_LINKS.format(joint=joint))

    with pytest.raises(
        ModelError, match=re.escape(f"{path}: <joint name='j'>: type 'screw'")
    ):
        parse_urdf(path)


def test_zero_axis_names_file_and_joint(tmp_path: Path) -> None:
    """A zero axis raises `ModelError` that names the file and joint."""
    joint = (
        '<joint name="j" type="revolute"><parent link="base"/><child link="tip"/>'
        '<axis xyz="0 0 0"/></joint>'
    )
    path = _write(tmp_path, TWO_LINKS.format(joint=joint))

    with pytest.raises(
        ModelError, match=re.escape(f"{path}: <joint name='j'>: <axis> is zero")
    ):
        parse_urdf(path)


@pytest.mark.parametrize("axis", ["1 0 0", "0 1 0", "0 0 -1"])
def test_a_planar_axis_other_than_z_names_file_and_joint(
    tmp_path: Path, axis: str
) -> None:
    """A planar `<axis>` other than z raises, and z or no `<axis>` loads.

    `JointPlanar` moves in the xy plane of its frame. An `<axis>` that asks for another
    plane raises, and z or no `<axis>` loads (both are Pinocchio's planar joint).
    """
    joint = (
        '<joint name="j" type="planar"><parent link="base"/><child link="tip"/>'
        "{axis}</joint>"
    )
    tilted = TWO_LINKS.format(joint=joint.format(axis=f'<axis xyz="{axis}"/>'))
    path = _write(tmp_path, tilted)

    with pytest.raises(
        ModelError,
        match=re.escape(
            f"{path}: <joint name='j'>: a planar joint moves in the xy plane"
        ),
    ):
        parse_urdf(path)

    for written in ('<axis xyz="0 0 2"/>', ""):
        loadable = TWO_LINKS.format(joint=joint.format(axis=written))
        parse_urdf(_write(tmp_path, loadable))

    # A <joint> nested in another element (a Gazebo extension) is not a URDF joint: its
    # <axis> is not the planar one's.
    gazebo = '<gazebo><joint name="j"><axis xyz="1 0 0"/></joint></gazebo>'
    with_gazebo = TWO_LINKS.format(joint=joint.format(axis="") + gazebo)
    parse_urdf(_write(tmp_path, with_gazebo))


def test_unsupported_shape_names_file_and_tag(tmp_path: Path) -> None:
    """An unsupported shape raises `ModelError` that names the file and tag."""
    visual = (
        '<visual><geometry><capsule radius="0.1" length="0.5"/></geometry></visual>'
    )
    path = _write(
        tmp_path, f'<robot name="r"><link name="base">{visual}</link></robot>'
    )

    with pytest.raises(
        ModelError, match=re.escape(f"{path}: ") + "Unknown tag: capsule"
    ):
        parse_urdf(path)


def test_unreadable_mesh_names_body_and_uri(tmp_path: Path) -> None:
    """A missing mesh raises `ModelError` at the draw, naming the body and uri.

    Mesh files are read where meshes are drawn, not at parse time.
    """
    visual = '<visual><geometry><mesh filename="missing.stl"/></geometry></visual>'
    path = _write(
        tmp_path, f'<robot name="r"><link name="base">{visual}</link></robot>'
    )
    model = load(path)

    with pytest.raises(
        ModelError,
        match=re.escape(
            f"body {model.body_id('base')}: mesh 'missing.stl' is not a file"
        ),
    ):
        viewer = Viewer(server=FakeServer(), ground=False)
        geometry = load_geometry(path, model)
        visual = RobotVisual(model, geometry=geometry, root=path)
        viewer.add(visual)


def test_a_two_component_axis_names_file_and_joint(tmp_path: Path) -> None:
    """A two-component axis raises `ModelError` that names the file and joint."""
    joint = (
        '<joint name="j" type="revolute"><parent link="base"/><child link="tip"/>'
        '<axis xyz="1 0"/></joint>'
    )
    path = _write(tmp_path, TWO_LINKS.format(joint=joint))

    with pytest.raises(
        ModelError,
        match=re.escape(f"{path}: <joint name='j'>: <axis> has 2 components"),
    ):
        parse_urdf(path)


@pytest.mark.parametrize(
    ("cut", "line"),
    [
        pytest.param(None, 1, id="unterminated_link"),
        pytest.param(0.8, None, id="panda_cut_at_80_percent"),
    ],
)
def test_malformed_xml_names_file_and_line(
    tmp_path: Path, cut: float | None, line: int | None
) -> None:
    """Malformed XML raises `ModelError` that names the file and the line.

    yourdfpy would recover these silently (the cut Panda loads with 7 of its 8
    coordinates).
    """
    text = (
        '<robot name="r"><link name="base">'
        if cut is None
        else panda_urdf().read_text()
    )
    if cut is not None:
        text = text[: int(len(text) * cut)]
        line = text.count("\n") + 1

    path = _write(tmp_path, text)

    with pytest.raises(
        ModelError, match=re.escape(f"{path}: not well-formed XML at line {line}")
    ):
        parse_urdf(path)


@pytest.mark.parametrize(
    ("body", "message"),
    [
        pytest.param(
            '<link name="tip"/><joint name="j" type="fixed"><parent link="base"/>'
            '<child link="tip"/></joint>',
            "two <link> elements are named 'tip'; rename one",
            id="duplicate_link",
        ),
        pytest.param(
            '<link name="end"/><joint name="j" type="fixed"><parent link="base"/>'
            '<child link="tip"/></joint>'
            '<joint name="j" type="fixed"><parent link="tip"/><child link="end"/>'
            "</joint>",
            "two <joint> elements are named 'j'; rename one",
            id="duplicate_joint",
        ),
    ],
)
def test_a_description_that_is_not_one_tree_names_the_culprit(
    tmp_path: Path, body: str, message: str
) -> None:
    """A duplicate link or joint name raises `ModelError` with its message."""
    path = _write(tmp_path, TWO_LINKS.format(joint=body))

    with pytest.raises(ModelError, match=re.escape(f"{path}: {message}")):
        parse_urdf(path)


@pytest.mark.parametrize(
    ("links", "found"),
    [
        (("base", "tip", "stray"), "['base', 'stray']"),
        (("stray", "base", "tip"), "['stray', 'base']"),
        # A "world" link is the universe only when a joint leaves it.
        (("world", "base", "tip"), "['world', 'base']"),
    ],
)
def test_a_stray_link_is_named_wherever_the_file_lists_it(
    tmp_path: Path, links: tuple[str, ...], found: str
) -> None:
    """A stray link raises `ModelError` that names the file and both roots.

    A link no joint moves besides the root fails the build, and `load` names the file
    although `build_model`, which owns the one-tree check, never sees it.
    """
    joint = (
        '<joint name="j" type="fixed"><parent link="base"/><child link="tip"/></joint>'
    )
    elements = "".join(f'<link name="{link}"/>' for link in links)
    path = _write(tmp_path, f'<robot name="r">{elements}{joint}</robot>')

    with pytest.raises(
        ModelError,
        match=re.escape(
            f"{path}: expected exactly one root body (a body no joint moves), "
            f"found 2: {found}"
        ),
    ):
        load(path)


def test_lower_above_upper_raises_in_the_limits_stage(tmp_path: Path) -> None:
    """Swapped limits raise one `ModelError` from a URDF and from the builder."""
    limit = '<limit lower="1" upper="-1" velocity="1" effort="1"/>'
    joint = (
        '<joint name="j" type="revolute"><parent link="base"/><child link="tip"/>'
        f'<axis xyz="0 0 1"/>{limit}</joint>'
    )
    message = re.escape("joint 'j': lower limit 1.0 > upper limit -1.0; swap them")

    with pytest.raises(ModelError, match=message):
        load(_write(tmp_path, TWO_LINKS.format(joint=joint)))

    builder = ModelBuilder("r")
    builder.add_body("base")
    builder.add_body("tip")
    builder.add_joint(
        "j",
        kind=JointRevolute(axis=(0.0, 0.0, 1.0)),
        parent="base",
        child="tip",
        lower=1.0,
        upper=-1.0,
    )

    with pytest.raises(ModelError, match=message):
        build_model(builder.finalize())
