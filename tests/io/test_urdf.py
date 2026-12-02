"""Tests for the URDF parser and `br.load()` with URDF files.

Checks:
 - `br.load("panda.urdf")` returns a `Model` with the Panda's coordinates, its finger
   mimic folded into one.
 - `br.load("g1.urdf", root_joint=br.model.JointFreeFlyer())` returns a `Model` whose
   `nq` is 7 + 29 = 36.
"""

from __future__ import annotations

import pinocchio as pin
import pytest
import torch

from better_robot.io import load
from better_robot.io.parser_urdf import parse_urdf
from better_robot.model.joints import JointFreeFlyer
from tests.support.robots import g1_urdf, panda_urdf


# ── build_model integration tests ────────────────────────────────────────────


@pytest.fixture(scope="module")
def panda_model():
    """The Panda model, loaded once per module."""
    path = panda_urdf()
    return load(path)


@pytest.fixture(scope="module")
def panda_ir():
    """The Panda IR, parsed once per module."""
    path = panda_urdf()
    return parse_urdf(path)


def test_panda_nq(panda_model):
    """Panda exposes 7 arm + 1 source finger coordinate."""
    assert panda_model.nq == 8
    assert panda_model.nq_full == 9


def test_panda_identity_mimic_is_accepted_with_metadata(panda_model, panda_ir):
    """Each identity mimic keeps its metadata and has no reduced coordinate."""
    mimic_joints = [
        joint for joint in panda_ir.joints if joint.mimic_source is not None
    ]
    assert mimic_joints

    for joint in mimic_joints:
        assert joint.mimic_multiplier == 1.0
        assert joint.mimic_offset == 0.0

        joint_id = panda_model.joint_id(joint.name)
        source_id = panda_model.joint_id(joint.mimic_source)
        assert panda_model.mimic_source_ids[joint_id] == source_id
        assert panda_model.mimic_multipliers[joint_id] == pytest.approx(1.0)
        assert panda_model.mimic_offsets[joint_id] == pytest.approx(0.0)

        assert panda_model.nqs[joint_id] == 0
        assert panda_model.nvs[joint_id] == 0
        assert panda_model.nqs_full[joint_id] == 1
        assert panda_model.nvs_full[joint_id] == 1


# ── G1 floating-base tests ───────────────────────────────────────────────────


@pytest.fixture(scope="module")
def g1_model():
    """The G1 with a free-flyer root, loaded once per module."""
    path = g1_urdf()
    return load(path, root_joint=JointFreeFlyer())


@pytest.mark.parametrize(
    "attr, expected",
    [
        # 29 actuated joints + 7 free-flyer DOFs.
        pytest.param("nq", 36, id="nq"),
        # 29 actuated + 6 free-flyer velocity DOFs.
        pytest.param("nv", 35, id="nv"),
    ],
)
def test_g1_dims(g1_model, attr, expected):
    """The G1 with a free-flyer root has the expected nq and nv."""
    assert getattr(g1_model, attr) == expected


def test_inertia_is_rotated_from_inertial_frame_into_link_frame(tmp_path):
    """An inertial origin's rotation rotates the inertia, as in Pinocchio.

    An `<inertial><origin rpy=...>` rotates the inertia tensor (URDF spec, Pinocchio).
    """
    urdf = tmp_path / "r.urdf"
    urdf.write_text(
        '<robot name="r"><link name="base"/>'
        '<link name="l1"><inertial><origin xyz="0.1 0.2 0.3" rpy="0.3 -0.5 1.1"/>'
        '<mass value="2"/>'
        '<inertia ixx="1" ixy="0.1" ixz="0" iyy="2" iyz="0" izz="3"/>'
        "</inertial></link>"
        '<joint name="j1" type="revolute"><parent link="base"/><child link="l1"/>'
        '<axis xyz="0 0 1"/>'
        '<limit lower="-1" upper="1" effort="1" velocity="1"/></joint></robot>'
    )

    body = next(b for b in parse_urdf(urdf).bodies if b.name == "l1")
    pin_model = pin.buildModelFromUrdf(str(urdf))
    expected = torch.tensor(pin_model.inertias[1].inertia)
    torch.testing.assert_close(body.inertia.to(torch.float64), expected)
