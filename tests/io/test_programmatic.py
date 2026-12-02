"""`ModelBuilder`: the IR it emits and the errors it raises."""

from __future__ import annotations

import math

import pytest
import torch

from better_robot.exceptions import ModelError, UnknownNameError
from better_robot.io import build_model
from better_robot.io.ir import IRModel, IRShape
from better_robot.io.builder import ModelBuilder
from better_robot.lie import se3
from better_robot.model.geometry import Sphere
from better_robot.model.joints import JointFixed, JointRevolute


def _simple_arm() -> IRModel:
    """Build a two-body arm with one revolute joint."""
    b = ModelBuilder("test_arm")
    b.add_body("base", mass=0.0)
    b.add_body("link1", mass=1.0)

    b.add_joint(
        "j1",
        kind=JointRevolute(axis=(1.0, 0.0, 0.0)),
        parent="base",
        child="link1",
        origin=torch.tensor([0.0, 0.0, 0.1, 0.0, 0.0, 0.0, 1.0]),
        lower=-math.pi,
        upper=math.pi,
    )
    return b.finalize()


def test_finalize_emits_the_bodies_and_joints():
    """The IR holds both bodies and the joint with its parent, child and kind."""
    ir = _simple_arm()
    assert len(ir.bodies) == 2
    assert len(ir.joints) == 1

    j = ir.joints[0]
    assert j.parent_body == "base"
    assert j.child_body == "link1"
    assert j.joint == JointRevolute(axis=(1.0, 0.0, 0.0))


def _add_base_link1_and_j1(b):
    """Add the bodies `base` and `link1` and the revolute `j1` between them."""
    b.add_body("base")
    b.add_body("link1")
    b.add_joint(
        "j1",
        kind=JointRevolute(axis=(0.0, 0.0, 1.0)),
        parent="base",
        child="link1",
        origin=se3.identity(),
    )


@pytest.mark.parametrize(
    ("setup", "action", "match"),
    [
        pytest.param(
            lambda b: b.add_body("base"),
            lambda b: b.add_body("base"),
            "already exists",
            id="duplicate_body",
        ),
        pytest.param(
            _add_base_link1_and_j1,
            lambda b: b.add_joint(
                "j1",
                kind=JointRevolute(axis=(0.0, 0.0, 1.0)),
                parent="base",
                child="link1",
                origin=se3.identity(),
            ),
            "already exists",
            id="duplicate_joint",
        ),
        # No joints, so two root candidates.
        pytest.param(
            lambda b: (b.add_body("a"), b.add_body("b")),
            lambda b: build_model(b.finalize()),
            "root body",
            id="multiple_root_bodies",
        ),
    ],
)
def test_builder_invalid_structure_raises(setup, action, match):
    """An invalid structure raises `ModelError` with its message."""
    b = ModelBuilder("x")
    setup(b)
    with pytest.raises(ModelError, match=match):
        action(b)


def test_add_shape():
    """Shapes reach the IR with their flag, and an unknown body raises."""
    b = ModelBuilder("x")
    b.add_body("base")
    b.add_body("link1")
    b.add_joint(
        "j1", kind=JointFixed(), parent="base", child="link1", origin=se3.identity()
    )

    sphere = Sphere(radius=0.05, placement=(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0))
    b.add_shape("link1", sphere)
    b.add_shape("base", sphere, collision=False)
    assert b.finalize().shapes == [
        IRShape(body="link1", shape=sphere, collision=True),
        IRShape(body="base", shape=sphere, collision=False),
    ]

    with pytest.raises(UnknownNameError, match="'link2'"):
        b.add_shape("link2", sphere)
