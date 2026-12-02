"""Compile tests of the public forward kinematics.

A plain `torch.compile` of the public forward kinematics traces as one graph from a
cold plan and stores no plan. The opt-in quaternion check reads the full
configuration.
"""

from __future__ import annotations

import pytest
import torch

from better_robot import load
from better_robot.exceptions import QuaternionNormError
from better_robot.io import build_model
from better_robot.io.builder import ModelBuilder
from better_robot.kinematics import forward_kinematics, frame_jacobian
from better_robot.model import JointFreeFlyer, JointRevolute, JointSpherical, Model
from tests.support.robots import panda_urdf


def _free_flyer():
    """Build a one-body model on a free-flyer joint."""
    builder = ModelBuilder("free_flyer_compile")
    builder.add_body("base", mass=1.0)

    builder.add_joint(
        "floating",
        kind=JointFreeFlyer(),
        parent="world",
        child="base",
        origin=torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]),
    )
    return build_model(builder.finalize())


def test_free_flyer_fk_compiles_fullgraph_on_a_cold_plan():
    """Free-flyer FK compiles as one graph on a cold plan and matches eager.

    A fresh model's first call is the compiled one, so the FK plan is built inside the
    trace: no plan step may read a tensor value.
    """
    model = _free_flyer()
    torch._dynamo.reset()
    q = model.q_neutral.unsqueeze(0).expand(2, -1).clone()

    compiled = torch.compile(
        lambda q: forward_kinematics(model, q).joint_transforms, fullgraph=True
    )
    actual = compiled(q)
    torch.testing.assert_close(actual, forward_kinematics(model, q).joint_transforms)


def test_a_cold_compiled_call_under_inference_mode_leaves_autograd_working():
    """After a cold compiled call in inference mode, autograd still works.

    The graph's outputs take the caller's inference mode whatever the trace's own. So
    the FK, mimic and Jacobian plans a cold compiled call stored were inference tensors,
    and every later autograd call raised. It stores none.
    """
    model = load(panda_urdf(), dtype=torch.float64)
    q = model.q_neutral.expand(2, -1) + torch.tensor(
        [[0.1], [-0.2]], dtype=torch.float64
    )
    frame = model.frame_names[-1]

    def jacobian(model: Model, q: torch.Tensor) -> torch.Tensor:
        return frame_jacobian(model, forward_kinematics(model, q), frame=frame)

    torch._dynamo.reset()
    compiled = torch.compile(jacobian, backend="aot_eager", fullgraph=True)
    with torch.inference_mode():
        compiled(model, q)
    assert model._plans == {}, "a compiled call stored a plan"

    # A freshly loaded model gives the reference gradient.
    q = q.clone().requires_grad_()
    fresh_model = load(panda_urdf(), dtype=torch.float64)
    fresh_jacobian = jacobian(fresh_model, q)
    expected = torch.autograd.grad(fresh_jacobian.sum(), q)[0]

    eager_gradient = torch.autograd.grad(jacobian(model, q).sum(), q)[0]
    torch.testing.assert_close(eager_gradient, expected, rtol=0, atol=0)
    compiled_gradient = torch.autograd.grad(compiled(model, q).sum(), q)[0]
    torch.testing.assert_close(compiled_gradient, expected)


def test_quaternion_norm_check_reads_the_full_configuration():
    """The opt-in quaternion norm check reads the right columns after a mimic.

    A mimic joint before a spherical joint shifts the quaternion's public columns by
    one.
    """
    builder = ModelBuilder("mimic_then_ball")
    for name in ("base", "first", "second", "ball_link", "tip"):
        builder.add_body(name, mass=1.0)
    z = (0.0, 0.0, 1.0)
    y = (0.0, 1.0, 0.0)

    builder.add_joint(
        "source",
        kind=JointRevolute(axis=z),
        parent="base",
        child="first",
        lower=-2.0,
        upper=2.0,
    )

    builder.add_joint(
        "target",
        kind=JointRevolute(axis=z),
        parent="first",
        child="second",
        lower=-2.0,
        upper=2.0,
        mimic_source="source",
    )

    builder.add_joint("ball", kind=JointSpherical(), parent="second", child="ball_link")
    builder.add_joint(
        "wrist",
        kind=JointRevolute(axis=y),
        parent="ball_link",
        child="tip",
        lower=-2.0,
        upper=2.0,
    )

    model = build_model(builder.finalize(), dtype=torch.float64)
    assert (model.nq, model.nq_full) == (6, 7)  # q = [source, qx, qy, qz, qw, wrist]

    valid = torch.tensor([0.3, 0.0, 0.0, 0.0, 1.0, 0.7], dtype=torch.float64)
    forward_kinematics(model, valid, check_quaternion_norm=True)

    # Quaternion norm 1.22.
    off_norm = torch.tensor([0.3, 0.7, 0.0, 0.0, 1.0, 0.0], dtype=torch.float64)
    with pytest.raises(QuaternionNormError, match="quaternion norm"):
        forward_kinematics(model, off_norm, check_quaternion_norm=True)
