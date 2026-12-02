"""C-DIFF-1: public kinematics and dynamics are differentiable.

Gradients reach `q` and the model tensors through every public kinematics and dynamics
function, and equal float64 central differences on the free-flyer G1.

The derivatives that Pinocchio computes analytically (RNEA, ABA, `integrate`,
`difference`, the centre of mass in `q`) are compared with it in
`tests/parity/pinocchio/test_joint_kinds_match_pinocchio.py`.
"""

from __future__ import annotations

from collections.abc import Callable

import pytest
import torch

import better_robot as br
from better_robot.dynamics import center_of_mass
from tests.support.robots import g1_urdf, panda_urdf


# `gradcheck` tolerances (`atol = rtol`) for steps of 1e-6 in float64. Measured
# passing: 1e-11 for the mass matrix and the kinematics, 1e-10 for RNEA and the
# centroidal quantities, 1e-7 for ABA, whose mass matrix has condition number 1e5 on
# the G1.
DIFFERENCE_TOLERANCE = 1e-8
ABA_DIFFERENCE_TOLERANCE = 1e-6


@pytest.fixture(scope="module")
def panda():
    """The Panda model in float64, loaded once for the module."""
    return br.load(panda_urdf(), dtype=torch.float64)


@pytest.fixture(scope="module")
def g1():
    """The G1 model with a free-flyer root in float64, loaded once."""
    return br.load(g1_urdf(), root_joint=br.model.JointFreeFlyer(), dtype=torch.float64)


def _g1_configuration(model) -> torch.Tensor:
    """Draw a random G1 configuration whose base quaternion has `qw < 0`."""
    q = model.random_configuration(generator=torch.Generator().manual_seed(0))
    quaternion = torch.tensor([0.3, -0.5, 0.1, -0.8], dtype=q.dtype)
    q[3:7] = quaternion / quaternion.norm()
    return q


def _configuration(model) -> torch.Tensor:
    """Return a Panda configuration near its neutral one."""
    q = model.q_neutral.clone()
    # Panda joint 4's interval excludes the nominal zero.
    q[3] = -1.0
    q[-1] = 0.02
    return q


def _hand_frame(model) -> int:
    """Return the id of the Panda's hand frame, by the first name it has."""
    for name in ("panda_hand", "panda_link8", "panda_link7"):
        if name in model.frame_names:
            return model.frame_id(name)
    raise AssertionError("Panda hand frame is missing")


def _flatten(*outputs: torch.Tensor) -> torch.Tensor:
    """Concatenate the flattened outputs into one vector."""
    return torch.cat(tuple(output.reshape(-1) for output in outputs))


def _assert_gradients(output: torch.Tensor, *inputs: torch.Tensor) -> None:
    """Assert a finite, nonzero gradient of `output` for each input.

    The gradient is that of a weighted sum of the entries of `output`.
    """
    weights = torch.linspace(
        0.5, 1.5, output.numel(), dtype=output.dtype, device=output.device
    )

    gradients = torch.autograd.grad((output.reshape(-1) * weights).sum(), inputs)
    for gradient in gradients:
        assert torch.isfinite(gradient).all()
        assert gradient.norm() > 0.0


def _placement_model(model):
    """Add a zero offset that requires grad to the joint placements.

    Returns:
        The new model and the offset.
    """
    delta = torch.zeros_like(model.joint_placements, requires_grad=True)
    return model.with_values(joint_placements=model.joint_placements + delta), delta


def _inertia_model(model):
    """Add a zero offset that requires grad to the body inertias.

    Returns:
        The new model and the offset.
    """
    delta = torch.zeros_like(model.body_inertias, requires_grad=True)
    return model.with_values(body_inertias=model.body_inertias + delta), delta


def test_workspace_fk_and_public_jacobians_reach_q_and_model_values(panda) -> None:
    """Gradients reach `q` and the joint placements through FK and Jacobians."""
    q = _configuration(panda).requires_grad_()
    model, placements = _placement_model(panda)

    state = br.forward_kinematics(model, q)
    frame = br.frame_jacobian(model, state, frame=_hand_frame(model))
    joint = br.joint_jacobian(model, state, joint=model.njoints - 1, reference="world")
    outputs = _flatten(state.joint_poses, state.frame_poses, frame, joint)
    _assert_gradients(outputs, q, placements)


def test_frame_jacobian_reaches_q_and_model_values(panda) -> None:
    """The frame Jacobian's gradient reaches `q` and both kinds of placement."""
    q = _configuration(panda).requires_grad_()
    model, joint_placements = _placement_model(panda)
    frame_placements = torch.zeros_like(model.frame_placements, requires_grad=True)
    model = model.with_values(
        frame_placements=model.frame_placements + frame_placements
    )

    state = br.forward_kinematics(model, q)
    jacobian = br.frame_jacobian(model, state, frame=_hand_frame(model))
    _assert_gradients(jacobian, q, joint_placements, frame_placements)


def _dynamics_inputs(model) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return a fixed velocity, acceleration and torque for `model`."""
    velocity = torch.linspace(0.03, 0.15, model.nv, dtype=model.q_neutral.dtype)
    acceleration = torch.linspace(-0.07, 0.11, model.nv, dtype=velocity.dtype)
    torque = torch.linspace(0.1, 0.3, model.nv, dtype=velocity.dtype)
    return velocity, acceleration, torque


def _rnea(model, q, velocity, acceleration, _torque) -> torch.Tensor:
    state = br.forward_kinematics(model, q)
    return br.inverse_dynamics(model, state, v=velocity, a=acceleration)


def _aba(model, q, velocity, _acceleration, torque) -> torch.Tensor:
    state = br.forward_kinematics(model, q)
    return br.forward_dynamics(model, state, v=velocity, tau=torque)


def _crba(model, q, _velocity, _acceleration, _torque) -> torch.Tensor:
    return br.mass_matrix(model, br.forward_kinematics(model, q))


def _centroidal_map(model, q, _velocity, _acceleration, _torque) -> torch.Tensor:
    return br.dynamics.centroidal_map(model, br.forward_kinematics(model, q))


def _centroidal_momentum(model, q, velocity, _acceleration, _torque) -> torch.Tensor:
    state = br.forward_kinematics(model, q)
    return br.dynamics.centroidal_momentum(model, state, v=velocity)


def _center_of_mass(model, q, _velocity, _acceleration, _torque) -> torch.Tensor:
    return center_of_mass(model, br.forward_kinematics(model, q))


@pytest.mark.parametrize(
    "entry",
    (_rnea, _aba, _crba, _centroidal_map, _centroidal_momentum, _center_of_mass),
)
def test_public_dynamics_reaches_q_and_body_inertias(
    panda,
    entry: Callable,
) -> None:
    """Gradients of each dynamics entry reach `q` and the body inertias."""
    q = _configuration(panda).requires_grad_()
    model, inertias = _inertia_model(panda)
    velocity, acceleration, torque = _dynamics_inputs(model)
    _assert_gradients(entry(model, q, velocity, acceleration, torque), q, inertias)


@pytest.mark.parametrize(
    "entry",
    (_rnea, _aba, _crba, _centroidal_map, _centroidal_momentum, _center_of_mass),
)
def test_public_dynamics_gradients_match_central_differences(
    g1, entry: Callable
) -> None:
    """Dynamics gradients match central differences on the G1.

    Gradients through `q` (stepped as `q ⊕ δ`) and the body inertias against
    `gradcheck`'s central differences, in fast mode: one random direction per input
    and output.
    """
    q = _g1_configuration(g1)
    velocity, acceleration, torque = _dynamics_inputs(g1)

    def function(step: torch.Tensor, inertias: torch.Tensor) -> torch.Tensor:
        model = g1.with_values(body_inertias=g1.body_inertias + inertias)
        stepped = br.kinematics.integrate(model, q, step)
        return entry(model, stepped, velocity, acceleration, torque)

    step = torch.zeros(g1.nv, dtype=torch.float64, requires_grad=True)
    inertias = torch.zeros_like(g1.body_inertias, requires_grad=True)
    tolerance = ABA_DIFFERENCE_TOLERANCE if entry is _aba else DIFFERENCE_TOLERANCE
    assert torch.autograd.gradcheck(
        function,
        (step, inertias),
        eps=1e-6,
        atol=tolerance,
        rtol=tolerance,
        fast_mode=True,
    )


def _poses(model, state, _forces) -> torch.Tensor:
    return _flatten(state.joint_poses, state.frame_poses)


def _frame_jacobian(model, state, _forces) -> torch.Tensor:
    return br.frame_jacobian(model, state, frame=model.frame_id("left_rubber_hand"))


def _joint_jacobian(model, state, _forces) -> torch.Tensor:
    return br.joint_jacobian(model, state, joint=model.njoints - 1, reference="world")


def _contact_wrenches(model, state, forces) -> torch.Tensor:
    return br.dynamics.contact_wrenches(
        model, state, forces=forces, frames=[model.frame_id("left_rubber_hand")]
    )


@pytest.mark.parametrize(
    "entry", (_poses, _frame_jacobian, _joint_jacobian, _contact_wrenches)
)
def test_public_kinematics_gradients_match_central_differences(
    g1, entry: Callable
) -> None:
    """Kinematics gradients match central differences on the G1.

    Gradients through `q` (stepped as `q ⊕ δ`), the joint and frame placements and
    contact forces against `gradcheck`'s central differences, in fast mode.
    """
    q = _g1_configuration(g1)

    def function(step, joint_placements, frame_placements, forces) -> torch.Tensor:
        model = g1.with_values(
            joint_placements=g1.joint_placements + joint_placements,
            frame_placements=g1.frame_placements + frame_placements,
        )
        stepped = br.kinematics.integrate(model, q, step)
        state = br.forward_kinematics(model, stepped)
        return entry(model, state, forces)

    inputs = (
        torch.zeros(g1.nv, dtype=torch.float64),
        torch.zeros_like(g1.joint_placements),
        torch.zeros_like(g1.frame_placements),
        torch.tensor([[1.0, -2.0, 3.0]], dtype=torch.float64),
    )
    inputs = tuple(tensor.requires_grad_() for tensor in inputs)
    tolerance = DIFFERENCE_TOLERANCE
    assert torch.autograd.gradcheck(
        function, inputs, eps=1e-6, atol=tolerance, rtol=tolerance, fast_mode=True
    )


def test_contact_wrenches_reach_q_forces_and_placements(panda) -> None:
    """Contact wrench gradients reach `q`, the forces and both placements."""
    q = _configuration(panda).requires_grad_()
    model, joint_placements = _placement_model(panda)
    frame_placements = torch.zeros_like(model.frame_placements, requires_grad=True)
    model = model.with_values(
        frame_placements=model.frame_placements + frame_placements
    )
    forces = torch.tensor([[1.0, -2.0, 3.0]], dtype=torch.float64, requires_grad=True)

    state = br.forward_kinematics(model, q)
    wrenches = br.dynamics.contact_wrenches(
        model, state, forces=forces, frames=[_hand_frame(model)]
    )
    _assert_gradients(wrenches, q, forces, joint_placements, frame_placements)


def test_integrate_and_difference_reach_q(panda) -> None:
    """Gradients of `integrate` and `difference` reach `q`."""
    step = torch.linspace(0.01, 0.04, panda.nv, dtype=torch.float64)

    q_integrate = _configuration(panda).requires_grad_()
    stepped = br.kinematics.integrate(panda, q_integrate, step)
    _assert_gradients(stepped, q_integrate)

    target = br.kinematics.integrate(panda, _configuration(panda), step)
    q_difference = _configuration(panda).requires_grad_()
    difference = br.kinematics.difference(panda, q_difference, target)
    _assert_gradients(difference, q_difference)
