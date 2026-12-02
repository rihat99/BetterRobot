"""Configuration and dynamics parity on every joint manifold, batched, in float64, values and first derivatives.

Two free-flyer models: ``mixed`` (`conftest.mixed_both`: spherical, planar, unbounded revolute, revolute, prismatic,
helical and translation joints on two branches) and ``g1`` (the tracked G1, `conftest.g1_both`). Each call takes a
batch of four configurations (`conftest.sample_pinocchio_q`: every quaternion has ``qw < 0`` in two of them) with
random nonzero ``v``, ``a`` and ``tau``. Oracle: Pinocchio, one configuration at a time in its own layout, gathered
into BetterRobot's by ``perm_q`` and ``perm_v``; derivatives are its analytical ones (``dIntegrate``,
``dDifference``, ``computeRNEADerivatives``, ``computeABADerivatives``, ``jacobianCenterOfMass``) against autograd,
a configuration stepped along the tangent (``q ⊕ δ``) as Pinocchio does.

Every comparison is element-wise, ``|ours - pinocchio| <= tolerance * (1 + |pinocchio|)``, and both libraries round
in float64. Measured gaps at the test's seeds: values at most 1.2e-14 (RNEA), derivatives at most 1.1e-13
(``∂τ/∂q``), a margin of about 90 under ``TOLERANCE`` and ``DERIVATIVE_TOLERANCE``; over eight seeds (these and seven
others) 5.4e-14 and 1.6e-13. ABA solves with the mass matrix, whose condition number on the G1 (hands of a few grams)
is 1.3e5: its gap at the test's seeds is 2.8e-12 on accelerations up to 8e3 and 1.2e-9 on ``∂q̈/∂q`` up to 5e3, over
eight seeds 1.3e-11 and 2.4e-9, under ``ABA_TOLERANCE`` and ``ABA_DERIVATIVE_TOLERANCE``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pinocchio as pin
import pytest
import torch

from better_robot.dynamics import (
    center_of_mass,
    centroidal_map,
    centroidal_momentum,
    forward_dynamics,
    inverse_dynamics,
    mass_matrix,
)
from better_robot.kinematics import difference, forward_kinematics, integrate
from better_robot.model import JointFreeFlyer, JointSpherical, Model

from .conftest import sample_pinocchio_q


TOLERANCE = 1e-12
ABA_TOLERANCE = 1e-10
DERIVATIVE_TOLERANCE = 1e-11
ABA_DERIVATIVE_TOLERANCE = 1e-8


@dataclass(frozen=True)
class _Case:
    """A model in both libraries and a batch of inputs in Pinocchio's layout: ``q (4, nq)``, the rest ``(4, nv)``."""

    model: Model
    pin_model: pin.Model
    pin_data: pin.Data
    perm_q: np.ndarray
    perm_v: np.ndarray
    q: np.ndarray
    v: np.ndarray
    a: np.ndarray
    tau: np.ndarray

    def ours_q(self, q: np.ndarray) -> torch.Tensor:
        return torch.from_numpy(q[..., self.perm_q])

    def ours_v(self, v: np.ndarray) -> torch.Tensor:
        return torch.from_numpy(v[..., self.perm_v])

    def pinocchio(self, function, *inputs: np.ndarray) -> np.ndarray:
        """``function(pin_model, pin_data, *row)`` for each row of the inputs, copied out of ``pin_data``."""
        return np.stack(
            [
                np.array(function(self.pin_model, self.pin_data, *row))
                for row in zip(*inputs, strict=True)
            ]
        )


@pytest.fixture(params=["mixed", "g1"])
def case(request) -> _Case:
    model, pin_model, pin_data, perm_q, perm_v = request.getfixturevalue(
        f"{request.param}_both"
    )
    v, a, tau = np.random.default_rng(2).normal(size=(3, 4, pin_model.nv))
    return _Case(
        model,
        pin_model,
        pin_data,
        perm_q.numpy(),
        perm_v.numpy(),
        sample_pinocchio_q(pin_model, 4, seed=1),
        v,
        a,
        tau,
    )


def _assert_close(
    ours: torch.Tensor, expected: np.ndarray, tolerance: float, what: str
) -> None:
    error = float(
        (np.abs(ours.detach().numpy() - expected) / (1.0 + np.abs(expected))).max()
    )
    assert error <= tolerance, f"{what}: relative error {error:.2e} > {tolerance:.0e}"


def _symmetric(upper: np.ndarray) -> np.ndarray:
    """Pinocchio fills the upper triangle of ``(..., n, n)`` matrices; mirror it."""
    return np.triu(upper) + np.swapaxes(np.triu(upper, 1), -1, -2)


def test_integrate_matches_pinocchio(case: _Case) -> None:
    expected = np.stack(
        [
            pin.integrate(case.pin_model, q, v)
            for q, v in zip(case.q, case.v, strict=True)
        ]
    )
    expected = expected[:, case.perm_q]
    ours = integrate(case.model, case.ours_q(case.q), case.ours_v(case.v))
    # Pinocchio's free-flyer integrate turns the quaternion into the start's hemisphere, its spherical one does not;
    # BetterRobot returns q ⊗ exp(ω) for both, the negation of Pinocchio's free flyer when |ω| > π (row 0 of the
    # mixed model). Same rotation (the double cover), so the signs are aligned before comparing.
    for joint, start in zip(case.model.joints, case.model.idx_qs, strict=True):
        if isinstance(joint, (JointFreeFlyer, JointSpherical)):
            columns = (
                slice(start + 3, start + 7)
                if isinstance(joint, JointFreeFlyer)
                else slice(start, start + 4)
            )
            signs = torch.from_numpy(
                np.sign((ours[:, columns].numpy() * expected[:, columns]).sum(-1))
            )
            ours[:, columns] *= signs.unsqueeze(-1)
    _assert_close(ours, expected, TOLERANCE, "integrate")


def test_difference_matches_pinocchio(case: _Case) -> None:
    # Reversed rows: each pair of configurations has quaternions of opposite qw signs.
    target = sample_pinocchio_q(case.pin_model, 4, seed=3)[::-1].copy()
    expected = np.stack(
        [
            pin.difference(case.pin_model, q0, q1)
            for q0, q1 in zip(case.q, target, strict=True)
        ]
    )
    ours = difference(case.model, case.ours_q(case.q), case.ours_q(target))
    _assert_close(ours, expected[:, case.perm_v], TOLERANCE, "difference")


def test_rnea_matches_pinocchio(case: _Case) -> None:
    expected = case.pinocchio(pin.rnea, case.q, case.v, case.a)
    state = forward_kinematics(case.model, case.ours_q(case.q))
    ours = inverse_dynamics(
        case.model, state, v=case.ours_v(case.v), a=case.ours_v(case.a)
    )
    _assert_close(ours, expected[:, case.perm_v], TOLERANCE, "rnea")


def test_crba_matches_pinocchio(case: _Case) -> None:
    expected = _symmetric(case.pinocchio(pin.crba, case.q))
    ours = mass_matrix(case.model, forward_kinematics(case.model, case.ours_q(case.q)))
    _assert_close(ours, expected[:, case.perm_v][:, :, case.perm_v], TOLERANCE, "crba")


def test_aba_matches_pinocchio(case: _Case) -> None:
    expected = case.pinocchio(pin.aba, case.q, case.v, case.tau)
    state = forward_kinematics(case.model, case.ours_q(case.q))
    ours = forward_dynamics(
        case.model, state, v=case.ours_v(case.v), tau=case.ours_v(case.tau)
    )
    _assert_close(ours, expected[:, case.perm_v], ABA_TOLERANCE, "aba")


def test_centroidal_quantities_match_pinocchio(case: _Case) -> None:
    """``A_g`` (``computeCentroidalMap``, rows ``[linear, angular]`` at the centre of mass), ``h_g = A_g v``
    (``computeCentroidalMomentum``) and the centre of mass they are taken about."""
    expected_map = case.pinocchio(pin.computeCentroidalMap, case.q)
    expected_momentum = case.pinocchio(
        lambda model, data, q, v: (
            pin.computeCentroidalMomentum(model, data, q, v).vector
        ),
        case.q,
        case.v,
    )
    expected_com = case.pinocchio(pin.centerOfMass, case.q)
    state = forward_kinematics(case.model, case.ours_q(case.q))
    momentum = centroidal_momentum(case.model, state, v=case.ours_v(case.v))
    _assert_close(
        centroidal_map(case.model, state),
        expected_map[:, :, case.perm_v],
        TOLERANCE,
        "centroidal map",
    )
    _assert_close(momentum, expected_momentum, TOLERANCE, "centroidal momentum")
    _assert_close(
        center_of_mass(case.model, state), expected_com, TOLERANCE, "centre of mass"
    )


def _row_jacobians(function, x: torch.Tensor) -> torch.Tensor:
    """``(B, out, in)``: the autograd Jacobian of each row of ``function: (B, in) -> (B, out)``, rows independent."""
    return torch.func.jacrev(lambda y: function(y).sum(0))(x).permute(1, 0, 2)


def _permuted(matrices: np.ndarray, perm_v: np.ndarray) -> np.ndarray:
    """``(..., nv, nv)`` Pinocchio's tangent layout on both axes into BetterRobot's."""
    return matrices[..., perm_v, :][..., perm_v]


def test_configuration_derivatives_match_pinocchio(case: _Case) -> None:
    """``dIntegrate`` and ``dDifference`` against autograd, each argument stepped along the tangent
    (``q ⊕ δ``) and the result read in the tangent at the output."""
    model, zero = case.model, torch.zeros(4, case.model.nv, dtype=torch.float64)
    q, v = case.ours_q(case.q), case.ours_v(case.v)
    target_pin = sample_pinocchio_q(case.pin_model, 4, seed=3)
    target = case.ours_q(target_pin)
    end = integrate(model, q, v)
    ours = {
        "dIntegrate/dq": _row_jacobians(
            lambda dq: difference(
                model, end, integrate(model, integrate(model, q, dq), v)
            ),
            zero,
        ),
        "dIntegrate/dv": _row_jacobians(
            lambda v_: difference(model, end, integrate(model, q, v_)), v
        ),
        "dDifference/dq0": _row_jacobians(
            lambda dq: difference(model, integrate(model, q, dq), target), zero
        ),
        "dDifference/dq1": _row_jacobians(
            lambda dq: difference(model, q, integrate(model, target, dq)), zero
        ),
    }
    arg0, arg1 = pin.ArgumentPosition.ARG0, pin.ArgumentPosition.ARG1
    rows = list(zip(case.q, case.v, target_pin, strict=True))
    expected = {
        "dIntegrate/dq": [
            pin.dIntegrate(case.pin_model, q_, v_, arg0) for q_, v_, _ in rows
        ],
        "dIntegrate/dv": [
            pin.dIntegrate(case.pin_model, q_, v_, arg1) for q_, v_, _ in rows
        ],
        "dDifference/dq0": [
            pin.dDifference(case.pin_model, q_, target_, arg0)
            for q_, _, target_ in rows
        ],
        "dDifference/dq1": [
            pin.dDifference(case.pin_model, q_, target_, arg1)
            for q_, _, target_ in rows
        ],
    }
    for name, jacobian in ours.items():
        _assert_close(
            jacobian,
            _permuted(np.stack(expected[name]), case.perm_v),
            DERIVATIVE_TOLERANCE,
            name,
        )


def test_rnea_derivatives_match_pinocchio(case: _Case) -> None:
    """``computeRNEADerivatives`` against autograd of ``inverse_dynamics``; ``∂τ/∂q`` steps ``q ⊕ δ``."""
    model, zero = case.model, torch.zeros(4, case.model.nv, dtype=torch.float64)
    q, v, a = case.ours_q(case.q), case.ours_v(case.v), case.ours_v(case.a)

    def torque(dq: torch.Tensor, v_: torch.Tensor, a_: torch.Tensor) -> torch.Tensor:
        return inverse_dynamics(
            model, forward_kinematics(model, integrate(model, q, dq)), v=v_, a=a_
        )

    expected = _permuted(
        case.pinocchio(pin.computeRNEADerivatives, case.q, case.v, case.a), case.perm_v
    )
    _assert_close(
        _row_jacobians(lambda x: torque(x, v, a), zero),
        expected[:, 0],
        DERIVATIVE_TOLERANCE,
        "dtau/dq",
    )
    _assert_close(
        _row_jacobians(lambda x: torque(zero, x, a), v),
        expected[:, 1],
        DERIVATIVE_TOLERANCE,
        "dtau/dv",
    )
    _assert_close(
        _row_jacobians(lambda x: torque(zero, v, x), a),
        _symmetric(expected[:, 2]),
        DERIVATIVE_TOLERANCE,
        "dtau/da",
    )


def test_aba_derivatives_match_pinocchio(case: _Case) -> None:
    """``computeABADerivatives`` against autograd of ``forward_dynamics``; ``∂q̈/∂q`` steps ``q ⊕ δ``."""
    model, zero = case.model, torch.zeros(4, case.model.nv, dtype=torch.float64)
    q, v, tau = case.ours_q(case.q), case.ours_v(case.v), case.ours_v(case.tau)

    def acceleration(
        dq: torch.Tensor, v_: torch.Tensor, tau_: torch.Tensor
    ) -> torch.Tensor:
        return forward_dynamics(
            model, forward_kinematics(model, integrate(model, q, dq)), v=v_, tau=tau_
        )

    expected = _permuted(
        case.pinocchio(pin.computeABADerivatives, case.q, case.v, case.tau), case.perm_v
    )
    tolerance = ABA_DERIVATIVE_TOLERANCE
    _assert_close(
        _row_jacobians(lambda x: acceleration(x, v, tau), zero),
        expected[:, 0],
        tolerance,
        "dddq/dq",
    )
    _assert_close(
        _row_jacobians(lambda x: acceleration(zero, x, tau), v),
        expected[:, 1],
        tolerance,
        "dddq/dv",
    )
    _assert_close(
        _row_jacobians(lambda x: acceleration(zero, v, x), tau),
        _symmetric(expected[:, 2]),
        tolerance,
        "dddq/dtau",
    )


def test_center_of_mass_jacobian_matches_pinocchio(case: _Case) -> None:
    """``jacobianCenterOfMass`` against autograd of ``center_of_mass`` stepped along ``q ⊕ δ``."""
    model, zero = case.model, torch.zeros(4, case.model.nv, dtype=torch.float64)
    q = case.ours_q(case.q)
    ours = _row_jacobians(
        lambda dq: center_of_mass(
            model, forward_kinematics(model, integrate(model, q, dq))
        ),
        zero,
    )
    expected = case.pinocchio(pin.jacobianCenterOfMass, case.q)
    _assert_close(ours, expected[:, :, case.perm_v], DERIVATIVE_TOLERANCE, "dcom/dq")
