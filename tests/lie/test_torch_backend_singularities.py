"""Edge-case angles θ for the pure-PyTorch backend.

- `θ = 0` must use the Taylor expansion and give finite gradients.
- `θ = π/2` is a generic mid-range value.
- `θ ≈ π − 1e-6` is close to the antipodal singularity in `Log`.

Every value is checked on both SE3 and SO3.
"""

from __future__ import annotations

import math
import warnings

import pytest
import torch

from better_robot.lie import se3, so3
from better_robot.lie.so3 import _LOG_SERIES_FP32, _taylor_theta2
from better_robot.lie.tangents import _series_theta2


@pytest.mark.parametrize("theta", [0.0, math.pi / 2, math.pi - 1e-6])
def test_so3_log_exp_round_trip(theta) -> None:
    """`so3.log` inverts `so3.exp` at the edge-case angles."""
    axis = torch.tensor([0.0, 0.0, 1.0], dtype=torch.float64)
    omega_in = theta * axis
    q = so3.exp(omega_in)
    omega_out = so3.log(q)
    torch.testing.assert_close(omega_out, omega_in, atol=1e-10, rtol=1e-10)


@pytest.mark.parametrize("theta", [0.0, math.pi / 2, math.pi - 1e-6])
def test_se3_log_exp_round_trip(theta) -> None:
    """`se3.log` inverts `se3.exp` at the edge-case angles."""
    axis = torch.tensor([0.0, 0.0, 1.0], dtype=torch.float64)
    v_lin = torch.tensor([0.1, 0.2, 0.3], dtype=torch.float64)
    omega = theta * axis
    xi_in = torch.cat([v_lin, omega])
    T = se3.exp(xi_in)
    xi_out = se3.log(T)
    torch.testing.assert_close(xi_out, xi_in, atol=1e-9, rtol=1e-9)


def _input(name: str, theta: float, dtype: torch.dtype) -> torch.Tensor:
    """Return an input of `name` at rotation angle `theta` about x.

    The SE3 inputs carry a translation, which exposes the V coefficients.
    """
    omega = torch.tensor([theta, 0.0, 0.0], dtype=dtype)
    xi = torch.cat([torch.tensor([0.1, -0.2, 0.3], dtype=dtype), omega])
    return {
        "so3_exp": omega,
        "so3_log": so3.exp(omega),
        "se3_exp": xi,
        "se3_log": se3.exp(xi),
    }[name]


@pytest.mark.parametrize(
    ("name", "op"),
    [
        ("so3_exp", so3.exp),
        ("so3_log", so3.log),
        ("se3_exp", se3.exp),
        ("se3_log", se3.log),
    ],
)
@pytest.mark.parametrize("theta", [0.0, 1e-9], ids=["identity", "theta_1e-9"])
def test_lie_singularities_first_and_second_order_gradients(name, op, theta) -> None:
    """Safe-where keeps fp64 first- and second-order derivatives finite."""
    value = _input(name, theta, torch.float64).requires_grad_(True)

    assert torch.autograd.gradcheck(op, (value,), atol=1e-6, rtol=1e-5)
    assert torch.autograd.gradgradcheck(op, (value,), atol=1e-6, rtol=1e-5)

    total = op(value).sum()
    (gradient,) = torch.autograd.grad(total, value)
    assert torch.isfinite(gradient).all()


def test_so3_exp_sum_gradient_at_identity_is_finite_and_correct() -> None:
    """The identity derivative is 1/2 per axis, not zero or NaN."""
    omega = torch.zeros(3, dtype=torch.float64, requires_grad=True)
    rotation = so3.exp(omega)
    rotation.sum().backward()

    assert omega.grad is not None
    torch.testing.assert_close(omega.grad, torch.full_like(omega, 0.5))


@pytest.mark.parametrize(
    ("name", "op"),
    [
        ("so3_exp", so3.exp),
        ("so3_log", so3.log),
        ("se3_exp", se3.exp),
        ("se3_log", se3.log),
    ],
)
@pytest.mark.parametrize(
    "cutoff_ratio", [0.5, 2.0], ids=["taylor_branch", "full_branch"]
)
def test_fp32_gradcheck_on_both_sides_of_taylor_cutoff(name, op, cutoff_ratio) -> None:
    """Float32 gradcheck passes on both sides of each Taylor cutoff.

    It exercises both branches without finite-difference samples crossing them. fp32
    finite differences need a larger step than fp64. At these two angles, `eps=5e-4`
    remains on the selected side of the cutoff. The tolerances account for fp32
    output quantization divided by that step.
    """
    # log switches at tan²(theta / 2) = _LOG_SERIES_FP32, about theta² / 4, and exp
    # at theta² = _taylor_theta2.
    cutoff = (
        4.0 * _LOG_SERIES_FP32
        if name.endswith("log")
        else _taylor_theta2(torch.float32)
    )
    theta = math.sqrt(cutoff) * cutoff_ratio
    value = _input(name, theta, torch.float32).requires_grad_(True)

    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore", message="Input #0 requires gradient and is not a double precision"
        )
        assert torch.autograd.gradcheck(
            op,
            (value,),
            eps=5e-4,
            atol=4e-3,
            rtol=2e-2,
        )


def _round_trip_derivatives(
    group: str, theta: float, dtype: torch.dtype
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the Jacobian and Hessian of log(exp(x)) at 8 tangents.

    The Jacobian is (8, n, n) and the Hessian (8, n, n, n). The tangents have rotation
    angle `theta` about seeded random axes. The SE3 ones carry a translation, which
    exposes the V coefficients.
    """
    generator = torch.Generator().manual_seed(0)
    axis = torch.nn.functional.normalize(
        torch.randn(8, 3, generator=generator, dtype=torch.float64), dim=-1
    )

    if group == "so3":
        x, fn = theta * axis, lambda w: so3.log(so3.exp(w))
    else:
        translation = torch.randn(8, 3, generator=generator, dtype=torch.float64)
        x, fn = (
            torch.cat([translation, theta * axis], dim=-1),
            lambda xi: se3.log(se3.exp(xi)),
        )
    x = x.to(dtype)

    batched_jacobian = torch.func.vmap(torch.func.jacrev(fn))
    jacobian = batched_jacobian(x)
    hessian_of_fn = torch.func.jacrev(torch.func.jacrev(fn))
    batched_hessian = torch.func.vmap(hessian_of_fn)
    return jacobian, batched_hessian(x)


@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
@pytest.mark.parametrize("group", ["so3", "se3"])
def test_log_exp_round_trip_derivatives_around_the_series_cutoffs(group, dtype) -> None:
    """The derivatives of log(exp(x)) hold on both sides of each series switch.

    `log(exp(x)) = x` below pi, so its Jacobian is I and its Hessian 0, the oracle.
    The angles lie on both sides of each switch to a series: `sqrt(_taylor_theta2)` in
    `so3` and `sqrt(_series_theta2)` in `tangents`, 0.2 in float64 and 0.71 in
    float32. The closed forms lose `eps / theta` of the second derivative to
    cancellation above the `so3` switch, hence the Hessian bound.

    The so3 series had the wrong coefficient: the float64 Jacobian was off by 1.1e-9
    at theta = 1e-4. The tangents coefficients cancelled above the switch: the
    float32 SE3 Jacobian was off by 1.6e-3 and the Hessian by 0.47 at 6e-3.
    """
    eps = torch.finfo(dtype).eps
    switch = math.sqrt(_taylor_theta2(dtype))
    tangents_switch = math.sqrt(_series_theta2(dtype))

    angles = [
        0.0,
        1e-9,
        0.5 * switch,
        0.999 * switch,
        1.001 * switch,
        2.0 * switch,
        0.05,
        0.199,
        0.201,
        1.0,
        3.0,
    ]

    for theta in angles + [0.999 * tangents_switch, 1.001 * tangents_switch]:
        jacobian, hessian = _round_trip_derivatives(group, theta, dtype)
        eye = torch.eye(jacobian.shape[-1], dtype=dtype).expand_as(jacobian)
        torch.testing.assert_close(
            jacobian,
            eye,
            atol=32 * eps,
            rtol=0.0,
            msg=lambda text: f"theta={theta}: {text}",
        )

        bound = 32 * eps / max(theta, switch)
        assert hessian.abs().max() <= bound, (
            f"theta={theta}: |hessian| {hessian.abs().max():.2e} > {bound:.2e}"
        )
