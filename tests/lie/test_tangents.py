"""Hat, vee and the Jacobians of `src/better_robot/lie/tangents.py`.

The key property checked: Jr(xi) satisfies the finite-difference definition

    log(exp(-xi) * exp(xi + eps*ej)) / eps ≈ Jr(xi)[:, j]

Random cases draw from a `torch.Generator` seeded by the `seed` in the test id.
"""

import math
import torch
import pytest
from better_robot.lie import so3 as _so3
from better_robot.lie import tangents


SEEDS = [0, 1, 2]


def _randn(seed: int, *shape: int, scale: float = 1.0) -> torch.Tensor:
    """Draw float32 N(0, scale^2) values from a generator seeded with `seed`."""
    generator = torch.Generator().manual_seed(seed)
    return scale * torch.randn(*shape, generator=generator)


# ──────────────────────────── hat / vee ──────────────────────────────────


@pytest.mark.parametrize("seed", SEEDS)
def test_hat_so3_antisymmetric(seed):
    """`hat_so3` gives an antisymmetric 3x3 matrix."""
    W = tangents.hat_so3(_randn(seed, 3))
    assert W.shape == (3, 3)
    assert torch.equal(W, -W.T)


@pytest.mark.parametrize("seed", SEEDS)
def test_hat_vee_so3_roundtrip(seed):
    """`vee_so3` inverts `hat_so3` exactly."""
    w = _randn(seed, 3)
    assert torch.equal(tangents.vee_so3(tangents.hat_so3(w)), w)


@pytest.mark.parametrize("seed", SEEDS)
def test_hat_se3_structure(seed):
    """`hat_se3` has a skew 3x3 block, v in its last column and a zero row."""
    xi = _randn(seed, 6)
    X = tangents.hat_se3(xi)
    assert X.shape == (4, 4)

    W = X[:3, :3]
    assert torch.equal(W, -W.T)
    assert torch.equal(X[:3, 3], xi[:3])  # translation column
    assert torch.equal(X[3], torch.zeros(4))


@pytest.mark.parametrize("seed", SEEDS)
def test_hat_vee_se3_roundtrip(seed):
    """`vee_se3` inverts `hat_se3` exactly."""
    xi = _randn(seed, 6)
    assert torch.equal(tangents.vee_se3(tangents.hat_se3(xi)), xi)


# ──────────────────────── SO3 Jacobians ──────────────────────────────────


def _fd_jr_so3(omega, eps=1e-5):
    """Compute the finite-difference right Jacobian of SO3 exp."""
    n = 3

    # Promote to float64 to avoid float32 round-off error (≈1e-7/eps ≈ 0.01 at eps=1e-5)
    omega_d = omega.double()
    Jr_d = torch.zeros(n, n, dtype=torch.float64)
    q0 = _so3.exp(omega_d)
    q0_inv = _so3.inverse(q0)

    for j in range(n):
        delta = torch.zeros(n, dtype=torch.float64)
        delta[j] = eps
        q1 = _so3.exp(omega_d + delta)
        diff_q = _so3.compose(q0_inv, q1)
        Jr_d[:, j] = _so3.log(_so3.normalize(diff_q)) / eps
    return Jr_d.to(dtype=omega.dtype)


@pytest.mark.parametrize("scale", [0.3, 1.0, 2.5])
@pytest.mark.parametrize("seed", SEEDS)
def test_right_jacobian_so3_fd(seed, scale):
    """`right_jacobian_so3` matches finite differences within 1e-4."""
    omega = _randn(seed, 3, scale=scale)
    Jr_analytic = tangents.right_jacobian_so3(omega)
    Jr_fd = _fd_jr_so3(omega)
    assert torch.allclose(Jr_analytic, Jr_fd, atol=1e-4), (
        f"Jr_so3 mismatch at scale={scale}:\n{Jr_analytic}\nvs FD:\n{Jr_fd}"
    )


@pytest.mark.parametrize("seed", SEEDS)
def test_right_jacobian_so3_small_angle(seed):
    """Near zero: Jr ≈ I - 1/2 * hat(omega)."""
    omega = _randn(seed, 3, scale=1e-3)
    Jr = tangents.right_jacobian_so3(omega)
    Jr_approx = torch.eye(3) - 0.5 * tangents.hat_so3(omega)
    assert torch.allclose(Jr, Jr_approx, atol=1e-5)


@pytest.mark.parametrize(
    "op",
    [tangents.right_jacobian_so3, tangents.right_jacobian_inverse_so3],
    ids=["right_jacobian", "right_jacobian_inverse"],
)
@pytest.mark.parametrize("theta", [0.0, 1e-9], ids=["identity", "theta_1e-9"])
def test_right_jacobian_singularities_gradcheck(op, theta):
    """SO3 Jacobians have finite fp64 derivatives through second order."""
    omega = torch.tensor([theta, 0.0, 0.0], dtype=torch.float64, requires_grad=True)

    assert torch.autograd.gradcheck(op, (omega,), atol=1e-6, rtol=1e-5)
    assert torch.autograd.gradgradcheck(op, (omega,), atol=1e-6, rtol=1e-5)

    total = op(omega).sum()
    (gradient,) = torch.autograd.grad(total, omega)
    assert torch.isfinite(gradient).all()


@pytest.mark.parametrize("seed", SEEDS)
def test_jr_jrinv_so3_product(seed):
    """Jr(omega) @ Jr_inv(omega) == I."""
    omega = _randn(seed, 3, scale=0.8)
    Jr = tangents.right_jacobian_so3(omega)
    Jr_inv = tangents.right_jacobian_inverse_so3(omega)
    assert torch.allclose(Jr @ Jr_inv, torch.eye(3), atol=1e-5)


@pytest.mark.parametrize("seed", SEEDS)
def test_left_right_so3_relation(seed):
    """Jl(phi) == Jr(-phi) and Jl^-1(phi) == Jr^-1(-phi)."""
    omega = _randn(seed, 3, scale=0.5)
    assert torch.equal(
        tangents.left_jacobian_so3(omega), tangents.right_jacobian_so3(-omega)
    )
    assert torch.equal(
        tangents.left_jacobian_inverse_so3(omega),
        tangents.right_jacobian_inverse_so3(-omega),
    )


# ──────────────────────── SE3 Jacobians ──────────────────────────────────


@pytest.mark.parametrize("seed", SEEDS)
def test_left_right_se3_relation(seed):
    """Jl(xi) == Jr(-xi) and Jl^-1(xi) == Jr^-1(-xi)."""
    xi = _randn(seed, 6, scale=0.5)
    assert torch.equal(tangents.left_jacobian_se3(xi), tangents.right_jacobian_se3(-xi))
    assert torch.equal(
        tangents.left_jacobian_inverse_se3(xi), tangents.right_jacobian_inverse_se3(-xi)
    )


# ───────────── SE3 Jacobians at large rotation angles ────────────────────


def _ad(xi: torch.Tensor) -> torch.Tensor:
    """Return the (..., 6, 6) se(3) adjoint of `xi` (..., 6).

    `ad([v, w]) = [[ŵ, v̂], [0, ŵ]]`.
    """
    linear, angular = tangents.hat_so3(xi[..., :3]), tangents.hat_so3(xi[..., 3:])
    top = torch.cat((angular, linear), -1)
    bottom = torch.cat((torch.zeros_like(angular), angular), -1)
    return torch.cat((top, bottom), -2)


def _series_right_jacobian_se3(xi: torch.Tensor, terms: int = 60) -> torch.Tensor:
    """Compute the reference Jr from the full power series in float64."""
    ad = _ad(xi)
    eye = torch.eye(6, dtype=xi.dtype)
    result = eye.expand_as(ad).clone()
    power = result.clone()

    for k in range(1, terms):
        power = power @ ad * (-1.0 / (k + 1))
        result = result + power
    return result


def _xi_with_angle(theta: float, batch: int = 16) -> torch.Tensor:
    """Draw (batch, 6) float64 tangents whose rotation angle is `theta`."""
    generator = torch.Generator().manual_seed(0)
    axis = torch.randn(batch, 3, generator=generator, dtype=torch.float64)
    axis = axis / axis.norm(dim=-1, keepdim=True)
    translation = torch.randn(batch, 3, generator=generator, dtype=torch.float64)
    return torch.cat([translation, theta * axis], dim=-1)


def test_right_jacobian_se3_small_angle():
    """At `xi = 0`, `Jr_SE3` is the identity."""
    xi = torch.zeros(6, dtype=torch.float64)
    eye = torch.eye(6, dtype=torch.float64)
    torch.testing.assert_close(
        tangents.right_jacobian_se3(xi), eye, atol=1e-10, rtol=1e-7
    )


@pytest.mark.parametrize("theta", [1e-7, 1e-3, 0.19, 0.21, 1.0, 2.0, 3.0, math.pi, 4.5])
def test_right_jacobian_se3_exact_at_any_angle(theta):
    """`Jr_SE3` and its inverse match the float64 series from 1e-7 to 4.5 rad."""
    xi = _xi_with_angle(theta)
    reference = _series_right_jacobian_se3(xi)

    torch.testing.assert_close(
        tangents.right_jacobian_se3(xi), reference, atol=1e-10, rtol=0.0
    )
    torch.testing.assert_close(
        tangents.right_jacobian_inverse_se3(xi),
        torch.linalg.inv(reference),
        atol=1e-9,
        rtol=0.0,
    )


@pytest.mark.parametrize("theta", [1e-4, 0.05, 0.5, 3.0])
def test_right_jacobian_se3_float32(theta):
    """Float32 `Jr_SE3` and its inverse stay float32 within 2e-5 of the series."""
    xi = _xi_with_angle(theta)
    reference = _series_right_jacobian_se3(xi)

    result = tangents.right_jacobian_se3(xi.float())
    inverse = tangents.right_jacobian_inverse_se3(xi.float())
    assert result.dtype == inverse.dtype == torch.float32

    torch.testing.assert_close(result.double(), reference, atol=2e-5, rtol=0.0)
    torch.testing.assert_close(
        inverse.double(), torch.linalg.inv(reference), atol=2e-5, rtol=0.0
    )


def test_right_jacobians_se3_keep_float32_digits_from_0_2_to_0_7_rad():
    """From 0.2 to 0.7 rad, float32 `Jr_SE3` and its inverse hold 1e-6.

    Float32 `Jr_SE3` and `Jr_SE3^-1` and their derivatives in `xi` stay within 1e-6 of
    the float64 power series and its inverse. The closed forms of their coefficients
    cancel there in float32: at 0.2 rad the value was off by 5.2e-6 and the
    derivative by 5.3e-5.
    """
    for theta in (0.2, 0.3, 0.4, 0.5, 0.6, 0.7):
        xi = _xi_with_angle(theta)

        for fn, reference in (
            (tangents.right_jacobian_se3, _series_right_jacobian_se3),
            (
                tangents.right_jacobian_inverse_se3,
                lambda x: torch.linalg.inv(_series_right_jacobian_se3(x)),
            ),
        ):
            value = fn(xi.float())
            torch.testing.assert_close(
                value.double(), reference(xi), atol=1e-6, rtol=0.0
            )

            # The derivatives in xi by reverse mode, one sample at a time.
            batched_jacobian = torch.func.vmap(torch.func.jacrev(fn))
            derivative = batched_jacobian(xi.float()).double()
            batched_reference = torch.func.vmap(torch.func.jacrev(reference))
            expected = batched_reference(xi)
            torch.testing.assert_close(derivative, expected, atol=1e-6, rtol=0.0)


@pytest.mark.parametrize("theta", [3.5, 5.0])
def test_right_jacobian_inverse_so3_beyond_pi(theta):
    """Beyond pi, `Jr_SO3` times its inverse is the identity."""
    omega = _xi_with_angle(theta)[:, 3:]
    jacobian = tangents.right_jacobian_so3(omega)
    jacobian_inverse = tangents.right_jacobian_inverse_so3(omega)
    product = jacobian @ jacobian_inverse

    eye = torch.eye(3, dtype=torch.float64).expand_as(product)
    torch.testing.assert_close(product, eye, atol=1e-10, rtol=0.0)


@pytest.mark.parametrize(
    "fn",
    [
        tangents.right_jacobian_so3,
        tangents.right_jacobian_inverse_so3,
        tangents.left_jacobian_so3,
        tangents.right_jacobian_se3,
        tangents.right_jacobian_inverse_se3,
        tangents.left_jacobian_se3,
    ],
)
def test_forward_mode_jacobian_of_an_unbatched_float32_tangent(fn):
    """`jacfwd` on one float32 tangent stays float32 and equals `jacrev`.

    The 0-dim theta² of an unbatched input got a float64 tangent, which turned the
    result float64 or raised in a matmul.
    """
    xi = _randn(0, 6, scale=0.4)
    x = xi if "se3" in fn.__name__ else xi[3:]

    forward = torch.func.jacfwd(fn)(x)
    assert forward.dtype == torch.float32
    reverse = torch.func.jacrev(fn)(x)
    torch.testing.assert_close(forward, reverse, atol=1e-6, rtol=0.0)
