"""SO(3) group operations of `better_robot.lie.so3`.

The cases are seeded random rotations and hand-built rotations.
"""

import itertools
import math

import pytest
import torch

from better_robot.lie import so3

SEEDS = [0, 1, 2]


def _random_quaternions(seed: int, batch: int = 8) -> torch.Tensor:
    """Draw (batch, 4) float64 unit quaternions as normalized Gaussian draws."""
    generator = torch.Generator().manual_seed(seed)
    return so3.normalize(
        torch.randn(batch, 4, generator=generator, dtype=torch.float64)
    )


@pytest.mark.parametrize("seed", SEEDS)
def test_compose_with_inverse_is_identity(seed):
    """q * q^{-1} is the identity, up to the quaternion sign."""
    q = _random_quaternions(seed)
    result = so3.compose(q, so3.inverse(q))
    expected = so3.identity(batch_shape=(8,), dtype=torch.float64)
    torch.testing.assert_close(result.abs(), expected, atol=1e-12, rtol=0.0)


def test_act_rotation():
    """A rotation about Z by pi/2 maps (1, 0, 0) to (0, 1, 0)."""
    q = so3.from_axis_angle(torch.tensor([0.0, 0.0, 1.0]), torch.tensor(math.pi / 2))
    result = so3.act(q, torch.tensor([1.0, 0.0, 0.0]))
    torch.testing.assert_close(
        result, torch.tensor([0.0, 1.0, 0.0]), atol=1e-6, rtol=0.0
    )


@pytest.mark.parametrize("seed", SEEDS)
def test_act_matches_rotation_matrix(seed):
    """act(q, p) == to_matrix(q) @ p."""
    q = _random_quaternions(seed)
    generator = torch.Generator().manual_seed(seed + 100)
    p = torch.randn(8, 3, generator=generator, dtype=torch.float64)
    expected = (so3.to_matrix(q) @ p.unsqueeze(-1)).squeeze(-1)
    torch.testing.assert_close(so3.act(q, p), expected, atol=1e-12, rtol=0.0)


@pytest.mark.parametrize("seed", SEEDS)
def test_from_matrix_round_trip(seed):
    """from_matrix(to_matrix(q)) == q, up to the quaternion sign."""
    q = _random_quaternions(seed)
    q_back = so3.from_matrix(so3.to_matrix(q))
    sign = torch.sign((q_back * q).sum(dim=-1, keepdim=True))
    torch.testing.assert_close(sign * q_back, q, atol=1e-12, rtol=0.0)


def _log_and_jacobian_by_hand(q: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return log(q) and its (3, 4) Jacobian, written out in Python float64.

    `log(q) = F v` with `F = 2 atan2(s, w) / s`, `v = q[:3]`, `s = |v|` and
    `w = q[3] > 0`. The Jacobian is `[F I + s dF/ds v̂ v̂ᵀ | dF/dw v]`. Both form an
    oracle outside the library.
    """
    v, w = q[:3].tolist(), float(q[3])
    s = math.sqrt(sum(x * x for x in v))
    factor = 2.0 * math.atan2(s, w) / s

    s_dfactor_ds = 2.0 * w / (s * s + w * w) - factor
    dfactor_dw = -2.0 / (s * s + w * w)
    jacobian = [
        [factor * (i == j) + s_dfactor_ds * v[i] * v[j] / (s * s) for j in range(3)]
        + [dfactor_dw * v[i]]
        for i in range(3)
    ]

    log_value = torch.tensor([factor * x for x in v], dtype=torch.float64)
    return log_value, torch.tensor(jacobian, dtype=torch.float64)


@pytest.mark.parametrize("scale", [1.0, 0.5, 2.0])
@pytest.mark.parametrize("theta", [1e-6, 3e-5, 9e-5, 2e-4])
def test_log_and_its_jacobian_match_the_closed_form_at_small_angles(theta, scale):
    """At small angles, `so3.log` and its Jacobian match the closed form.

    The angles lie inside and beside the float64 series region, theta < 1e-4. There
    `log` and its Jacobian in all four components of `q` equal those of
    `2 atan2(|v|, w) / |v| v`, for unit and scaled `q`. The series had the wrong
    quadratic coefficient, with a relative error of 7e-11 at theta = 4e-5. It also
    ignored `w`, with dlog/dw = 0.
    """
    generator = torch.Generator().manual_seed(0)
    axis = torch.nn.functional.normalize(
        torch.randn(3, generator=generator, dtype=torch.float64), dim=0
    )
    vector_part = math.sin(theta / 2) * axis
    scalar_part = torch.tensor([math.cos(theta / 2)], dtype=torch.float64)
    q = scale * torch.cat([vector_part, scalar_part])

    expected, expected_jacobian = _log_and_jacobian_by_hand(q)
    torch.testing.assert_close(so3.log(q), expected, atol=0.0, rtol=1e-15)
    jacobian = torch.func.jacrev(so3.log)(q)
    torch.testing.assert_close(jacobian, expected_jacobian, atol=4e-15, rtol=0.0)


# Rotation angles about each of three axes, up to 3 rad. They lie on both sides of the
# float32 and float64 series switches.
PATH_ANGLES = (1e-4, 1e-3, 3.2e-3, 5.7e-3, 1e-2, 2.8e-2, 3e-2, 0.1, 1.0, 3.0)

# The absolute tolerance of the value, the first and the second derivative along the
# path, for each dtype.
PATH_ATOLS = {torch.float32: (4e-7, 4e-7, 1e-5), torch.float64: (1e-15, 1e-15, 1e-12)}


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_log_derivatives_hold_float_accuracy_along_a_rotation(dtype):
    """Along a rotation, `so3.log` and its t-derivatives hold `PATH_ATOLS`.

    `log((sin(t/2) a, cos(t/2))) = t a` for `t` in `[0, pi]`, so its first and second
    derivatives in `t` are `a` and 0, worked by hand. The float32 switch to the series
    at `theta = 3.2e-3`, set for the value, left the closed form's rounding in the
    second derivative: 2.6e-5 at `t = 3.2e-3`.
    """
    value_atol, first_atol, second_atol = PATH_ATOLS[dtype]
    for axis in [(0.36, -0.48, 0.80), (1.0, 0.0, 0.0), (0.6, 0.0, -0.8)]:
        a = torch.tensor(axis, dtype=dtype)
        for angle in PATH_ANGLES:
            t = torch.tensor(angle, dtype=dtype, requires_grad=True)
            quaternion = torch.cat((torch.sin(t / 2) * a, torch.cos(t / 2)[None]))
            value = so3.log(quaternion)

            # The first and second derivatives in t, one component at a time.
            first = torch.stack(
                [
                    torch.autograd.grad(component, t, create_graph=True)[0]
                    for component in value
                ]
            )

            second = torch.stack(
                [
                    torch.autograd.grad(component, t, retain_graph=True)[0]
                    for component in first
                ]
            )

            expected = a.double()
            torch.testing.assert_close(
                value.double(), angle * expected, rtol=0, atol=value_atol
            )
            torch.testing.assert_close(
                first.double(), expected, rtol=0, atol=first_atol
            )
            torch.testing.assert_close(
                second.double(), torch.zeros_like(expected), rtol=0, atol=second_atol
            )


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_log_of_the_zero_quaternion_is_zero_with_a_finite_gradient(dtype):
    """A zero quaternion logs to zero with a finite batch gradient through it.

    A zero quaternion comes from padding or a zeroed buffer. The series
    `6 w / (|v|² + 3 w²)` gave 0 / 0 there.
    """
    q = torch.tensor(
        [[0.0, 0.0, 0.0, 0.0], [0.1, -0.2, 0.3, 0.9]], dtype=dtype, requires_grad=True
    )
    log = so3.log(q)
    log.sum().backward()

    assert log[0].tolist() == [0.0, 0.0, 0.0]
    assert torch.isfinite(q.grad).all()


@pytest.mark.parametrize(
    ("axis_batch", "angle_batch"),
    [((4,), ()), ((4,), (1,)), ((2, 4), (4,)), ((), (4,))],
)
def test_from_axis_angle_broadcasts_axis_and_angle(axis_batch, angle_batch):
    """The batch axes of `axis` and `angle` broadcast together.

    With more axis axes than angle axes it raised. Oracle: `[sin(a/2) n, cos(a/2)]`
    written out by hand.
    """
    generator = torch.Generator().manual_seed(0)
    axis = torch.nn.functional.normalize(
        torch.randn(*axis_batch, 3, generator=generator, dtype=torch.float64), dim=-1
    )
    angle = torch.rand(angle_batch, generator=generator, dtype=torch.float64) * 3.0

    half_angle = angle / 2
    batch = torch.broadcast_shapes(axis_batch, angle_batch)
    half = half_angle.expand(batch).unsqueeze(-1)
    expected = torch.cat([torch.sin(half) * axis, torch.cos(half)], dim=-1)

    torch.testing.assert_close(
        so3.from_axis_angle(axis, angle), expected, atol=1e-15, rtol=0.0
    )


def test_normalize():
    """`so3.normalize` returns a unit quaternion."""
    q_norm = so3.normalize(torch.tensor([0.0, 0.0, 0.0, 2.0]))
    torch.testing.assert_close(q_norm.norm(), torch.tensor(1.0))


def _rotations_with_equal_diagonal_entries() -> torch.Tensor:
    """Return (30, 3, 3) exact float64 rotations with ties on the diagonal.

    They are the 24 rotations with entries in {-1, 0, 1}, then the six by pi about the
    face diagonals `a`: `R = a aᵀ - I` for `|a|² = 2`.
    """
    rotations = []
    for columns in itertools.permutations(range(3)):
        for signs in itertools.product([-1.0, 1.0], repeat=3):
            matrix = torch.zeros(3, 3, dtype=torch.float64)
            matrix[range(3), list(columns)] = torch.tensor(signs, dtype=torch.float64)
            if torch.det(matrix) > 0:
                rotations.append(matrix)

    for axis in [(1, 1, 0), (1, -1, 0), (1, 0, 1), (1, 0, -1), (0, 1, 1), (0, 1, -1)]:
        a = torch.tensor(axis, dtype=torch.float64)
        rotations.append(torch.outer(a, a) - torch.eye(3, dtype=torch.float64))
    return torch.stack(rotations)


@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
def test_from_matrix_sign_rule_at_equal_diagonal_entries(dtype):
    """`so3.from_matrix` follows the sign rule at equal diagonal entries.

    `qw > 0` when the trace is positive. Else the component of the largest diagonal
    entry, the last of equal ones, is positive. So each rotation has one quaternion,
    the same at ties on every device.
    """
    R = _rotations_with_equal_diagonal_entries()
    q = so3.from_matrix(R.to(dtype))
    torch.testing.assert_close(so3.to_matrix(q), R.to(dtype), atol=1e-6, rtol=0.0)

    for matrix, quaternion in zip(R, q):
        diagonal = matrix.diagonal().tolist()
        largest = max(index for index in range(3) if diagonal[index] == max(diagonal))
        assert float(quaternion[3 if sum(diagonal) > 0 else largest]) > 0
