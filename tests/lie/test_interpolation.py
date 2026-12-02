"""Tests for SLERP of rotations and ScLERP of poses.

The functions live in `src/better_robot/lie/so3.py` and `src/better_robot/lie/se3.py`.
Random cases draw from a `torch.Generator` seeded by the `seed` in the test id.
"""

import math

import pytest
import torch

from better_robot.lie import se3, so3

SEEDS = [0, 1, 2]


# ────────────────────────────── SLERP (SO3) ──────────────────────────────


def test_slerp_endpoints():
    """Slerp returns q1 at t=0 and q2 up to entry signs at t=1."""
    q1 = so3.exp(torch.tensor([0.3, -0.4, 0.5]))
    q2 = so3.exp(torch.tensor([-0.2, 0.6, 0.1]))
    out0 = so3.slerp(q1, q2, 0.0)
    out1 = so3.slerp(q1, q2, 1.0)
    assert torch.allclose(out0, q1, atol=1e-6)
    assert torch.allclose(out1.abs(), q2.abs(), atol=1e-6)


def test_slerp_midpoint_axis_angle():
    """SLERP at t=0.5 on a Z-axis π/2 rotation produces a π/4 rotation."""
    axis = torch.tensor([0.0, 0.0, 1.0])
    q1 = so3.identity()
    q2 = so3.from_axis_angle(axis, torch.tensor(math.pi / 2))
    mid = so3.slerp(q1, q2, 0.5)
    expected = so3.from_axis_angle(axis, torch.tensor(math.pi / 4))
    assert torch.allclose(mid.abs(), expected.abs(), atol=1e-6)


def test_slerp_antipodal():
    """Slerp takes the shortest arc when dot(q1, q2) < 0."""
    q1 = so3.identity()
    # A small rotation whose quaternion we deliberately negate.
    q2_short = so3.from_axis_angle(torch.tensor([0.0, 0.0, 1.0]), torch.tensor(0.1))
    q2 = -q2_short  # same rotation, antipodal quaternion
    out = so3.slerp(q1, q2, 0.1)
    expected = so3.from_axis_angle(torch.tensor([0.0, 0.0, 1.0]), torch.tensor(0.01))
    assert torch.allclose(out.abs(), expected.abs(), atol=1e-5)


@pytest.mark.parametrize("seed", SEEDS)
def test_slerp_near_identical(seed):
    """Slerp of nearly equal quaternions is finite and stays near q1.

    q2 is q1 plus tiny noise, which takes the LERP fallback.
    """
    generator = torch.Generator().manual_seed(seed)
    q1 = so3.normalize(torch.randn(4, generator=generator))
    q2 = so3.normalize(q1 + 1e-8 * torch.randn(4, generator=generator))
    out = so3.slerp(q1, q2, 0.5)
    assert torch.isfinite(out).all()
    assert torch.allclose(out.abs(), q1.abs(), atol=1e-5)


def test_slerp_identical():
    """Slerp of q with itself returns q at four values of t, with no 0/0."""
    q = so3.exp(torch.tensor([0.2, -0.3, 0.4]))
    for t in [0.0, 0.3, 0.7, 1.0]:
        out = so3.slerp(q, q, t)
        assert torch.isfinite(out).all()
        assert torch.allclose(out, q, atol=1e-6)


def test_slerp_constant_speed():
    """‖log(q1⁻¹ · slerp(t))‖ is linear in t."""
    q1 = so3.exp(torch.tensor([0.1, 0.2, -0.3]))
    q2 = so3.exp(torch.tensor([0.6, -0.4, 0.2]))
    ts = torch.linspace(0.0, 1.0, 5)

    dists = []
    for t in ts:
        q_t = so3.slerp(q1, q2, t.item())
        relative = so3.compose(so3.inverse(q1), q_t)
        distance = so3.log(relative).norm()
        dists.append(distance.item())

    total = dists[-1]
    for i, t in enumerate(ts):
        assert abs(dists[i] - t.item() * total) < 1e-5


@pytest.mark.parametrize("seed", SEEDS)
def test_slerp_unit_norm(seed):
    """Output is unit-norm."""
    generator = torch.Generator().manual_seed(seed)
    q1 = so3.normalize(torch.randn(4, generator=generator))
    q2 = so3.normalize(torch.randn(4, generator=generator))
    for t in [0.0, 0.25, 0.5, 0.75, 1.0]:
        out = so3.slerp(q1, q2, t)
        assert torch.allclose(out.norm(), torch.tensor(1.0), atol=1e-6)


@pytest.mark.parametrize("seed", SEEDS)
def test_slerp_batched(seed):
    """Slerp of (5, 4) inputs at a scalar t gives (5, 4) unit quaternions."""
    generator = torch.Generator().manual_seed(seed)
    q1 = so3.exp(torch.randn(5, 3, generator=generator) * 0.3)
    q2 = so3.exp(torch.randn(5, 3, generator=generator) * 0.3)
    out = so3.slerp(q1, q2, 0.3)
    assert out.shape == (5, 4)
    assert torch.allclose(out.norm(dim=-1), torch.ones(5), atol=1e-6)


def test_slerp_t_broadcast():
    """A grid t gives a trajectory from q1 to q2, the end up to entry signs."""
    identity = so3.identity()
    q1 = identity.expand(10, 4).clone()
    quarter_turn = so3.from_axis_angle(
        torch.tensor([0.0, 0.0, 1.0]), torch.tensor(math.pi / 2)
    )
    q2 = quarter_turn.expand(10, 4).clone()

    ts = torch.linspace(0.0, 1.0, 10)
    out = so3.slerp(q1, q2, ts)
    assert out.shape == (10, 4)

    # First frame ≈ identity, last frame ≈ ±q2.
    assert torch.allclose(out[0], so3.identity(), atol=1e-6)
    assert torch.allclose(out[-1].abs(), q2[-1].abs(), atol=1e-5)


def _z_rotation(angle: torch.Tensor) -> torch.Tensor:
    """Return the (..., 4) quaternions of the rotations by angle (...) about z.

    The quaternions are written out by hand.
    """
    zero = torch.zeros_like(angle)
    return torch.stack([zero, zero, torch.sin(angle / 2), torch.cos(angle / 2)], dim=-1)


@pytest.mark.parametrize("count", [4, 5])
def test_slerp_of_one_pair_at_many_fractions(count):
    """A fraction t of shape (n,) with unbatched quaternions gives (n, 4).

    `t` was unsqueezed up to the rank of `q1`: the result was (4,) for n = 4 and n = 5
    raised. Oracle: about a fixed axis, slerp turns by `t` times the angle.
    """
    angle = torch.tensor(1.2, dtype=torch.float64)
    t = torch.linspace(0.0, 1.0, count, dtype=torch.float64)

    result = so3.slerp(so3.identity(dtype=torch.float64), _z_rotation(angle), t)
    torch.testing.assert_close(result, _z_rotation(t * angle), atol=1e-14, rtol=0.0)


def test_slerp_lines_t_up_with_the_last_batch_axis():
    """Fractions t (3,) pair with the last batch axis of quaternions (3, 3, 4).

    It pairs as any two batch shapes broadcast. It paired with the first axis.
    """
    angle_of_row = torch.tensor([0.3, 0.7, 1.2], dtype=torch.float64)
    angles = angle_of_row.unsqueeze(-1).expand(3, 3)  # rows differ
    t = torch.tensor([0.0, 0.25, 1.0], dtype=torch.float64)

    result = so3.slerp(so3.identity(dtype=torch.float64), _z_rotation(angles), t)
    torch.testing.assert_close(result, _z_rotation(t * angles), atol=1e-14, rtol=0.0)


def test_slerp_gradient_finite():
    """Autograd through slerp at endpoints gives finite grads."""
    tangent1 = torch.tensor([0.1, 0.2, 0.3])
    q1 = so3.exp(tangent1).requires_grad_(True)
    tangent2 = torch.tensor([-0.2, 0.3, 0.1])
    q2 = so3.exp(tangent2).requires_grad_(True)

    for t in [0.0, 0.5, 1.0]:
        out = so3.slerp(q1, q2, t)
        (g1,) = torch.autograd.grad(out.sum(), q1, retain_graph=True)
        assert torch.isfinite(g1).all(), f"NaN/Inf grad at t={t}"


# ────────────────────────────── ScLERP (SE3) ─────────────────────────────


def test_sclerp_endpoints():
    """Sclerp gives T1 at t=0 and T2 at t=1, the quaternion up to entry signs."""
    T1 = se3.exp(torch.tensor([0.1, 0.2, -0.3, 0.2, -0.1, 0.3]))
    T2 = se3.exp(torch.tensor([-0.2, 0.3, 0.5, -0.4, 0.2, 0.1]))
    out0 = se3.sclerp(T1, T2, 0.0)
    out1 = se3.sclerp(T1, T2, 1.0)

    assert torch.allclose(out0[:3], T1[:3], atol=1e-5)
    assert torch.allclose(out0[3:].abs(), T1[3:].abs(), atol=1e-5)
    assert torch.allclose(out1[:3], T2[:3], atol=1e-5)
    assert torch.allclose(out1[3:].abs(), T2[3:].abs(), atol=1e-5)


def test_sclerp_pure_translation():
    """Sclerp of a pure translation at t=0.5 gives the midpoint, no rotation."""
    T1 = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0])
    T2 = torch.tensor([2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0])
    out = se3.sclerp(T1, T2, 0.5)
    assert torch.allclose(out[:3], torch.tensor([1.0, 0.0, 0.0]), atol=1e-5)
    assert torch.allclose(out[3:], torch.tensor([0.0, 0.0, 0.0, 1.0]), atol=1e-5)


def test_sclerp_pure_rotation():
    """Sclerp of a pure rotation keeps zero translation and turns half way."""
    axis = torch.tensor([0.0, 0.0, 1.0])
    T1 = se3.identity()
    q2 = so3.from_axis_angle(axis, torch.tensor(math.pi / 2))
    T2 = torch.cat([torch.zeros(3), q2])
    out = se3.sclerp(T1, T2, 0.5)
    expected_q = so3.from_axis_angle(axis, torch.tensor(math.pi / 4))
    assert torch.allclose(out[:3], torch.zeros(3), atol=1e-5)
    assert torch.allclose(out[3:].abs(), expected_q.abs(), atol=1e-5)


def test_sclerp_constant_speed():
    """‖log(T1⁻¹ · sclerp(t))‖ is linear in t."""
    T1 = se3.exp(torch.tensor([0.2, 0.1, -0.3, 0.1, 0.2, -0.1]))
    T2 = se3.exp(torch.tensor([0.5, -0.4, 0.2, 0.3, -0.2, 0.4]))
    ts = torch.linspace(0.0, 1.0, 5)

    dists = []
    for t in ts:
        T_t = se3.sclerp(T1, T2, t.item())
        relative = se3.compose(se3.inverse(T1), T_t)
        distance = se3.log(relative).norm()
        dists.append(distance.item())

    total = dists[-1]
    for i, t in enumerate(ts):
        assert abs(dists[i] - t.item() * total) < 1e-5


@pytest.mark.parametrize("seed", SEEDS)
def test_sclerp_batched(seed):
    """Sclerp of (4, 7) inputs at a scalar t gives (4, 7)."""
    generator = torch.Generator().manual_seed(seed)
    T1 = se3.exp(torch.randn(4, 6, generator=generator) * 0.3)
    T2 = se3.exp(torch.randn(4, 6, generator=generator) * 0.3)
    out = se3.sclerp(T1, T2, 0.4)
    assert out.shape == (4, 7)
    # Quaternion part stays unit-norm.
    assert torch.allclose(out[..., 3:].norm(dim=-1), torch.ones(4), atol=1e-5)


@pytest.mark.parametrize("count", [6, 7])
def test_sclerp_of_one_pair_at_many_fractions(count):
    """A fraction t of shape (n,) with unbatched poses gives (n, 7).

    It gave (7,) for n = 6 and raised for n = 7. Oracle: along a screw about z
    through the origin, which turns `phi` and advances `h`, sclerp turns `t phi` and
    advances `t h`.
    """
    phi, h = 1.2, 0.5
    translation = torch.tensor([0.0, 0.0, h], dtype=torch.float64)
    turn = _z_rotation(torch.tensor(phi, dtype=torch.float64))
    end = torch.cat([translation, turn])
    t = torch.linspace(0.0, 1.0, count, dtype=torch.float64)
    result = se3.sclerp(se3.identity(dtype=torch.float64), end, t)

    zero = torch.zeros_like(t)
    expected = torch.cat(
        [torch.stack([zero, zero, t * h], dim=-1), _z_rotation(t * phi)], dim=-1
    )
    torch.testing.assert_close(result, expected, atol=1e-14, rtol=0.0)


def test_sclerp_vs_decoupled():
    """Sclerp is not a slerp of the rotation beside a lerp of the translation.

    In general the screw couples the two.
    """
    T1 = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0])
    axis = torch.tensor([0.0, 0.0, 1.0])
    q2 = so3.from_axis_angle(axis, torch.tensor(math.pi))  # 180° about Z
    T2 = torch.cat([torch.tensor([2.0, 0.0, 0.0]), q2])

    t = 0.5
    out = se3.sclerp(T1, T2, t)

    # Decoupled version: slerp rotation, lerp translation.
    q_dec = so3.slerp(T1[3:], T2[3:], t)
    p_dec = (1 - t) * T1[:3] + t * T2[:3]
    decoupled = torch.cat([p_dec, q_dec])

    # Translations should differ — screw coupling curves the straight-line path.
    assert not torch.allclose(out[:3], decoupled[:3], atol=1e-3)
