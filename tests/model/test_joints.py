"""Every joint kind honours the `JointModel` contract.

The check is `check_joint_model`.
"""

from __future__ import annotations

import inspect
import math

import pytest
import torch

from better_robot.exceptions import ArgumentError
from better_robot.model import (
    JointFixed,
    JointFreeFlyer,
    JointHelical,
    JointPlanar,
    JointPrismatic,
    JointRevolute,
    JointRevoluteUnbounded,
    JointSpherical,
    JointTranslation,
    joints,
)
from better_robot.model.manifolds import CIRCLE, PLANE
from better_robot.testing.joints import check_joint_model
from tests.support.cases import failures

_AXIS = (0.6, 0.0, 0.8)
KINDS = [
    pytest.param(JointFixed(), id="fixed"),
    pytest.param(JointRevolute(axis=_AXIS), id="revolute"),
    pytest.param(JointRevoluteUnbounded(axis=_AXIS), id="continuous"),
    pytest.param(JointPrismatic(axis=_AXIS), id="prismatic"),
    pytest.param(JointHelical(axis=_AXIS, pitch=0.25), id="helical"),
    pytest.param(JointSpherical(), id="spherical"),
    pytest.param(JointPlanar(), id="planar"),
    pytest.param(JointTranslation(), id="translation"),
    pytest.param(JointFreeFlyer(), id="free_flyer"),
]


def test_kinds_cover_every_exported_joint_class() -> None:
    """`KINDS` lists exactly the concrete classes of `model.joints.__all__`.

    A new concrete kind in `model.joints.__all__` joins `KINDS`, the contract check's
    list, or fails here.
    """
    exported = {
        cls
        for name in joints.__all__
        if not inspect.isabstract(cls := getattr(joints, name))
    }
    assert {type(param.values[0]) for param in KINDS} == exported


@pytest.mark.parametrize("joint", KINDS)
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_kind_honours_the_joint_model_contract(joint, seed: int) -> None:
    """Each kind passes `check_joint_model` for three seeds.

    In float32 and in float64.
    """

    def check(dtype: torch.dtype) -> None:
        """Run the contract check in `dtype`."""
        generator = torch.Generator().manual_seed(seed)
        check_joint_model(joint, dtype=dtype, generator=generator)

    failed = failures(check, (torch.float32, torch.float64))
    assert not failed, "\n".join(failed)


@pytest.mark.parametrize("joint", KINDS)
def test_random_draws_on_the_device_of_the_limits(joint) -> None:
    """Every kind, the fixed one included, draws on the device of `lower`.

    The device is meta here, so no GPU is needed.
    """
    lower = torch.full((joint.nq,), -1.0, device="meta")
    assert (
        joint.random(torch.Generator(), lower=lower, upper=lower + 2.0).device
        == lower.device
    )


def test_kinds_are_values() -> None:
    """Equal fields mean equal joints, and the axis is data, not a class."""
    assert JointRevolute(axis=(0.0, 0.0, 1.0)) == JointRevolute(axis=(0.0, 0.0, 1.0))
    assert JointRevolute(axis=(0.0, 0.0, 1.0)) != JointRevolute(axis=(0.0, 1.0, 0.0))
    assert JointRevolute(axis=(0.0, 0.0, 1.0)) != JointPrismatic(axis=(0.0, 0.0, 1.0))
    assert hash(JointHelical(axis=_AXIS, pitch=0.25)) == hash(
        JointHelical(axis=_AXIS, pitch=0.25)
    )
    assert JointFixed() == JointFixed()


AXIS_KINDS = {
    "revolute": lambda axis: JointRevolute(axis=axis),
    "continuous": lambda axis: JointRevoluteUnbounded(axis=axis),
    "prismatic": lambda axis: JointPrismatic(axis=axis),
    "helical": lambda axis: JointHelical(axis=axis, pitch=0.25),
}
BAD_AXES = {
    "non_unit": ((1.2, 1.6, 0.0), "has norm 2"),
    "zero": ((0.0, 0.0, 0.0), "has norm 0"),
    "two_entries": ((0.0, 1.0), "three finite floats"),
    "list": ([0.0, 0.0, 1.0], "three finite floats"),
    "tensor": (torch.tensor([0.0, 0.0, 1.0]), "three finite floats"),
    "nan": ((0.0, float("nan"), 1.0), "three finite floats"),
}


def test_axis_must_be_a_unit_tuple() -> None:
    """Each axis kind rejects each axis of `BAD_AXES` with an ArgumentError.

    An axis must be a tuple of three finite floats of unit norm. The kinds are
    hashable values, and a non-unit axis would scale the placement and the Jacobian
    column.
    """

    def check(case: str) -> None:
        """Check that one kind rejects one bad axis."""
        kind, bad = case.split("-")
        axis, match = BAD_AXES[bad]
        with pytest.raises(ArgumentError, match=match):
            AXIS_KINDS[kind](axis)

    failed = failures(
        check, [f"{kind}-{bad}" for kind in AXIS_KINDS for bad in BAD_AXES]
    )
    assert not failed, "\n".join(failed)


@pytest.mark.parametrize(
    ("lower", "upper", "low", "high"),
    [
        pytest.param(4.0, torch.inf, 4.0, 4.0 + 2.0 * torch.pi, id="lower_only"),
        pytest.param(-torch.inf, -4.0, -4.0 - 2.0 * torch.pi, -4.0, id="upper_only"),
        pytest.param(-torch.inf, torch.inf, -torch.pi, torch.pi, id="neither"),
    ],
)
def test_a_revolute_draw_with_a_missing_limit_stays_inside_the_other(
    lower, upper, low, high
) -> None:
    """A revolute draw with one missing limit respects the limit that exists.

    A missing limit is one turn from the given one.
    """
    joint, generator = JointRevolute(axis=_AXIS), torch.Generator().manual_seed(0)
    bounds = {
        "lower": torch.tensor([lower], dtype=torch.float64),
        "upper": torch.tensor([upper], dtype=torch.float64),
    }
    draws = torch.cat([joint.random(generator, **bounds) for _ in range(200)])

    assert low <= float(draws.min()) and float(draws.max()) <= high
    # The draws spread over the turn, not collapsed onto the limit.
    assert float(draws.max() - draws.min()) > torch.pi


def test_circle_difference_is_the_wrapped_angle() -> None:
    """`CIRCLE.difference` returns the angle wrapped past pi."""
    cosine = torch.cos(torch.tensor(3.0))
    sine = torch.sin(torch.tensor(3.0))
    q0 = torch.tensor([[cosine, sine]], dtype=torch.float64)

    # The angle 3.5 wraps past pi.
    q1 = CIRCLE.integrate(q0, torch.tensor([[0.5]], dtype=torch.float64))
    torch.testing.assert_close(
        CIRCLE.difference(q0, q1), torch.tensor([[0.5]], dtype=torch.float64)
    )


def test_plane_is_the_se2_exponential() -> None:
    """A forward speed with a yaw rate traces an arc.

    It does so as the free flyer does in three dimensions.
    """
    q = torch.tensor([0.0, 0.0, 1.0, 0.0], dtype=torch.float64)
    arc = PLANE.integrate(
        q, torch.tensor([1.0, 0.0, torch.pi / 2], dtype=torch.float64)
    )
    radius = 2.0 / torch.pi  # arc length 1 over a quarter turn
    torch.testing.assert_close(
        arc, torch.tensor([radius, radius, 0.0, 1.0], dtype=torch.float64)
    )


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_plane_keeps_the_precision_of_its_dtype_above_the_series_cutoff(
    dtype: torch.dtype,
) -> None:
    """Above its series cutoff, the plane keeps the precision of its dtype.

    Just above the cutoff `eps ** 0.25` of its series, `(1 - cos θ) / θ` cancels:
    written so, it lost a relative 4.2e-5 in float32 and 2.8e-9 in float64. Oracle:
    the closed form in float64 `math`, with `1 - cos θ = 2 sin²(θ / 2)`. A lateral
    speed `[0, 1, θ]` from the origin ends at `[-b, a]`.
    """
    # 1.5 times the cutoff, rounded to the dtype.
    requested_angle = 1.5 * torch.finfo(dtype).eps ** 0.25
    angle = float(torch.tensor(requested_angle, dtype=dtype))
    a, b = math.sin(angle) / angle, 2.0 * math.sin(angle / 2.0) ** 2 / angle
    start = torch.tensor([0.0, 0.0, 1.0, 0.0], dtype=dtype)
    speed = torch.tensor([0.0, 1.0, angle], dtype=dtype)
    end = torch.tensor([-b, a, math.cos(angle), math.sin(angle)], dtype=dtype)
    tolerance = 4.0 * torch.finfo(dtype).eps

    torch.testing.assert_close(
        PLANE.integrate(start, speed), end, rtol=0.0, atol=tolerance
    )
    torch.testing.assert_close(
        PLANE.difference(start, end), speed, rtol=0.0, atol=tolerance
    )
