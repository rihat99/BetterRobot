"""Spatial cross products and frame changes of `better_robot.spatial`.

They are tested against Pinocchio and against their identities. Oracle: Pinocchio 3,
compared in float64 on seeded random twists, wrenches, poses and inertias. It uses
`pin.Motion.cross` and `pin.SE3.act` on `pin.Motion`, `pin.Force` and `pin.Inertia`.
Random cases draw from a `torch.Generator` seeded by the `seed` in the test id.
"""

from __future__ import annotations

import numpy as np
import pinocchio as pin
import pytest
import torch

from better_robot.lie import se3, so3
from better_robot.spatial import (
    cross_force,
    cross_motion,
    inertia_from_mass_com,
    inertia_matrix,
    rotational_inertia,
    transform_force,
    transform_inertia,
    transform_motion,
)
from tests.support.boundary import check_boundary
from tests.support.cases import failures

SEEDS = [0, 1, 2, 3]
TOLERANCE = 1e-12


def _samples(
    seed: int, batch: int = 6, dtype: torch.dtype = torch.float64
) -> dict[str, torch.Tensor]:
    """Draw seeded twists, motions, wrenches, poses and inertias.

    The twists, motions and wrenches are (batch, 6), the poses (batch, 7) and the
    inertias (batch, 10).
    """
    generator = torch.Generator().manual_seed(seed)

    def randn(*shape: int) -> torch.Tensor:
        """Draw normal values of `shape` from the seeded generator."""
        return torch.randn(*shape, generator=generator, dtype=dtype)

    spread = randn(batch, 3, 3)
    inertia = inertia_from_mass_com(
        torch.rand(batch, generator=generator, dtype=dtype) + 0.5,
        randn(batch, 3),
        rotational_inertia=spread @ spread.mT + 0.1 * torch.eye(3, dtype=dtype),
    )

    return {
        "twist": randn(batch, 6),
        "motion": randn(batch, 6),
        "force": randn(batch, 6),
        "pose": se3.exp(randn(batch, 6)),
        "inertia": inertia,
    }


def _pin_pose(pose: torch.Tensor) -> pin.SE3:
    """Convert a (7,) pose to a Pinocchio SE3."""
    rotation = so3.to_matrix(pose[3:7]).numpy()
    return pin.SE3(rotation, pose[:3].numpy())


def _pin_inertia(inertia: torch.Tensor) -> pin.Inertia:
    """Convert a packed (10,) inertia to a Pinocchio Inertia."""
    ixx, iyy, izz, ixy, ixz, iyz = inertia[4:10].tolist()
    rotational = np.array([[ixx, ixy, ixz], [ixy, iyy, iyz], [ixz, iyz, izz]])
    return pin.Inertia(float(inertia[0]), inertia[1:4].numpy(), rotational)


def _max_error(actual: torch.Tensor, expected: np.ndarray) -> float:
    """Return the largest absolute difference between `actual` and `expected`."""
    expected_tensor = torch.from_numpy(np.asarray(expected))
    error = (actual - expected_tensor).abs().max()
    return float(error)


@pytest.mark.parametrize("seed", SEEDS)
def test_cross_products_match_pinocchio(seed: int) -> None:
    """`cross_motion` and `cross_force` match Pinocchio within `TOLERANCE`."""
    sample = _samples(seed)
    for twist, motion, force in zip(
        sample["twist"], sample["motion"], sample["force"], strict=True
    ):
        pin_twist = pin.Motion(twist.numpy())

        motion_product = cross_motion(twist, motion)
        pin_motion = pin.Motion(motion.numpy())
        motion_error = _max_error(motion_product, pin_twist.cross(pin_motion).vector)

        force_product = cross_force(twist, force)
        pin_force = pin.Force(force.numpy())
        force_error = _max_error(force_product, pin_twist.cross(pin_force).vector)

        assert motion_error <= TOLERANCE
        assert force_error <= TOLERANCE


@pytest.mark.parametrize("seed", SEEDS)
def test_frame_changes_match_pinocchio(seed: int) -> None:
    """Frame changes of motions, forces and inertias match Pinocchio."""
    sample = _samples(seed)
    for pose, motion, force, inertia in zip(
        sample["pose"],
        sample["motion"],
        sample["force"],
        sample["inertia"],
        strict=True,
    ):
        placement = _pin_pose(pose)
        moved = placement.act(_pin_inertia(inertia))

        moved_motion = transform_motion(pose, motion)
        pin_motion = pin.Motion(motion.numpy())
        motion_error = _max_error(moved_motion, placement.act(pin_motion).vector)

        moved_force = transform_force(pose, force)
        pin_force = pin.Force(force.numpy())
        force_error = _max_error(moved_force, placement.act(pin_force).vector)

        inertia_error = _max_error(
            inertia_matrix(transform_inertia(pose, inertia)), moved.matrix()
        )
        com_error = _max_error(transform_inertia(pose, inertia)[1:4], moved.lever)

        assert motion_error <= TOLERANCE
        assert force_error <= TOLERANCE
        assert inertia_error <= TOLERANCE
        assert com_error <= TOLERANCE


@pytest.mark.parametrize("seed", SEEDS)
def test_inertia_matrix_matches_pinocchio(seed: int) -> None:
    """`inertia_matrix` matches Pinocchio within `TOLERANCE`."""
    for inertia in _samples(seed)["inertia"]:
        assert (
            _max_error(inertia_matrix(inertia), _pin_inertia(inertia).matrix())
            <= TOLERANCE
        )


@pytest.mark.parametrize("seed", SEEDS)
def test_cross_products_are_dual_and_antisymmetric(seed: int) -> None:
    """The motion cross product is antisymmetric, the force one its dual.

    `twist ×m twist = 0`, `a ×m b = -(b ×m a)` and
    `(twist ×f force) · motion = -force · (twist ×m motion)`.
    """
    sample = _samples(seed)
    twist, motion, force = sample["twist"], sample["motion"], sample["force"]

    torch.testing.assert_close(
        cross_motion(twist, twist), torch.zeros_like(twist), atol=1e-15, rtol=0.0
    )
    torch.testing.assert_close(
        cross_motion(twist, motion), -cross_motion(motion, twist), atol=1e-15, rtol=0.0
    )

    power = (cross_force(twist, force) * motion).sum(-1)
    dual_power = -(force * cross_motion(twist, motion)).sum(-1)
    torch.testing.assert_close(power, dual_power, atol=1e-12, rtol=0.0)


@pytest.mark.parametrize("seed", SEEDS)
def test_frame_changes_compose_invert_and_keep_power_and_momentum(seed: int) -> None:
    """Frame changes invert, keep power and move momentum as forces.

    A twist moves by the adjoint of the pose.
    """
    sample = _samples(seed)
    pose, motion, force, inertia = (
        sample["pose"],
        sample["motion"],
        sample["force"],
        sample["inertia"],
    )

    # The inverse pose brings each quantity back.
    inverse = se3.inverse(pose)
    motion_there = transform_motion(pose, motion)
    torch.testing.assert_close(transform_motion(inverse, motion_there), motion)
    force_there = transform_force(pose, force)
    torch.testing.assert_close(transform_force(inverse, force_there), force)
    inertia_there = transform_inertia(pose, inertia)
    torch.testing.assert_close(transform_inertia(inverse, inertia_there), inertia)

    # Power does not depend on the frame.
    moved_force = transform_force(pose, force)
    moved_power = (moved_force * transform_motion(pose, motion)).sum(-1)
    torch.testing.assert_close(moved_power, (force * motion).sum(-1))

    # Momentum moves as a force.
    momentum = (inertia_matrix(inertia) @ motion.unsqueeze(-1)).squeeze(-1)
    moved_matrix = inertia_matrix(transform_inertia(pose, inertia))
    moved_momentum = moved_matrix @ transform_motion(pose, motion).unsqueeze(-1)
    torch.testing.assert_close(
        moved_momentum.squeeze(-1), transform_force(pose, momentum)
    )

    # A twist moves by the adjoint of the pose.
    adjoint = (se3.adjoint(pose) @ motion.unsqueeze(-1)).squeeze(-1)
    torch.testing.assert_close(transform_motion(pose, motion), adjoint)


def test_transform_inertia_keeps_the_centre_of_mass_of_a_massless_body() -> None:
    """A zero mass moves its centre of mass with the pose and back.

    A zero mass still carries its centre of mass through the pose, so the round trip
    returns the input.
    """
    sample = _samples(0, batch=2)
    massless = sample["inertia"].index_fill(-1, torch.tensor([0]), 0.0)
    moved = transform_inertia(sample["pose"], massless)

    torch.testing.assert_close(
        moved[..., 1:4], se3.act(sample["pose"], massless[..., 1:4])
    )
    inverse = se3.inverse(sample["pose"])
    torch.testing.assert_close(transform_inertia(inverse, moved), massless)


def test_leading_axes_broadcast() -> None:
    """Leading axes broadcast in every frame change and cross product."""
    sample = _samples(1, batch=4)
    pose, twist = sample["pose"][0], sample["twist"]

    assert transform_motion(pose, twist).shape == (4, 6)
    assert transform_force(pose, twist[:, None, :].expand(4, 3, 6)).shape == (4, 3, 6)
    assert transform_inertia(sample["pose"][:, None], sample["inertia"][0]).shape == (
        4,
        1,
        10,
    )
    assert cross_motion(twist[0], twist).shape == (4, 6)
    assert cross_force(twist[:, None], twist).shape == (4, 4, 6)

    torch.testing.assert_close(
        transform_motion(pose, twist)[2], transform_motion(pose, twist[2])
    )


def test_frame_changes_are_differentiable() -> None:
    """Every frame change and cross product passes float64 gradcheck."""
    sample = _samples(3, batch=2)
    pose = sample["pose"].requires_grad_(True)
    inertia = sample["inertia"].requires_grad_(True)
    motion = sample["motion"].requires_grad_(True)

    assert torch.autograd.gradcheck(transform_motion, (pose, motion))
    assert torch.autograd.gradcheck(transform_force, (pose, motion))
    assert torch.autograd.gradcheck(transform_inertia, (pose, inertia))
    assert torch.autograd.gradcheck(
        cross_motion, (motion, motion.detach().flip(0).requires_grad_(True))
    )
    assert torch.autograd.gradcheck(
        cross_force, (motion, motion.detach().flip(0).requires_grad_(True))
    )


# Each public function with the trailing shape of each tensor parameter, in call order.
_CHECKED = {
    "cross_motion": (cross_motion, {"twist": (6,), "other": (6,)}),
    "cross_force": (cross_force, {"twist": (6,), "wrench": (6,)}),
    "transform_motion": (transform_motion, {"pose": (7,), "twist": (6,)}),
    "transform_force": (transform_force, {"pose": (7,), "wrench": (6,)}),
    "transform_inertia": (transform_inertia, {"pose": (7,), "inertia": (10,)}),
    "inertia_matrix": (inertia_matrix, {"inertia": (10,)}),
    "rotational_inertia": (rotational_inertia, {"inertia": (10,)}),
}


def test_public_functions_check_type_dtype_trailing_size_device_and_batch() -> None:
    """Each public function rejects bad inputs with the typed error.

    It rejects a non-tensor, an integer dtype, a wrong trailing size, and mixed dtypes,
    devices or batch axes, with the typed error that names the parameter. The checks
    live in `tests/support/boundary.py`.
    """
    failed = failures(lambda name: check_boundary(*_CHECKED[name]), _CHECKED)
    assert not failed, "\n".join(failed)
