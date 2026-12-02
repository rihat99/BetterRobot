"""Joint-space dynamics of a `KinematicState`.

The module computes the torques of an acceleration (`inverse_dynamics`), the mass
matrix, the accelerations of torques (`forward_dynamics`), and world forces at frames as
the external wrenches both take (`contact_wrenches`).
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch

from ..kinematics import KinematicState
from ..kinematics.forward import check_state
from ..kinematics.configuration import (
    full_tangent,
    reduced_columns,
    reduced_mass_matrix,
)
from ..lie.checks import check_tensor
from ..model._checks import expand_batch
from ..model.model import Model
from ._world import (
    WorldKinematics,
    inverse_dynamics_full,
    mass_matrix_full,
    world_kinematics,
)


def _full_tangent(
    model: Model, batch: tuple[int, ...], value: torch.Tensor, name: str
) -> torch.Tensor:
    """Check a `(..., nv)` tangent and bring it to the full tangent.

    The tangent is broadcast to the state's batch and flattened to `(N, nv_full)`.
    """
    check_tensor(name, value, shape=(model.nv,), dtype=model.dtype, device=model.device)
    value = expand_batch(name, value, batch, (model.nv,))
    return full_tangent(model, value).reshape(math.prod(batch), model.nv_full)


def inverse_dynamics(
    model: Model,
    state: KinematicState,
    *,
    v: torch.Tensor,
    a: torch.Tensor,
    external_forces: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute the joint torques of a joint acceleration.

    The torques are `τ = M(q) a + C(q, v) v + g(q) - Σ_i J_iᵀ f_i`. `M` includes the
    motor armature: `model.armature * a` (`armature: (nv,)`) is added per coordinate.
    The bias forces are `inverse_dynamics(model, state, v=v, a=zeros)`, and the gravity
    torque also sets `v` to zeros. The method is recursive Newton-Euler in the world
    frame (`_world`).

    Args:
        v: (B..., nv) joint velocities.
        a: (B..., nv) joint accelerations.
        external_forces: (B..., njoints, 6) optional wrench `f_i = [force, torque]`
            acting on the body of each joint `i`, expressed in that joint's own frame.

    Returns:
        (B..., nv) joint torques.

    Raises:
        TypeError: An input that is not a tensor.
        ShapeError: An input without the trailing shape above, or with a batch that
            does not broadcast to the state's.
        DtypeMismatchError: An input not in the model's dtype.
        DeviceMismatchError: An input not on the model's device.
    """
    check_state(model, state)
    kin = world_kinematics(model, state)

    v_full = _full_tangent(model, kin.batch, v, "v")
    a_full = _full_tangent(model, kin.batch, a, "a")
    forces = _external_forces(model, kin.batch, external_forces)
    return _torques(model, kin, v_full, a_full, forces) + model.armature * a


def _external_forces(
    model: Model, batch: tuple[int, ...], forces: torch.Tensor | None
) -> torch.Tensor | None:
    """Check `external_forces` and flatten it to `(N, njoints, 6)`.

    The `(B..., njoints, 6)` wrenches are broadcast to the state's batch first. `None`
    stays `None`.
    """
    if forces is None:
        return None

    event = (model.njoints, 6)
    check_tensor(
        "external_forces", forces, shape=event, dtype=model.dtype, device=model.device
    )
    forces = expand_batch("external_forces", forces, batch, event)
    return forces.reshape(math.prod(batch), *event)


def _torques(
    model: Model,
    kin: WorldKinematics,
    v_full: torch.Tensor,
    a_full: torch.Tensor,
    forces: torch.Tensor | None,
) -> torch.Tensor:
    """Compute the RNEA torques `(B..., nv)` without the armature term.

    The inputs are checked and flattened to `(N, nv_full)`.
    """
    gravity = model.gravity.broadcast_to(*kin.batch, 6).reshape(math.prod(kin.batch), 6)
    tau_full = inverse_dynamics_full(kin, gravity, v_full, a_full, forces)
    return reduced_columns(model, tau_full).view(*kin.batch, model.nv)


def mass_matrix(model: Model, state: KinematicState) -> torch.Tensor:
    """Compute the joint-space inertia matrix `M(q)`.

    The matrix is symmetric positive definite. The motor armature
    `model.armature (nv,)` is added on the diagonal. The method is composite rigid
    bodies in the world frame (`_world`).

    Returns:
        (B..., nv, nv) mass matrix.
    """
    check_state(model, state)
    return _mass_matrix(model, world_kinematics(model, state))


def _mass_matrix(model: Model, kin: WorldKinematics) -> torch.Tensor:
    """Compute `mass_matrix` from the world kinematics of a checked state.

    Returns:
        (B..., nv, nv) mass matrix.
    """
    mass = reduced_mass_matrix(model, mass_matrix_full(kin))
    return mass.view(*kin.batch, model.nv, model.nv) + torch.diag(model.armature)


def forward_dynamics(
    model: Model,
    state: KinematicState,
    *,
    v: torch.Tensor,
    tau: torch.Tensor,
    external_forces: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute the joint accelerations of joint torques.

    The accelerations are `ddq = M(q)⁻¹ (τ - C(q, v) v - g(q) + Σ_i J_iᵀ f_i)`. The
    bias forces come from `inverse_dynamics` with zero acceleration, then a Cholesky
    solve with `mass_matrix`. A batch element whose mass matrix is not positive
    definite (a non-physical model, for example a massless moving body) gets NaN
    accelerations, and the other elements keep theirs. Their gradients stay finite
    only for inputs batched per element. An input shared across the batch (for example
    `q (nq,)` against a model value batch) gets non-finite gradients, even from a loss
    that reads only the finite elements.

    Args:
        v: (B..., nv) joint velocities.
        tau: (B..., nv) joint torques.
        external_forces: (B..., njoints, 6) optional wrenches, as in
            `inverse_dynamics`.

    Returns:
        (B..., nv) joint accelerations.

    Raises:
        TypeError: An input that is not a tensor.
        ShapeError: An input without the trailing shape above, or with a batch that
            does not broadcast to the state's.
        DtypeMismatchError: An input not in the model's dtype.
        DeviceMismatchError: An input not on the model's device.
    """
    check_state(model, state)
    kin = world_kinematics(model, state)

    # The bias forces: inverse dynamics at zero acceleration.
    v_full = _full_tangent(model, kin.batch, v, "v")
    bias = _torques(
        model,
        kin,
        v_full,
        torch.zeros_like(v_full),
        _external_forces(model, kin.batch, external_forces),
    )

    check_tensor("tau", tau, shape=(model.nv,), dtype=model.dtype, device=model.device)
    tau = expand_batch("tau", tau, kin.batch, (model.nv,))

    # cholesky_ex and two triangular solves leave the check to us (torch.cholesky_solve
    # reads its own back to the host): no host sync, so the call can be captured in a
    # CUDA graph. The first solve is one statement, so the (..., nv, 1) net torque is
    # freed once solved.
    factor, info = torch.linalg.cholesky_ex(_mass_matrix(model, kin))
    half = torch.linalg.solve_triangular(
        factor, (tau - bias).unsqueeze(-1), upper=False
    )
    ddq = torch.linalg.solve_triangular(factor.mT, half, upper=True).squeeze(-1)
    return torch.where((info == 0).unsqueeze(-1), ddq, torch.nan)


def contact_wrenches(
    model: Model,
    state: KinematicState,
    *,
    forces: torch.Tensor,
    frames: Sequence[int | str],
) -> torch.Tensor:
    """Turn world forces at the origins of frames into `external_forces`.

    The result feeds `inverse_dynamics` and `forward_dynamics`. Each force becomes a
    wrench `[force, torque]` on the body of its frame's parent joint, expressed in that
    joint's frame as `external_forces` reads it. Forces on frames of one joint add up.
    `forces` broadcasts to the state's batch `B...`.

    Args:
        forces: (B..., C, 3) world forces pushing at the origins of the frames.
        frames: The `C` frames, as ids or names.

    Returns:
        (B..., njoints, 6) external wrenches.

    Raises:
        UnknownNameError: A frame the model does not have.
        TypeError: `forces` that are not a tensor.
        ShapeError: `forces` that do not end in `(C, 3)`, or whose batch does not
            broadcast to the state's.
        DtypeMismatchError: `forces` not in the model's dtype.
        DeviceMismatchError: `forces` not on the model's device.
    """
    check_state(model, state)
    batch, event = tuple(state.q.shape[:-1]), (len(frames), 3)
    check_tensor("forces", forces, shape=event, dtype=model.dtype, device=model.device)
    forces = expand_batch("forces", forces, batch, event)

    # The frame ids and the parent joint of each frame.
    ids = [model.frame_id(frame) for frame in frames]
    frame_ids = torch.as_tensor(ids, dtype=torch.long, device=forces.device)
    parents = torch.as_tensor(
        [model.frame_parent_joint_ids[i] for i in ids],
        dtype=torch.long,
        device=forces.device,
    )

    # Each force and its torque about the joint origin, in the joint frame.
    joint = state.joint_transforms[..., parents, :, :]  # (B..., C, 3, 4)
    lever = state.frame_translations[..., frame_ids, :] - joint[..., 3]
    rotation = joint[..., :3]
    linear = (rotation.mT @ forces[..., None]).squeeze(-1)
    angular = (rotation.mT @ torch.linalg.cross(lever, forces)[..., None]).squeeze(-1)

    wrenches = forces.new_zeros((*batch, model.njoints, 6))
    return wrenches.index_add(-2, parents, torch.cat((linear, angular), dim=-1))


__all__ = ["contact_wrenches", "forward_dynamics", "inverse_dynamics", "mass_matrix"]
