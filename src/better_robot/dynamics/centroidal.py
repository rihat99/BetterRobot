"""Centre of mass and centroidal momentum of a `KinematicState`."""

from __future__ import annotations

import math

import torch

from ..kinematics import KinematicState
from ..kinematics.forward import check_state
from ..kinematics.configuration import reduced_columns
from ..lie.checks import check_broadcast, check_tensor
from ..model.model import Model
from ._world import centroidal_map_full, world_kinematics


def center_of_mass(model: Model, state: KinematicState) -> torch.Tensor:
    """Compute the whole-body centre of mass in the world frame.

    Returns:
        (B..., 3) centre of mass.
    """
    check_state(model, state)
    return _center_of_mass(model, state)


def _center_of_mass(model: Model, state: KinematicState) -> torch.Tensor:
    """Compute `center_of_mass` of a checked state, `(B..., 3)`."""
    # Packed inertias (..., njoints, 10): mass, com and rotational inertia.
    inertias = model.body_inertias
    masses, com_local = inertias[..., 0], inertias[..., 1:4]

    # Kept as one statement, so the (B..., njoints, 3) rotated centres are freed once
    # added.
    com_world = (state.joint_rotations @ com_local.unsqueeze(-1)).squeeze(
        -1
    ) + state.joint_translations
    return (masses.unsqueeze(-1) * com_world).sum(-2) / masses.sum(-1).unsqueeze(-1)


def centroidal_map(model: Model, state: KinematicState) -> torch.Tensor:
    """Compute the centroidal momentum matrix `A_g(q)`.

    It gives `h_g = A_g v` in world axes at the centre of mass. The rows are
    `[linear momentum, angular momentum]`. The motor armature does not enter, as in
    Pinocchio.

    Returns:
        (B..., 6, nv) centroidal momentum matrix.
    """
    check_state(model, state)
    return _centroidal_map(model, state)


def _centroidal_map(model: Model, state: KinematicState) -> torch.Tensor:
    """Compute `centroidal_map` of a checked state, `(B..., 6, nv)`."""
    kin = world_kinematics(model, state)
    com = _center_of_mass(model, state).reshape(math.prod(kin.batch), 3)
    full_map = centroidal_map_full(kin, com)
    return reduced_columns(model, full_map).view(*kin.batch, 6, model.nv)


def centroidal_momentum(
    model: Model, state: KinematicState, *, v: torch.Tensor
) -> torch.Tensor:
    """Compute the centroidal momentum `h_g = A_g(q) v`.

    The rows are as in `centroidal_map`. `B...` is the broadcast of `V...` and the
    state's batch, so a `v` with more batch axes than the state (several velocities per
    configuration) is allowed.

    Args:
        v: (V..., nv) joint velocities.

    Returns:
        (B..., 6) centroidal momentum.

    Raises:
        ShapeError: The two batches do not broadcast, or `v` does not end in `nv`.
        TypeError: A `v` that is not a tensor.
        DtypeMismatchError: A `v` not in the model's dtype.
        DeviceMismatchError: A `v` not on the model's device.
    """
    check_state(model, state)
    check_tensor("v", v, shape=(model.nv,), dtype=model.dtype, device=model.device)
    check_broadcast(state=tuple(state.q.shape[:-1]), v=tuple(v.shape[:-1]))
    return (_centroidal_map(model, state) @ v.unsqueeze(-1)).squeeze(-1)


__all__ = ["center_of_mass", "centroidal_map", "centroidal_momentum"]
