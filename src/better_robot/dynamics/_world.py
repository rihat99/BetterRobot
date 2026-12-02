"""World-frame dynamics core of the dynamics functions.

It serves `inverse_dynamics`, `mass_matrix`, `forward_dynamics` and `centroidal_map`.
Everything is expressed in the world frame, so every ancestor or descendant sum over
the tree is one matmul with a constant support matrix (`DynamicsPlan`, a plan on the
model) instead of a Python loop over joints:

* `C (N, 6, nv_full)`: world Jacobian columns, the state's
  `KinematicState.jacobian_columns`;
* body velocity `V_i = Σ_{a supports i} C_a v_a`;
* body acceleration `A_i = -g + Σ_{a supports i} (C_a a_a + (V_a × C_a) v_a)`
  (`V_a × C_a` is the time derivative of a world column);
* body wrench `f_i = I_i A_i + V_i ×* I_i V_i - f_ext,i` with `I_i` the spatial inertia
  of body `i`;
* torque `τ_a = C_a · Σ_{i in subtree(a)} f_i`;
* mass matrix `M[r, c] = C_r · I^c_{owner(c)} C_c` for `r` on the path of `c`, `I^c`
  the composite inertia of the subtree (one matmul with the support matrix).

Operator counts are independent of the joint count. The support matmuls cost
`O(njoints²)` flops per batch element, negligible up to a few hundred joints. Forward
dynamics solves `M ddq = τ - b` by Cholesky: the articulated-body recursion is
sequential in the tree depth and gains nothing in batched torch for `nv` up to a few
hundred, and with mimic joints the projected equations are the only correct form.

The world geometry (`KinematicState.world_geometry`) is the state's column table (about
the world origin) moved to a reference origin with one cross product, with the joint
rotations and origins. Kinematics memoises it on the state, keyed by grad mode, so
dynamics calls on one state (`forward_dynamics` makes two) derive it once. All world
quantities are taken about that origin, the first joint's position in each sample, so
lever arms stay of the robot's size and float32 accuracy does not degrade far from the
world origin (G1 at 100 m: mass matrix within 4.8e-6 of float64).

* RNEA forms wrenches in the joint frames, where the inertia is constant. CRBA needs
  the world inertia (the centre of mass and `R I_c Rᵀ` handed unpacked to `spatial`'s
  6x6 kernel `inertia_matrix_from_mass_com_raw`).
* Twists and wrenches change frame with the joint's rotation matrix and origin (two
  `3x3` products and a cross product), not through a `6x6` adjoint and not through
  `spatial.transform_motion`/`transform_force`, which take quaternion poses. On one CPU
  thread those cost 2-3x the matrix form (41 joints at batch 4096: 30.5 against 15.7 ms
  per twist change, 18.9 against 7.4 ms per wrench change) plus 24.8 ms to convert the
  state's matrices to quaternions (0.16 ms at batch 1). `spatial` does not take
  `(..., 3, 4)` transforms instead: one input form per public name (principles 2.2,
  2.5). `tests/dynamics/test_world_frames.py` pins these copies, and `world_inertias`,
  against `spatial.transform_*`.
* Cross products and inertia matrices are `spatial`'s unchecked `*_raw` twins: the
  public wrappers check every input once, and the checked forms add 2.2-3.1 us per call
  at batch 1.
* Constant matrices multiply from the right, joints last (`wrenches @ support` with
  world wrenches `(N, 6, njoints)`), so torch folds the batch into one `mm`. A left
  multiply becomes a slow batched `bmm`.

Cost model: at batch 1 and in backward the operator count dominates. At large CPU
batches every operator streams an `(N, njoints, 6)` tensor through memory, so a
per-joint loop on cache-resident slices is not much slower in forward mode. The mass
matrix `(N, nv, nv)` is then the cost (tree200 at 4096 is 655 MB).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import final

import torch

from ..kinematics import KinematicState
from ..kinematics._plans import JacobianPlan, jacobian_plan
from ..kinematics.compilation import fused_forms, small_matmul
from ..kinematics.tree import build_supports
from ..model.model import Model
from ..spatial.algebra import cross_force_raw, cross_motion_raw
from ..spatial.inertia import (
    inertia_matrix_from_mass_com_raw,
    inertia_matrix_raw,
    rotational_inertia_raw,
)


@final
@dataclass(frozen=True)
class DynamicsPlan:
    """Constant support masks derived from the topology, a plan on the model.

    The two masks that multiply are in the plan's dtype, so a call does not convert
    them.

    Attributes:
        jacobian: The Jacobian plan the masks build on.
        support: (njoints, njoints) 0 or 1. `[i, a]` is 1 when joint `a` is on the path
            of joint `i`.
        column_support: (njoints, nv_full) 0 or 1. `[i, c]` is 1 when the owner of
            column `c` supports joint `i`.
        upper: (nv_full, nv_full) bool. `[r, c]` is True when the owner of `r` supports
            the owner of `c`.
        lower: (nv_full, nv_full) bool. The transpose of `upper` minus the blocks
            `upper` already covers.
    """

    jacobian: JacobianPlan
    support: torch.Tensor
    column_support: torch.Tensor
    upper: torch.Tensor
    lower: torch.Tensor


def build_plan(model: Model, dtype: torch.dtype, device: torch.device) -> DynamicsPlan:
    """Derive the support masks from the topology, on top of the Jacobian plan."""
    jacobian = jacobian_plan(model, dtype=dtype, device=device)

    # The universe transmits its children's wrenches only, never its own external
    # force: no (0, 0) entry.
    chains = build_supports(model.parent_joint_ids)
    support = torch.tensor(
        [
            [
                column in chain and (joint, column) != (0, 0)
                for column in range(model.njoints)
            ]
            for joint, chain in enumerate(chains)
        ],
        dtype=torch.bool,
        device=device,
    )

    column_support = jacobian.support_mask.squeeze(-2)
    upper = column_support.index_select(0, jacobian.column_owner).mT.contiguous()
    return DynamicsPlan(
        jacobian, support.to(dtype), column_support.to(dtype), upper, upper.mT & ~upper
    )


def dynamics_plan(
    model: Model, *, dtype: torch.dtype, device: torch.device
) -> DynamicsPlan:
    """Return the model's `DynamicsPlan` in `dtype` on `device`.

    It is built once per model, dtype and device.
    """
    return model._plan("dynamics", build_plan, dtype=dtype, device=device)


@final
@dataclass(frozen=True)
class WorldKinematics:
    """World-frame quantities of one state that every dynamics pass reads.

    The batch is flattened to `N`. All world quantities are taken about `origin`, the
    first joint's position in each sample, not the world origin. Torques, mass and
    centroidal matrices are invariant to this choice. Callers shifting twists or points
    use `origin`.

    Attributes:
        batch: The state's batch shape `B...`, with `N = prod(batch)`.
        plan: Support masks of the model's tree.
        columns: (N, 6, nv_full) world Jacobian columns about `origin`.
        rotations: (N, njoints, 3, 3) world rotation of every joint frame.
        translations: (N, njoints, 3) position of every joint frame relative to
            `origin`.
        origin: (N, 3) reference point of the world quantities.
        inertias: (njoints, 6, 6) or (N, njoints, 6, 6) spatial inertia in each joint
            frame.
        body_inertias: (njoints, 10) or (N, njoints, 10) packed body inertias.
    """

    batch: tuple[int, ...]
    plan: DynamicsPlan
    columns: torch.Tensor
    rotations: torch.Tensor
    translations: torch.Tensor
    origin: torch.Tensor
    inertias: torch.Tensor
    body_inertias: torch.Tensor

    def to_joint_frames(self, motions: torch.Tensor) -> torch.Tensor:
        """Express world twists in each joint's own frame, `Ad(oMi⁻¹)`.

        Args:
            motions: (N, njoints, 6) world twists.

        Returns:
            (N, njoints, 6) twists in the joint frames.
        """
        rotations_t = self.rotations.mT
        linear = motions[..., :3] - torch.linalg.cross(
            self.translations, motions[..., 3:]
        )
        linear, angular = (
            small_matmul(rotations_t, linear.unsqueeze(-1)),
            small_matmul(rotations_t, motions[..., 3:, None]),
        )
        return torch.cat((linear, angular), dim=-2).squeeze(-1)

    def to_world_force(self, wrenches: torch.Tensor) -> torch.Tensor:
        """Express joint-frame wrenches in the world frame, `Ad(oMi)⁻ᵀ`.

        Joints come last, so a product with a constant `(njoints, k)` support matrix
        folds the batch into one `mm`.

        Args:
            wrenches: (N, njoints, 6) wrenches in the joint frames.

        Returns:
            (N, 6, njoints) world wrenches.
        """
        linear = small_matmul(self.rotations, wrenches[..., :3, None]).squeeze(-1)
        angular = small_matmul(self.rotations, wrenches[..., 3:, None]).squeeze(-1)
        angular = angular + torch.linalg.cross(self.translations, linear)
        return torch.cat((linear.mT, angular.mT), dim=-2)

    def world_inertias(self) -> torch.Tensor:
        """Compute the spatial inertia of every body about `origin` in world axes.

        The packed inertia's centre of mass and rotational inertia are rotated with
        `3x3` products (`R c + p`, `R I_c Rᵀ`) and handed unpacked to `spatial`'s matrix
        kernel. The `6x6` congruence with the adjoint costs several times more memory
        traffic.

        Returns:
            (N, njoints, 6, 6) spatial inertias.
        """
        com_world = (
            small_matmul(self.rotations, self.body_inertias[..., 1:4, None]).squeeze(-1)
            + self.translations
        )

        rotational = small_matmul(
            small_matmul(self.rotations, rotational_inertia_raw(self.body_inertias)),
            self.rotations.mT,
        )

        mass = self.body_inertias[..., 0].expand(com_world.shape[:-1])
        return inertia_matrix_from_mass_com_raw(
            mass, com_world, rotational_inertia=rotational
        )


def world_kinematics(model: Model, state: KinematicState) -> WorldKinematics:
    """Collect the world-frame quantities of `state`.

    They are taken about each sample's first joint. The geometry is the state's
    `KinematicState.world_geometry`, memoised on the state by kinematics. The inertias
    come from `model` on every call (their `6x6` form memoised on the model by grad
    mode). A batched model's inertias are broadcast to the flattened batch.
    """
    batch = tuple(state.q.shape[:-1])
    columns, rotations, translations, origin = state.world_geometry
    count, nj = math.prod(batch), model.njoints

    body_inertias = model.body_inertias
    inertias = model._value(
        "spatial_inertias", lambda m: inertia_matrix_raw(m.body_inertias)
    )
    if body_inertias.ndim > 2:
        body_inertias = body_inertias.broadcast_to(*batch, nj, 10).reshape(
            count, nj, 10
        )
        inertias = inertias.broadcast_to(*batch, nj, 6, 6).reshape(count, nj, 6, 6)

    return WorldKinematics(
        batch=batch,
        plan=dynamics_plan(model, dtype=state.q.dtype, device=state.q.device),
        columns=columns,
        rotations=rotations,
        translations=translations,
        origin=origin,
        inertias=inertias,
        body_inertias=body_inertias,
    )


def apply_inertias(inertias: torch.Tensor, motions: torch.Tensor) -> torch.Tensor:
    """Multiply twists by spatial inertias, `I v`.

    Args:
        inertias: (njoints, 6, 6) or (N, njoints, 6, 6) spatial inertias.
        motions: (N, njoints, 6) twists.

    Returns:
        (N, njoints, 6) products `I v`.
    """
    if inertias.ndim == 3 and not fused_forms():
        # einsum batches over joints without materialising the broadcast inertia.
        return torch.einsum("jab,njb->nja", inertias, motions)
    return small_matmul(inertias, motions.unsqueeze(-1)).squeeze(-1)


def inverse_dynamics_full(
    kin: WorldKinematics,
    gravity: torch.Tensor,
    v_full: torch.Tensor,
    a_full: torch.Tensor,
    external_forces: torch.Tensor | None,
) -> torch.Tensor:
    """Compute full-tangent torques by world-frame recursive Newton-Euler sums.

    Args:
        kin: World kinematics of the state.
        gravity: (N, 6) spatial gravity about the world origin. The base accelerates
            at `-gravity`.
        v_full: (N, nv_full) velocity.
        a_full: (N, nv_full) acceleration.
        external_forces: (N, njoints, 6) external wrench per joint in the joint frame,
            or None.

    Returns:
        (N, nv_full) joint torques.
    """
    plan = kin.plan

    # Body velocities, each a sum of weighted columns over the joint's support.
    weighted = kin.columns * v_full.unsqueeze(-2)  # (N, 6, nv_full)
    velocities = (weighted @ plan.column_support.mT).mT  # (N, njoints, 6)

    # Body accelerations, with the column rates V_a × C_a of shape (N, 6, nv_full).
    # Advanced indexing, not index_select: column_owner repeats a joint per column (a
    # free flyer six times), and index_select's CUDA backward adds the repeats with
    # atomics, so its gradients are not bitwise reproducible.
    owner_velocities = velocities[..., plan.jacobian.column_owner, :]  # (N, nv_full, 6)
    column_rates = cross_motion_raw(owner_velocities, kin.columns.mT).mT
    weighted = kin.columns * a_full.unsqueeze(-2) + column_rates * v_full.unsqueeze(-2)

    # Gravity is given about the world origin. Move its linear part to the reference
    # origin. Kept as one statement, so the (N, 3) moved part is freed once
    # concatenated.
    gravity = torch.cat(
        (
            gravity[:, :3] + torch.linalg.cross(gravity[:, 3:], kin.origin),
            gravity[:, 3:],
        ),
        dim=-1,
    )
    accelerations = (weighted @ plan.column_support.mT).mT - gravity.unsqueeze(-2)

    # Body wrenches in the joint frames (the inertia lives there), then back to the
    # world frame. The inertial wrenches are one statement, so the local
    # accelerations of every joint are freed once applied.
    local_velocities = kin.to_joint_frames(velocities)
    momenta = apply_inertias(kin.inertias, local_velocities)
    local_wrenches = apply_inertias(kin.inertias, kin.to_joint_frames(accelerations))
    local_wrenches = local_wrenches + cross_force_raw(local_velocities, momenta)
    if external_forces is not None:
        local_wrenches = local_wrenches - external_forces
    wrenches = kin.to_world_force(local_wrenches)  # (N, 6, njoints)

    # Each column against the summed wrench of its owner's subtree.
    subtree_wrenches = wrenches @ plan.support  # (N, 6, njoints)
    return (kin.columns * subtree_wrenches[..., plan.jacobian.column_owner]).sum(-2)


def momentum_columns(kin: WorldKinematics) -> torch.Tensor:
    """Compute the world spatial momentum per unit velocity of each column.

    It is the momentum of the column's subtree. Column `c` is `I^c_{owner(c)} C_c`,
    with `I^c` the composite inertia of the subtree.

    Returns:
        (N, 6, nv_full) momentum columns.
    """
    plan = kin.plan
    inertias = kin.world_inertias()

    # The composite inertia of each subtree, then the one of each column's owner.
    composite = (inertias.flatten(-2, -1).mT @ plan.support).mT  # (N, njoints, 36)
    composite = composite.reshape(*inertias.shape)
    composite = composite[..., plan.jacobian.column_owner, :, :]  # (N, nv_full, 6, 6)
    return small_matmul(composite, kin.columns.mT.unsqueeze(-1)).squeeze(-1).mT


def mass_matrix_full(kin: WorldKinematics) -> torch.Tensor:
    """Compute the joint-space inertia matrix over the full tangent.

    Returns:
        (N, nv_full, nv_full) mass matrix.
    """
    # Every column against every momentum column, (N, nv_full, nv_full).
    products = small_matmul(kin.columns.mT, momentum_columns(kin))

    # Two passes over the (large) matrix: keep the entries whose row is on the
    # column's path, mirror them below, zero the rest.
    mirrored = torch.where(kin.plan.lower, products.mT, 0.0)
    return torch.where(kin.plan.upper, products, mirrored)


def centroidal_map_full(kin: WorldKinematics, com: torch.Tensor) -> torch.Tensor:
    """Compute the centroidal momentum matrix over the full tangent.

    The world momentum columns move to the frame with world axes at the centre of
    mass.

    Args:
        kin: World kinematics of the state.
        com: (N, 3) centre of mass, in world coordinates.

    Returns:
        (N, 6, nv_full) centroidal momentum matrix.
    """
    columns = momentum_columns(kin)
    linear = columns[..., :3, :]
    lever = (com - kin.origin).unsqueeze(-1)
    angular = columns[..., 3:, :] - torch.linalg.cross(lever, linear, dim=-2)
    return torch.cat((linear, angular), dim=-2)


__all__ = [
    "DynamicsPlan",
    "WorldKinematics",
    "apply_inertias",
    "centroidal_map_full",
    "dynamics_plan",
    "inverse_dynamics_full",
    "mass_matrix_full",
    "momentum_columns",
    "world_kinematics",
]
