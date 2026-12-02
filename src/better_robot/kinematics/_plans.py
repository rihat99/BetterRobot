"""Static schedules of the kinematics kernels.

A plan is a pure function of a model's static fields. It fixes the structure of a
computation so that only tensor values vary (principle 5.5). The FK plan holds the
per-joint feature map and the tree levels, and the Jacobian plan the column owners,
subspace columns and support mask. Both are built once per model, dtype and device
through `Model._plan`, and read by `_fk` and `_jacobian`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import final

import torch

from ..lie.tangents import hat_so3_raw
from ..model.joints import (
    JointFreeFlyer,
    JointPrismatic,
    JointRevolute,
    JointRevoluteUnbounded,
    JointSpherical,
)
from ..model.model import Model
from .tree import build_supports

# Offset of `[qx, qy, qz, qw]` inside the configuration block of each joint kind.
_QUATERNION = {JointSpherical: 0, JointFreeFlyer: 3}

# vec(R(q)) = vec(q qᵀ) · C / |q|² for q = [x, y, z, w]; entry (a, b, k) adds
# k · q_a q_b to R[row].
_QUATERNION_TERMS = {
    0: [(0, 0, 1), (1, 1, -1), (2, 2, -1), (3, 3, 1)],
    1: [(0, 1, 2), (2, 3, -2)],
    2: [(0, 2, 2), (1, 3, 2)],
    3: [(0, 1, 2), (2, 3, 2)],
    4: [(0, 0, -1), (1, 1, 1), (2, 2, -1), (3, 3, 1)],
    5: [(1, 2, 2), (0, 3, -2)],
    6: [(0, 2, 2), (1, 3, -2)],
    7: [(1, 2, 2), (0, 3, 2)],
    8: [(0, 0, -1), (1, 1, -1), (2, 2, 1), (3, 3, 1)],
}


@final
@dataclass(frozen=True)
class FkPlan:
    """Constants of the FK kernel for one topology, dtype and device.

    Joints are stored in level order.

    Attributes:
        njoints: Number of joints.
        angle_columns: (n_rev,) columns of `q_full` holding revolute angles.
        circle_columns: (n_unb, 2) columns holding `(cos, sin)` of unbounded
            revolutes.
        quaternion_columns: (n_quat, 4) columns holding `[qx, qy, qz, qw]`.
        linear_columns: (n_lin,) columns that enter translations linearly.
        feature_index: (njoints · F,) feature read by each joint slot; padding reads
            feature 0.
        weight: (njoints, F, 4, 4) map from each joint's features to its `4x4`
            transform; zero at padding.
        bias: (njoints, 4, 4) constant part of each joint's transform.
        order: (njoints,) joint id at each level-order slot.
        inverse_order: Slot of each joint id, or None when the order is the
            identity.
        level_slices: Slot range of each tree level.
        parent_position: For each level after the first, the index of each joint's
            parent in the previous level.
        fallbacks: `(slot (1,), joint id, q start, q width)` of each joint of a rare
            kind.
        frame_parents: (nframes,) long parent joint of each frame.
    """

    njoints: int
    angle_columns: torch.Tensor
    circle_columns: torch.Tensor
    quaternion_columns: torch.Tensor
    linear_columns: torch.Tensor
    feature_index: torch.Tensor
    weight: torch.Tensor
    bias: torch.Tensor
    order: torch.Tensor
    inverse_order: torch.Tensor | None
    level_slices: tuple[tuple[int, int], ...]
    parent_position: tuple[torch.Tensor | None, ...]
    fallbacks: tuple[tuple[torch.Tensor, int, int, int], ...]
    frame_parents: torch.Tensor


@final
@dataclass(frozen=True)
class JacobianPlan:
    """Static, device-resident schedule of the shared Jacobian column table.

    Attributes:
        max_nv: Widest per-joint subspace.
        column_owner: (nv_full,) long joint owning each full-width v-column.
        column_subspace: (nv_full, 3, 2) constant joint-frame motion subspace column
            of each column, with its linear part in `[..., 0]` and its angular part
            in `[..., 1]`, so one matmul rotates both.
        support_mask: (njoints, 1, nv_full) bool, True where `column_owner` supports
            the row joint.
        owner_support: (nv_full, nv_full) in the plan's dtype. `[r, c]` is 1 where
            the owner of column `r` supports the owner of column `c`, so
            `(columns * v) @ owner_support` is the world twist of every column's
            owner.
    """

    max_nv: int
    column_owner: torch.Tensor
    column_subspace: torch.Tensor
    support_mask: torch.Tensor
    owner_support: torch.Tensor


def _tree_levels(model: Model) -> list[list[int]]:
    """Return the joint ids grouped by depth in the tree, parents first."""
    parents = model.parent_joint_ids
    depth = [0] * model.njoints
    # parents[i] < i, so index order is a topological order.
    for joint in range(model.njoints):
        depth[joint] = 0 if parents[joint] < 0 else depth[parents[joint]] + 1

    return [
        [j for j in range(model.njoints) if depth[j] == d]
        for d in range(max(depth) + 1)
    ]


def _feature_map(
    axes: torch.Tensor,
    slot: dict[int, int],
    rotary: list,
    quaternions: list,
    linear: list,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build the per-joint map from features to the joint transform.

    The results are in level order, and F is the largest number of features any joint
    reads.

    Returns:
        feature_index: (nj, F) feature read by each joint slot.
        weight: (nj, F, 4, 4) weight of each feature.
        bias: (nj, 4, 4) constant part of each joint transform.
    """
    nj = len(slot)
    n_rot = len(rotary)
    # Per slot: (feature, 4x4 weight).
    entries: list[list[tuple[int, torch.Tensor]]] = [[] for _ in range(nj)]
    bias = torch.eye(4, dtype=torch.float64).repeat(nj, 1, 1)

    def block(
        rotation: torch.Tensor | None = None, translation: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Return a 4x4 block of the given rotation and translation.

        The rest of the block is zero.
        """
        out = torch.zeros(4, 4, dtype=torch.float64)
        if rotation is not None:
            out[:3, :3] = rotation
        if translation is not None:
            out[:3, 3] = translation
        return out

    # A revolute joint: R = (I + K²) + sin · K - cos · K².
    for index, (joint, _) in enumerate(rotary):
        # The axis is unit within 1e-6 (check_axis); exact here, in float64.
        K = hat_so3_raw(axes[joint] / axes[joint].norm())
        bias[slot[joint], :3, :3] += K @ K
        entries[slot[joint]] += [(index, block(K)), (n_rot + index, block(-K @ K))]

    # A quaternion joint: the rotation is linear in the products q_a q_b.
    base = 2 * n_rot
    products = torch.zeros(16, 9, dtype=torch.float64)
    for entry, terms in _QUATERNION_TERMS.items():
        for a, b, factor in terms:
            products[a * 4 + b, entry] += factor

    # Only the 10 products q_a q_b with a <= b carry a weight; reading the other 6
    # would widen every joint's padding (a free flyer sets the width F of all joints:
    # 19 -> 13 on the G1). Read from the table, not from tensor values, so a plan
    # built inside a compiled call traces.
    used = sorted(
        {4 * a + b for terms in _QUATERNION_TERMS.values() for a, b, _ in terms}
    )
    for index, (joint, _) in enumerate(quaternions):
        bias[slot[joint], :3, :3] = 0.0
        entries[slot[joint]] += [
            (base + 16 * index + k, block(products[k].view(3, 3))) for k in used
        ]

    # A linear coordinate moves the translation along its direction.
    base += 16 * len(quaternions)
    for index, (joint, _, direction) in enumerate(linear):
        entries[slot[joint]].append((base + index, block(translation=direction)))

    # Pad every joint to the widest one: padding reads feature 0 with a zero weight.
    width = max(1, *(len(joint_entries) for joint_entries in entries))
    feature_index = torch.zeros(nj, width, dtype=torch.long)
    weight = torch.zeros(nj, width, 4, 4, dtype=torch.float64)
    for position, joint_entries in enumerate(entries):
        for column, (feature, matrix) in enumerate(joint_entries):
            feature_index[position, column] = feature
            weight[position, column] = matrix

    return feature_index, weight, bias


def build_fk_plan(model: Model, dtype: torch.dtype, device: torch.device) -> FkPlan:
    """Derive the FK constants from the static topology and the joint axes."""
    nj = model.njoints
    parents = model.parent_joint_ids
    starts = model.idx_qs_full
    widths = model.nqs_full
    levels = _tree_levels(model)
    order = [j for level in levels for j in level]
    slot = {joint: index for index, joint in enumerate(order)}
    axis_values = [joint.axis or (0.0, 0.0, 0.0) for joint in model.joints]
    axes = torch.tensor(axis_values, dtype=torch.float64).reshape(nj, 3)
    unit = torch.eye(3, dtype=torch.float64)

    # Sort the joints by kind. A common kind becomes features, and a rare kind falls
    # back to its own placement.
    angles, circles, quaternions, fallbacks = [], [], [], []
    linear: list[tuple[int, int, torch.Tensor]] = []  # (joint, column, direction)
    for joint, model_joint in enumerate(model.joints):
        kind = type(model_joint)
        start = starts[joint]
        if model_joint.nq == 0:
            continue

        if kind is JointRevolute:
            angles.append((joint, start))
        elif kind is JointRevoluteUnbounded:
            circles.append((joint, start))
        elif kind is JointPrismatic:
            linear.append((joint, start, axes[joint]))
        elif kind in _QUATERNION:
            quaternions.append((joint, start + _QUATERNION[kind]))
            if _QUATERNION[kind]:
                linear += [(joint, start + k, unit[k]) for k in range(3)]
        else:
            joint_slot = torch.tensor([slot[joint]], device=device)
            fallbacks.append((joint_slot, joint, start, widths[joint]))

    # Feature layout: [sin | cos] of revolute then unbounded joints, quaternion
    # products, linear coordinates.
    feature_index, weight, bias = _feature_map(
        axes, slot, angles + circles, quaternions, linear
    )

    def columns(values: list, shape: tuple[int, ...]) -> torch.Tensor:
        """Return `values` as a long tensor of `shape` on the plan's device."""
        return torch.tensor(values, dtype=torch.long, device=device).reshape(shape)

    # The slot range of each level, and where each joint's parent sits in the level
    # above.
    level_slices, parent_position = [], []
    start = 0
    for index, level in enumerate(levels):
        level_slices.append((start, start + len(level)))
        start += len(level)
        if index:
            previous = {
                joint: position for position, joint in enumerate(levels[index - 1])
            }
            # A single parent broadcasts; no gather needed.
            parent_position.append(
                None
                if len(previous) == 1
                else columns([previous[parents[j]] for j in level], (-1,))
            )

    identity = order == list(range(nj))
    order_tensor = columns(order, (-1,))

    # The configuration columns each feature reads.
    angle_columns = columns([c for _, c in angles], (-1,))
    circle_columns = columns([[c, c + 1] for _, c in circles], (-1, 2))
    quaternion_columns = columns(
        [[c + k for k in range(4)] for _, c in quaternions], (-1, 4)
    )
    linear_columns = columns([c for _, c, _ in linear], (-1,))
    return FkPlan(
        njoints=nj,
        angle_columns=angle_columns,
        circle_columns=circle_columns,
        quaternion_columns=quaternion_columns,
        linear_columns=linear_columns,
        feature_index=feature_index.reshape(-1).to(device),
        weight=weight.to(dtype=dtype, device=device),
        bias=bias.to(dtype=dtype, device=device),
        order=order_tensor,
        inverse_order=None if identity else torch.argsort(order_tensor),
        level_slices=tuple(level_slices),
        parent_position=tuple(parent_position),
        fallbacks=tuple(fallbacks),
        frame_parents=torch.tensor(
            model.frame_parent_joint_ids, dtype=torch.long, device=device
        ),
    )


def build_jacobian_plan(
    model: Model, dtype: torch.dtype, device: torch.device
) -> JacobianPlan:
    """Derive the column schedule from the topology and the neutral subspaces.

    The subspaces are the joints' motion subspaces at `neutral()`.
    """
    njoints = model.njoints
    nv_full = model.nv_full
    max_nv = max(model.nvs_full, default=0)

    # The owner joint of each full-width column, and where the column sits in the
    # padded (njoints, max_nv) grid of subspace columns.
    owner = [0] * nv_full
    gather = [0] * nv_full
    for joint_id in range(njoints):
        for local_col in range(model.nvs_full[joint_id]):
            column = model.idx_vs_full[joint_id] + local_col
            owner[column] = joint_id
            gather[column] = joint_id * max_nv + local_col

    chains = build_supports(model.parent_joint_ids)
    is_support = torch.tensor(
        [[joint_id in chain for joint_id in range(njoints)] for chain in chains],
        dtype=torch.bool,
        device=device,
    )

    # Each joint's constant motion subspace, read once at its neutral configuration.
    subspaces = torch.zeros((njoints, 6, max_nv), dtype=dtype, device=device)
    for joint_id, joint in enumerate(model.joints):
        if joint.nv:
            neutral = joint.neutral().to(device=device, dtype=dtype)
            subspace = joint.motion_subspace(neutral).to(device=device, dtype=dtype)
            subspaces[joint_id, :, : joint.nv] = subspace

    column_owner = torch.tensor(owner, dtype=torch.long, device=device)
    column_gather = torch.tensor(gather, dtype=torch.long, device=device)
    padded = subspaces.transpose(-2, -1).reshape(-1, 6)  # (njoints · max_nv, 6)
    columns = padded.index_select(0, column_gather)  # (nv_full, 6)
    column_support = is_support.index_select(-1, column_owner)  # (njoints, nv_full)

    column_subspace = columns.reshape(-1, 2, 3).mT.contiguous()
    support_mask = column_support.unsqueeze(-2).contiguous()
    owner_support = column_support.index_select(0, column_owner).mT.to(dtype)
    owner_support = owner_support.contiguous()
    return JacobianPlan(
        max_nv=max_nv,
        column_owner=column_owner,
        column_subspace=column_subspace,
        support_mask=support_mask,
        owner_support=owner_support,
    )


def fk_plan(model: Model, *, dtype: torch.dtype, device: torch.device) -> FkPlan:
    """Return the model's `FkPlan` in `dtype` on `device`.

    The plan is built once per model, dtype and device.
    """
    return model._plan("fk", build_fk_plan, dtype=dtype, device=device)


def jacobian_plan(
    model: Model, *, dtype: torch.dtype, device: torch.device
) -> JacobianPlan:
    """Return the model's `JacobianPlan` in `dtype` on `device`.

    The plan is built once per model, dtype and device.
    """
    return model._plan("jacobian", build_jacobian_plan, dtype=dtype, device=device)


__all__ = [
    "FkPlan",
    "JacobianPlan",
    "build_fk_plan",
    "build_jacobian_plan",
    "fk_plan",
    "jacobian_plan",
]
