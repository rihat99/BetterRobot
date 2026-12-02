"""Forward kinematics kernel: one affine map and one matmul per tree level.

Every common joint transform is affine in a few features of `q`: `sin` and `cos` of a
revolute angle, the products `q_a q_b` of a unit quaternion, and the raw value of a
translation coordinate. So all joint transforms of a model come from one batched product
of each joint's own features with a constant per-joint matrix. That matrix depends only
on the topology and the joint axes (`_plans.FkPlan`, built once per model, dtype and
device; cost linear in the number of joints). Placements, which stay differentiable and
may be batched, are folded into that matrix when they carry no batch, or applied with
one matmul. The world chain needs one matmul per tree level.

Transforms are `[R | p]` matrices throughout; nothing is converted to quaternions here.
Rare joint kinds (planar, translation, helical, custom) are evaluated one by one through
their own `placement` and written into the same tensor. Frames are not computed here:
`KinematicState.frame_transforms` derives them from the joints on first use
(`world_frames`), so dynamics and joint-only callers never pay for them (21-23 % of a
batch-4096 FK call).

Everything stays autograd- and `torch.func`-safe (jacrev and jacfwd), with no host
syncs. The public wrapper traces as one graph under `torch.compile(fullgraph=True)`,
from a cold plan too (`tests/kinematics/test_fk_compile.py`,
`tests/kinematics/test_compilation.py`, and the zero graph breaks of
`tests/contract/test_compile_counters.py`).

The `(njoints, 7)` and `(nframes, 7)` placements are converted to `4x4` matrices by
`joint_map` and `world_frames` and memoised on the model by grad mode. Converting per
call cost 0.17 ms, 44 % of a batch-1 Panda FK call on CPU (0.19 -> 0.39 ms; one thread,
float32, torch 2.13, AMD EPYC 9654), and under 1.2 % at batch 4096. The memo holds
unbatched joint placements already folded into the feature map: the fold costs two
products independent of the batch size, which were 29 % of a batch-1 G1 FK call.
Placements that carry a graph are converted per call, so that each differentiable call
owns its graph.
"""

from __future__ import annotations

import torch

from ..lie import se3
from ..model.model import Model
from ._plans import fk_plan
from .compilation import fused_forms, small_matmul


def joint_map(model: Model) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Return the joint placements as the FK kernel reads them (`_joint_map`).

    Memoised on the model by grad or inference mode. Placements that carry a graph
    are converted per call.
    """
    return model._value("joint_matrices", _joint_map)


def _joint_map(model: Model) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Return the joint placement matrices, or fold them into the feature map.

    The joint transform is affine in the features, so constant placements fold into
    the map's weight and bias. They fold without a value batch or a rare joint kind.

    Returns:
        (I..., njoints, 4, 4) joint placement matrices, or the folded pair
        `(weight (njoints, F, 4, 4), bias (njoints, 4, 4))` in level order.
    """
    matrices = se3.to_matrix_raw(model.joint_placements)
    plan = fk_plan(model, dtype=matrices.dtype, device=matrices.device)
    if matrices.ndim > 3 or plan.fallbacks:
        return matrices

    if plan.inverse_order is not None:
        matrices = matrices.index_select(-3, plan.order)
    weight = matrices.unsqueeze(1) @ plan.weight
    bias = matrices @ plan.bias
    return weight, bias


def world_transforms(
    model: Model,
    q_full: torch.Tensor,
    joint_map: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
) -> torch.Tensor:
    """Return the world `[R | p]` of every joint, in joint order.

    Trusts validated inputs.

    Args:
        q_full: (N, nq_full) mimic-expanded configuration.
        joint_map: The value of `joint_map`. Its placement matrices are flattened to
            (N, njoints, 4, 4) when the model's values are batched.

    Returns:
        (N, njoints, 3, 4) world joint transforms.
    """
    plan = fk_plan(model, dtype=q_full.dtype, device=q_full.device)
    nj = plan.njoints
    count = q_full.shape[0]

    # The features each joint transform is affine in: sine and cosine of each angle,
    # the products of each quaternion, the raw linear coordinates.
    features = []
    n_circle = plan.circle_columns.shape[0]

    if plan.angle_columns.numel() or n_circle:
        angle = q_full.index_select(-1, plan.angle_columns)
        sine = [torch.sin(angle)]
        cosine = [torch.cos(angle)]
        if n_circle:
            pair = q_full[:, plan.circle_columns]  # (N, n, 2) as (cos, sin)
            pair = pair / pair.norm(dim=-1, keepdim=True)
            sine.append(pair[..., 1])
            cosine.append(pair[..., 0])
        features += sine + cosine

    if plan.quaternion_columns.numel():
        quaternion = q_full[:, plan.quaternion_columns]  # (N, n, 4)
        outer = quaternion.unsqueeze(-1) * quaternion.unsqueeze(-2)
        # The trace is |q|², so the quotient holds the products of the unit quaternion.
        # Kept as one statement, so the (N, n) trace is freed once used.
        outer = outer / outer.diagonal(dim1=-2, dim2=-1).sum(-1)[..., None, None]
        features.append(outer.flatten(-3))

    if plan.linear_columns.numel():
        features.append(q_full.index_select(-1, plan.linear_columns))

    # Each joint's own features, in level order. Kept as one statement, so the
    # concatenation of every joint's features is freed once gathered.
    if features:
        gathered = (
            torch.cat(features, dim=-1)
            .index_select(1, plan.feature_index)
            .view(count, nj, plan.feature_index.numel() // nj)
        )
    else:
        gathered = plan.bias.new_zeros(count, nj, 1)

    # The local transform of each joint: its placement times its joint transform.
    if isinstance(joint_map, tuple):
        weight, bias = joint_map

        if fused_forms():
            product = small_matmul(gathered.unsqueeze(-2), weight.flatten(-2))
            local = bias + product.view(count, nj, 4, 4)
        else:
            local = bias + torch.einsum("njf,jfab->njab", gathered, weight)
    else:
        placements = (
            joint_map
            if plan.inverse_order is None
            else joint_map.index_select(-3, plan.order)
        )
        joint = plan.bias + torch.einsum("njf,jfab->njab", gathered, plan.weight)

        # A rare joint kind writes the matrix of its own `placement` into its slot.
        # Kept as one statement, so the (N, 1, 4, 4) matrix is freed once copied.
        for slot, joint_id, start, width in plan.fallbacks:
            pose = model.joints[joint_id].placement(q_full[:, start : start + width])
            joint = joint.index_copy(1, slot, se3.to_matrix_raw(pose).unsqueeze(1))
        local = placements @ joint  # (N, nj, 4, 4), level order

    # Chain the local transforms down the tree, one matmul per level.
    first_start, first_stop = plan.level_slices[0]
    levels = [local[:, first_start:first_stop, :3]]
    for (start, stop), position in zip(plan.level_slices[1:], plan.parent_position):
        parent = (
            levels[-1] if position is None else levels[-1].index_select(1, position)
        )
        levels.append(small_matmul(parent, local[:, start:stop]))

    world = torch.cat(levels, dim=1)
    return (
        world
        if plan.inverse_order is None
        else world.index_select(1, plan.inverse_order)
    )


def world_frames(model: Model, joints: torch.Tensor) -> torch.Tensor:
    """Return the world `[R | p]` of every frame from the joints'.

    B... already holds the model's value batch I..., so batched frame placements
    broadcast.

    Args:
        joints: (B..., njoints, 3, 4) world joint transforms.

    Returns:
        (B..., nframes, 3, 4) world frame transforms.
    """
    # Memoised as joint_map.
    frames = model._value(
        "frame_matrices", lambda m: se3.to_matrix_raw(m.frame_placements)
    )
    plan = fk_plan(model, dtype=joints.dtype, device=joints.device)
    parents = joints.index_select(-3, plan.frame_parents)

    # einsum is several times faster than a broadcast matmul on CPU when one side has
    # no batch axis.
    return (
        torch.einsum("...fab,fbc->...fac", parents, frames)
        if frames.ndim == 3
        else parents @ frames
    )


__all__ = ["joint_map", "world_frames", "world_transforms"]
