"""Public (reduced) coordinates of a model.

The module holds the mimic expansion and the configuration manifold. The public `q` and
`v` omit mimic targets, while the recursions run over every joint. `full_configuration`
and `full_tangent` expand, and `reduced_columns` and `reduced_mass_matrix` contract,
with the same affine map. That map is a pure function of the model's static mimic
fields.

`integrate` and `difference` are the retraction and the tangent of the public
coordinates. The coordinates are grouped by `JointManifold`: each group is one batched
call of the manifold's own map over the gathered coordinate columns, so every joint
kind on a manifold shares one formula. Mimic targets have no public coordinates and
take no part.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import final

import torch

from ..exceptions import ShapeError
from ..lie.checks import broadcast_batch, check_tensor
from ..model.manifolds import EUCLIDEAN, JointManifold
from ..model.model import Model


@final
@dataclass(frozen=True)
class MimicPlan:
    """Affine map between public and full coordinates.

    The configuration maps as `q_full = q @ q_expansion.mT + q_offset`.

    Attributes:
        q_expansion: (nq_full, nq) expansion of the configuration.
        q_offset: (nq_full,) offset of the configuration.
        v_expansion: (nv_full, nv) expansion of the tangent.
    """

    q_expansion: torch.Tensor
    q_offset: torch.Tensor
    v_expansion: torch.Tensor


def build_mimic_plan(
    model: Model, dtype: torch.dtype, device: torch.device
) -> MimicPlan:
    """Build the expansion matrices from the model's mimic fields.

    The fields are `mimic_source_ids`, `mimic_multipliers` and `mimic_offsets`.
    """
    q_entries: list[tuple[int, int, float]] = []  # (full row, public column, weight)
    v_entries: list[tuple[int, int, float]] = []
    q_offset = [0.0] * model.nq_full
    for joint_id in range(model.njoints):
        full_q = model.idx_qs_full[joint_id]
        full_v = model.idx_vs_full[joint_id]

        # A mimic target follows its source's public coordinate: q scaled and offset,
        # v scaled.
        source = model.mimic_source_ids[joint_id]
        if source != joint_id:
            q_entries.append(
                (full_q, model.idx_qs[source], model.mimic_multipliers[joint_id])
            )
            v_entries.append(
                (full_v, model.idx_vs[source], model.mimic_multipliers[joint_id])
            )
            q_offset[full_q] = model.mimic_offsets[joint_id]
            continue

        # Any other joint maps its own public coordinates one to one.
        q_entries += [
            (full_q + k, model.idx_qs[joint_id] + k, 1.0)
            for k in range(model.nqs_full[joint_id])
        ]
        v_entries += [
            (full_v + k, model.idx_vs[joint_id] + k, 1.0)
            for k in range(model.nvs_full[joint_id])
        ]

    def matrix(
        entries: list[tuple[int, int, float]], shape: tuple[int, int]
    ) -> torch.Tensor:
        result = torch.zeros(shape, dtype=dtype, device=device)
        rows, columns, weights = zip(*entries) if entries else ((), (), ())
        result[list(rows), list(columns)] = torch.tensor(
            weights, dtype=dtype, device=device
        )
        return result

    return MimicPlan(
        q_expansion=matrix(q_entries, (model.nq_full, model.nq)),
        q_offset=torch.tensor(q_offset, dtype=dtype, device=device),
        v_expansion=matrix(v_entries, (model.nv_full, model.nv)),
    )


def mimic_plan(model: Model, *, dtype: torch.dtype, device: torch.device) -> MimicPlan:
    """Return the model's `MimicPlan` in `dtype` on `device`.

    The plan is built once per model, dtype and device.
    """
    return model._plan("mimic", build_mimic_plan, dtype=dtype, device=device)


def full_configuration(model: Model, q: torch.Tensor) -> torch.Tensor:
    """Return `q` with the mimic targets filled in.

    A model without mimics returns `q` itself.

    Args:
        q: (B..., nq) public configuration.

    Returns:
        (B..., nq_full) configuration over every joint.

    Raises:
        TypeError: A `q` that is not a tensor.
        ShapeError: A `q` whose last axis is not `nq`.
        DtypeMismatchError: A `q` in another dtype than the model's.
        DeviceMismatchError: A `q` on another device than the model's.
    """
    check_tensor("q", q, shape=(model.nq,), dtype=model.dtype, device=model.device)
    return full_configuration_raw(model, q)


def full_configuration_raw(model: Model, q: torch.Tensor) -> torch.Tensor:
    """Run `full_configuration` without input checks, for a checked `q`.

    Args:
        q: (B..., nq) checked public configuration.

    Returns:
        (B..., nq_full) configuration over every joint.
    """
    if model.nq_full == model.nq:
        return q

    plan = mimic_plan(model, dtype=q.dtype, device=q.device)
    return q @ plan.q_expansion.mT + plan.q_offset


def full_tangent(model: Model, v: torch.Tensor) -> torch.Tensor:
    """Return a public tangent over every joint.

    Args:
        v: (B..., nv) velocity or acceleration.

    Returns:
        (B..., nv_full) tangent over every joint.
    """
    if model.nv_full == model.nv:
        return v

    plan = mimic_plan(model, dtype=v.dtype, device=v.device)
    return v @ plan.v_expansion.mT


def reduced_columns(model: Model, full: torch.Tensor) -> torch.Tensor:
    """Sum full-tangent columns onto the public tangent.

    Args:
        full: (B..., nv_full) columns, such as a generalized force or Jacobian rows.

    Returns:
        (B..., nv) columns over the public tangent.
    """
    if model.nv_full == model.nv:
        return full

    plan = mimic_plan(model, dtype=full.dtype, device=full.device)
    return full @ plan.v_expansion


def reduced_mass_matrix(model: Model, mass_full: torch.Tensor) -> torch.Tensor:
    """Project a mass matrix onto the public tangent, `G.T @ M @ G`.

    Args:
        mass_full: (B..., nv_full, nv_full) mass matrix over every joint.

    Returns:
        (B..., nv, nv) mass matrix over the public tangent.
    """
    if model.nv_full == model.nv:
        return mass_full

    plan = mimic_plan(model, dtype=mass_full.dtype, device=mass_full.device)
    expansion = plan.v_expansion
    return expansion.mT @ mass_full @ expansion


@final
@dataclass(frozen=True)
class ManifoldPlan:
    """Coordinate columns of each manifold on one device.

    Attributes:
        device: Device of the column tensors.
        groups: `(manifold, q columns (n, nq), v columns (n, nv))` of each manifold.
        whole: The manifold of every coordinate when one manifold holds them all in
            order (an arm of revolute joints), else None. `integrate` and
            `difference` then step the whole vectors without a gather and a scatter.
    """

    device: torch.device
    groups: tuple[tuple[JointManifold, torch.Tensor, torch.Tensor], ...]
    whole: JointManifold | None

    def columns(self, manifold: JointManifold) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the long q and v columns of `manifold`.

        Returns:
            q_columns: (n, manifold.nq) configuration columns.
            v_columns: (n, manifold.nv) tangent columns. n is 0 when no joint lives
                on the manifold.
        """
        for candidate, q_columns, v_columns in self.groups:
            if candidate is manifold:
                return q_columns, v_columns

        empty = torch.zeros(0, dtype=torch.long, device=self.device)
        return empty.reshape(0, manifold.nq), empty.reshape(0, manifold.nv)


def build_manifold_plan(
    model: Model, dtype: torch.dtype, device: torch.device
) -> ManifoldPlan:
    """Group the public coordinates by manifold, as integer columns.

    The columns have the integer `dtype`.
    """
    columns: dict[JointManifold, tuple[list[list[int]], list[list[int]]]] = {}
    for joint_id, joint in enumerate(model.joints):
        if model.nqs[joint_id] == 0:
            continue
        manifold = joint.manifold
        q_columns, v_columns = columns.setdefault(manifold, ([], []))
        q_start = model.idx_qs[joint_id]
        v_start = model.idx_vs[joint_id]

        # A joint holds one or more blocks of its manifold's width.
        for block in range(joint.nq // manifold.nq):
            q_columns.append(
                [q_start + block * manifold.nq + k for k in range(manifold.nq)]
            )
            v_columns.append(
                [v_start + block * manifold.nv + k for k in range(manifold.nv)]
            )

    # A single manifold that holds every coordinate in order steps whole vectors.
    whole = None
    if len(columns) == 1:
        manifold, (q_columns, v_columns) = next(iter(columns.items()))
        in_order = sum(q_columns, []) == list(range(model.nq)) and sum(
            v_columns, []
        ) == list(range(model.nv))
        whole = manifold if in_order else None

    return ManifoldPlan(
        device=device,
        whole=whole,
        groups=tuple(
            (
                manifold,
                torch.tensor(q_columns, dtype=dtype, device=device).reshape(
                    -1, manifold.nq
                ),
                torch.tensor(v_columns, dtype=dtype, device=device).reshape(
                    -1, manifold.nv
                ),
            )
            for manifold, (q_columns, v_columns) in columns.items()
        ),
    )


def manifold_plan(model: Model, *, device: torch.device) -> ManifoldPlan:
    """Return the model's `ManifoldPlan` on `device`.

    The plan is built once per model and device, whatever the model's dtype.
    """
    return model._plan("manifold", build_manifold_plan, dtype=torch.long, device=device)


def euclidean_columns(model: Model) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the public coordinates on the `EUCLIDEAN` manifold.

    These are the coordinates whose joints declare that manifold, where `integrate`
    adds `v` to `q`. The grouping is the one `integrate` itself uses.

    Returns:
        q_columns: (n,) long configuration columns on the model's device.
        v_columns: (n,) long tangent columns on the model's device.
    """
    plan = manifold_plan(model, device=model.device)
    q_columns, v_columns = plan.columns(EUCLIDEAN)
    return q_columns.reshape(-1), v_columns.reshape(-1)


def _pair(
    model: Model,
    name_a: str,
    a: torch.Tensor,
    name_b: str,
    b: torch.Tensor,
    width_a: int,
    width_b: int,
):
    """Check two tensor inputs and expand them to their common batch."""
    check_tensor(name_a, a, shape=(width_a,), dtype=model.dtype, device=model.device)
    check_tensor(name_b, b, shape=(width_b,), dtype=model.dtype, device=model.device)
    try:
        batch = broadcast_batch(a.shape[:-1], b.shape[:-1])
    except ShapeError as error:
        raise ShapeError(
            f"{name_a} batch {tuple(a.shape[:-1])} and "
            f"{name_b} batch {tuple(b.shape[:-1])} do not broadcast"
        ) from error

    return a.expand(*batch, width_a), b.expand(*batch, width_b), batch


def integrate(model: Model, q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Step `q` along `v` on the configuration manifold, `q ⊕ v`.

    Args:
        q: (B..., nq) configuration.
        v: (B..., nv) tangent.

    Returns:
        (B..., nq) stepped configuration.

    Raises:
        ShapeError: A wrong last axis, or batches that do not broadcast.
        DtypeMismatchError: An input in another dtype than the model's.
        DeviceMismatchError: An input on another device than the model's.
    """
    q, v, _ = _pair(model, "q", q, "v", v, model.nq, model.nv)
    plan = manifold_plan(model, device=q.device)

    # One manifold over the whole vectors: one call, no gather and no scatter.
    if plan.whole is not None:
        manifold = plan.whole
        q_blocks = q.unflatten(-1, (-1, manifold.nq))
        v_blocks = v.unflatten(-1, (-1, manifold.nv))
        stepped = manifold.integrate(q_blocks, v_blocks)
        return stepped.flatten(-2)

    # Otherwise each manifold steps its gathered columns, written back in place.
    result = q.clone()
    for manifold, q_columns, v_columns in plan.groups:
        values = manifold.integrate(q[..., q_columns], v[..., v_columns])
        result = result.index_copy(
            -1, q_columns.reshape(-1), values.flatten(start_dim=-2)
        )
    return result


def difference(model: Model, q0: torch.Tensor, q1: torch.Tensor) -> torch.Tensor:
    """Return the tangent from `q0` to `q1`, `q1 ⊖ q0`.

    Args:
        q0: (B..., nq) start configuration.
        q1: (B..., nq) end configuration.

    Returns:
        (B..., nv) tangent.

    Raises:
        ShapeError: A wrong last axis, or batches that do not broadcast.
        DtypeMismatchError: An input in another dtype than the model's.
        DeviceMismatchError: An input on another device than the model's.
    """
    q0, q1, batch = _pair(model, "q0", q0, "q1", q1, model.nq, model.nq)
    plan = manifold_plan(model, device=q0.device)

    # One manifold over the whole vectors: one call, no gather and no scatter.
    if plan.whole is not None:
        manifold = plan.whole
        q0_blocks = q0.unflatten(-1, (-1, manifold.nq))
        q1_blocks = q1.unflatten(-1, (-1, manifold.nq))
        tangent = manifold.difference(q0_blocks, q1_blocks)
        return tangent.flatten(-2)

    # Otherwise each manifold subtracts its gathered columns, written into place.
    result = q0.new_zeros(*batch, model.nv)
    for manifold, q_columns, v_columns in plan.groups:
        values = manifold.difference(q0[..., q_columns], q1[..., q_columns])
        result = result.index_copy(
            -1, v_columns.reshape(-1), values.flatten(start_dim=-2)
        )
    return result


__all__ = [
    "ManifoldPlan",
    "MimicPlan",
    "difference",
    "euclidean_columns",
    "full_configuration",
    "full_tangent",
    "integrate",
    "manifold_plan",
    "mimic_plan",
    "reduced_columns",
    "reduced_mass_matrix",
]
