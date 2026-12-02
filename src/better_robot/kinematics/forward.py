"""Forward kinematics: `forward_kinematics` turns a configuration into a frozen `KinematicState` of world transforms."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, TypeVar, final

import torch

from ..exceptions import (
    DeviceMismatchError,
    DtypeMismatchError,
    ModelError,
    QuaternionNormError,
    ShapeError,
)
from ..lie import so3
from ..lie.checks import check_tensor
from ..model._checks import batch_shape, expand_batch
from ..model.model import Model
from ._fk import joint_map, world_frames, world_transforms
from ._jacobian import geometry_about_first_joint, world_column_table
from ._plans import fk_plan, jacobian_plan
from .configuration import full_configuration_raw

_T = TypeVar("_T")

#: Tolerance of the opt-in quaternion norm check.
_QUATERNION_NORM_TOLERANCE = 0.1
#: The model fields a state's poses are computed from.
_POSE_FIELDS = ("joint_placements", "frame_placements")


def _poses(transforms: torch.Tensor) -> torch.Tensor:
    """``[R | p]: (..., 3, 4)`` to ``[x y z qx qy qz qw]: (..., 7)`` with canonical-sign quaternions."""
    return torch.cat(
        [transforms[..., 3], so3.from_matrix_raw(transforms[..., :3])], dim=-1
    )


@final
@dataclass(frozen=True, eq=False, kw_only=True)
class KinematicState:
    """World placements of every joint and frame at one configuration batch, as ``[R | p]`` matrices.

    Frame transforms, poses and the Jacobian column table are derived from the joint transforms on first use.
    Derived tensors are memoised under ``(name, mode)`` by the one writer `_memoised`, so a value made under
    ``torch.no_grad`` never serves a differentiable call, and one made under ``torch.inference_mode`` is served only
    there; ``dataclasses.replace`` starts with an empty memo.
    """

    model: Model  #: The model the state was computed from.
    q: torch.Tensor = field(  #: ``(B..., nq)`` configuration the state was computed at.
        repr=False
    )
    joint_transforms: torch.Tensor = (  #: ``(B..., njoints, 3, 4)`` world ``[R | p]`` of every joint.
        field(repr=False)
    )
    _memo: dict[tuple[str, bool | str], Any] = field(
        default_factory=dict, init=False, repr=False, compare=False
    )

    def __post_init__(self) -> None:
        """Check that ``q`` and the joint transforms have the model's sizes and one batch (``ShapeError``)."""
        # Shapes only, about 1.2 us: forward_kinematics builds a state on every call, and a hand-built one is caught
        # here instead of failing later with a raw IndexError.
        model, batch = self.model, tuple(self.q.shape[:-1])
        tables = (
            ("q", self.q, (model.nq,)),
            ("joint_transforms", self.joint_transforms, (model.njoints, 3, 4)),
        )
        for name, value, event in tables:
            if tuple(value.shape) != (*batch, *event):
                raise ShapeError(
                    f"{name} must have shape (B..., {', '.join(map(str, event))}) with the batch {batch} of q, got "
                    f"{tuple(value.shape)}; build a state with forward_kinematics(model, q)"
                )

    @property
    def frame_transforms(self) -> torch.Tensor:
        """``(B..., nframes, 3, 4)`` world ``[R | p]`` of every frame, computed from the joints on first use."""
        return self._memoised(
            "frame_transforms", lambda: world_frames(self.model, self.joint_transforms)
        )

    @property
    def joint_rotations(self) -> torch.Tensor:
        """``(B..., njoints, 3, 3)`` world joint rotation matrices, a view of `joint_transforms`."""
        return self.joint_transforms[..., :3]

    @property
    def joint_translations(self) -> torch.Tensor:
        """``(B..., njoints, 3)`` world joint origins, a view of `joint_transforms`."""
        return self.joint_transforms[..., 3]

    @property
    def frame_rotations(self) -> torch.Tensor:
        """``(B..., nframes, 3, 3)`` world frame rotation matrices, a view of `frame_transforms`."""
        return self.frame_transforms[..., :3]

    @property
    def frame_translations(self) -> torch.Tensor:
        """``(B..., nframes, 3)`` world frame origins, a view of `frame_transforms`."""
        return self.frame_transforms[..., 3]

    @property
    def joint_poses(self) -> torch.Tensor:
        """``(B..., njoints, 7)`` world poses ``[x y z qx qy qz qw]``, converted on first use."""
        return self._memoised("joint_poses", lambda: _poses(self.joint_transforms))

    @property
    def frame_poses(self) -> torch.Tensor:
        """``(B..., nframes, 7)`` world poses ``[x y z qx qy qz qw]``, converted on first use."""
        return self._memoised("frame_poses", lambda: _poses(self.frame_transforms))

    def joint_pose_of(self, joint: int | str) -> torch.Tensor:
        """``(B..., 7)`` world pose of one joint (id or name), without converting the others."""
        return _poses(self.joint_transforms[..., self.model.joint_id(joint), :, :])

    def frame_pose_of(self, frame: int | str) -> torch.Tensor:
        """``(B..., 7)`` world pose of one frame (id or name), without converting the others."""
        return _poses(self.frame_transforms[..., self.model.frame_id(frame), :, :])

    @property
    def jacobian_columns(self) -> torch.Tensor:
        """``(B..., 6, nv_full)`` world Jacobian column table shared by every joint and frame, built on first use.

        Column ``c`` holds ``Ad(oM_a) S_a[:, k]`` for its owner joint ``a`` and local column ``k``; a joint's world
        Jacobian is this table masked by the joint's support and reduced to the public ``nv`` (`jacobians`).
        """
        plan = jacobian_plan(self.model, dtype=self.q.dtype, device=self.q.device)
        return self._memoised(
            "jacobian_columns", lambda: world_column_table(self.joint_transforms, plan)
        )

    @property
    def world_geometry(
        self,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """`jacobian_columns`, joint rotations and origins about each sample's first joint, for `dynamics`.

        ``(columns (N, 6, nv_full), rotations (N, njoints, 3, 3), translations (N, njoints, 3), origin (N, 3))``
        with the batch flattened to ``N``; ``origin`` is joint 1's position and ``translations`` are relative to it,
        so float32 lever arms stay of the robot's size far from the world origin. Built on first use.
        """
        return self._memoised(
            "world_geometry",
            lambda: geometry_about_first_joint(
                self.joint_transforms, self.jacobian_columns
            ),
        )

    def _memoised(self, name: str, derive: Callable[[], _T]) -> _T:
        """``derive()`` once per ``(name, mode)``: the only writer of ``_memo``.

        ``mode`` is the grad mode, or ``"inference"`` under ``torch.inference_mode``, as in `Model._value`: an
        inference tensor is served only under inference mode, where autograd records nothing even inside
        ``enable_grad``, never to a later autograd call of the same state. Under ``torch.compile`` the
        derivation is traced into the graph instead (Dynamo cannot trace the inference-mode check).
        """
        if torch.compiler.is_compiling():
            return derive()
        key = (
            name,
            "inference"
            if torch.is_inference_mode_enabled()
            else torch.is_grad_enabled(),
        )
        if key not in self._memo:
            self._memo[key] = derive()
        return self._memo[key]


def check_state(model: Model, state: KinematicState) -> None:
    """Raise unless ``state`` comes from ``model`` or from a copy of it with the same placements, dtype and device.

    Every public function taking ``(model, state)`` calls it once (contract 06, C-STATE-6). The usual call passes
    the state's own model and returns at the identity test; a copy of the same robot (``with_values``, ``to``) is
    compared by `Model.structure_key`, and it must hold the state's own joint and frame placement tensors, since the
    state's poses come from those. ``TypeError`` for a non-state, ``ModelError`` for another structure or other
    placements, ``DtypeMismatchError`` / ``DeviceMismatchError`` for a state in another dtype or on another device,
    ``ShapeError`` for a model value batch (``with_values(body_inertias=...)``) that does not broadcast to the state's.
    """
    if not isinstance(state, KinematicState):
        raise TypeError(f"state must be a KinematicState, got {type(state).__name__}")
    if state.model is model:
        return
    if state.model.structure_key != model.structure_key:
        raise ModelError(
            f"state comes from model {state.model.name!r}, whose structure differs from model {model.name!r}; "
            "pass the state of forward_kinematics(model, q)"
        )
    dtype, device = state.q.dtype, state.q.device
    if dtype != model.dtype:
        raise DtypeMismatchError(
            f"state.dtype={dtype} != model.dtype={model.dtype}; pass the state of forward_kinematics(model, q)"
        )
    if device != model.device:
        raise DeviceMismatchError(
            f"state.device={device} != model.device={model.device}; pass the state of forward_kinematics(model, q)"
        )
    # Identity, not values: comparing values would read them, and a copy that keeps the placements shares them.
    stale = [
        name
        for name in _POSE_FIELDS
        if getattr(model, name) is not getattr(state.model, name)
    ]
    if stale:
        raise ModelError(
            f"state comes from a model with other {' and '.join(stale)} than model {model.name!r}, so its poses "
            "are not this model's: a model has placement tensors of its own after copy.deepcopy, a pickle round trip, "
            "a second load of the robot or with_values with new placements, even when their values are equal; "
            "recompute the state with forward_kinematics(model, q)"
        )
    batch = tuple(state.q.shape[:-1])
    if batch_shape(model, "state.q", state.q, (model.nq,)) != batch:
        raise ShapeError(
            f"the value batch of model {model.name!r} does not broadcast to the state batch {batch}; pass the state "
            "of forward_kinematics(model, q)"
        )


def _check_quaternion_norms(model: Model, q_full: torch.Tensor) -> None:
    """Raise `QuaternionNormError` if a spherical or free-flyer quaternion of ``q_full: (N, nq_full)`` is off unit norm.

    The plan's columns index the mimic-expanded configuration: a mimic joint before a quaternion joint shifts the
    quaternion's columns in the public ``q``, so the check reads ``q_full``.

    Converts a tensor predicate to a Python ``bool`` and so synchronises accelerators: called only behind the
    opt-in flag of `forward_kinematics`.
    """
    columns = fk_plan(
        model, dtype=q_full.dtype, device=q_full.device
    ).quaternion_columns  # (n_quat, 4)
    if columns.numel() == 0:
        return
    norms = q_full[:, columns].norm(dim=-1)  # (N, n_quat)
    tolerance = _QUATERNION_NORM_TOLERANCE
    # Within the tolerance, not outside it: a NaN norm compares false both ways and must raise.
    if not bool(  # bench-ok: opt-in public-boundary debug validation
        ((norms - 1.0).abs() <= tolerance).all()
    ):
        observed = (
            float(norms.min()),  # bench-ok: opt-in public-boundary debug validation
            float(norms.max()),  # bench-ok: opt-in public-boundary debug validation
        )
        raise QuaternionNormError(
            f"quaternion norm of a spherical or free-flyer joint outside [{1 - tolerance}, {1 + tolerance}] "
            f"(observed range {observed}). Normalise q before passing it."
        )


def forward_kinematics(
    model: Model, q: torch.Tensor, *, check_quaternion_norm: bool = False
) -> KinematicState:
    """Forward kinematics. ``q: (B..., nq)`` -> `KinematicState` of every joint and frame at batch ``broadcast(B..., I...)``.

    ``I...`` is the model's value batch; a ``q`` batch that does not broadcast with it raises `ShapeError`.
    ``check_quaternion_norm=True`` raises `QuaternionNormError` when the quaternion of any spherical or free-flyer
    joint is farther than 0.1 from unit norm. It syncs accelerators, so it is off by default.
    """
    check_tensor("q", q, shape=(model.nq,), dtype=model.dtype, device=model.device)
    batch = batch_shape(model, "q", q, (model.nq,))
    q = expand_batch("q", q, batch, (model.nq,))
    placements = joint_map(model)
    count = math.prod(batch)  # explicit: a model without coordinates has zero-width q
    nj = model.njoints
    # Unbatched placements are folded into the kernel's map; batched ones are flattened with q.
    if isinstance(placements, torch.Tensor) and placements.ndim > 3:
        placements = placements.broadcast_to(*batch, nj, 4, 4).reshape(count, nj, 4, 4)
    q_full = full_configuration_raw(model, q).reshape(count, model.nq_full)
    if check_quaternion_norm:
        _check_quaternion_norms(model, q_full)
    joints = world_transforms(model, q_full, placements)
    return KinematicState(
        model=model, q=q, joint_transforms=joints.view(*batch, nj, 3, 4)
    )


__all__ = ["KinematicState", "forward_kinematics"]
