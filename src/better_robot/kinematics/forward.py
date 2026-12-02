"""Forward kinematics: from a configuration to a frozen `KinematicState`.

`forward_kinematics` turns a configuration into a frozen `KinematicState` of world
transforms.
"""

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

# Tolerance of the opt-in quaternion norm check.
_QUATERNION_NORM_TOLERANCE = 0.1

# The model fields a state's poses are computed from.
_POSE_FIELDS = ("joint_placements", "frame_placements")


def _poses(transforms: torch.Tensor) -> torch.Tensor:
    """Convert `[R | p]` matrices to poses with canonical-sign quaternions.

    Args:
        transforms: (..., 3, 4) `[R | p]` matrices.

    Returns:
        (..., 7) poses `[x y z qx qy qz qw]`.
    """
    translations = transforms[..., 3]
    quaternions = so3.from_matrix_raw(transforms[..., :3])
    return torch.cat([translations, quaternions], dim=-1)


@final
@dataclass(frozen=True, eq=False, kw_only=True)
class KinematicState:
    """World placements of every joint and frame at one configuration batch.

    The placements are `[R | p]` matrices. Frame transforms, poses and the Jacobian
    column table are derived from the joint transforms on first use. Derived tensors
    are memoised under `(name, mode)` by the one writer `_memoised`. So a value made
    under `torch.no_grad` never serves a differentiable call, and one made under
    `torch.inference_mode` is served only there. `dataclasses.replace` starts with an
    empty memo.

    Attributes:
        model: The model the state was computed from.
        q: (B..., nq) configuration the state was computed at.
        joint_transforms: (B..., njoints, 3, 4) world `[R | p]` of every joint.
    """

    model: Model
    q: torch.Tensor = field(repr=False)
    joint_transforms: torch.Tensor = field(repr=False)
    _memo: dict[tuple[str, bool | str], Any] = field(
        default_factory=dict, init=False, repr=False, compare=False
    )

    def __post_init__(self) -> None:
        """Check the shapes of `q` and the joint transforms against the model.

        Both must have the model's sizes and one batch.

        Raises:
            ShapeError: Another size or another batch.
        """
        # Shapes only, about 1.2 us: forward_kinematics builds a state on every call,
        # and a hand-built one is caught here instead of failing later with a raw
        # IndexError.
        model = self.model
        batch = tuple(self.q.shape[:-1])
        tables = (
            ("q", self.q, (model.nq,)),
            ("joint_transforms", self.joint_transforms, (model.njoints, 3, 4)),
        )

        for name, value, event in tables:
            if tuple(value.shape) != (*batch, *event):
                raise ShapeError(
                    f"{name} must have shape (B..., {', '.join(map(str, event))}) "
                    f"with the batch {batch} of q, got {tuple(value.shape)}; "
                    "build a state with forward_kinematics(model, q)"
                )

    @property
    def frame_transforms(self) -> torch.Tensor:
        """(B..., nframes, 3, 4) world `[R | p]` of every frame.

        Computed from the joints on first use.
        """
        return self._memoised(
            "frame_transforms", lambda: world_frames(self.model, self.joint_transforms)
        )

    @property
    def joint_rotations(self) -> torch.Tensor:
        """(B..., njoints, 3, 3) world rotation matrix of every joint.

        A view of `joint_transforms`.
        """
        return self.joint_transforms[..., :3]

    @property
    def joint_translations(self) -> torch.Tensor:
        """(B..., njoints, 3) world origin of every joint.

        A view of `joint_transforms`.
        """
        return self.joint_transforms[..., 3]

    @property
    def frame_rotations(self) -> torch.Tensor:
        """(B..., nframes, 3, 3) world rotation matrix of every frame.

        A view of `frame_transforms`.
        """
        return self.frame_transforms[..., :3]

    @property
    def frame_translations(self) -> torch.Tensor:
        """(B..., nframes, 3) world origin of every frame.

        A view of `frame_transforms`.
        """
        return self.frame_transforms[..., 3]

    @property
    def joint_poses(self) -> torch.Tensor:
        """(B..., njoints, 7) world pose `[x y z qx qy qz qw]` of every joint.

        Converted on first use.
        """
        return self._memoised("joint_poses", lambda: _poses(self.joint_transforms))

    @property
    def frame_poses(self) -> torch.Tensor:
        """(B..., nframes, 7) world pose `[x y z qx qy qz qw]` of every frame.

        Converted on first use.
        """
        return self._memoised("frame_poses", lambda: _poses(self.frame_transforms))

    def joint_pose_of(self, joint: int | str) -> torch.Tensor:
        """Return the world pose of one joint, without converting the others.

        Args:
            joint: Id or name of the joint.

        Returns:
            (B..., 7) world pose.
        """
        return _poses(self.joint_transforms[..., self.model.joint_id(joint), :, :])

    def frame_pose_of(self, frame: int | str) -> torch.Tensor:
        """Return the world pose of one frame, without converting the others.

        Args:
            frame: Id or name of the frame.

        Returns:
            (B..., 7) world pose.
        """
        return _poses(self.frame_transforms[..., self.model.frame_id(frame), :, :])

    @property
    def jacobian_columns(self) -> torch.Tensor:
        """(B..., 6, nv_full) world Jacobian column table, built on first use.

        Every joint and frame shares the table. Column `c` holds `Ad(oM_a) S_a[:, k]`
        for its owner joint `a` and local column `k`. A joint's world Jacobian is this
        table masked by the joint's support and reduced to the public `nv`
        (`jacobians`).
        """
        plan = jacobian_plan(self.model, dtype=self.q.dtype, device=self.q.device)
        return self._memoised(
            "jacobian_columns", lambda: world_column_table(self.joint_transforms, plan)
        )

    @property
    def world_geometry(
        self,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Jacobian columns and joint frames about the first joint, for `dynamics`.

        The tuple holds `jacobian_columns` (N, 6, nv_full) about `origin`, the joint
        rotations (N, njoints, 3, 3), the joint translations (N, njoints, 3) and
        `origin` (N, 3), with the batch flattened to N. `origin` is joint 1's position
        and `translations` are relative to it, so float32 lever arms stay of the
        robot's size far from the world origin. Built on first use.
        """
        return self._memoised(
            "world_geometry",
            lambda: geometry_about_first_joint(
                self.joint_transforms, self.jacobian_columns
            ),
        )

    def _memoised(self, name: str, derive: Callable[[], _T]) -> _T:
        """Return `derive()`, memoised once per `(name, mode)`.

        This is the only writer of `_memo`. `mode` is the grad mode, or "inference"
        under `torch.inference_mode`, as in `Model._value`. An inference tensor is
        served only under inference mode, where autograd records nothing even inside
        `enable_grad`, never to a later autograd call of the same state. Under
        `torch.compile` the derivation is traced into the graph instead (Dynamo cannot
        trace the inference-mode check).
        """
        if torch.compiler.is_compiling():
            return derive()

        mode = (
            "inference"
            if torch.is_inference_mode_enabled()
            else torch.is_grad_enabled()
        )
        key = (name, mode)
        if key not in self._memo:
            self._memo[key] = derive()
        return self._memo[key]


def check_state(model: Model, state: KinematicState) -> None:
    """Check that `state` comes from `model` or from a copy of it.

    A copy must have the same placements, dtype and device. Every public function
    taking `(model, state)` calls this once (contract 06, C-STATE-6). The usual call
    passes the state's own model and returns at the identity test. A copy of the same
    robot (`with_values`, `to`) is compared by `Model.structure_key`, and it must hold
    the state's own joint and frame placement tensors, since the state's poses come
    from those.

    Raises:
        TypeError: A `state` that is not a `KinematicState`.
        ModelError: Another structure, or other placement tensors.
        DtypeMismatchError: A state in another dtype.
        DeviceMismatchError: A state on another device.
        ShapeError: A model value batch, as from `with_values(body_inertias=...)`,
            that does not broadcast to the state's.
    """
    if not isinstance(state, KinematicState):
        raise TypeError(f"state must be a KinematicState, got {type(state).__name__}")
    if state.model is model:
        return

    if state.model.structure_key != model.structure_key:
        raise ModelError(
            f"state comes from model {state.model.name!r}, "
            f"whose structure differs from model {model.name!r}; "
            "pass the state of forward_kinematics(model, q)"
        )

    dtype = state.q.dtype
    device = state.q.device
    if dtype != model.dtype:
        raise DtypeMismatchError(
            f"state.dtype={dtype} != model.dtype={model.dtype}; "
            "pass the state of forward_kinematics(model, q)"
        )
    if device != model.device:
        raise DeviceMismatchError(
            f"state.device={device} != model.device={model.device}; "
            "pass the state of forward_kinematics(model, q)"
        )

    # Identity, not values: comparing values would read them, and a copy that keeps
    # the placements shares them.
    stale = [
        name
        for name in _POSE_FIELDS
        if getattr(model, name) is not getattr(state.model, name)
    ]

    if stale:
        raise ModelError(
            f"state comes from a model with other {' and '.join(stale)} "
            f"than model {model.name!r}, so its poses are not this model's: "
            "a model has placement tensors of its own after copy.deepcopy, "
            "a pickle round trip, a second load of the robot or with_values with new "
            "placements, even when their values are equal; "
            "recompute the state with forward_kinematics(model, q)"
        )

    batch = tuple(state.q.shape[:-1])
    if batch_shape(model, "state.q", state.q, (model.nq,)) != batch:
        raise ShapeError(
            f"the value batch of model {model.name!r} does not broadcast to the "
            f"state batch {batch}; pass the state of forward_kinematics(model, q)"
        )


def _check_quaternion_norms(model: Model, q_full: torch.Tensor) -> None:
    """Raise `QuaternionNormError` if a joint quaternion is off unit norm.

    The joints checked are the spherical and free-flyer ones. The plan's columns index
    the mimic-expanded configuration: a mimic joint before a quaternion joint shifts
    the quaternion's columns in the public `q`, so the check reads `q_full`.

    Converts a tensor predicate to a Python `bool` and so synchronises accelerators:
    called only behind the opt-in flag of `forward_kinematics`.

    Args:
        q_full: (N, nq_full) mimic-expanded configuration.
    """
    plan = fk_plan(model, dtype=q_full.dtype, device=q_full.device)
    columns = plan.quaternion_columns  # (n_quat, 4)
    if columns.numel() == 0:
        return

    norms = q_full[:, columns].norm(dim=-1)  # (N, n_quat)
    tolerance = _QUATERNION_NORM_TOLERANCE

    # Within the tolerance, not outside it: a NaN norm compares false both ways and
    # must raise.
    within = ((norms - 1.0).abs() <= tolerance).all()
    if not bool(within):  # bench-ok: opt-in public-boundary debug validation
        observed = (
            float(norms.min()),  # bench-ok: opt-in public-boundary debug validation
            float(norms.max()),  # bench-ok: opt-in public-boundary debug validation
        )

        raise QuaternionNormError(
            "quaternion norm of a spherical or free-flyer joint outside "
            f"[{1 - tolerance}, {1 + tolerance}] "
            f"(observed range {observed}). Normalise q before passing it."
        )


def forward_kinematics(
    model: Model, q: torch.Tensor, *, check_quaternion_norm: bool = False
) -> KinematicState:
    """Compute the world transforms of every joint and frame.

    I... is the model's value batch, and the state's batch is `broadcast(B..., I...)`.

    Args:
        q: (B..., nq) configuration.
        check_quaternion_norm: Raise `QuaternionNormError` when the quaternion of any
            spherical or free-flyer joint is farther than 0.1 from unit norm. It
            syncs accelerators, so it is off by default.

    Returns:
        The `KinematicState` of every joint and frame.

    Raises:
        ShapeError: A `q` batch that does not broadcast with the value batch.
        QuaternionNormError: A quaternion off unit norm, with `check_quaternion_norm`.
    """
    check_tensor("q", q, shape=(model.nq,), dtype=model.dtype, device=model.device)
    batch = batch_shape(model, "q", q, (model.nq,))
    q = expand_batch("q", q, batch, (model.nq,))

    placements = joint_map(model)
    # Explicit, because a model without coordinates has a zero-width q.
    count = math.prod(batch)
    nj = model.njoints

    # Unbatched placements are folded into the kernel's map; batched ones are flattened
    # with q.
    if isinstance(placements, torch.Tensor) and placements.ndim > 3:
        placements = placements.broadcast_to(*batch, nj, 4, 4).reshape(count, nj, 4, 4)
    q_full = full_configuration_raw(model, q).reshape(count, model.nq_full)
    if check_quaternion_norm:
        _check_quaternion_norms(model, q_full)

    flat = world_transforms(model, q_full, placements)
    joints = flat.view(*batch, nj, 3, 4)
    return KinematicState(model=model, q=q, joint_transforms=joints)


__all__ = ["KinematicState", "forward_kinematics"]
