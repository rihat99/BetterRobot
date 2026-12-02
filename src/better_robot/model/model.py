"""`Model`: one flat frozen record of a robot."""

from __future__ import annotations

import dataclasses
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any, TypeVar, final, override

import torch
from torch.utils import _pytree

from ..exceptions import ArgumentError, ModelError, ShapeError, UnknownNameError
from ..lie import se3
from ..lie.checks import broadcast_batch, check_dtype, check_tensor
from .joints.base import JointModel

_TENSOR_FIELDS = (
    "joint_placements",
    "body_inertias",
    "frame_placements",
    "lower_position_limit",
    "upper_position_limit",
    "velocity_limit",
    "effort_limit",
    "armature",
    "damping",
    "gravity",
    "q_neutral",
)
_BATCHED_FIELDS = ("joint_placements", "body_inertias", "frame_placements")
_V = TypeVar("_V", bound=torch.Tensor | tuple[torch.Tensor, ...])


@final
@dataclass(frozen=True, eq=False, repr=False, kw_only=True)
class Model:
    """A robot: static topology plus the tensors that parametrize it.

    Build one with `better_robot.load`. Static fields are plain Python and hashed into
    `structure_key`. Tensor fields, the entries below that open with a shape, are
    differentiable, moved by `to` and replaced by `with_values`. I... is an optional
    batch of robots that share one topology.

    Attributes:
        name: Name of the robot.
        joint_names: Name of each joint.
        body_names: Name of each body.
        frame_names: Name of each frame.
        joints: The `JointModel` of each joint. Joint 0 is the universe.
        parent_joint_ids: Parent joint of each joint, with
            `parent_joint_ids[0] == -1` and `parent_joint_ids[i] < i`.
        frame_parent_joint_ids: Parent joint of each frame.
        nqs: Public width of each joint's `q` slice.
        nvs: Public width of each joint's `v` slice.
        idx_qs: Public start of each joint's `q` slice.
        idx_vs: Public start of each joint's `v` slice.
        nqs_full: Width of each joint's slice of the configuration over every
            joint's coordinates.
        nvs_full: Width of each joint's slice of the tangent over every joint's
            coordinates.
        idx_qs_full: Start of each joint's slice of the configuration over every
            joint's coordinates.
        idx_vs_full: Start of each joint's slice of the tangent over every joint's
            coordinates.
        mimic_source_ids: Public joint that drives each joint, itself when the joint
            is not a mimic target.
        mimic_multipliers: Multiplier of each joint in
            `q_full[j] = multiplier * q[source] + offset`.
        mimic_offsets: Offset of each joint in the same formula.
        joint_placements: (I..., njoints, 7) pose of each joint in its parent joint
            frame.
        body_inertias: (I..., nbodies, 10) mass, centre of mass and symmetric
            inertia of each body.
        frame_placements: (I..., nframes, 7) pose of each frame in its parent joint
            frame.
        lower_position_limit: (nq,) lower position limit.
        upper_position_limit: (nq,) upper position limit.
        velocity_limit: (nv,) velocity limit.
        effort_limit: (nv,) effort limit.
        armature: (nv,) armature.
        damping: (nv,) damping.
        gravity: (6,) spatial gravity `[linear, angular]`.
        q_neutral: (nq,) neutral configuration.
        _plan_owner: The `Model` whose plans a `with_values` or `to` copy shares,
            else None. A static field that is not hashed.
    """

    name: str
    joint_names: tuple[str, ...]
    body_names: tuple[str, ...]
    frame_names: tuple[str, ...]
    joints: tuple[JointModel, ...]
    parent_joint_ids: tuple[int, ...]
    frame_parent_joint_ids: tuple[int, ...]
    nqs: tuple[int, ...]
    nvs: tuple[int, ...]
    idx_qs: tuple[int, ...]
    idx_vs: tuple[int, ...]
    nqs_full: tuple[int, ...]
    nvs_full: tuple[int, ...]
    idx_qs_full: tuple[int, ...]
    idx_vs_full: tuple[int, ...]
    mimic_source_ids: tuple[int, ...]
    mimic_multipliers: tuple[float, ...]
    mimic_offsets: tuple[float, ...]
    joint_placements: torch.Tensor
    body_inertias: torch.Tensor
    frame_placements: torch.Tensor
    lower_position_limit: torch.Tensor
    upper_position_limit: torch.Tensor
    velocity_limit: torch.Tensor
    effort_limit: torch.Tensor
    armature: torch.Tensor
    damping: torch.Tensor
    gravity: torch.Tensor
    q_neutral: torch.Tensor

    # Plans (constant tensors derived from the static fields) keyed by (kind, dtype,
    # device); never copied.
    _plans: dict = field(default_factory=dict, init=False, repr=False, compare=False)

    # Tensor-field values keyed by (kind, grad mode, requires_grad flags), stored only
    # without a graph; never copied.
    _memo: dict = field(default_factory=dict, init=False, repr=False, compare=False)

    # A copy keeps every static field and plans derive from those alone, so
    # `with_values` and `to` point their copy at the first model of the line, and
    # `_plan` takes that model's plans instead of building them again. Not in
    # `structure_key`, the pytree context or the value memo. The link is strong: a
    # copy keeps that model, with its tensors and value memo, alive and pickles it
    # along. A weak link would make every copy unpicklable and rebuild the plans once
    # the first model is dropped; `_plans` itself cannot be handed over, as it is
    # `init=False`.
    _plan_owner: Model | None = field(
        default=None,
        repr=False,
        compare=False,
        kw_only=True,
    )

    @property
    def nq(self) -> int:
        """Width of a public configuration `q`."""
        return sum(self.nqs)

    @property
    def nv(self) -> int:
        """Width of a public tangent `v`."""
        return sum(self.nvs)

    @property
    def nq_full(self) -> int:
        """Width of the configuration over every joint, mimic targets included."""
        return sum(self.nqs_full)

    @property
    def nv_full(self) -> int:
        """Width of the tangent over every joint, mimic targets included."""
        return sum(self.nvs_full)

    @property
    def njoints(self) -> int:
        """Number of joints, the universe included."""
        return len(self.joints)

    @property
    def nbodies(self) -> int:
        """Number of bodies, the universe included (one per joint)."""
        return len(self.body_names)

    @property
    def nframes(self) -> int:
        """Number of frames."""
        return len(self.frame_names)

    @property
    def dtype(self) -> torch.dtype:
        """dtype of every tensor field."""
        return self.joint_placements.dtype

    @property
    def device(self) -> torch.device:
        """Device of every tensor field."""
        return self.joint_placements.device

    @property
    def structure_key(self) -> tuple:
        """Hashable value of the static fields.

        Two models with equal keys share every plan and index table.
        """
        return tuple(getattr(self, name) for name in _STATIC_FIELDS)

    @override
    def __repr__(self) -> str:
        dtype = str(self.dtype).removeprefix("torch.")
        return (
            f"Model({self.name!r}, nq={self.nq}, nv={self.nv}, "
            f"njoints={self.njoints}, {dtype}, {self.device})"
        )

    def _id(self, kind: str, names: tuple[str, ...], value: int | str) -> int:
        if isinstance(value, str):
            if value not in names:
                raise UnknownNameError(kind, value, valid=names)
            return names.index(value)
        if not 0 <= value < len(names):
            raise ArgumentError(f"{kind} id {value} out of range [0, {len(names)})")
        return value

    def joint_id(self, joint: int | str) -> int:
        """Return the id of a joint given by name or by id.

        Args:
            joint: Name of the joint, or its id, which is range-checked.

        Raises:
            UnknownNameError: A name the model lacks.
            ArgumentError: An id out of range.
        """
        return self._id("joint", self.joint_names, joint)

    def frame_id(self, frame: int | str) -> int:
        """Return the id of a frame given by name or by id.

        Args:
            frame: Name of the frame, or its id, which is range-checked.

        Raises:
            UnknownNameError: A name the model lacks.
            ArgumentError: An id out of range.
        """
        return self._id("frame", self.frame_names, frame)

    def body_id(self, body: int | str) -> int:
        """Return the id of a body given by name or by id.

        Args:
            body: Name of the body, or its id, which is range-checked.

        Raises:
            UnknownNameError: A name the model lacks.
            ArgumentError: An id out of range.
        """
        return self._id("body", self.body_names, body)

    def q_permutation(
        self, other_joint_order: Sequence[str]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the gather indices from vectors laid out in another joint order.

        The external vectors concatenate this model's public per-joint slices in the
        given order. Names of zero-width joints may be omitted. Gather with
        `q_model = q_external[..., perm_q]`.

        Args:
            other_joint_order: Joint names in the order of the external vectors.

        Returns:
            perm_q: (nq,) gather indices into an external configuration.
            perm_v: (nv,) gather indices into an external tangent.

        Raises:
            ArgumentError: A duplicate name, or a missing joint that has a public q
                or v slice.
            UnknownNameError: A name the model lacks.
        """
        order = tuple(other_joint_order)
        duplicates = sorted({name for name in order if order.count(name) > 1})
        if duplicates:
            raise ArgumentError(
                f"other_joint_order contains duplicate joint names: {duplicates}"
            )

        joint_ids = [self.joint_id(name) for name in order]
        missing = [
            name
            for joint_id, name in enumerate(self.joint_names)
            if (self.nqs[joint_id] or self.nvs[joint_id]) and joint_id not in joint_ids
        ]
        if missing:
            raise ArgumentError(
                f"other_joint_order is missing joints with public q/v slices: {missing}"
            )

        # Start of each joint's slice in the external vectors.
        q_start, v_start = {}, {}
        q_offset = v_offset = 0
        for joint_id in joint_ids:
            q_start[joint_id], v_start[joint_id] = q_offset, v_offset
            q_offset += self.nqs[joint_id]
            v_offset += self.nvs[joint_id]

        # Walk the model's joints in its own order and gather each coordinate from its
        # external position.
        perm_q = [
            q_start[j] + k
            for j in range(self.njoints)
            if self.nqs[j]
            for k in range(self.nqs[j])
        ]

        perm_v = [
            v_start[j] + k
            for j in range(self.njoints)
            if self.nvs[j]
            for k in range(self.nvs[j])
        ]

        return (
            torch.tensor(perm_q, dtype=torch.long, device=self.device),
            torch.tensor(perm_v, dtype=torch.long, device=self.device),
        )

    def random_configuration(self, *, generator: torch.Generator) -> torch.Tensor:
        """Draw a configuration inside the position limits.

        A revolute joint without limits draws from `[-pi, pi]`, and one with a single
        limit from one turn beyond it. The generator is required, never the global
        RNG (principle 05: a draw is reproducible by construction). The draw happens
        on the model's device, as in `terms.random_start`, so `generator` lives
        there: `torch.Generator(device=model.device)`. A meta model holds no values,
        so it takes a CPU generator and is not checked for finite limits.

        Args:
            generator: Random generator on the model's device.

        Returns:
            (nq,) configuration.

        Raises:
            ArgumentError: A `generator` that is not a `torch.Generator`.
            ModelError: A joint without finite position limits.
        """
        if not isinstance(generator, torch.Generator):
            raise ArgumentError(
                "random_configuration needs "
                f"generator=torch.Generator().manual_seed(seed), got {generator!r}"
            )

        parts = []
        for joint_id, joint in enumerate(self.joints):
            width = self.nqs[joint_id]
            start = self.idx_qs[joint_id]
            if width:
                lower = self.lower_position_limit[start : start + width]
                upper = self.upper_position_limit[start : start + width]
                parts.append(joint.random(generator, lower=lower, upper=upper))

        if not parts:
            return torch.zeros(self.nq, dtype=self.dtype, device=self.device)
        sample = torch.cat(parts, dim=-1).to(dtype=self.dtype, device=self.device)

        # One host sync per call, off the hot path; a meta tensor has no values to read.
        if sample.device.type != "meta" and not bool(torch.isfinite(sample).all()):
            unlimited = [
                self.joint_names[j]
                for j, start in enumerate(self.idx_qs)
                if self.nqs[j]
                and not bool(torch.isfinite(sample[start : start + self.nqs[j]]).all())
            ]
            raise ModelError(
                f"joints without finite position limits: {unlimited}; "
                "set limits before sampling"
            )

        return sample

    def with_values(self, **fields: torch.Tensor) -> Model:
        """Return a copy with the given tensor fields replaced.

        Placements are normalised. `joint_placements`, `body_inertias` and
        `frame_placements` may carry a batch I... that broadcasts across the three.
        The other fields have exactly their event shape. The copy shares the plans of
        the first model of its line and keeps that model alive while it lives.

        Args:
            **fields: (I..., *event) new value of each named tensor field, such as
                `joint_placements=`.

        Returns:
            The copy, with the new values checked.

        Raises:
            ArgumentError: A name that is not a tensor field.
            ShapeError: A value of another event shape, a batch on a field that takes
                none, or value batches that do not broadcast.
            DtypeMismatchError: A value in another dtype than the model's.
            DeviceMismatchError: A value on another device than the model's.
        """
        unknown = sorted(set(fields) - set(_TENSOR_FIELDS))
        if unknown:
            raise ArgumentError(
                f"with_values: unknown tensor fields {unknown}; "
                f"valid: {list(_TENSOR_FIELDS)}"
            )

        # Check each value against the event shape of its field.
        checked = {}
        for name, value in fields.items():
            current = getattr(self, name)
            event = (
                tuple(current.shape[-2:])
                if name in _BATCHED_FIELDS
                else tuple(current.shape)
            )

            # Only the three batched fields may carry a batch.
            tensor = check_tensor(
                name, value, shape=event, dtype=self.dtype, device=self.device
            )
            if name not in _BATCHED_FIELDS and tensor.ndim != len(event):
                raise ShapeError(
                    f"{name} must have shape {event}, got {tuple(tensor.shape)}"
                )

            checked[name] = (
                se3.normalize_raw(tensor) if name.endswith("placements") else tensor
            )

        # The batches of the three batched fields, new or kept, must broadcast.
        batches = {
            name: tuple(checked.get(name, getattr(self, name)).shape[:-2])
            for name in _BATCHED_FIELDS
        }
        try:
            broadcast_batch(*batches.values())
        except ShapeError as error:
            raise ShapeError(f"value batches do not broadcast: {batches}") from error

        return dataclasses.replace(
            self,
            **checked,
            _plan_owner=self if self._plan_owner is None else self._plan_owner,
        )

    def to(
        self, device: torch.device | str | None = None, dtype: torch.dtype | None = None
    ) -> Model:
        """Return a copy with every tensor field on `device` in `dtype`.

        The copy shares the plans of the first model of its line, and a plan for a new
        dtype or device is built there on demand. It keeps that model, tensors
        included, alive while it lives, so `load(...).to("cuda")` holds the CPU model
        too.

        Args:
            device: Target device, or None to keep the current one.
            dtype: Target dtype, or None to keep the current one.

        Raises:
            DtypeMismatchError: A `dtype` other than float32 or float64.
        """
        if dtype is not None:
            check_dtype(dtype)

        moved = {
            name: getattr(self, name).to(device=device, dtype=dtype)
            for name in _TENSOR_FIELDS
        }

        return dataclasses.replace(
            self,
            **moved,
            _plan_owner=self if self._plan_owner is None else self._plan_owner,
        )

    def _plan(
        self,
        kind: str,
        build: Callable[[Model, torch.dtype, torch.device], Any],
        *,
        dtype: torch.dtype,
        device: torch.device,
    ) -> Any:
        """Return the `kind` plan for `dtype` and `device`, built on first use.

        `build(model, dtype, device)` builds the plan. A `with_values` or `to` copy
        takes the plan of its `_plan_owner`, building it there when missing, so every
        copy of one model shares one plan per key. A `dataclasses.replace` that changed
        a static field has another `structure_key` and builds its own.

        Under `torch.compile` a missing plan is built in the graph and not stored. The
        graph's outputs take the caller's mode, not the `inference_mode(False)` of the
        build (AOTAutograd drops it). So a plan stored by a call under
        `torch.inference_mode` would hold inference tensors and break every later
        autograd call.
        """
        key = (kind, dtype, device)
        if key not in self._plans:
            # A copy whose static fields still match the owner's shares its plans.
            owner = self._plan_owner
            if owner is None or owner.structure_key != self.structure_key:
                owner = self

            if key not in owner._plans:
                if torch.compiler.is_compiling():
                    return build(self, dtype, device)
                # An inference tensor in a plan would break later autograd calls.
                with torch.inference_mode(False):
                    owner._plans[key] = build(self, dtype, device)
            self._plans[key] = owner._plans[key]
        return self._plans[key]

    def _value(self, kind: str, derive: Callable[[Model], _V]) -> _V:
        """Return `derive(model)`, memoised once no tensor of it carries a graph.

        The value is a tensor or a tuple of tensors, memoised under
        `(kind, mode, requires_grad flags)`. `mode` is the grad mode, or "inference"
        under `torch.inference_mode`.

        The flags of the tensor fields are in the key so that `requires_grad_()` on a
        model tensor after a query, an in-place edit C-STATE-1 forbids, still gets a
        fresh value. A value made under `torch.inference_mode` is an inference tensor,
        which a later autograd call cannot save for backward. So it is served only
        under inference mode, where autograd records nothing, `enable_grad` or not.

        Under `torch.compile` the memo is read, never written, under the grad mode
        alone. Dynamo cannot trace the inference-mode check, and such a value is never
        an inference tensor. So a value an eager call stored enters the graph as an
        input, and a missing one is derived in the graph.
        """
        flags = tuple(getattr(self, name).requires_grad for name in _TENSOR_FIELDS)
        if torch.compiler.is_compiling():
            key = (kind, torch.is_grad_enabled(), flags)
            return self._memo[key] if key in self._memo else derive(self)

        mode = (
            "inference"
            if torch.is_inference_mode_enabled()
            else torch.is_grad_enabled()
        )
        key = (kind, mode, flags)

        if key not in self._memo:
            value = derive(self)
            # A differentiable call owns its graph.
            if any(part.requires_grad for part in _pytree.tree_leaves(value)):
                return value
            self._memo[key] = value
        return self._memo[key]


# The pytree context: the static fields (the plan link is not data of the robot).
_STATIC_FIELDS = tuple(
    f.name
    for f in dataclasses.fields(Model)
    if f.init and f.name not in (*_TENSOR_FIELDS, "_plan_owner")
)


def _flatten(model: Model) -> tuple[list[torch.Tensor], tuple]:
    return [getattr(model, name) for name in _TENSOR_FIELDS], model.structure_key


def _unflatten(leaves: Iterable[torch.Tensor], context: tuple) -> Model:
    static = dict(zip(_STATIC_FIELDS, context, strict=True))
    tensors = dict(zip(_TENSOR_FIELDS, leaves, strict=True))
    return Model(**static, **tensors)


_pytree.register_pytree_node(Model, _flatten, _unflatten)

__all__ = ["Model"]
